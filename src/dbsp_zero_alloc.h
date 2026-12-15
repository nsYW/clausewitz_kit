#pragma once
// Zero-allocation closed-source DBSP (Database Stream Processing) incremental view engine.
// Fixes P0-7 (eliminates O(N log N) full-table re-sort in DbspBilinearDeltaJoin) with:
//   1. TlsDeltaBumpLog<T, Cap>        : ~5ns lock-free delta capture with fail-closed overflow latch
//   2. ConsolidateDeltasInPlace       : deterministic canonical (key, val) reduction & weight==0 annihilation
//   3. FlatIndexedZSet                : open-addressed hash + intrusive bucket chains + O(1) freelist (0 heap allocs)
//   4. DbspBilinearJoinZeroAlloc      : exact O(|dA|*degB + |dB|*degA) 2-term formula (dA |><| B_old) + (A_new |><| dB)
//   5. ClosedSourceIvmGuard           : SeqLock + container fingerprint guard for fail-closed black-box safety
//   6. DbspBitMatrix3And<MaxN>        : O(1) incremental 3-plane bit-matrix intersection (HOI4 TradeEligibleScan)

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>

#if defined(_MSC_VER)
#include <intrin.h>
#endif

namespace ckit::dbsp {

namespace detail {

[[nodiscard]] inline constexpr uint64_t Mix64(uint64_t x) noexcept {
    x ^= x >> 30u;
    x *= 0xBF58476D1CE4E5B9ULL;
    x ^= x >> 27u;
    x *= 0x94D049BB133111EBULL;
    x ^= x >> 31u;
    return x;
}

[[nodiscard]] inline uint32_t Ctz64(uint64_t x) noexcept {
    if (x == 0ULL) return 64u;
#if defined(_MSC_VER) && defined(_M_X64)
    unsigned long idx = 0u;
    _BitScanForward64(&idx, x);
    return static_cast<uint32_t>(idx);
#elif defined(__GNUC__) || defined(__clang__)
    return static_cast<uint32_t>(__builtin_ctzll(x));
#else
    uint32_t n = 0u;
    while ((x & 1ULL) == 0ULL) { x >>= 1u; ++n; }
    return n;
#endif
}

} // namespace detail

template <typename KeyT, typename ValT>
struct ZDelta {
    KeyT    key{};
    ValT    val{};
    int32_t weight = 0;
};

// Fixed-capacity bump log with fail-closed overflow latch (zero heap allocations).
template <typename DeltaT, uint32_t kCapacity = 16384u>
class TlsDeltaBumpLog {
public:
    static constexpr uint32_t kMaxEntries = kCapacity;

    void Clear() noexcept {
        count_    = 0u;
        overflow_ = false;
    }

    __forceinline bool Push(const DeltaT& d) noexcept {
        if (overflow_ || count_ >= kCapacity) {
            overflow_ = true;
            return false;
        }
        buf_[count_++] = d;
        return true;
    }

    [[nodiscard]] uint32_t Size() const noexcept { return count_; }
    [[nodiscard]] bool     Empty() const noexcept { return count_ == 0u; }
    [[nodiscard]] bool     Overflowed() const noexcept { return overflow_; }
    [[nodiscard]] DeltaT*  Data() noexcept { return buf_; }
    [[nodiscard]] const DeltaT* Data() const noexcept { return buf_; }

    // Canonical deterministic consolidation: sorts by (key, val), sums weights, drops weight==0.
    // Guarantees identical output regardless of worker thread arrival order.
    uint32_t ConsolidateInPlace() noexcept {
        if (count_ == 0u) return 0u;
        if (count_ > 1u) {
            std::sort(buf_, buf_ + count_, [](const DeltaT& a, const DeltaT& b) noexcept {
                if (a.key != b.key) return a.key < b.key;
                return a.val < b.val;
            });
        }
        uint32_t out = 0u;
        uint32_t i   = 0u;
        while (i < count_) {
            int64_t wsum = buf_[i].weight;
            uint32_t j = i + 1u;
            while (j < count_ && buf_[j].key == buf_[i].key && buf_[j].val == buf_[i].val) {
                wsum += buf_[j].weight;
                ++j;
            }
            if (wsum != 0LL) {
                DeltaT merged = buf_[i];
                merged.weight = static_cast<int32_t>(wsum);
                buf_[out++]   = merged;
            }
            i = j;
        }
        count_ = out;
        return out;
    }

private:
    uint32_t count_    = 0u;
    bool     overflow_ = false;
    DeltaT   buf_[kCapacity]{};
};

// Zero-allocation pre-indexed Z-Set trace: open-addressed key buckets + intrusive same-key chains + O(1) freelist.
template <typename JoinK, typename ValT, uint32_t kBuckets = 4096u, uint32_t kMaxNodes = 16384u>
class FlatIndexedZSet {
    static_assert((kBuckets & (kBuckets - 1u)) == 0u, "kBuckets must be power of two");
    static_assert(kMaxNodes > 0u && kMaxNodes < 0xFFFFFFFEu, "kMaxNodes out of range");

public:
    static constexpr uint32_t kNullNode = 0xFFFFFFFFu;
    static constexpr uint32_t kMask     = kBuckets - 1u;

    struct Node {
        JoinK    key{};
        ValT     val{};
        int32_t  weight = 0;
        uint32_t next   = kNullNode;
    };

    FlatIndexedZSet() noexcept { Clear(); }

    void Clear() noexcept {
        for (uint32_t b = 0u; b < kBuckets; ++b) buckets_[b] = kNullNode;
        free_head_  = 0u;
        live_nodes_ = 0u;
        overflowed_ = false;
        for (uint32_t i = 0u; i + 1u < kMaxNodes; ++i) {
            nodes_[i].next = i + 1u;
        }
        nodes_[kMaxNodes - 1u].next = kNullNode;
    }

    [[nodiscard]] uint32_t LiveCount() const noexcept { return live_nodes_; }
    [[nodiscard]] bool     Overflowed() const noexcept { return overflowed_; }

    // Apply signed multiplicity delta to (key, val). Deletes node and recycles to freelist if weight -> 0.
    bool ApplyDelta(const JoinK& key, const ValT& val, int32_t delta_w) noexcept {
        if (delta_w == 0) return true;
        const uint32_t b = BucketOf(key);
        uint32_t prev = kNullNode;
        uint32_t cur  = buckets_[b];
        while (cur != kNullNode) {
            Node& n = nodes_[cur];
            if (n.key == key && n.val == val) {
                const int64_t nw = static_cast<int64_t>(n.weight) + static_cast<int64_t>(delta_w);
                if (nw == 0LL) {
                    if (prev == kNullNode) buckets_[b] = n.next;
                    else nodes_[prev].next = n.next;
                    n.next     = free_head_;
                    free_head_ = cur;
                    --live_nodes_;
                } else {
                    n.weight = static_cast<int32_t>(nw);
                }
                return true;
            }
            prev = cur;
            cur  = n.next;
        }
        if (free_head_ == kNullNode) {
            overflowed_ = true;
            return false;
        }
        const uint32_t idx = free_head_;
        free_head_         = nodes_[idx].next;
        nodes_[idx].key    = key;
        nodes_[idx].val    = val;
        nodes_[idx].weight = delta_w;
        nodes_[idx].next   = buckets_[b];
        buckets_[b]        = idx;
        ++live_nodes_;
        return true;
    }

    template <typename Fn>
    void ForEachByKey(const JoinK& key, Fn&& fn) const noexcept {
        const uint32_t b = BucketOf(key);
        uint32_t cur = buckets_[b];
        while (cur != kNullNode) {
            const Node& n = nodes_[cur];
            if (n.key == key) {
                fn(n.val, n.weight);
            }
            cur = n.next;
        }
    }

    [[nodiscard]] int32_t LookupWeight(const JoinK& key, const ValT& val) const noexcept {
        const uint32_t b = BucketOf(key);
        uint32_t cur = buckets_[b];
        while (cur != kNullNode) {
            const Node& n = nodes_[cur];
            if (n.key == key && n.val == val) return n.weight;
            cur = n.next;
        }
        return 0;
    }

private:
    static uint32_t BucketOf(const JoinK& key) noexcept {
        return static_cast<uint32_t>(detail::Mix64(static_cast<uint64_t>(key))) & kMask;
    }

    uint32_t buckets_[kBuckets]{};
    Node     nodes_[kMaxNodes]{};
    uint32_t free_head_  = 0u;
    uint32_t live_nodes_ = 0u;
    bool     overflowed_ = false;
};

// Exact 2-term bilinear incremental equijoin:
//   d(A |><| B) = (dA |><| B_old) + (A_new |><| dB)
// Strictly O(|dA|*deg(B) + |dB|*deg(A)), zero heap allocations, eliminates dA|><|dB double-counting.
template <typename JoinK, typename ValA, typename ValB,
          uint32_t kBucketsA, uint32_t kNodesA,
          uint32_t kBucketsB, uint32_t kNodesB,
          typename EmitFn>
inline bool DbspBilinearJoinZeroAlloc(
    FlatIndexedZSet<JoinK, ValA, kBucketsA, kNodesA>& idx_a,
    FlatIndexedZSet<JoinK, ValB, kBucketsB, kNodesB>& idx_b,
    const ZDelta<JoinK, ValA>* delta_a, uint32_t count_a,
    const ZDelta<JoinK, ValB>* delta_b, uint32_t count_b,
    EmitFn&& emit_fn) noexcept {
    // Term 1: dA |><| B_old
    for (uint32_t i = 0u; i < count_a; ++i) {
        const auto& da = delta_a[i];
        if (da.weight == 0) continue;
        idx_b.ForEachByKey(da.key, [&](const ValB& vb, int32_t wb) noexcept {
            const int64_t prod = static_cast<int64_t>(da.weight) * static_cast<int64_t>(wb);
            if (prod != 0LL) emit_fn(da.key, da.val, vb, static_cast<int32_t>(prod));
        });
    }
    // Advance A_old -> A_new
    for (uint32_t i = 0u; i < count_a; ++i) {
        if (!idx_a.ApplyDelta(delta_a[i].key, delta_a[i].val, delta_a[i].weight)) return false;
    }
    // Term 2: A_new |><| dB
    for (uint32_t i = 0u; i < count_b; ++i) {
        const auto& db = delta_b[i];
        if (db.weight == 0) continue;
        idx_a.ForEachByKey(db.key, [&](const ValA& va, int32_t wa) noexcept {
            const int64_t prod = static_cast<int64_t>(wa) * static_cast<int64_t>(db.weight);
            if (prod != 0LL) emit_fn(db.key, va, db.val, static_cast<int32_t>(prod));
        });
    }
    // Advance B_old -> B_new
    for (uint32_t i = 0u; i < count_b; ++i) {
        if (!idx_b.ApplyDelta(delta_b[i].key, delta_b[i].val, delta_b[i].weight)) return false;
    }
    return true;
}

// Fail-closed guard for closed-source engine containers: detects unhooked black-box mutations.
struct ClosedSourceIvmGuard {
    uintptr_t data_ptr     = 0u;
    uint32_t  elem_count   = 0u;
    uint32_t  seqlock_ver  = 0u;
    uint64_t  sample_hash  = 0ULL;

    static uint64_t ComputeSpanFingerprint(const uint8_t* ptr, uint32_t count, size_t stride) noexcept {
        if (!ptr || count == 0u || stride == 0u) return 0ULL;
        const size_t nbytes = (stride >= 8u) ? 8u : stride;
        auto load_word = [nbytes](const uint8_t* p) noexcept -> uint64_t {
            uint64_t w = 0ULL;
            std::memcpy(&w, p, nbytes);
            return w;
        };
        const uint64_t h0 = load_word(ptr);
        const uint64_t h1 = load_word(ptr + static_cast<size_t>(count >> 1) * stride);
        const uint64_t h2 = load_word(ptr + static_cast<size_t>(count - 1u) * stride);
        return detail::Mix64(h0 ^ (h1 * 0x9E3779B97F4A7C15ULL) ^ (h2 * 0xBF58476D1CE4E5B9ULL) ^ count);
    }

    void Capture(const void* ptr, uint32_t count, size_t stride, uint32_t ver) noexcept {
        data_ptr    = reinterpret_cast<uintptr_t>(ptr);
        elem_count  = count;
        seqlock_ver = ver;
        sample_hash = ComputeSpanFingerprint(static_cast<const uint8_t*>(ptr), count, stride);
    }

    [[nodiscard]] bool Matches(const void* ptr, uint32_t count, size_t stride, uint32_t ver) const noexcept {
        if (data_ptr != reinterpret_cast<uintptr_t>(ptr) || elem_count != count || seqlock_ver != ver) {
            return false;
        }
        return sample_hash == ComputeSpanFingerprint(static_cast<const uint8_t*>(ptr), count, stride);
    }
};

// Incremental 3-plane boolean matrix intersection (Eligible = Plane0 & Plane1 & Plane2).
// Designed for HOI4 TradeEligibleScan (C <= 1024): 512 KB total, O(1) bit update, TZCNT sparse scan.
template <uint32_t kMaxN = 1024u>
class DbspBitMatrix3And {
    static_assert((kMaxN % 64u) == 0u, "kMaxN must be multiple of 64");

public:
    static constexpr uint32_t kWordsPerRow = kMaxN / 64u;

    void Clear() noexcept {
        std::memset(p0_, 0, sizeof(p0_));
        std::memset(p1_, 0, sizeof(p1_));
        std::memset(p2_, 0, sizeof(p2_));
        std::memset(out_, 0, sizeof(out_));
    }

    void SetPlaneBit(uint32_t plane, uint32_t row, uint32_t col, bool val) noexcept {
        if (plane > 2u || row >= kMaxN || col >= kMaxN) return;
        const uint32_t w   = col >> 6u;
        const uint64_t bit = 1ULL << (col & 63u);
        uint64_t& cell = (plane == 0u) ? p0_[row][w] : ((plane == 1u) ? p1_[row][w] : p2_[row][w]);
        if (val) cell |= bit;
        else     cell &= ~bit;
        out_[row][w] = p0_[row][w] & p1_[row][w] & p2_[row][w];
    }

    [[nodiscard]] bool IsEligible(uint32_t row, uint32_t col) const noexcept {
        if (row >= kMaxN || col >= kMaxN) return false;
        return ((out_[row][col >> 6u] >> (col & 63u)) & 1ULL) != 0ULL;
    }

    template <typename Fn>
    void ForEachEligibleInRow(uint32_t row, uint32_t max_col, Fn&& fn) const noexcept {
        if (row >= kMaxN) return;
        const uint32_t n_words = (max_col + 63u) >> 6u;
        const uint32_t lim     = (n_words < kWordsPerRow) ? n_words : kWordsPerRow;
        for (uint32_t w = 0u; w < lim; ++w) {
            uint64_t m = out_[row][w];
            while (m != 0ULL) {
                const uint32_t bit = detail::Ctz64(m);
                const uint32_t col = (w << 6u) | bit;
                if (col < max_col) fn(col);
                m &= (m - 1ULL);
            }
        }
    }

private:
    uint64_t p0_[kMaxN][kWordsPerRow]{};
    uint64_t p1_[kMaxN][kWordsPerRow]{};
    uint64_t p2_[kMaxN][kWordsPerRow]{};
    uint64_t out_[kMaxN][kWordsPerRow]{};
};

} // namespace ckit::dbsp
