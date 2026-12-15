#pragma once
// Wait-free O(1) localisation table cache (0 LOCK ops on hot reads, retired-list UAF-safe).
// Uses an owned contiguous sorted copy + adaptive <=16-bit Radix Prefix Directory (<=256 KB,
// ~3 entries per bucket on 1 cache line, exact std::lower_bound first-entry semantics) for
// sorted 64-bit FNV-1a tables, with open-addressing fallback for unsorted inputs, and
// per-object stability tracking so multi-table (e.g. primary + fallback language) alternating
// lookups never ping-pong reset the build counter.

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <new>
#include <vector>

namespace ckit::loc {

struct LocHashEntry {
    uint64_t hash64;
    int32_t  off;
    int32_t  pad;
};
static_assert(sizeof(LocHashEntry) == 16u, "LocHashEntry must be 16 bytes");

struct LocHashSlot {
    uint64_t hash64 = 0u;
    int32_t  off    = 0;
    uint32_t tag    = 0u; // 0 = empty, 1 = occupied
};
static_assert(sizeof(LocHashSlot) == 16u, "LocHashSlot must be 16 bytes");

struct LocHashSnapshot {
    const uint8_t*                  obj           = nullptr;
    const LocHashEntry*             data          = nullptr;
    int32_t                         count         = 0;
    uint32_t                        epoch         = 0u;
    uint32_t                        session_epoch = 0u;

    // Mode 1 (primary): owned sorted copy + adaptive radix prefix directory (<=256 KB).
    bool                            use_radix     = false;
    uint32_t                        radix_shift   = 64u;
    std::unique_ptr<LocHashEntry[]> entries;
    std::unique_ptr<uint32_t[]>     buckets;

    // Mode 2 (fallback for unsorted arrays): Fibonacci open-addressing table.
    uint32_t                        shift         = 60u;
    uint32_t                        mask          = 0u;
    std::unique_ptr<LocHashSlot[]>  slots;

    __forceinline bool Matches(const uint8_t* q_obj,
                               const LocHashEntry* q_data,
                               int32_t q_count,
                               uint32_t q_epoch,
                               uint32_t q_sess) const noexcept {
        return obj == q_obj &&
               data == q_data &&
               count == q_count &&
               epoch == q_epoch &&
               session_epoch == q_sess;
    }

    bool Build(const uint8_t* in_obj,
               const LocHashEntry* in_data,
               int32_t in_count,
               uint32_t in_epoch,
               uint32_t in_sess) noexcept {
        constexpr int32_t kMaxLocEntries = 1 << 24;
        if (!in_obj || !in_data || in_count <= 0 || in_count > kMaxLocEntries) {
            return false;
        }

        const size_t n = static_cast<size_t>(in_count);
        auto* raw_entries = new (std::nothrow) LocHashEntry[n];
        if (!raw_entries) {
            return false;
        }
        std::memcpy(raw_entries, in_data, n * sizeof(LocHashEntry));

        bool is_sorted = true;
        for (size_t i = 1u; i < n; ++i) {
            if (raw_entries[i].hash64 < raw_entries[i - 1u].hash64) {
                is_sorted = false;
                break;
            }
        }

        if (is_sorted) {
            // Choose adaptive radix bits so average bucket holds ~2-4 entries, capped at 16 bits (256 KB).
            uint32_t radix_bits = 4u;
            const size_t target = n >> 1u;
            while (radix_bits < 16u && (size_t(1) << (radix_bits + 1u)) <= target) {
                ++radix_bits;
            }
            const size_t num_buckets = size_t(1) << radix_bits;
            const uint32_t rshift = 64u - radix_bits;

            auto* raw_buckets = new (std::nothrow) uint32_t[num_buckets + 1u];
            if (!raw_buckets) {
                delete[] raw_entries;
                return false;
            }

            size_t b = 0u;
            for (size_t i = 0u; i < n; ++i) {
                const size_t hb = static_cast<size_t>(raw_entries[i].hash64 >> rshift);
                while (b <= hb) {
                    raw_buckets[b++] = static_cast<uint32_t>(i);
                }
            }
            while (b <= num_buckets) {
                raw_buckets[b++] = static_cast<uint32_t>(n);
            }

            obj           = in_obj;
            data          = in_data;
            count         = in_count;
            epoch         = in_epoch;
            session_epoch = in_sess;
            use_radix     = true;
            radix_shift   = rshift;
            entries.reset(raw_entries);
            buckets.reset(raw_buckets);
            slots.reset();
            return true;
        }

        // Unsorted fallback: open-addressing Fibonacci hash table preserving FIRST-entry semantics.
        size_t cap = 16u;
        const size_t min_cap = n * 2u;
        while (cap < min_cap && cap < (size_t(1) << 26u)) {
            cap <<= 1u;
        }
        if (cap < min_cap) {
            delete[] raw_entries;
            return false;
        }

        auto* raw_slots = new (std::nothrow) LocHashSlot[cap]();
        if (!raw_slots) {
            delete[] raw_entries;
            return false;
        }

        uint32_t log2_cap = 0u;
        for (size_t t = cap; t > 1u; t >>= 1u) {
            ++log2_cap;
        }
        const uint32_t sh = 64u - log2_cap;
        const uint32_t mk = static_cast<uint32_t>(cap - 1u);

        for (size_t i = 0u; i < n; ++i) {
            const uint64_t h = raw_entries[i].hash64;
            uint32_t idx = static_cast<uint32_t>((h * 0x9E3779B97F4A7C15ULL) >> sh);
            for (;;) {
                LocHashSlot& s = raw_slots[idx];
                if (s.tag == 0u) {
                    s.hash64 = h;
                    s.off    = raw_entries[i].off;
                    s.tag    = 1u;
                    break;
                }
                if (s.hash64 == h) {
                    break;
                }
                idx = (idx + 1u) & mk;
            }
        }

        delete[] raw_entries;
        obj           = in_obj;
        data          = in_data;
        count         = in_count;
        epoch         = in_epoch;
        session_epoch = in_sess;
        use_radix     = false;
        radix_shift   = 64u;
        shift         = sh;
        mask          = mk;
        entries.reset();
        buckets.reset();
        slots.reset(raw_slots);
        return true;
    }

    __forceinline bool FindOffset(uint64_t h, int32_t& out_off) const noexcept {
        if (use_radix) {
            const uint32_t b = static_cast<uint32_t>(h >> radix_shift);
            const uint32_t* const bkt = buckets.get();
            uint32_t lo = bkt[b];
            uint32_t hi = bkt[b + 1u];
            const LocHashEntry* const arr = entries.get();
            const uint32_t len = hi - lo;
            if (len <= 16u) {
                for (uint32_t i = lo; i < hi; ++i) {
                    const uint64_t eh = arr[i].hash64;
                    if (eh >= h) {
                        if (eh == h) {
                            out_off = arr[i].off;
                            return true;
                        }
                        return false;
                    }
                }
                return false;
            }
            // Binary search (lower_bound) for dense/skewed bucket, exact first-entry semantics.
            while (lo < hi) {
                const uint32_t mid = lo + ((hi - lo) >> 1u);
                if (arr[mid].hash64 < h) {
                    lo = mid + 1u;
                } else {
                    hi = mid;
                }
            }
            if (lo < static_cast<uint32_t>(count) && arr[lo].hash64 == h) {
                out_off = arr[lo].off;
                return true;
            }
            return false;
        }

        const LocHashSlot* const tbl = slots.get();
        const uint32_t mk = mask;
        uint32_t idx = static_cast<uint32_t>((h * 0x9E3779B97F4A7C15ULL) >> shift);
        for (;;) {
            const LocHashSlot& s = tbl[idx];
            if (s.tag == 0u) {
                return false;
            }
            if (s.hash64 == h) {
                out_off = s.off;
                return true;
            }
            idx = (idx + 1u) & mk;
        }
    }
};

// Wait-free reader cache (0 LOCK instructions on hot path, zero UAF ever).
// Active snapshots live in `snaps_`; replaced snapshots are retained in
// `retired_` and destroyed only at process exit.
class LocHashTableCache {
public:
    static constexpr size_t kMaxSlots   = 8u;
    static constexpr size_t kMaxRetired = 128u;

    ~LocHashTableCache() noexcept {
        for (size_t i = 0u; i < kMaxSlots; ++i) {
            const LocHashSnapshot* const p = snaps_[i].exchange(nullptr, std::memory_order_acq_rel);
            delete p;
        }
        retired_.clear();
    }

    const LocHashSnapshot* AcquireSnapshot(const uint8_t* self,
                                           const LocHashEntry* data,
                                           int32_t count,
                                           uint32_t cur_epoch,
                                           uint32_t cur_sess,
                                           const std::atomic<uint32_t>& mutating_flag,
                                           const std::atomic<uint32_t>& epoch_flag,
                                           uint32_t build_threshold = 64u) noexcept {
        const LocHashSnapshot* s0 = snaps_[0].load(std::memory_order_acquire);
        if (s0 != nullptr && s0->Matches(self, data, count, cur_epoch, cur_sess)) {
            return s0;
        }
        const LocHashSnapshot* s1 = snaps_[1].load(std::memory_order_acquire);
        if (s1 != nullptr && s1->Matches(self, data, count, cur_epoch, cur_sess)) {
            return s1;
        }
        for (size_t i = 2u; i < kMaxSlots; ++i) {
            const LocHashSnapshot* si = snaps_[i].load(std::memory_order_acquire);
            if (si != nullptr && si->Matches(self, data, count, cur_epoch, cur_sess)) {
                return si;
            }
        }

        if (build_lock_.exchange(1u, std::memory_order_acquire) != 0u) {
            return nullptr;
        }

        const LocHashSnapshot* result = nullptr;
        do {
            if (mutating_flag.load(std::memory_order_acquire) != 0u ||
                epoch_flag.load(std::memory_order_acquire) != cur_epoch) {
                break;
            }

            for (size_t i = 0u; i < kMaxSlots; ++i) {
                const LocHashSnapshot* si = snaps_[i].load(std::memory_order_acquire);
                if (si != nullptr && si->Matches(self, data, count, cur_epoch, cur_sess)) {
                    result = si;
                    break;
                }
            }
            if (result != nullptr) {
                break;
            }

            // Per-object stability tracking so alternating primary/fallback language tables
            // accumulate hits independently instead of resetting each other on every call.
            if (build_threshold > 1u) {
                StableTracker* tr = nullptr;
                for (size_t i = 0u; i < kMaxSlots; ++i) {
                    if (stable_[i].obj == self) {
                        tr = &stable_[i];
                        break;
                    }
                }
                if (!tr) {
                    for (size_t i = 0u; i < kMaxSlots; ++i) {
                        if (stable_[i].obj == nullptr) {
                            tr = &stable_[i];
                            break;
                        }
                    }
                    if (!tr) {
                        tr = &stable_[stable_evict_++ & (kMaxSlots - 1u)];
                        tr->rebuilds = 0u;
                    }
                    tr->obj   = self;
                    tr->epoch = cur_epoch;
                    tr->hits  = 1u;
                    break;
                }
                if (tr->epoch != cur_epoch) {
                    tr->epoch = cur_epoch;
                    tr->hits  = 1u;
                    break;
                }
                // Adaptive backoff on rapid startup mutations: 64 -> 128 -> 256 -> 512 -> 1024 -> 2048.
                const uint32_t shift_bo = (tr->rebuilds < 5u) ? tr->rebuilds : 5u;
                uint32_t eff_thresh = build_threshold << shift_bo;
                if (eff_thresh > 2048u) eff_thresh = 2048u;
                if (++tr->hits < eff_thresh) {
                    break;
                }
                if (tr->rebuilds < 32u) {
                    ++tr->rebuilds;
                }
            }

            size_t target_slot = kMaxSlots;
            for (size_t i = 0u; i < kMaxSlots; ++i) {
                const LocHashSnapshot* si = snaps_[i].load(std::memory_order_relaxed);
                if (si != nullptr && si->obj == self) {
                    target_slot = i;
                    break;
                }
            }
            if (target_slot == kMaxSlots) {
                for (size_t i = 0u; i < kMaxSlots; ++i) {
                    const LocHashSnapshot* si = snaps_[i].load(std::memory_order_relaxed);
                    if (si == nullptr || si->epoch != cur_epoch || si->session_epoch != cur_sess) {
                        target_slot = i;
                        break;
                    }
                }
            }
            if (target_slot == kMaxSlots) {
                break;
            }

            const LocHashSnapshot* const old_snap = snaps_[target_slot].load(std::memory_order_relaxed);
            if (old_snap != nullptr && retired_.size() >= kMaxRetired) {
                break;
            }

            std::unique_ptr<LocHashSnapshot> built(new (std::nothrow) LocHashSnapshot());
            if (!built || !built->Build(self, data, count, cur_epoch, cur_sess)) {
                break;
            }

            if (mutating_flag.load(std::memory_order_acquire) != 0u ||
                epoch_flag.load(std::memory_order_acquire) != cur_epoch) {
                break;
            }

            if (old_snap != nullptr) {
                retired_.emplace_back(const_cast<LocHashSnapshot*>(old_snap));
            }
            const LocHashSnapshot* const published = built.release();
            snaps_[target_slot].store(published, std::memory_order_release);
            result = published;
        } while (false);

        build_lock_.store(0u, std::memory_order_release);
        return result;
    }

private:
    struct StableTracker {
        const uint8_t* obj      = nullptr;
        uint32_t       epoch    = 0xFFFFFFFFu;
        uint32_t       hits     = 0u;
        uint32_t       rebuilds = 0u;
    };

    std::atomic<const LocHashSnapshot*>           snaps_[kMaxSlots]{};
    std::atomic<uint32_t>                         build_lock_{0u};
    std::vector<std::unique_ptr<LocHashSnapshot>> retired_;
    StableTracker                                 stable_[kMaxSlots]{};
    uint32_t                                      stable_evict_ = 0u;
};

template <typename OrigFn, uint32_t DataOff = 0x20u, uint32_t CountOff = 0x2Cu>
inline const char* LocFindByHashFast(const uint8_t* self,
                                     uint64_t hash64,
                                     LocHashTableCache& cache,
                                     const uint8_t* const* buf_slot,
                                     uint32_t buf_field_off,
                                     const std::atomic<uint32_t>& mutating_flag,
                                     const std::atomic<uint32_t>& epoch_flag,
                                     uint32_t cur_sess,
                                     OrigFn&& orig_fallback,
                                     bool& out_handled_by_hash,
                                     uint32_t build_threshold = 64u) noexcept {
    out_handled_by_hash = false;
    if (!self || !buf_slot) {
        return orig_fallback(self, hash64);
    }
    const uint32_t cur_epoch = epoch_flag.load(std::memory_order_acquire);
    if (mutating_flag.load(std::memory_order_acquire) != 0u) {
        return orig_fallback(self, hash64);
    }

    const int32_t count = *reinterpret_cast<const int32_t*>(self + CountOff);
    if (count == 0) {
        if (epoch_flag.load(std::memory_order_acquire) != cur_epoch) {
            return orig_fallback(self, hash64);
        }
        out_handled_by_hash = true;
        return nullptr;
    }
    if (count < 0) {
        return orig_fallback(self, hash64);
    }

    const LocHashEntry* const data = *reinterpret_cast<const LocHashEntry* const*>(self + DataOff);
    if (!data) {
        return orig_fallback(self, hash64);
    }
    if (epoch_flag.load(std::memory_order_acquire) != cur_epoch) {
        return orig_fallback(self, hash64);
    }

    const LocHashSnapshot* const snap = cache.AcquireSnapshot(
        self, data, count, cur_epoch, cur_sess, mutating_flag, epoch_flag, build_threshold);
    if (!snap) {
        return orig_fallback(self, hash64);
    }

    int32_t entry_off = 0;
    const bool found = snap->FindOffset(hash64, entry_off);
    if (!found) {
        if (epoch_flag.load(std::memory_order_acquire) != cur_epoch) {
            return orig_fallback(self, hash64);
        }
        out_handled_by_hash = true;
        return nullptr;
    }

    const uint8_t* const loc_mgr = *buf_slot;
    if (!loc_mgr) {
        return orig_fallback(self, hash64);
    }
    const char* const buf = *reinterpret_cast<const char* const*>(loc_mgr + buf_field_off);
    if (!buf) {
        return orig_fallback(self, hash64);
    }
    if (epoch_flag.load(std::memory_order_acquire) != cur_epoch) {
        return orig_fallback(self, hash64);
    }

    out_handled_by_hash = true;
    return buf + static_cast<ptrdiff_t>(entry_off);
}

} // namespace ckit::loc
