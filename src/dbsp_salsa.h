#pragma once
// [DEPRECATED — P0-7] Legacy vector/sort-based Salsa + DBSP prototype.
// Superseded by `dbsp_zero_alloc.h` (ckit::dbsp: zero-alloc TlsDeltaBumpLog, FlatIndexedZSet,
// O(|dA|*degB + |dB|*degA) DbspBilinearJoinZeroAlloc, ClosedSourceIvmGuard, DbspBitMatrix3And).
// Retained only for backwards-compatibility with legacy offline tests; DO NOT wire into new hot paths.

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

namespace ckit::inc {

namespace detail {

[[nodiscard]] inline constexpr uint64_t Mix64(uint64_t x) noexcept {
    x ^= x >> 30u;
    x *= 0xBF58476D1CE4E5B9ULL;
    x ^= x >> 27u;
    x *= 0x94D049BB133111EBULL;
    x ^= x >> 31u;
    return x;
}

[[nodiscard]] inline uint64_t HashBytes64(const void* data, size_t len) noexcept {
    const auto* p = static_cast<const unsigned char*>(data);
    uint64_t h = 0xCBF29CE484222325ULL;
    for (size_t i = 0u; i < len; ++i) {
        h ^= static_cast<uint64_t>(p[i]);
        h *= 0x100000001B3ULL;
    }
    return Mix64(h);
}

template <typename T>
[[nodiscard]] inline uint64_t DeterministicHash64(const T& v) noexcept {
    if constexpr (std::is_integral_v<T>) {
        return Mix64(static_cast<uint64_t>(v));
    } else if constexpr (std::is_enum_v<T>) {
        using U = std::underlying_type_t<T>;
        return Mix64(static_cast<uint64_t>(static_cast<U>(v)));
    } else if constexpr (std::is_pointer_v<T>) {
        return Mix64(static_cast<uint64_t>(reinterpret_cast<uintptr_t>(v)));
    } else if constexpr (std::is_same_v<T, std::string> || std::is_same_v<T, std::string_view>) {
        return HashBytes64(v.data(), v.size());
    } else if constexpr (std::is_floating_point_v<T>) {
        if constexpr (sizeof(T) == 4u) {
            uint32_t bits = 0u;
            std::memcpy(&bits, &v, sizeof(bits));
            if (bits == 0x80000000u) bits = 0u; // canonicalize -0.0f
            return Mix64(static_cast<uint64_t>(bits));
        } else {
            uint64_t bits = 0ULL;
            std::memcpy(&bits, &v, sizeof(bits));
            if (bits == 0x8000000000000000ULL) bits = 0ULL; // canonicalize -0.0
            return Mix64(bits);
        }
    } else {
        static_assert(std::has_unique_object_representations_v<T>,
                      "DeterministicHash64 requires integral, enum, pointer, string, float, "
                      "or padding-free trivially-copyable type.");
        return HashBytes64(&v, sizeof(T));
    }
}

} // namespace detail

enum class SalsaDurability : uint8_t {
    Low    = 0u, // Per-day/tick volatile inputs (fleets, combat, active counters)
    Medium = 1u, // Diplomacy, tech, edicts, ownership changes
    High   = 2u  // Static rules, world topology, rarely mutated globals
};

class SalsaRevClock {
public:
    static constexpr size_t kTierCount = 3u;

    SalsaRevClock() noexcept = default;
    SalsaRevClock(const SalsaRevClock&) = delete;
    SalsaRevClock& operator=(const SalsaRevClock&) = delete;

    [[nodiscard]] uint64_t CurrentRev() const noexcept {
        return rev_.load(std::memory_order_acquire);
    }

    [[nodiscard]] uint64_t LastChanged(SalsaDurability dur) const noexcept {
        const size_t idx = static_cast<size_t>(dur);
        return last_changed_[(idx < kTierCount) ? idx : 0u].load(std::memory_order_acquire);
    }

    [[nodiscard]] uint32_t GenEpoch() const noexcept {
        return gen_epoch_.load(std::memory_order_acquire);
    }

    // Advances revision and cascades downward to tiers <= dur; call only on actual value change.
    uint64_t NotifyInputChanged(SalsaDurability dur) noexcept {
        const uint64_t next_rev = rev_.fetch_add(1ULL, std::memory_order_acq_rel) + 1ULL;
        const size_t top = static_cast<size_t>(dur);
        const size_t limit = (top < kTierCount) ? top : (kTierCount - 1u);
        for (size_t k = 0u; k <= limit; ++k) {
            last_changed_[k].store(next_rev, std::memory_order_release);
        }
        return next_rev;
    }

    void ResetSession() noexcept {
        gen_epoch_.fetch_add(1u, std::memory_order_acq_rel);
        (void)NotifyInputChanged(SalsaDurability::High);
    }

private:
    std::atomic<uint64_t> rev_{1ULL};
    std::atomic<uint64_t> last_changed_[kTierCount]{{1ULL}, {1ULL}, {1ULL}};
    std::atomic<uint32_t> gen_epoch_{1u};
};

// Single-thread / thread_local open-addressed red-green memo table with backdating early cutoff.
template <typename KeyT, typename ValT, size_t kSlots = 1024u>
class SalsaMemoTable {
    static_assert((kSlots & (kSlots - 1u)) == 0u && kSlots >= 2u,
                  "SalsaMemoTable kSlots must be a power of two >= 2");

public:
    struct QueryResult {
        const ValT* value      = nullptr;
        uint64_t    changed_at = 0ULL;
        bool        cache_hit  = false;
        bool        backdated  = false;
    };

    void Clear() noexcept {
        for (size_t i = 0u; i < kSlots; ++i) {
            slots_[i].occupied    = false;
            slots_[i].verified_at = 0ULL;
            slots_[i].changed_at  = 0ULL;
            slots_[i].gen_epoch   = 0u;
        }
    }

    void ResetStats() noexcept {
        hits_             = 0ULL;
        misses_           = 0ULL;
        durability_skips_ = 0ULL;
        backdate_cutoffs_ = 0ULL;
    }

    template <typename ComputeFn>
    QueryResult GetOrCompute(const SalsaRevClock& clock,
                             const KeyT& key,
                             SalsaDurability dur,
                             ComputeFn&& compute) {
        const uint64_t cur_rev = clock.CurrentRev();
        const uint32_t cur_gen = clock.GenEpoch();
        Slot& slot = FindOrAllocSlot(key, cur_gen);

        if (slot.occupied && slot.gen_epoch == cur_gen && slot.key == key) {
            if (slot.verified_at == cur_rev) {
                ++hits_;
                return QueryResult{&slot.val, slot.changed_at, true, false};
            }
            if (slot.verified_at != 0ULL && clock.LastChanged(slot.durability) <= slot.verified_at) {
                slot.verified_at = cur_rev;
                ++hits_;
                ++durability_skips_;
                return QueryResult{&slot.val, slot.changed_at, true, false};
            }

            ValT next_val = compute();
            const uint64_t next_hash = detail::DeterministicHash64(next_val);
            slot.verified_at = cur_rev;
            slot.durability  = dur;
            if (next_hash == slot.val_hash && next_val == slot.val) {
                // Backdating early cutoff: unchanged value preserves changed_at.
                ++backdate_cutoffs_;
                return QueryResult{&slot.val, slot.changed_at, false, true};
            }
            slot.val        = std::move(next_val);
            slot.val_hash   = next_hash;
            slot.changed_at = cur_rev;
            ++misses_;
            return QueryResult{&slot.val, slot.changed_at, false, false};
        }

        ValT next_val = compute();
        const uint64_t next_hash = detail::DeterministicHash64(next_val);
        slot.key         = key;
        slot.val         = std::move(next_val);
        slot.val_hash    = next_hash;
        slot.verified_at = cur_rev;
        slot.changed_at  = cur_rev;
        slot.gen_epoch   = cur_gen;
        slot.durability  = dur;
        slot.occupied    = true;
        ++misses_;
        return QueryResult{&slot.val, slot.changed_at, false, false};
    }

    template <typename ComputeFn>
    QueryResult GetOrComputeWithDeps(const SalsaRevClock& clock,
                                     const KeyT& key,
                                     SalsaDurability dur,
                                     uint64_t max_dep_changed_at,
                                     ComputeFn&& compute) {
        const uint64_t cur_rev = clock.CurrentRev();
        const uint32_t cur_gen = clock.GenEpoch();
        Slot& slot = FindOrAllocSlot(key, cur_gen);

        if (slot.occupied && slot.gen_epoch == cur_gen && slot.key == key) {
            if (slot.verified_at == cur_rev) {
                ++hits_;
                return QueryResult{&slot.val, slot.changed_at, true, false};
            }
            if (slot.verified_at != 0ULL &&
                (clock.LastChanged(slot.durability) <= slot.verified_at ||
                 max_dep_changed_at <= slot.verified_at)) {
                slot.verified_at = cur_rev;
                ++hits_;
                ++durability_skips_;
                return QueryResult{&slot.val, slot.changed_at, true, false};
            }
        }
        return GetOrCompute(clock, key, dur, static_cast<ComputeFn&&>(compute));
    }

    [[nodiscard]] uint64_t Hits() const noexcept { return hits_; }
    [[nodiscard]] uint64_t Misses() const noexcept { return misses_; }
    [[nodiscard]] uint64_t DurabilitySkips() const noexcept { return durability_skips_; }
    [[nodiscard]] uint64_t BackdateCutoffs() const noexcept { return backdate_cutoffs_; }

private:
    static constexpr size_t kMask     = kSlots - 1u;
    static constexpr size_t kMaxProbe = (kSlots < 8u) ? kSlots : 8u;

    struct Slot {
        KeyT            key{};
        ValT            val{};
        uint64_t        val_hash    = 0ULL;
        uint64_t        verified_at = 0ULL;
        uint64_t        changed_at  = 0ULL;
        uint32_t        gen_epoch   = 0u;
        SalsaDurability durability  = SalsaDurability::Low;
        bool            occupied    = false;
    };

    Slot& FindOrAllocSlot(const KeyT& key, uint32_t cur_gen) noexcept {
        const size_t home = static_cast<size_t>(detail::DeterministicHash64(key)) & kMask;
        size_t pos = home;
        size_t free_pos = kSlots;
        for (size_t probe = 0u; probe < kMaxProbe; ++probe) {
            Slot& s = slots_[pos];
            if (s.occupied && s.gen_epoch == cur_gen) {
                if (s.key == key) return s;
            } else if (free_pos == kSlots) {
                free_pos = pos;
            }
            pos = (pos + 1u) & kMask;
        }
        return slots_[(free_pos < kSlots) ? free_pos : home];
    }

    Slot     slots_[kSlots]{};
    uint64_t hits_             = 0ULL;
    uint64_t misses_           = 0ULL;
    uint64_t durability_skips_ = 0ULL;
    uint64_t backdate_cutoffs_ = 0ULL;
};

// Deterministic signed-weight Z-set delta stream with zero-weight annihilation.
template <typename KeyT>
class DbspZSet {
public:
    struct Entry {
        KeyT    key{};
        int64_t weight = 0LL;
    };

    void Reserve(size_t n) { entries_.reserve(n); }

    void Clear() noexcept {
        entries_.clear();
        consolidated_ = true;
    }

    void Insert(const KeyT& key, int64_t weight = 1LL) {
        if (weight == 0LL) return;
        entries_.push_back(Entry{key, weight});
        consolidated_ = false;
    }

    void Delete(const KeyT& key, int64_t weight = 1LL) {
        if (weight == 0LL) return;
        entries_.push_back(Entry{key, -weight});
        consolidated_ = false;
    }

    void Consolidate() {
        if (consolidated_) return;
        if (entries_.empty()) {
            consolidated_ = true;
            return;
        }
        std::sort(entries_.begin(), entries_.end(), [](const Entry& a, const Entry& b) {
            return a.key < b.key;
        });
        size_t out = 0u;
        for (size_t i = 0u; i < entries_.size(); ) {
            int64_t w = entries_[i].weight;
            size_t j = i + 1u;
            while (j < entries_.size() && !(entries_[i].key < entries_[j].key) && !(entries_[j].key < entries_[i].key)) {
                w += entries_[j].weight;
                ++j;
            }
            if (w != 0LL) {
                if (out != i) {
                    entries_[out].key = std::move(entries_[i].key);
                }
                entries_[out].weight = w;
                ++out;
            }
            i = j;
        }
        entries_.resize(out);
        consolidated_ = true;
    }

    void AddInPlace(const DbspZSet& delta) {
        if (delta.entries_.empty()) return;
        entries_.reserve(entries_.size() + delta.entries_.size());
        for (const Entry& e : delta.entries_) {
            if (e.weight != 0LL) {
                entries_.push_back(e);
            }
        }
        consolidated_ = false;
        Consolidate();
    }

    [[nodiscard]] static DbspZSet Add(const DbspZSet& a, const DbspZSet& b) {
        DbspZSet out;
        out.entries_.reserve(a.entries_.size() + b.entries_.size());
        for (const Entry& e : a.entries_) {
            if (e.weight != 0LL) out.entries_.push_back(e);
        }
        for (const Entry& e : b.entries_) {
            if (e.weight != 0LL) out.entries_.push_back(e);
        }
        out.consolidated_ = false;
        out.Consolidate();
        return out;
    }

    [[nodiscard]] static DbspZSet Negate(const DbspZSet& a) {
        DbspZSet out = a;
        for (Entry& e : out.entries_) {
            e.weight = -e.weight;
        }
        return out;
    }

    [[nodiscard]] int64_t Weight(const KeyT& key) const noexcept {
        if (consolidated_) {
            auto it = std::lower_bound(entries_.begin(), entries_.end(), key,
                [](const Entry& e, const KeyT& k) { return e.key < k; });
            if (it != entries_.end() && !(key < it->key)) {
                return it->weight;
            }
            return 0LL;
        }
        int64_t sum = 0LL;
        for (const Entry& e : entries_) {
            if (!(e.key < key) && !(key < e.key)) {
                sum += e.weight;
            }
        }
        return sum;
    }

    [[nodiscard]] const std::vector<Entry>& Entries() const noexcept { return entries_; }
    [[nodiscard]] bool   IsConsolidated() const noexcept { return consolidated_; }
    [[nodiscard]] bool   Empty() const noexcept { return entries_.empty(); }
    [[nodiscard]] size_t Size() const noexcept { return entries_.size(); }

private:
    std::vector<Entry> entries_{};
    bool               consolidated_ = true;
};

template <typename KeyT>
[[nodiscard]] DbspZSet<KeyT> DbspEquiJoin(const DbspZSet<KeyT>& a_in, const DbspZSet<KeyT>& b_in) {
    DbspZSet<KeyT> a_tmp;
    DbspZSet<KeyT> b_tmp;
    const DbspZSet<KeyT>* pa = &a_in;
    const DbspZSet<KeyT>* pb = &b_in;
    if (!a_in.IsConsolidated()) { a_tmp = a_in; a_tmp.Consolidate(); pa = &a_tmp; }
    if (!b_in.IsConsolidated()) { b_tmp = b_in; b_tmp.Consolidate(); pb = &b_tmp; }

    DbspZSet<KeyT> out;
    const auto& ea = pa->Entries();
    const auto& eb = pb->Entries();
    size_t i = 0u, j = 0u;
    while (i < ea.size() && j < eb.size()) {
        if (ea[i].key < eb[j].key) {
            ++i;
        } else if (eb[j].key < ea[i].key) {
            ++j;
        } else {
            const int64_t w = ea[i].weight * eb[j].weight;
            if (w != 0LL) {
                out.Insert(ea[i].key, w);
            }
            ++i;
            ++j;
        }
    }
    out.Consolidate();
    return out;
}

// Delta(A join B) = (DeltaA join B_old) + (A_old join DeltaB) + (DeltaA join DeltaB).
template <typename KeyT>
[[nodiscard]] DbspZSet<KeyT> DbspEquiDeltaJoin(const DbspZSet<KeyT>& a_old,
                                               const DbspZSet<KeyT>& da,
                                               const DbspZSet<KeyT>& b_old,
                                               const DbspZSet<KeyT>& db) {
    DbspZSet<KeyT> res = DbspEquiJoin(da, b_old);
    res.AddInPlace(DbspEquiJoin(a_old, db));
    res.AddInPlace(DbspEquiJoin(da, db));
    return res;
}

template <typename KeyA, typename KeyB, typename KeyFnA, typename KeyFnB, typename CombineFn>
auto DbspJoin(const DbspZSet<KeyA>& a_in,
              const DbspZSet<KeyB>& b_in,
              KeyFnA&& key_a,
              KeyFnB&& key_b,
              CombineFn&& combine) {
    using OutT = std::decay_t<decltype(combine(std::declval<const KeyA&>(), std::declval<const KeyB&>()))>;
    using JoinK = std::decay_t<decltype(key_a(std::declval<const KeyA&>()))>;

    DbspZSet<KeyA> a_tmp;
    DbspZSet<KeyB> b_tmp;
    const DbspZSet<KeyA>* pa = &a_in;
    const DbspZSet<KeyB>* pb = &b_in;
    if (!a_in.IsConsolidated()) { a_tmp = a_in; a_tmp.Consolidate(); pa = &a_tmp; }
    if (!b_in.IsConsolidated()) { b_tmp = b_in; b_tmp.Consolidate(); pb = &b_tmp; }

    struct IndexedA { JoinK jk; size_t idx; };
    struct IndexedB { JoinK jk; size_t idx; };
    const auto& ea = pa->Entries();
    const auto& eb = pb->Entries();

    std::vector<IndexedA> ia;
    std::vector<IndexedB> ib;
    ia.reserve(ea.size());
    ib.reserve(eb.size());
    for (size_t i = 0u; i < ea.size(); ++i) ia.push_back(IndexedA{key_a(ea[i].key), i});
    for (size_t j = 0u; j < eb.size(); ++j) ib.push_back(IndexedB{key_b(eb[j].key), j});

    std::sort(ia.begin(), ia.end(), [](const IndexedA& x, const IndexedA& y) {
        if (x.jk < y.jk) return true;
        if (y.jk < x.jk) return false;
        return x.idx < y.idx;
    });
    std::sort(ib.begin(), ib.end(), [](const IndexedB& x, const IndexedB& y) {
        if (x.jk < y.jk) return true;
        if (y.jk < x.jk) return false;
        return x.idx < y.idx;
    });

    DbspZSet<OutT> out;
    size_t i = 0u, j = 0u;
    while (i < ia.size() && j < ib.size()) {
        if (ia[i].jk < ib[j].jk) {
            ++i;
        } else if (ib[j].jk < ia[i].jk) {
            ++j;
        } else {
            size_t ie = i + 1u;
            while (ie < ia.size() && !(ia[i].jk < ia[ie].jk) && !(ia[ie].jk < ia[i].jk)) ++ie;
            size_t je = j + 1u;
            while (je < ib.size() && !(ib[j].jk < ib[je].jk) && !(ib[je].jk < ib[j].jk)) ++je;
            for (size_t ai = i; ai < ie; ++ai) {
                for (size_t bj = j; bj < je; ++bj) {
                    const int64_t w = ea[ia[ai].idx].weight * eb[ib[bj].idx].weight;
                    if (w != 0LL) {
                        out.Insert(combine(ea[ia[ai].idx].key, eb[ib[bj].idx].key), w);
                    }
                }
            }
            i = ie;
            j = je;
        }
    }
    out.Consolidate();
    return out;
}

template <typename KeyA, typename KeyB, typename KeyFnA, typename KeyFnB, typename CombineFn>
auto DbspBilinearDeltaJoin(const DbspZSet<KeyA>& a_old,
                           const DbspZSet<KeyA>& da,
                           const DbspZSet<KeyB>& b_old,
                           const DbspZSet<KeyB>& db,
                           KeyFnA&& key_a,
                           KeyFnB&& key_b,
                           CombineFn&& combine) {
    auto res = DbspJoin(da, b_old, key_a, key_b, combine);
    res.AddInPlace(DbspJoin(a_old, db, key_a, key_b, combine));
    res.AddInPlace(DbspJoin(da, db, key_a, key_b, combine));
    return res;
}

class DbspIncrementalSum {
public:
    void Reset() noexcept {
        total_     = 0LL;
        delta_ops_ = 0ULL;
    }

    void ApplyDelta(int64_t value, int64_t weight) noexcept {
        total_ += value * weight;
        ++delta_ops_;
    }

    void ApplyInsert(int64_t value) noexcept {
        total_ += value;
        ++delta_ops_;
    }

    void ApplyDelete(int64_t value) noexcept {
        total_ -= value;
        ++delta_ops_;
    }

    template <typename KeyT, typename ValFn>
    void ApplyZSetDelta(const DbspZSet<KeyT>& delta, ValFn&& value_of) {
        for (const auto& e : delta.Entries()) {
            if (e.weight != 0LL) {
                total_ += static_cast<int64_t>(value_of(e.key)) * e.weight;
                ++delta_ops_;
            }
        }
    }

    [[nodiscard]] int64_t  Total() const noexcept { return total_; }
    [[nodiscard]] uint64_t DeltaOps() const noexcept { return delta_ops_; }

private:
    int64_t  total_     = 0LL;
    uint64_t delta_ops_ = 0ULL;
};

} // namespace ckit::inc

namespace ckit {
using inc::SalsaDurability;
using inc::SalsaRevClock;
using inc::SalsaMemoTable;
using inc::DbspZSet;
using inc::DbspEquiJoin;
using inc::DbspEquiDeltaJoin;
using inc::DbspJoin;
using inc::DbspBilinearDeltaJoin;
using inc::DbspIncrementalSum;
} // namespace ckit
