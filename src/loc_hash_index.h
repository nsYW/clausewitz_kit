#pragma once
// Wait-free O(1) Fibonacci-hashed localisation table cache (0 LOCK ops on hot reads, retired-list UAF-safe).

#include <atomic>
#include <cstddef>
#include <cstdint>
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
    const uint8_t*                 obj           = nullptr;
    const LocHashEntry*            data          = nullptr;
    int32_t                        count         = 0;
    uint32_t                       epoch         = 0u;
    uint32_t                       session_epoch = 0u;
    uint32_t                       shift         = 60u;
    uint32_t                       mask          = 0u;
    std::unique_ptr<LocHashSlot[]> slots;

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

        size_t cap = 16u;
        const size_t min_cap = static_cast<size_t>(in_count) * 2u;
        while (cap < min_cap && cap < (size_t(1) << 26u)) {
            cap <<= 1u;
        }
        if (cap < min_cap) {
            return false;
        }

        auto* raw_slots = new (std::nothrow) LocHashSlot[cap]();
        if (!raw_slots) {
            return false;
        }

        uint32_t log2_cap = 0u;
        for (size_t t = cap; t > 1u; t >>= 1u) {
            ++log2_cap;
        }
        const uint32_t sh = 64u - log2_cap;
        const uint32_t mk = static_cast<uint32_t>(cap - 1u);

        // Forward insertion preserves FIRST-entry semantics matching std::lower_bound.
        for (int32_t i = 0; i < in_count; ++i) {
            const uint64_t h = in_data[i].hash64;
            uint32_t idx = static_cast<uint32_t>((h * 0x9E3779B97F4A7C15ULL) >> sh);
            for (;;) {
                LocHashSlot& s = raw_slots[idx];
                if (s.tag == 0u) {
                    s.hash64 = h;
                    s.off    = in_data[i].off;
                    s.tag    = 1u;
                    break;
                }
                if (s.hash64 == h) {
                    break;
                }
                idx = (idx + 1u) & mk;
            }
        }

        obj           = in_obj;
        data          = in_data;
        count         = in_count;
        epoch         = in_epoch;
        session_epoch = in_sess;
        shift         = sh;
        mask          = mk;
        slots.reset(raw_slots);
        return true;
    }

    __forceinline bool FindOffset(uint64_t h, int32_t& out_off) const noexcept {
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
    static constexpr size_t kMaxSlots   = 4u;
    static constexpr size_t kMaxRetired = 32u;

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
        for (size_t i = 1u; i < kMaxSlots; ++i) {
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

            if (build_threshold > 1u) {
                if (stable_epoch_ != cur_epoch || stable_obj_ != self) {
                    stable_epoch_ = cur_epoch;
                    stable_obj_   = self;
                    stable_hits_  = 1u;
                    break;
                }
                if (++stable_hits_ < build_threshold) {
                    break;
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
    std::atomic<const LocHashSnapshot*>           snaps_[kMaxSlots]{};
    std::atomic<uint32_t>                         build_lock_{0u};
    std::vector<std::unique_ptr<LocHashSnapshot>> retired_;
    uint32_t                                      stable_epoch_ = 0xFFFFFFFFu;
    const uint8_t*                                stable_obj_   = nullptr;
    uint32_t                                      stable_hits_  = 0u;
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
