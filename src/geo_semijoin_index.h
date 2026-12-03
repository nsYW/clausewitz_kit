#pragma once
#include <algorithm>
#include <atomic>
#include <cstdint>
#include <memory>
#include <new>
#include <unordered_map>
#include <vector>
#if defined(_MSC_VER)
#include <intrin.h>
#elif defined(__x86_64__)
#include <immintrin.h>
#endif

namespace eng::cw {

template <size_t NumLayers = 4u, uint32_t CacheSz = 16384u>
class GeoSemiJoinIndex {
    static_assert(NumLayers >= 1u && NumLayers <= 8u, "NumLayers must be in [1, 8]");
    static_assert((CacheSz & (CacheSz - 1u)) == 0u, "CacheSz must be a power of 2");
    static constexpr uint32_t kCacheMask = CacheSz - 1u;

    struct ListSlot {
        std::atomic<uintptr_t>      trig_ptr{0};
        const std::vector<int32_t>* list_ptr = nullptr;
        uint8_t                     status   = 0;
    };

    __forceinline static void SpinLock(std::atomic_flag& f) noexcept {
        while (f.test_and_set(std::memory_order_acquire)) {
#if defined(_M_X64) || defined(__x86_64__)
            _mm_pause();
#endif
        }
    }

    __forceinline static void SpinUnlock(std::atomic_flag& f) noexcept {
        f.clear(std::memory_order_release);
    }

public:
    struct Snapshot {
        uint64_t  ses_ep           = 0;
        uintptr_t state_ptr        = 0;
        uintptr_t items_ptr        = 0;
        int32_t   items_cnt        = 0;
        int32_t   total_valid_cnt  = 0;

        std::vector<int32_t> empty_ids;
        std::unordered_map<const void*, std::vector<int32_t>> layers[NumLayers];
        std::vector<std::unique_ptr<std::vector<int32_t>>>    owned_unions;

        ListSlot         cache[CacheSz]{};
        std::atomic_flag cache_lock = ATOMIC_FLAG_INIT;

        void AddEntry(size_t layer, const void* group_ptr, int32_t item_id, bool dedup_back = false) {
            if (layer >= NumLayers || !group_ptr) return;
            auto& vec = layers[layer][group_ptr];
            if (!dedup_back || vec.empty() || vec.back() != item_id) {
                vec.push_back(item_id);
            }
        }

        __forceinline bool LookupCached(uintptr_t key, const std::vector<int32_t>*& out_list, uint8_t& out_status) const noexcept {
            const uint32_t s0 = static_cast<uint32_t>((key * 0x9E3779B97F4A7C15ULL) >> 50) & kCacheMask;
            for (uint32_t p = 0; p < 8u; ++p) {
                const ListSlot& s = cache[(s0 + p) & kCacheMask];
                const uintptr_t cur = s.trig_ptr.load(std::memory_order_acquire);
                if (cur == key) {
                    out_list   = s.list_ptr;
                    out_status = s.status;
                    return true;
                }
                if (cur == 0u) return false;
            }
            return false;
        }

        const std::vector<int32_t>* CacheLeafResult(uintptr_t key, size_t layer, const void* target_ptr) {
            const std::vector<int32_t>* list_ptr = nullptr;
            uint8_t status = 2u;
            if (target_ptr && layer < NumLayers) {
                status = 1u;
                auto it = layers[layer].find(target_ptr);
                list_ptr = (it != layers[layer].end()) ? &it->second : &empty_ids;
            }
            const uint32_t s0 = static_cast<uint32_t>((key * 0x9E3779B97F4A7C15ULL) >> 50) & kCacheMask;
            SpinLock(cache_lock);
            for (uint32_t p = 0; p < 8u; ++p) {
                ListSlot& s = cache[(s0 + p) & kCacheMask];
                const uintptr_t cur = s.trig_ptr.load(std::memory_order_relaxed);
                if (cur == 0u) {
                    s.list_ptr = list_ptr;
                    s.status   = status;
                    s.trig_ptr.store(key, std::memory_order_release);
                    break;
                }
                if (cur == key) break;
            }
            SpinUnlock(cache_lock);
            return (status == 1u) ? list_ptr : nullptr;
        }

        const std::vector<int32_t>* CacheUnionResult(uintptr_t key, std::vector<int32_t>&& merged, uint8_t status, bool& out_exact) {
            out_exact = false;
            const uint32_t s0 = static_cast<uint32_t>((key * 0x9E3779B97F4A7C15ULL) >> 50) & kCacheMask;
            const std::vector<int32_t>* pub = nullptr;
            SpinLock(cache_lock);
            for (uint32_t p = 0; p < 8u; ++p) {
                ListSlot& s = cache[(s0 + p) & kCacheMask];
                const uintptr_t cur = s.trig_ptr.load(std::memory_order_relaxed);
                if (cur == key) {
                    if (s.status == 1u || s.status == 3u) {
                        out_exact = (s.status == 1u);
                        pub = s.list_ptr;
                    }
                    SpinUnlock(cache_lock);
                    return pub;
                }
                if (cur == 0u) {
                    if (status == 1u || status == 3u) {
                        if (merged.empty()) {
                            pub = &empty_ids;
                        } else {
                            auto up = std::make_unique<std::vector<int32_t>>(std::move(merged));
                            pub = up.get();
                            owned_unions.push_back(std::move(up));
                        }
                    }
                    s.list_ptr = pub;
                    s.status   = status;
                    s.trig_ptr.store(key, std::memory_order_release);
                    out_exact = (status == 1u);
                    SpinUnlock(cache_lock);
                    return pub;
                }
            }
            SpinUnlock(cache_lock);
            return nullptr;
        }
    };

private:
    std::atomic<Snapshot*> cur_{nullptr};
    std::atomic_flag       build_lock_ = ATOMIC_FLAG_INIT;
    std::vector<Snapshot*> retired_;

public:
    template <typename BuildFn>
    Snapshot* GetOrBuild(uint64_t ses_ep, uintptr_t state_ptr, uintptr_t items_ptr, int32_t items_cnt, BuildFn&& builder) {
        Snapshot* cur = cur_.load(std::memory_order_acquire);
        if (cur && cur->ses_ep == ses_ep && cur->state_ptr == state_ptr &&
            cur->items_ptr == items_ptr && cur->items_cnt == items_cnt) {
            return cur;
        }
        SpinLock(build_lock_);
        cur = cur_.load(std::memory_order_relaxed);
        if (cur && cur->ses_ep == ses_ep && cur->state_ptr == state_ptr &&
            cur->items_ptr == items_ptr && cur->items_cnt == items_cnt) {
            SpinUnlock(build_lock_);
            return cur;
        }
        auto* snap = new (std::nothrow) Snapshot();
        if (!snap) {
            SpinUnlock(build_lock_);
            return nullptr;
        }
        snap->ses_ep    = ses_ep;
        snap->state_ptr = state_ptr;
        snap->items_ptr = items_ptr;
        snap->items_cnt = items_cnt;
        builder(*snap);
        if (cur) retired_.push_back(cur);
        cur_.store(snap, std::memory_order_release);
        SpinUnlock(build_lock_);
        return snap;
    }

    void Reset(bool process_terminating = false) noexcept {
        if (process_terminating) {
            cur_.store(nullptr, std::memory_order_relaxed);
            return;
        }
        SpinLock(build_lock_);
        Snapshot* cur = cur_.exchange(nullptr, std::memory_order_acq_rel);
        delete cur;
        for (Snapshot* p : retired_) delete p;
        retired_.clear();
        SpinUnlock(build_lock_);
    }
};

}
