#pragma once
// ABA-immune lock-free striped SeqLock reader for dirty-cached pointers guarded by {readers, writers}.

#include <atomic>
#include <cstddef>
#include <cstdint>

namespace ckit::sync {

namespace detail {

struct alignas(64) SeqLockStripe {
    std::atomic<uint64_t> epoch{0ULL};
};

// 64 cacheline-isolated stripes: even epoch = quiescent, odd = refresh active.
inline SeqLockStripe& GetCachedPtrStripe(const void* obj) noexcept {
    static SeqLockStripe s_stripes[64];
    const size_t idx = (reinterpret_cast<uintptr_t>(obj) >> 6) & 63u;
    return s_stripes[idx];
}

} // namespace detail

// ABI layout: lock_ptr+0x00 int32_t readers, +0x04 int32_t writers; dirty_byte cleared after ptr write.
// Precondition: all refresh_fn writers must route through this helper to bump the stripe epoch.
template <typename WriteLockFn, typename RefreshFn, typename WriteUnlockFn>
inline void* ReadDirtyCachedPtrLockFree(void* obj,
                                        void* lock_ptr,
                                        uint8_t* dirty_byte,
                                        void** cached_ptr_slot,
                                        WriteLockFn write_lock,
                                        RefreshFn refresh_fn,
                                        WriteUnlockFn write_unlock) noexcept {
    auto& stripe = detail::GetCachedPtrStripe(obj).epoch;
    std::atomic_ref<int32_t> writer_ref(*reinterpret_cast<int32_t*>(
        reinterpret_cast<uint8_t*>(lock_ptr) + 4));
    std::atomic_ref<uint8_t> dirty_ref(*dirty_byte);
    std::atomic_ref<void*>   ptr_ref(*cached_ptr_slot);

    // Zero-write SeqLock fast path; acquire fence orders cached_ptr load before re-validation.
    const uint64_t seq0 = stripe.load(std::memory_order_acquire);
    if ((seq0 & 1ULL) == 0ULL &&
        dirty_ref.load(std::memory_order_acquire) == 0u &&
        writer_ref.load(std::memory_order_relaxed) == 0) {
        void* const val = ptr_ref.load(std::memory_order_relaxed);
        std::atomic_thread_fence(std::memory_order_acquire);
        if (stripe.load(std::memory_order_relaxed) == seq0 &&
            dirty_ref.load(std::memory_order_relaxed) == 0u &&
            writer_ref.load(std::memory_order_relaxed) == 0) {
            return val;
        }
    }

    write_lock(lock_ptr);
    if (dirty_ref.load(std::memory_order_acquire) != 0u) {
        stripe.fetch_add(1ULL, std::memory_order_acq_rel); // odd: full barrier before refresh writes ptr
        refresh_fn(obj);
        stripe.fetch_add(1ULL, std::memory_order_release); // even: refresh complete
    }
    void* const val = ptr_ref.load(std::memory_order_acquire);
    write_unlock(lock_ptr);
    return val;
}

} // namespace ckit::sync
