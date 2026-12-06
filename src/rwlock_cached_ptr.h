#pragma once
// -----------------------------------------------------------------------------
// clausewitz_kit: ABA-Immune Lock-Free Striped SeqLock Reader for Clausewitz
// Dirty-Cached Pointers Guarded by Spin-RWLock { int32_t readers; int32_t writers; }
//
// Eliminates multi-core `lock inc` / `lock dec` cache-line bouncing on clean
// read-mostly cached pointers while preventing ABA / torn-intermediate-pointer
// reads via a 64-stripe cacheline-padded monotonic 64-bit SeqLock epoch table.
// Zero writes on the clean read fast path; strictly C++20 data-race-free.
// -----------------------------------------------------------------------------

#include <atomic>
#include <cstddef>
#include <cstdint>

namespace ckit::sync {

namespace detail {

struct alignas(64) SeqLockStripe {
    std::atomic<uint64_t> epoch{0ULL};
};

// 64 cacheline-isolated stripes shared across all callers of a given refresh family.
// Even epoch = quiescent; odd epoch = refresh in progress under engine write lock.
inline SeqLockStripe& GetCachedPtrStripe(const void* obj) noexcept {
    static SeqLockStripe s_stripes[64];
    const size_t idx = (reinterpret_cast<uintptr_t>(obj) >> 6) & 63u;
    return s_stripes[idx];
}

} // namespace detail

// Layout assumptions (verified on Clausewitz COrder/COrdersGroup caches):
// - lock_ptr + 0x00: int32_t readers (atomic)
// - lock_ptr + 0x04: int32_t writers (atomic, >0 while refresh holds write lock)
// - dirty_byte:      uint8_t (0 = clean, !=0 = needs refresh; cleared AFTER ptr write)
// - cached_ptr_slot: void*   (ONLY written inside refresh_fn under write_lock!)
//
// Precondition: ALL callers that invoke refresh_fn MUST go through this helper
// (so every write to cached_ptr_slot increments the striped SeqLock epoch).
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

    // Zero-write, ABA-immune SeqLock fast path:
    // 1. Acquire-load monotonic 64-bit epoch (reject if odd -> refresh active).
    // 2. Check dirty==0 and writers==0.
    // 3. Load cached pointer + acquire fence.
    // 4. Re-verify epoch unchanged (64-bit monotonic -> zero ABA) and dirty==0 && writers==0.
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

    // Slow path: acquire engine write lock, bracket refresh_fn with odd/even epoch bumps.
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
