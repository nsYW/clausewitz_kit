#pragma once
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <immintrin.h>

namespace ckit::lifecycle {

// Fixed-capacity, zero-heap, Loader-Lock-safe session lifecycle bus.
// Enforces strict separation between read-only caches and write-back stores:
// - ReadOnlyCache callbacks fire on PostSaveLoad, WorldPointerChanged, WorldInitBegin (when switching
//   from a prior live world), and PreWorldDestroy.
// - WriteBackStore callbacks fire ONLY on PreWorldDestroy (or an unbracketed WorldPointerChanged
//   where PreWorldDestroy was missed), preventing post-load dirty-store wipes.
// - Seqlock-style even/odd read_epoch_ + spin-serialization guarantee CAS losers never read
//   half-cleared caches while another thread is running invalidation callbacks.
template <size_t MaxCallbacks = 32u>
class SessionLifecycleBus {
    static_assert(MaxCallbacks >= 1u, "MaxCallbacks must be >= 1");

public:
    using CallbackFn = void(*)() noexcept;

    bool RegisterReadOnlyCache(CallbackFn cb) noexcept {
        return RegisterInto(ro_cbs_, ro_count_, cb);
    }

    bool RegisterWriteBackStore(CallbackFn cb) noexcept {
        return RegisterInto(wb_cbs_, wb_count_, cb);
    }

    // Call BEFORE loading a save into `world_ptr`.
    // Marks the load bracket active so PollWorldPointer will not fire spuriously for `world_ptr`.
    // If transitioning directly from a different live world, immediately invalidates read-only caches
    // so hooks firing during save-load never observe stale data from the previous world.
    void NotifyWorldInitBegin(uintptr_t world_ptr) noexcept {
        AcquireBusLock();
        in_load_bracket_.store(true, std::memory_order_release);
        const uintptr_t prev = observed_world_.exchange(world_ptr, std::memory_order_acq_rel);
        if (prev != 0u && world_ptr != 0u && prev != world_ptr) {
            read_epoch_.fetch_add(1u, std::memory_order_acq_rel); // odd: invalidating
            InvokeCallbacks(ro_cbs_, ro_count_);
            read_epoch_.fetch_add(1u, std::memory_order_acq_rel); // even: quiescent
        }
        ReleaseBusLock();
    }

    // Call AFTER a save finishes loading.
    // Invalidates ONLY read-only caches; preserves dirty write-back stores populated during load.
    void NotifyPostSaveLoad(uintptr_t world_ptr = 0u) noexcept {
        AcquireBusLock();
        if (world_ptr != 0u) {
            observed_world_.store(world_ptr, std::memory_order_release);
        }
        in_load_bracket_.store(false, std::memory_order_release);
        read_epoch_.fetch_add(1u, std::memory_order_acq_rel); // odd: invalidating
        InvokeCallbacks(ro_cbs_, ro_count_);
        read_epoch_.fetch_add(1u, std::memory_order_acq_rel); // even: quiescent
        ReleaseBusLock();
    }

    // Call BEFORE tearing down an existing world (MapClear / exit-to-menu teardown).
    // Clears observed_world_ to prevent heap-reuse ABA on the next campaign and invalidates
    // both write-back stores and read-only caches.
    void NotifyPreWorldDestroy() noexcept {
        AcquireBusLock();
        in_load_bracket_.store(false, std::memory_order_release);
        observed_world_.store(0u, std::memory_order_release);
        writeback_epoch_.fetch_add(1u, std::memory_order_acq_rel);
        read_epoch_.fetch_add(1u, std::memory_order_acq_rel);
        InvokeCallbacks(wb_cbs_, wb_count_);
        InvokeCallbacks(ro_cbs_, ro_count_);
        read_epoch_.fetch_add(1u, std::memory_order_acq_rel);
        writeback_epoch_.fetch_add(1u, std::memory_order_acq_rel);
        ReleaseBusLock();
    }

    // Polls for in-process world pointer replacement (e.g. no-restart main-menu reload).
    // Fast path is a single acquire load + quiescent check; slow path serializes under bus lock
    // so racing threads wait until invalidation completes before reading caches.
    bool PollWorldPointer(uintptr_t cur_world_ptr, uintptr_t* out_prev = nullptr) noexcept {
        if (cur_world_ptr == 0u) return false;
        const uintptr_t fast_prev = observed_world_.load(std::memory_order_acquire);
        if (fast_prev == cur_world_ptr && (read_epoch_.load(std::memory_order_acquire) & 1u) == 0u) {
            return false;
        }

        AcquireBusLock();
        const uintptr_t prev = observed_world_.load(std::memory_order_acquire);
        if (prev == cur_world_ptr) {
            ReleaseBusLock();
            return false;
        }
        observed_world_.store(cur_world_ptr, std::memory_order_release);
        if (prev == 0u) {
            ReleaseBusLock();
            return false;
        }
        if (out_prev) *out_prev = prev;
        read_epoch_.fetch_add(1u, std::memory_order_acq_rel);
        InvokeCallbacks(ro_cbs_, ro_count_);
        read_epoch_.fetch_add(1u, std::memory_order_acq_rel);
        ReleaseBusLock();
        return true;
    }

    // Monotonic even/odd epochs (even = quiescent, odd = invalidation in progress).
    [[nodiscard]] uint64_t read_epoch() const noexcept {
        return read_epoch_.load(std::memory_order_acquire);
    }

    [[nodiscard]] uint64_t writeback_epoch() const noexcept {
        return writeback_epoch_.load(std::memory_order_acquire);
    }

    [[nodiscard]] uintptr_t observed_world() const noexcept {
        return observed_world_.load(std::memory_order_acquire);
    }

    [[nodiscard]] bool is_in_load_bracket() const noexcept {
        return in_load_bracket_.load(std::memory_order_acquire);
    }

    [[nodiscard]] size_t read_only_count() const noexcept {
        const size_t n = ro_count_.load(std::memory_order_acquire);
        return (n < MaxCallbacks) ? n : MaxCallbacks;
    }

    [[nodiscard]] size_t write_back_count() const noexcept {
        const size_t n = wb_count_.load(std::memory_order_acquire);
        return (n < MaxCallbacks) ? n : MaxCallbacks;
    }

    // Single-threaded test reset; bumps epochs monotonically instead of rewinding to avoid ABA.
    void Reset() noexcept {
        AcquireBusLock();
        ro_count_.store(0u, std::memory_order_release);
        wb_count_.store(0u, std::memory_order_release);
        for (size_t i = 0; i < MaxCallbacks; ++i) {
            ro_cbs_[i].store(nullptr, std::memory_order_release);
            wb_cbs_[i].store(nullptr, std::memory_order_release);
        }
        observed_world_.store(0u, std::memory_order_release);
        in_load_bracket_.store(false, std::memory_order_release);
        read_epoch_.fetch_add(2u, std::memory_order_acq_rel);
        writeback_epoch_.fetch_add(2u, std::memory_order_acq_rel);
        ReleaseBusLock();
    }

private:
    void AcquireBusLock() noexcept {
        while (bus_lock_.test_and_set(std::memory_order_acquire)) {
            _mm_pause();
        }
    }

    void ReleaseBusLock() noexcept {
        bus_lock_.clear(std::memory_order_release);
    }

    bool RegisterInto(std::atomic<CallbackFn>* arr,
                      std::atomic<size_t>& cnt_atom,
                      CallbackFn cb) noexcept {
        if (!cb) return false;
        AcquireBusLock();
        const size_t cur = cnt_atom.load(std::memory_order_acquire);
        for (size_t i = 0; i < cur && i < MaxCallbacks; ++i) {
            if (arr[i].load(std::memory_order_relaxed) == cb) {
                ReleaseBusLock();
                return true; // idempotent duplicate registration
            }
        }
        if (cur >= MaxCallbacks) {
            ReleaseBusLock();
            return false;
        }
        arr[cur].store(cb, std::memory_order_release);
        cnt_atom.store(cur + 1u, std::memory_order_release);
        ReleaseBusLock();
        return true;
    }

    static void InvokeCallbacks(const std::atomic<CallbackFn>* arr,
                                const std::atomic<size_t>& cnt_atom) noexcept {
        size_t n = cnt_atom.load(std::memory_order_acquire);
        if (n > MaxCallbacks) n = MaxCallbacks;
        for (size_t i = 0; i < n; ++i) {
            if (CallbackFn fn = arr[i].load(std::memory_order_acquire)) {
                fn();
            }
        }
    }

    std::atomic_flag        bus_lock_ = ATOMIC_FLAG_INIT;
    std::atomic<CallbackFn> ro_cbs_[MaxCallbacks]{};
    std::atomic<CallbackFn> wb_cbs_[MaxCallbacks]{};
    std::atomic<size_t>     ro_count_{0u};
    std::atomic<size_t>     wb_count_{0u};
    std::atomic<uintptr_t>  observed_world_{0u};
    std::atomic<bool>       in_load_bracket_{false};
    std::atomic<uint64_t>   read_epoch_{2u};      // even = quiescent
    std::atomic<uint64_t>   writeback_epoch_{2u}; // even = quiescent
};

}
