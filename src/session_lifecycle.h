#pragma once
#include <atomic>
#include <cstddef>
#include <cstdint>

namespace ckit::lifecycle {

enum class LifecyclePhase : uint8_t {
    PreWorldDestroy     = 0,
    PostSaveLoad        = 1,
    WorldPointerChanged = 2,
};

// Fixed-capacity, zero-heap, Loader-Lock-safe session lifecycle bus.
// Enforces strict separation between read-only caches and write-back stores:
// - ReadOnlyCache callbacks fire on PostSaveLoad, WorldPointerChanged, and PreWorldDestroy.
// - WriteBackStore callbacks fire ONLY on PreWorldDestroy, preventing post-load dirty-store wipes.
template <size_t MaxCallbacks = 32u>
class SessionLifecycleBus {
    static_assert(MaxCallbacks >= 1u, "MaxCallbacks must be >= 1");

public:
    using CallbackFn = void(*)();

    bool RegisterReadOnlyCache(CallbackFn cb) noexcept {
        if (!cb) return false;
        const size_t idx = ro_count_.fetch_add(1u, std::memory_order_acq_rel);
        if (idx >= MaxCallbacks) {
            ro_count_.fetch_sub(1u, std::memory_order_relaxed);
            return false;
        }
        ro_cbs_[idx].store(cb, std::memory_order_release);
        return true;
    }

    bool RegisterWriteBackStore(CallbackFn cb) noexcept {
        if (!cb) return false;
        const size_t idx = wb_count_.fetch_add(1u, std::memory_order_acq_rel);
        if (idx >= MaxCallbacks) {
            wb_count_.fetch_sub(1u, std::memory_order_relaxed);
            return false;
        }
        wb_cbs_[idx].store(cb, std::memory_order_release);
        return true;
    }

    // Call BEFORE loading a save into `world_ptr` so PollWorldPointer stays synchronized.
    void NotifyWorldInitBegin(uintptr_t world_ptr) noexcept {
        if (world_ptr != 0u) {
            observed_world_.store(world_ptr, std::memory_order_release);
        }
    }

    // Call AFTER a save finishes loading. Invalidates ONLY read-only caches; preserves dirty write-back stores.
    void NotifyPostSaveLoad(uintptr_t world_ptr = 0u) noexcept {
        if (world_ptr != 0u) {
            observed_world_.store(world_ptr, std::memory_order_release);
        }
        read_epoch_.fetch_add(1u, std::memory_order_acq_rel);
        InvokeCallbacks(ro_cbs_, ro_count_);
    }

    // Call BEFORE tearing down an existing world (MapClear / exit-to-menu teardown).
    // Safely invalidates both write-back stores and read-only caches.
    void NotifyPreWorldDestroy() noexcept {
        writeback_epoch_.fetch_add(1u, std::memory_order_acq_rel);
        read_epoch_.fetch_add(1u, std::memory_order_acq_rel);
        InvokeCallbacks(wb_cbs_, wb_count_);
        InvokeCallbacks(ro_cbs_, ro_count_);
    }

    // Polls for in-process world pointer replacement (e.g., no-restart main-menu reload).
    // Returns true if a replacement occurred (only invalidates read-only caches).
    bool PollWorldPointer(uintptr_t cur_world_ptr, uintptr_t* out_prev = nullptr) noexcept {
        if (cur_world_ptr == 0u) return false;
        uintptr_t prev = observed_world_.load(std::memory_order_acquire);
        if (prev == cur_world_ptr) return false;
        if (!observed_world_.compare_exchange_strong(prev, cur_world_ptr, std::memory_order_acq_rel)) {
            return false;
        }
        if (prev == 0u) return false;
        if (out_prev) *out_prev = prev;
        read_epoch_.fetch_add(1u, std::memory_order_acq_rel);
        InvokeCallbacks(ro_cbs_, ro_count_);
        return true;
    }

    [[nodiscard]] uint64_t read_epoch() const noexcept {
        return read_epoch_.load(std::memory_order_acquire);
    }

    [[nodiscard]] uint64_t writeback_epoch() const noexcept {
        return writeback_epoch_.load(std::memory_order_acquire);
    }

    [[nodiscard]] uintptr_t observed_world() const noexcept {
        return observed_world_.load(std::memory_order_acquire);
    }

    [[nodiscard]] size_t read_only_count() const noexcept {
        const size_t n = ro_count_.load(std::memory_order_acquire);
        return (n < MaxCallbacks) ? n : MaxCallbacks;
    }

    [[nodiscard]] size_t write_back_count() const noexcept {
        const size_t n = wb_count_.load(std::memory_order_acquire);
        return (n < MaxCallbacks) ? n : MaxCallbacks;
    }

    void Reset() noexcept {
        for (size_t i = 0; i < MaxCallbacks; ++i) {
            ro_cbs_[i].store(nullptr, std::memory_order_relaxed);
            wb_cbs_[i].store(nullptr, std::memory_order_relaxed);
        }
        ro_count_.store(0u, std::memory_order_release);
        wb_count_.store(0u, std::memory_order_release);
        observed_world_.store(0u, std::memory_order_release);
        read_epoch_.store(1u, std::memory_order_release);
        writeback_epoch_.store(1u, std::memory_order_release);
    }

private:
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

    std::atomic<CallbackFn> ro_cbs_[MaxCallbacks]{};
    std::atomic<CallbackFn> wb_cbs_[MaxCallbacks]{};
    std::atomic<size_t>     ro_count_{0u};
    std::atomic<size_t>     wb_count_{0u};
    std::atomic<uintptr_t>  observed_world_{0u};
    std::atomic<uint64_t>   read_epoch_{1u};
    std::atomic<uint64_t>   writeback_epoch_{1u};
};

}
