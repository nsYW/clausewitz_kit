#pragma once
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <immintrin.h>

namespace ckit::lifecycle {

template <class Domain>
class MutationScope {
    inline static std::atomic<unsigned> depth_{0};
public:
    MutationScope() noexcept { depth_.fetch_add(1, std::memory_order_acq_rel); }
    ~MutationScope() { depth_.fetch_sub(1, std::memory_order_acq_rel); }
    MutationScope(const MutationScope&) = delete;
    MutationScope& operator=(const MutationScope&) = delete;
    static bool Active() noexcept {
        return depth_.load(std::memory_order_acquire) != 0;
    }
};

class ReadOnlyEpoch {
    std::atomic<uint64_t> state_{1ull << 32u};
public:
    void Enter() noexcept { state_.fetch_add(1u, std::memory_order_acq_rel); }
    void Leave() noexcept {
        uint64_t cur = state_.load(std::memory_order_acquire);
        while (const auto depth = static_cast<uint32_t>(cur)) {
            uint64_t next = cur - 1u;
            if (depth == 1u) next += 1ull << 32u;
            if (state_.compare_exchange_weak(cur, next, std::memory_order_acq_rel,
                                           std::memory_order_acquire)) return;
        }
    }
    bool Active() const noexcept {
        return static_cast<uint32_t>(state_.load(std::memory_order_acquire)) != 0u;
    }
    template<class ReadEpoch>
    uint64_t Current(ReadEpoch epoch) const noexcept {
        const uint64_t state = state_.load(std::memory_order_acquire);
        return static_cast<uint32_t>(state) ? (state & 0xFFFFFFFF00000000ull) | epoch() : 0ull;
    }
};

constexpr uint64_t PackEpochs(uint32_t a, uint32_t b) noexcept {
    const uint64_t ep = (static_cast<uint64_t>(a) << 32u) | b;
    return ep ? ep : 1ull;
}

constexpr uint64_t PackEpochs20_22_22(uint64_t a, uint64_t b, uint64_t c) noexcept {
    const uint64_t ep = ((a & 0xFFFFFull) << 44u) | ((b & 0x3FFFFFull) << 22u) | (c & 0x3FFFFFull);
    return ep ? ep : 1ull;
}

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

    void NotifyWorldInitBegin(uintptr_t world_ptr) noexcept {
        AcquireBusLock();
        const uintptr_t prev = observed_world_.load(std::memory_order_relaxed);
        const bool changed = prev != 0u && prev != world_ptr;
        if (changed) read_epoch_.fetch_add(1u, std::memory_order_acq_rel);
        in_load_bracket_.store(true, std::memory_order_release);
        observed_world_.store(world_ptr, std::memory_order_release);
        if (changed) {
            InvokeCallbacks(ro_cbs_, ro_count_);
            read_epoch_.fetch_add(1u, std::memory_order_acq_rel);
        }
        ReleaseBusLock();
    }

    void NotifyPostSaveLoad(uintptr_t world_ptr = 0u) noexcept {
        AcquireBusLock();
        read_epoch_.fetch_add(1u, std::memory_order_acq_rel);
        if (world_ptr != 0u) {
            observed_world_.store(world_ptr, std::memory_order_release);
        }
        in_load_bracket_.store(false, std::memory_order_release);
        InvokeCallbacks(ro_cbs_, ro_count_);
        read_epoch_.fetch_add(1u, std::memory_order_acq_rel);
        ReleaseBusLock();
    }

    // Clear observed_world_ before teardown to prevent heap-reuse ABA.
    void NotifyPreWorldDestroy() noexcept {
        AcquireBusLock();
        writeback_epoch_.fetch_add(1u, std::memory_order_acq_rel);
        read_epoch_.fetch_add(1u, std::memory_order_acq_rel);
        in_load_bracket_.store(false, std::memory_order_release);
        observed_world_.store(0u, std::memory_order_release);
        InvokeCallbacks(wb_cbs_, wb_count_);
        InvokeCallbacks(ro_cbs_, ro_count_);
        read_epoch_.fetch_add(1u, std::memory_order_acq_rel);
        writeback_epoch_.fetch_add(1u, std::memory_order_acq_rel);
        ReleaseBusLock();
    }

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
        if (prev == 0u) {
            observed_world_.store(cur_world_ptr, std::memory_order_release);
            ReleaseBusLock();
            return false;
        }
        if (out_prev) *out_prev = prev;
        read_epoch_.fetch_add(1u, std::memory_order_acq_rel);
        observed_world_.store(cur_world_ptr, std::memory_order_release);
        InvokeCallbacks(ro_cbs_, ro_count_);
        read_epoch_.fetch_add(1u, std::memory_order_acq_rel);
        ReleaseBusLock();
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

    // Bump epochs monotonically instead of rewinding to avoid ABA.
    void Reset() noexcept {
        AcquireBusLock();
        writeback_epoch_.fetch_add(1u, std::memory_order_acq_rel);
        read_epoch_.fetch_add(1u, std::memory_order_acq_rel);
        ro_count_.store(0u, std::memory_order_release);
        wb_count_.store(0u, std::memory_order_release);
        for (size_t i = 0; i < MaxCallbacks; ++i) {
            ro_cbs_[i].store(nullptr, std::memory_order_release);
            wb_cbs_[i].store(nullptr, std::memory_order_release);
        }
        observed_world_.store(0u, std::memory_order_release);
        in_load_bracket_.store(false, std::memory_order_release);
        read_epoch_.fetch_add(1u, std::memory_order_acq_rel);
        writeback_epoch_.fetch_add(1u, std::memory_order_acq_rel);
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
                return true;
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
    std::atomic<uint64_t>   read_epoch_{2u};
    std::atomic<uint64_t>   writeback_epoch_{2u};
};

}
