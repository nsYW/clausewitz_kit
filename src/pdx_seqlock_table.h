#pragma once
// Zero-RMW SeqLock version counter for read-mostly tables (writers externally serialized).

#include <atomic>
#include <cstdint>

namespace ckit {

class alignas(64) SeqLockVersion {
public:
    SeqLockVersion() noexcept = default;
    SeqLockVersion(const SeqLockVersion&) = delete;
    SeqLockVersion& operator=(const SeqLockVersion&) = delete;

    // External writer lock required; acq_rel prevents mutations hoisting above odd publish.
    void WriteBegin() noexcept {
        seq_.fetch_add(1u, std::memory_order_acq_rel);
    }

    void WriteEnd() noexcept {
        seq_.fetch_add(1u, std::memory_order_release);
    }

    [[nodiscard]] uint64_t ReadBegin() const noexcept {
        return seq_.load(std::memory_order_acquire);
    }

    [[nodiscard]] static constexpr bool IsWriterActive(uint64_t seq) noexcept {
        return (seq & 1u) != 0u;
    }

    [[nodiscard]] bool TryReadBegin(uint64_t& out_seq) const noexcept {
        const uint64_t s = ReadBegin();
        out_seq = s;
        return (s & 1u) == 0u;
    }

    // Acquire fence orders payload loads before the closing sequence check.
    [[nodiscard]] bool ReadRetry(uint64_t start_seq) const noexcept {
        std::atomic_thread_fence(std::memory_order_acquire);
        return ((start_seq & 1u) != 0u) || (seq_.load(std::memory_order_relaxed) != start_seq);
    }

    template <typename ReadFn>
    [[nodiscard]] bool TryReadOnce(ReadFn&& read_fn) const noexcept(noexcept(read_fn())) {
        const uint64_t s = ReadBegin();
        if ((s & 1u) != 0u) return false;
        read_fn();
        return !ReadRetry(s);
    }

    [[nodiscard]] uint64_t Version() const noexcept {
        return seq_.load(std::memory_order_relaxed);
    }

    class WriteGuard {
    public:
        explicit WriteGuard(SeqLockVersion& lock) noexcept : lock_(lock) { lock_.WriteBegin(); }
        ~WriteGuard() noexcept { lock_.WriteEnd(); }
        WriteGuard(const WriteGuard&) = delete;
        WriteGuard& operator=(const WriteGuard&) = delete;
    private:
        SeqLockVersion& lock_;
    };

private:
    std::atomic<uint64_t> seq_{0u};
};

} // namespace ckit
