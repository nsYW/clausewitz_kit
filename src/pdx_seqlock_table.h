#pragma once
// -----------------------------------------------------------------------------
// clausewitz_kit: Zero-Lock SeqLock Read-Mostly Table Guard
// Eliminates global RWLock cache-line thrash on read-mostly Clausewitz tables.
//
// Readers perform ZERO atomic RMWs and ZERO locks: the cache line stays in
// Shared (S) state across all CPU cores. Writers (externally serialized by the
// engine's native write lock) publish an odd sequence number before mutating the
// table and an even sequence number after mutation completes.
// 100% standard C++20, header-only, Win7-safe.
// -----------------------------------------------------------------------------

#include <atomic>
#include <cstdint>

namespace ckit {

class alignas(64) SeqLockVersion {
public:
    SeqLockVersion() noexcept = default;
    SeqLockVersion(const SeqLockVersion&) = delete;
    SeqLockVersion& operator=(const SeqLockVersion&) = delete;

    // Writer entry (caller must serialize concurrent writers externally, e.g. via
    // Clausewitz's native write lock): transitions sequence from even -> odd with
    // acquire-release ordering so table mutations cannot hoist above odd publish.
    void WriteBegin() noexcept {
        seq_.fetch_add(1u, std::memory_order_acq_rel);
    }

    // Writer exit: publishes all prior table mutations before transitioning sequence
    // from odd -> even with release ordering.
    void WriteEnd() noexcept {
        seq_.fetch_add(1u, std::memory_order_release);
    }

    // Reader begin: zero-RMW acquire load. Even => consistent snapshot may be read;
    // Odd => writer currently active (caller should retry or fall back to locked path).
    [[nodiscard]] uint64_t ReadBegin() const noexcept {
        return seq_.load(std::memory_order_acquire);
    }

    // Returns true if the given sequence snapshot indicates an active writer (odd).
    [[nodiscard]] static constexpr bool IsWriterActive(uint64_t seq) noexcept {
        return (seq & 1u) != 0u;
    }

    // Convenience helper: loads sequence and returns true iff no writer is active.
    [[nodiscard]] bool TryReadBegin(uint64_t& out_seq) const noexcept {
        const uint64_t s = ReadBegin();
        out_seq = s;
        return (s & 1u) == 0u;
    }

    // Reader validation: issues an acquire fence to prevent prior payload loads from
    // reordering past the closing sequence load, then verifies the sequence is even
    // and unchanged since ReadBegin(). Returns true if the caller MUST retry/fallback.
    [[nodiscard]] bool ReadRetry(uint64_t start_seq) const noexcept {
        std::atomic_thread_fence(std::memory_order_acquire);
        return ((start_seq & 1u) != 0u) || (seq_.load(std::memory_order_relaxed) != start_seq);
    }

    // Single-attempt optimistic read helper: invokes `read_fn()` only when no writer
    // is active and validates consistency afterward. Returns true iff the read was
    // clean and tear-free; returns false if caller should fall back to native lock.
    template <typename ReadFn>
    [[nodiscard]] bool TryReadOnce(ReadFn&& read_fn) const noexcept(noexcept(read_fn())) {
        const uint64_t s = ReadBegin();
        if ((s & 1u) != 0u) return false;
        read_fn();
        return !ReadRetry(s);
    }

    // Diagnostic inspection of current raw sequence counter.
    [[nodiscard]] uint64_t Version() const noexcept {
        return seq_.load(std::memory_order_relaxed);
    }

    // RAII writer guard ensuring paired WriteBegin() / WriteEnd().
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
