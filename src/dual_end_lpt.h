#pragma once
// -----------------------------------------------------------------------------
// clausewitz_kit: Lock-Free Dual-End P/E-Core LPT ParallelFor Dispatcher
//
// Eliminates straggler tails on skewed per-entity ParallelFor barriers without
// mutating engine arrays:
// - Builds a read-only index permutation sorted descending by EWMA cycle cost.
// - Dispatches slots via a single packed 64-bit CAS {head, tail}:
//     * Performance cores & main thread pop `head++` (heaviest entities first)
//     * Efficiency cores pop `--tail` (lightest entities first)
//     * Symmetric CPUs pop `head++` uniformly (pure LPT)
// - Guarantees exact-once execution of every index in [0, N) and zero deadlock
//   even under OS preemption of either core class.
// -----------------------------------------------------------------------------

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace ckit::sched {

template <size_t kTableCap = 2048u>
class EwmaCostTable {
    static_assert((kTableCap & (kTableCap - 1u)) == 0u, "kTableCap must be power of two");

public:
    void Reset() noexcept {
        std::memset(keys_, 0, sizeof(keys_));
        std::memset(vals_, 0, sizeof(vals_));
    }

    [[nodiscard]] uint32_t Lookup(uintptr_t key) const noexcept {
        if (key == 0u) return 0u;
        uint32_t pos = HashKey(key) & kMask;
        for (size_t probe = 0u; probe < kMaxProbe; ++probe) {
            const uintptr_t k = keys_[pos];
            if (k == key) return vals_[pos];
            if (k == 0u) return 0u;
            pos = (pos + 1u) & kMask;
        }
        return 0u;
    }

    void Update(uintptr_t key, uint32_t sample) noexcept {
        if (key == 0u || sample == 0u) return;
        uint32_t pos = HashKey(key) & kMask;
        uint32_t first_slot = pos;
        for (size_t probe = 0u; probe < kMaxProbe; ++probe) {
            const uintptr_t k = keys_[pos];
            if (k == key) {
                const uint32_t prev = vals_[pos];
                vals_[pos] = (prev == 0u) ? sample
                                          : static_cast<uint32_t>((static_cast<uint64_t>(prev) * 7ULL + sample) >> 3);
                return;
            }
            if (k == 0u) {
                keys_[pos] = key;
                vals_[pos] = sample;
                return;
            }
            pos = (pos + 1u) & kMask;
        }
        // Probe window saturated: overwrite home slot so table never stalls.
        keys_[first_slot] = key;
        vals_[first_slot] = sample;
    }

private:
    static constexpr uint32_t kMask     = static_cast<uint32_t>(kTableCap - 1u);
    static constexpr size_t   kMaxProbe = 16u;

    static uint32_t HashKey(uintptr_t k) noexcept {
        uint64_t x = static_cast<uint64_t>(k);
        x ^= x >> 33;
        x *= 0xFF51AFD7ED558CCDULL;
        x ^= x >> 33;
        return static_cast<uint32_t>(x);
    }

    uintptr_t keys_[kTableCap]{};
    uint32_t  vals_[kTableCap]{};
};

template <uint32_t kMaxItems = 1024u, uint32_t kMinItems = 9u, size_t kEwmaCap = 2048u>
class DualEndLptDispatcher {
    static_assert(kMaxItems <= 65535u && kMinItems >= 1u && kMinItems <= kMaxItems,
                  "DualEndLptDispatcher requires 1 <= kMinItems <= kMaxItems <= 65535");

public:
    static constexpr uint32_t kMaxCount = kMaxItems;
    static constexpr uint32_t kMinCount = kMinItems;

    // Single-threaded entry setup before dispatching ParallelFor workers.
    // Returns false if n is out of bounds or a nested dispatch is already active.
    bool BeginDispatch(uint32_t n,
                       uintptr_t capture_token,
                       const uintptr_t* item_keys) noexcept {
        if (n < kMinItems || n > kMaxItems || !item_keys) return false;
        bool expected = false;
        if (!active_.compare_exchange_strong(expected, true, std::memory_order_acq_rel)) {
            return false; // nested invocation falls back to vanilla
        }

        for (uint32_t i = 0u; i < n; ++i) {
            tmp_[i].cost     = ewma_.Lookup(item_keys[i]);
            tmp_[i].orig_idx = static_cast<uint16_t>(i);
        }
        std::sort(tmp_, tmp_ + n, [](const SortItem& a, const SortItem& b) noexcept {
            if (a.cost != b.cost) return a.cost > b.cost;
            return a.orig_idx < b.orig_idx;
        });

        for (uint32_t slot = 0u; slot < n; ++slot) {
            const uint16_t idx = tmp_[slot].orig_idx;
            perm_[slot]        = idx;
            slot_keys_[slot]   = item_keys[idx];
            slot_cycles_[slot] = 0u;
        }
        n_.store(n, std::memory_order_relaxed);
        capture_token_.store(capture_token, std::memory_order_relaxed);
        packed_bounds_.store(static_cast<uint64_t>(n) << 32, std::memory_order_release);
        ready_.store(true, std::memory_order_release);
        return true;
    }

    // Single-threaded teardown after the ParallelFor join barrier completes.
    void EndDispatch() noexcept {
        ready_.store(false, std::memory_order_release);
        const uint32_t n = n_.load(std::memory_order_relaxed);
        for (uint32_t slot = 0u; slot < n; ++slot) {
            const uint32_t cyc = slot_cycles_[slot];
            if (cyc != 0u) {
                ewma_.Update(slot_keys_[slot], cyc);
            }
        }
        active_.store(false, std::memory_order_release);
    }

    // Worker check: validates active state, item count, and capture token.
    [[nodiscard]] bool MatchesWorker(uint32_t n, uintptr_t capture_token) const noexcept {
        return ready_.load(std::memory_order_acquire) &&
               n_.load(std::memory_order_relaxed) == n &&
               capture_token_.load(std::memory_order_relaxed) == capture_token;
    }

    // Lock-free single-CAS dual-end pop: returns slot in [0, n) or -1 if exhausted.
    [[nodiscard]] int32_t PopSlot(bool from_tail) noexcept {
        uint64_t cur = packed_bounds_.load(std::memory_order_relaxed);
        for (;;) {
            const uint32_t head = static_cast<uint32_t>(cur);
            const uint32_t tail = static_cast<uint32_t>(cur >> 32);
            if (head >= tail) return -1;
            const uint64_t next = from_tail
                ? ((static_cast<uint64_t>(tail - 1u) << 32) | static_cast<uint64_t>(head))
                : ((static_cast<uint64_t>(tail) << 32) | static_cast<uint64_t>(head + 1u));
            if (packed_bounds_.compare_exchange_weak(cur, next,
                                                     std::memory_order_relaxed,
                                                     std::memory_order_relaxed)) {
                return static_cast<int32_t>(from_tail ? (tail - 1u) : head);
            }
        }
    }

    [[nodiscard]] uint32_t OriginalIndex(int32_t slot) const noexcept {
        return static_cast<uint32_t>(perm_[slot]);
    }

    void RecordSlotCycles(int32_t slot, uint64_t cycles) noexcept {
        slot_cycles_[slot] = (cycles > 0xFFFFFFFFULL) ? 0xFFFFFFFFu : static_cast<uint32_t>(cycles);
    }

    void ResetHistoryIfIdle() noexcept {
        bool expected = false;
        if (active_.compare_exchange_strong(expected, true, std::memory_order_acq_rel)) {
            ewma_.Reset();
            active_.store(false, std::memory_order_release);
        }
    }

private:
    struct SortItem {
        uint32_t cost;
        uint16_t orig_idx;
    };

    alignas(64) std::atomic<uint64_t> packed_bounds_{0ULL};
    alignas(64) std::atomic<bool>     active_{false};
    std::atomic<bool>                 ready_{false};
    std::atomic<uint32_t>             n_{0u};
    std::atomic<uintptr_t>            capture_token_{0u};
    uint16_t                          perm_[kMaxItems]{};
    uintptr_t                         slot_keys_[kMaxItems]{};
    uint32_t                          slot_cycles_[kMaxItems]{};
    SortItem                          tmp_[kMaxItems]{};
    EwmaCostTable<kEwmaCap>           ewma_{};
};

} // namespace ckit::sched
