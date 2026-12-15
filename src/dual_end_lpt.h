#pragma once
// Lock-free dual-end P/E-core LPT & static shadow-steal ParallelFor dispatcher.
// Guarantees exact-once execution of [0, N) without mutating engine arrays.

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace ckit::sched {

enum class DispatchMode : uint8_t {
    DynamicDualEnd    = 0u,
    StaticShadowSteal = 1u
};

template <size_t kTableCap = 2048u>
class EwmaCostTable {
    static_assert((kTableCap & (kTableCap - 1u)) == 0u, "kTableCap must be power of two");

public:
    static constexpr uint32_t kDefaultSpeedQ8 = 256u; // 1.00x (P-core reference)
    static constexpr uint32_t kDefaultECoreQ8 = 159u; // ~0.62x (E-core reference)

    void Reset() noexcept {
        std::memset(keys_, 0, sizeof(keys_));
        std::memset(vals_, 0, sizeof(vals_));
        std::memset(mads_, 0, sizeof(mads_));
        std::memset(cusum_, 0, sizeof(cusum_));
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

    [[nodiscard]] uint32_t LookupMad(uintptr_t key) const noexcept {
        if (key == 0u) return 0u;
        uint32_t pos = HashKey(key) & kMask;
        for (size_t probe = 0u; probe < kMaxProbe; ++probe) {
            const uintptr_t k = keys_[pos];
            if (k == key) return mads_[pos];
            if (k == 0u) return 0u;
            pos = (pos + 1u) & kMask;
        }
        return 0u;
    }

    void LookupWithMad(uintptr_t key, uint32_t& out_cost, uint32_t& out_mad) const noexcept {
        out_cost = 0u;
        out_mad  = 0u;
        if (key == 0u) return;
        uint32_t pos = HashKey(key) & kMask;
        for (size_t probe = 0u; probe < kMaxProbe; ++probe) {
            const uintptr_t k = keys_[pos];
            if (k == key) {
                out_cost = vals_[pos];
                out_mad  = mads_[pos];
                return;
            }
            if (k == 0u) return;
            pos = (pos + 1u) & kMask;
        }
    }

    // Speed-normalized Huber-EWMA + MAD update (outlier clamp [0.25*prev, 3.0*prev]).
    void Update(uintptr_t key, uint32_t sample, uint32_t core_speed_scale_q8 = kDefaultSpeedQ8) noexcept {
        if (key == 0u || sample == 0u) return;
        const uint32_t scale_q8 = (core_speed_scale_q8 != 0u) ? core_speed_scale_q8 : kDefaultSpeedQ8;
        uint64_t norm64 = (static_cast<uint64_t>(sample) * static_cast<uint64_t>(scale_q8) + 128ULL) >> 8;
        if (norm64 == 0ULL) norm64 = 1ULL;
        if (norm64 > 0xFFFFFFFFULL) norm64 = 0xFFFFFFFFULL;
        const uint32_t norm_sample = static_cast<uint32_t>(norm64);

        uint32_t pos = HashKey(key) & kMask;
        const uint32_t first_slot = pos;
        for (size_t probe = 0u; probe < kMaxProbe; ++probe) {
            const uintptr_t k = keys_[pos];
            if (k == key) {
                const uint32_t prev = vals_[pos];
                if (prev == 0u) {
                    vals_[pos]  = norm_sample;
                    mads_[pos]  = 0u;
                    cusum_[pos] = 0u;
                } else {
                    const uint64_t abs_dev = (norm_sample >= prev)
                        ? static_cast<uint64_t>(norm_sample - prev)
                        : static_cast<uint64_t>(prev - norm_sample);

                    // CompactCusumQ4 (2B/key): rejects 1-tick spikes, triggers bumpless reset on 3-tick regime shifts.
                    uint64_t scale = (static_cast<uint64_t>(mads_[pos]) * 5ULL) >> 2;
                    const uint64_t floor_scale = (static_cast<uint64_t>(prev) >> 3) | 1ULL;
                    if (scale < floor_scale) scale = floor_scale;
                    uint8_t s_pos = static_cast<uint8_t>(cusum_[pos] & 0xFFu);
                    uint8_t s_neg = static_cast<uint8_t>(cusum_[pos] >> 8);
                    const uint64_t z_q4 = (abs_dev * 16ULL) / scale;
                    const uint8_t inc = (z_q4 > 16ULL)
                        ? static_cast<uint8_t>((std::min<uint64_t>)(z_q4 - 16ULL, 16ULL))
                        : 0u;
                    if (norm_sample >= prev) {
                        const uint32_t np = static_cast<uint32_t>(s_pos) + static_cast<uint32_t>(inc);
                        s_pos = (inc > 0u) ? static_cast<uint8_t>(np > 255u ? 255u : np) : static_cast<uint8_t>(s_pos >> 1);
                        s_neg = static_cast<uint8_t>(s_neg >> 1);
                    } else {
                        const uint32_t nn = static_cast<uint32_t>(s_neg) + static_cast<uint32_t>(inc);
                        s_neg = (inc > 0u) ? static_cast<uint8_t>(nn > 255u ? 255u : nn) : static_cast<uint8_t>(s_neg >> 1);
                        s_pos = static_cast<uint8_t>(s_pos >> 1);
                    }
                    if (s_pos >= 48u || s_neg >= 48u) {
                        vals_[pos]  = norm_sample;
                        mads_[pos]  = norm_sample >> 3;
                        cusum_[pos] = 0u;
                        return;
                    }
                    cusum_[pos] = static_cast<uint16_t>(s_pos) | (static_cast<uint16_t>(s_neg) << 8);

                    const uint64_t next_mad = (static_cast<uint64_t>(mads_[pos]) * 7ULL + abs_dev) >> 3;
                    mads_[pos] = (next_mad > 0xFFFFFFFFULL) ? 0xFFFFFFFFu : static_cast<uint32_t>(next_mad);

                    uint64_t lo = static_cast<uint64_t>(prev) >> 2;
                    if (lo == 0ULL) lo = 1ULL;
                    const uint64_t hi = static_cast<uint64_t>(prev) * 3ULL;
                    uint64_t clamped = norm64;
                    if (clamped < lo) clamped = lo;
                    else if (clamped > hi) clamped = hi;
                    const uint64_t next = (static_cast<uint64_t>(prev) * 7ULL + clamped) >> 3;
                    vals_[pos] = (next > 0xFFFFFFFFULL) ? 0xFFFFFFFFu : static_cast<uint32_t>(next);
                }
                return;
            }
            if (k == 0u) {
                keys_[pos]  = key;
                vals_[pos]  = norm_sample;
                mads_[pos]  = 0u;
                cusum_[pos] = 0u;
                return;
            }
            pos = (pos + 1u) & kMask;
        }
        // Probe window saturated: overwrite home slot so table never stalls.
        keys_[first_slot]  = key;
        vals_[first_slot]  = norm_sample;
        mads_[first_slot]  = 0u;
        cusum_[first_slot] = 0u;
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
    uint32_t  mads_[kTableCap]{};
    uint16_t  cusum_[kTableCap]{};
};

template <uint32_t kMaxItems = 1024u, uint32_t kMinItems = 9u, size_t kEwmaCap = 2048u>
class DualEndLptDispatcher {
    static_assert(kMaxItems <= 65535u && kMinItems >= 1u && kMinItems <= kMaxItems,
                  "DualEndLptDispatcher requires 1 <= kMinItems <= kMaxItems <= 65535");

public:
    static constexpr uint32_t kMaxCount         = kMaxItems;
    static constexpr uint32_t kMinCount         = kMinItems;
    static constexpr uint32_t kMaxStaticWorkers = 32u;
    static constexpr size_t   kSlotMetricsStride = 64u;

    void SetHeteroConfig(uint32_t p_cores,
                         uint32_t e_cores,
                         uint32_t e_speed_q8 = EwmaCostTable<kEwmaCap>::kDefaultECoreQ8) noexcept {
        p_cores_    = (p_cores > 0u) ? p_cores : 1u;
        e_cores_    = e_cores;
        e_speed_q8_ = (e_speed_q8 > 0u && e_speed_q8 <= 256u)
                          ? e_speed_q8
                          : EwmaCostTable<kEwmaCap>::kDefaultECoreQ8;
    }

    void SetDispatchMode(DispatchMode mode) noexcept {
        dispatch_mode_ = mode;
    }

    [[nodiscard]] DispatchMode GetDispatchMode() const noexcept {
        return dispatch_mode_;
    }

    [[nodiscard]] uint32_t StaticWorkerCount() const noexcept {
        return static_worker_count_;
    }

    // Single-threaded entry before dispatching workers; returns false on nested dispatch.
    bool BeginDispatch(uint32_t n,
                       uintptr_t capture_token,
                       const uintptr_t* item_keys) noexcept {
        if (n < kMinItems || n > kMaxItems || !item_keys) return false;
        bool expected = false;
        if (!active_.compare_exchange_strong(expected, true, std::memory_order_acq_rel)) {
            return false; // nested invocation falls back to vanilla
        }

        uint32_t out_of_order = 0u;
        for (uint32_t i = 0u; i < n; ++i) {
            uint32_t c = 0u;
            uint32_t d = 0u;
            ewma_.LookupWithMad(item_keys[i], c, d);
            tmp_[i].cost     = c;
            tmp_[i].mad      = d;
            tmp_[i].orig_idx = static_cast<uint16_t>(i);
            if (i > 0u && c > tmp_[i - 1u].cost) {
                ++out_of_order;
            }
        }

        if (out_of_order > 0u) {
            if (out_of_order <= (n >> 3) + 4u) {
                for (uint32_t i = 1u; i < n; ++i) {
                    const SortItem key = tmp_[i];
                    uint32_t j = i;
                    while (j > 0u &&
                           (tmp_[j - 1u].cost < key.cost ||
                            (tmp_[j - 1u].cost == key.cost && tmp_[j - 1u].orig_idx > key.orig_idx))) {
                        tmp_[j] = tmp_[j - 1u];
                        --j;
                    }
                    tmp_[j] = key;
                }
            } else {
                std::sort(tmp_, tmp_ + n, [](const SortItem& a, const SortItem& b) noexcept {
                    if (a.cost != b.cost) return a.cost > b.cost;
                    return a.orig_idx < b.orig_idx;
                });
            }
        }

        prefix_cost_[0] = 0ULL;
        prefix_mad_[0]  = 0ULL;
        for (uint32_t slot = 0u; slot < n; ++slot) {
            const uint16_t idx   = tmp_[slot].orig_idx;
            perm_[slot]          = idx;
            slot_keys_[slot]     = item_keys[idx];
            slot_est_cost_[slot]          = tmp_[slot].cost;
            slot_est_mad_[slot]           = tmp_[slot].mad;
            slot_metrics_[slot].cycles    = 0u;
            slot_metrics_[slot].speed_q8  = EwmaCostTable<kEwmaCap>::kDefaultSpeedQ8;
            prefix_cost_[slot + 1u] = prefix_cost_[slot] + static_cast<uint64_t>(tmp_[slot].cost);
            prefix_mad_[slot + 1u]  = prefix_mad_[slot]  + static_cast<uint64_t>(tmp_[slot].mad);
        }

        active_mode_ = dispatch_mode_;
        if (active_mode_ == DispatchMode::StaticShadowSteal) {
            BuildStaticShadowPartition(n);
        } else {
            static_worker_count_ = 0u;
        }

        n_.store(n, std::memory_order_relaxed);
        capture_token_.store(capture_token, std::memory_order_relaxed);
        packed_bounds_.store(static_cast<uint64_t>(n) << 32, std::memory_order_release);
        ready_.store(true, std::memory_order_release);
        return true;
    }

    // Single-threaded teardown after the join barrier completes.
    void EndDispatch() noexcept {
        ready_.store(false, std::memory_order_release);
        const uint32_t n = n_.load(std::memory_order_relaxed);
        for (uint32_t slot = 0u; slot < n; ++slot) {
            const uint32_t cyc = slot_metrics_[slot].cycles;
            if (cyc != 0u) {
                ewma_.Update(slot_keys_[slot], cyc, slot_metrics_[slot].speed_q8);
            }
        }
        active_.store(false, std::memory_order_release);
    }

    [[nodiscard]] bool MatchesWorker(uint32_t n, uintptr_t capture_token) const noexcept {
        return ready_.load(std::memory_order_acquire) &&
               n_.load(std::memory_order_relaxed) == n &&
               capture_token_.load(std::memory_order_relaxed) == capture_token;
    }

    // Single-CAS dual-end pop over packed {tail:32, head:32}; returns -1 when exhausted.
    [[nodiscard]] int32_t PopSlot(bool from_tail) noexcept {
        if (active_mode_ == DispatchMode::StaticShadowSteal) {
            return PopForWorker(0u, from_tail, EffESpeedQ8());
        }
        uint64_t cur = packed_bounds_.load(std::memory_order_relaxed);
        for (;;) {
            const uint32_t head = static_cast<uint32_t>(cur);
            const uint32_t tail = static_cast<uint32_t>(cur >> 32);
            if (head >= tail) return -1;
            const uint32_t chosen = from_tail ? (tail - 1u) : head;
            const uint64_t next = from_tail
                ? ((static_cast<uint64_t>(tail - 1u) << 32) | static_cast<uint64_t>(head))
                : ((static_cast<uint64_t>(tail) << 32) | static_cast<uint64_t>(head + 1u));
            if (packed_bounds_.compare_exchange_weak(cur, next,
                                                     std::memory_order_relaxed,
                                                     std::memory_order_relaxed)) {
                return static_cast<int32_t>(chosen);
            }
        }
    }

    [[nodiscard]] int32_t PopHead() noexcept {
        return PopSlot(false);
    }

    [[nodiscard]] int32_t PopTail(bool apply_makespan_guard = false, uint32_t e_speed_q8 = 0u) noexcept {
        if (active_mode_ == DispatchMode::StaticShadowSteal) {
            return PopForWorker(EffPCores(), true, e_speed_q8);
        }
        if (!apply_makespan_guard) {
            return PopSlot(true);
        }
        const uint32_t spd = (e_speed_q8 != 0u) ? e_speed_q8 : EffESpeedQ8();
        uint64_t cur = packed_bounds_.load(std::memory_order_relaxed);
        for (;;) {
            const uint32_t head = static_cast<uint32_t>(cur);
            const uint32_t tail = static_cast<uint32_t>(cur >> 32);
            if (head >= tail) return -1;
            const uint32_t chosen = tail - 1u;
            const uint64_t rem    = prefix_cost_[tail] - prefix_cost_[head];
            if (!PassesMakespanGuard(static_cast<uint64_t>(slot_est_cost_[chosen]),
                                     static_cast<uint64_t>(slot_est_mad_[chosen]),
                                     rem, spd)) {
                return -1;
            }
            const uint64_t next = (static_cast<uint64_t>(chosen) << 32) | static_cast<uint64_t>(head);
            if (packed_bounds_.compare_exchange_weak(cur, next,
                                                     std::memory_order_relaxed,
                                                     std::memory_order_relaxed)) {
                return static_cast<int32_t>(chosen);
            }
        }
    }

    // GSS tail batch pop for E-cores: claims [out_first_slot, out_first_slot + out_count) in one CAS.
    [[nodiscard]] bool PopTailBatch(uint32_t& out_first_slot,
                                    uint32_t& out_count,
                                    uint32_t total_workers = 0u,
                                    bool apply_makespan_guard = true,
                                    uint32_t e_speed_q8 = 0u) noexcept {
        out_first_slot = 0u;
        out_count      = 0u;
        if (active_mode_ == DispatchMode::StaticShadowSteal) {
            const int32_t s = PopForWorker(EffPCores(), true, e_speed_q8);
            if (s < 0) return false;
            out_first_slot = static_cast<uint32_t>(s);
            out_count      = 1u;
            return true;
        }
        const uint32_t spd = (e_speed_q8 != 0u) ? e_speed_q8 : EffESpeedQ8();
        const uint32_t workers = (total_workers != 0u) ? total_workers : (EffPCores() + EffECores());
        const uint32_t denom = (workers > 0u) ? (workers * 2u) : 2u;

        uint64_t cur = packed_bounds_.load(std::memory_order_relaxed);
        for (;;) {
            const uint32_t head = static_cast<uint32_t>(cur);
            const uint32_t tail = static_cast<uint32_t>(cur >> 32);
            if (head >= tail) return false;

            const uint32_t rem_items = tail - head;
            uint32_t k = rem_items / denom;
            if (k == 0u) k = 1u;
            if (k > 16u) k = 16u;
            if (k > rem_items) k = rem_items;

            if (apply_makespan_guard) {
                const uint64_t rem_work = prefix_cost_[tail] - prefix_cost_[head];
                // Q8 table of round(256 / sqrt(batch_len)) for batch_len in [0..16] (P0-6 sqrt(k) tail scaling).
                static constexpr uint16_t kInvSqrtQ8[17] = {
                    256u, 256u, 181u, 148u, 128u, 114u, 105u, 97u,
                    91u,  85u,  81u,  77u,  74u,  71u,  68u,  66u, 64u
                };
                uint32_t accepted = 0u;
                while (accepted < k) {
                    const uint32_t batch_len   = accepted + 1u;
                    const uint32_t batch_start = tail - batch_len;
                    const uint64_t cand_cost   = prefix_cost_[tail] - prefix_cost_[batch_start];
                    const uint64_t raw_mad     = prefix_mad_[tail]  - prefix_mad_[batch_start];
                    const uint64_t cand_mad    = (raw_mad * static_cast<uint64_t>(kInvSqrtQ8[batch_len]) + 128ULL) >> 8;
                    if (!PassesMakespanGuard(cand_cost, cand_mad, rem_work, spd)) {
                        break;
                    }
                    ++accepted;
                }
                if (accepted == 0u) return false;
                k = accepted;
            }

            const uint32_t new_tail = tail - k;
            const uint64_t next = (static_cast<uint64_t>(new_tail) << 32) | static_cast<uint64_t>(head);
            if (packed_bounds_.compare_exchange_weak(cur, next,
                                                     std::memory_order_relaxed,
                                                     std::memory_order_relaxed)) {
                out_first_slot = new_tail;
                out_count      = k;
                return true;
            }
        }
    }

    [[nodiscard]] int32_t PopForWorker(uint32_t worker_id,
                                       bool is_e_core,
                                       uint32_t e_speed_q8 = 0u) noexcept {
        if (active_mode_ != DispatchMode::StaticShadowSteal) {
            return is_e_core ? PopTail(true, e_speed_q8) : PopHead();
        }
        const uint32_t W = static_worker_count_;
        if (W == 0u) return -1;
        const uint32_t my_w = worker_id % W;

        if (const int32_t local_slot = PopSliceEnd(my_w, false); local_slot >= 0) {
            return local_slot;
        }

        const uint32_t spd = (e_speed_q8 != 0u) ? e_speed_q8 : EffESpeedQ8();
        if (!is_e_core) {
            for (;;) {
                uint32_t best_v   = W;
                uint64_t best_rem = 0ULL;
                uint32_t best_cnt = 0u;
                for (uint32_t step = 1u; step < W; ++step) {
                    const uint32_t v = (my_w + step) % W;
                    const uint64_t b = slices_[v].bounds.load(std::memory_order_relaxed);
                    const uint32_t h = static_cast<uint32_t>(b);
                    const uint32_t t = static_cast<uint32_t>(b >> 32);
                    if (h >= t) continue;
                    const uint64_t r = static_prefix_cost_[t] - static_prefix_cost_[h];
                    const uint32_t c = t - h;
                    if (best_v == W || r > best_rem || (r == best_rem && c > best_cnt)) {
                        best_v   = v;
                        best_rem = r;
                        best_cnt = c;
                    }
                }
                if (best_v == W) return -1;
                const int32_t stolen = PopSliceEnd(best_v, false);
                if (stolen >= 0) return stolen;
            }
        } else {
            const uint64_t total_rem = ComputeStaticRemainingWork();
            for (uint32_t step = 1u; step < W; ++step) {
                const uint32_t v = (my_w + step) % W;
                uint64_t cur = slices_[v].bounds.load(std::memory_order_relaxed);
                for (;;) {
                    const uint32_t h = static_cast<uint32_t>(cur);
                    const uint32_t t = static_cast<uint32_t>(cur >> 32);
                    if (h >= t) break;
                    const uint32_t pos  = t - 1u;
                    const uint16_t slot = static_order_[pos];
                    if (!PassesMakespanGuard(static_cast<uint64_t>(slot_est_cost_[slot]),
                                             static_cast<uint64_t>(slot_est_mad_[slot]),
                                             total_rem, spd)) {
                        break;
                    }
                    const uint64_t next = (static_cast<uint64_t>(pos) << 32) | static_cast<uint64_t>(h);
                    if (slices_[v].bounds.compare_exchange_weak(cur, next,
                                                                std::memory_order_relaxed,
                                                                std::memory_order_relaxed)) {
                        return static_cast<int32_t>(slot);
                    }
                }
            }
            return -1;
        }
    }

    [[nodiscard]] uint32_t OriginalIndex(int32_t slot) const noexcept {
        return static_cast<uint32_t>(perm_[slot]);
    }

    [[nodiscard]] uint32_t SlotEstCost(int32_t slot) const noexcept {
        return slot_est_cost_[slot];
    }

    [[nodiscard]] uint32_t SlotEstMad(int32_t slot) const noexcept {
        return slot_est_mad_[slot];
    }

    [[nodiscard]] uint64_t PrefixCost(uint32_t idx) const noexcept {
        return prefix_cost_[idx];
    }

    [[nodiscard]] uint64_t PrefixMad(uint32_t idx) const noexcept {
        return prefix_mad_[idx];
    }

    [[nodiscard]] uint64_t RemainingWorkEst() const noexcept {
        if (active_mode_ == DispatchMode::StaticShadowSteal) {
            return ComputeStaticRemainingWork();
        }
        const uint64_t cur  = packed_bounds_.load(std::memory_order_relaxed);
        const uint32_t head = static_cast<uint32_t>(cur);
        const uint32_t tail = static_cast<uint32_t>(cur >> 32);
        const uint32_t n    = n_.load(std::memory_order_relaxed);
        if (head >= tail || tail > n) return 0ULL;
        return prefix_cost_[tail] - prefix_cost_[head];
    }

    void RecordSlotCycles(int32_t slot,
                          uint64_t cycles,
                          uint32_t core_speed_scale_q8 = EwmaCostTable<kEwmaCap>::kDefaultSpeedQ8) noexcept {
        SlotMetrics& m = slot_metrics_[slot];
        m.cycles   = (cycles > 0xFFFFFFFFULL) ? 0xFFFFFFFFu : static_cast<uint32_t>(cycles);
        m.speed_q8 = (core_speed_scale_q8 != 0u)
                         ? static_cast<uint16_t>(core_speed_scale_q8 > 65535u ? 65535u : core_speed_scale_q8)
                         : static_cast<uint16_t>(EwmaCostTable<kEwmaCap>::kDefaultSpeedQ8);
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
        uint32_t mad;
        uint16_t orig_idx;
    };

    struct alignas(64) SlotMetrics {
        uint32_t cycles   = 0u;
        uint16_t speed_q8 = EwmaCostTable<kEwmaCap>::kDefaultSpeedQ8;
        uint16_t pad0     = 0u;
    };
    static_assert(sizeof(SlotMetrics) == kSlotMetricsStride, "SlotMetrics must occupy its own 64B cache line");

    struct alignas(64) WorkerSlice {
        std::atomic<uint64_t> bounds{0ULL}; // {tail:32, head:32} indexing static_order_[]
        uint32_t              is_e_core{0u};
        uint32_t              slice_begin{0u};
        uint32_t              slice_end{0u};
    };

    // Vysochanskij-Petunin robust tail guard: kappa_0 * sigma_est = 2.50 * 1.25 * MAD = (25/8) * MAD (P0-6).
    [[nodiscard]] bool PassesMakespanGuard(uint64_t item_cost,
                                           uint64_t item_mad,
                                           uint64_t rem_work,
                                           uint32_t e_speed_q8) const noexcept {
        if (item_cost == 0ULL && item_mad == 0ULL) return true;
        if (rem_work == 0ULL) return true;
        const uint64_t spd = (e_speed_q8 != 0u) ? static_cast<uint64_t>(e_speed_q8) : 159ULL;
        const uint64_t eff_cap_q8 =
            static_cast<uint64_t>(EffPCores()) * 256ULL + static_cast<uint64_t>(EffECores()) * spd;
        const uint64_t t_lb      = (rem_work * 256ULL) / (eff_cap_q8 ? eff_cap_q8 : 256ULL);
        const uint64_t tail_cost = item_cost + ((item_mad * 25ULL + 4ULL) >> 3);
        const uint64_t e_time    = (tail_cost * 256ULL) / spd;
        return e_time <= t_lb;
    }

    [[nodiscard]] int32_t PopSliceEnd(uint32_t w, bool from_tail) noexcept {
        uint64_t cur = slices_[w].bounds.load(std::memory_order_relaxed);
        for (;;) {
            const uint32_t h = static_cast<uint32_t>(cur);
            const uint32_t t = static_cast<uint32_t>(cur >> 32);
            if (h >= t) return -1;
            const uint32_t pos = from_tail ? (t - 1u) : h;
            const uint64_t next = from_tail
                ? ((static_cast<uint64_t>(t - 1u) << 32) | static_cast<uint64_t>(h))
                : ((static_cast<uint64_t>(t) << 32) | static_cast<uint64_t>(h + 1u));
            if (slices_[w].bounds.compare_exchange_weak(cur, next,
                                                        std::memory_order_relaxed,
                                                        std::memory_order_relaxed)) {
                return static_cast<int32_t>(static_order_[pos]);
            }
        }
    }

    [[nodiscard]] uint64_t ComputeStaticRemainingWork() const noexcept {
        const uint32_t W = static_worker_count_;
        uint64_t rem = 0ULL;
        for (uint32_t w = 0u; w < W; ++w) {
            const uint64_t b = slices_[w].bounds.load(std::memory_order_relaxed);
            const uint32_t h = static_cast<uint32_t>(b);
            const uint32_t t = static_cast<uint32_t>(b >> 32);
            if (h < t && t <= kMaxItems) {
                rem += static_prefix_cost_[t] - static_prefix_cost_[h];
            }
        }
        return rem;
    }

    // Heterogeneous MULTIFIT (7-step FFD binary search seeded by LPT-ECT).
    void BuildStaticShadowPartition(uint32_t n) noexcept {
        const uint32_t num_p = std::min<uint32_t>(EffPCores(), kMaxStaticWorkers);
        const uint32_t num_e = std::min<uint32_t>(EffECores(), kMaxStaticWorkers - num_p);
        uint32_t W = num_p + num_e;
        if (W == 0u) W = 1u;
        static_worker_count_ = W;

        uint64_t spd_q8[kMaxStaticWorkers]{};
        uint64_t sum_spd = 0ULL;
        for (uint32_t w = 0u; w < W; ++w) {
            spd_q8[w] = (w < num_p) ? 256ULL : static_cast<uint64_t>(EffESpeedQ8());
            sum_spd += spd_q8[w];
        }

        uint64_t loads[kMaxStaticWorkers]{};
        uint64_t hi = 0ULL;
        for (uint32_t s = 0u; s < n; ++s) {
            const uint64_t c = (slot_est_cost_[s] > 0u) ? static_cast<uint64_t>(slot_est_cost_[s]) : 1ULL;
            uint32_t best_w  = 0u;
            uint64_t best_ft = ~0ULL;
            for (uint32_t w = 0u; w < W; ++w) {
                const uint64_t ft = ((loads[w] + c) * 256ULL) / spd_q8[w];
                if (ft < best_ft) {
                    best_ft = ft;
                    best_w  = w;
                }
            }
            loads[best_w] += c;
            best_assign_[s] = static_cast<uint8_t>(best_w);
            if (best_ft > hi) hi = best_ft;
        }

        const uint64_t total_work = prefix_cost_[n];
        if (total_work > 0ULL && hi > 0ULL) {
            const uint64_t avg_lb  = (total_work * 256ULL + sum_spd - 1ULL) / sum_spd;
            const uint64_t max_job = static_cast<uint64_t>(slot_est_cost_[0]);
            uint64_t lo = (avg_lb > max_job) ? avg_lb : max_job;
            if (lo < hi) {
                for (uint32_t iter = 0u; iter < 7u && lo < hi; ++iter) {
                    const uint64_t mid = lo + ((hi - lo) >> 1);
                    uint64_t cap[kMaxStaticWorkers]{};
                    uint64_t cur_load[kMaxStaticWorkers]{};
                    for (uint32_t w = 0u; w < W; ++w) {
                        cap[w] = (mid * spd_q8[w]) / 256ULL;
                    }
                    bool fits = true;
                    for (uint32_t s = 0u; s < n; ++s) {
                        const uint64_t c = static_cast<uint64_t>(slot_est_cost_[s]);
                        uint32_t placed = W;
                        for (uint32_t w = 0u; w < W; ++w) {
                            if (cur_load[w] + c <= cap[w]) {
                                placed = w;
                                break;
                            }
                        }
                        if (placed == W) {
                            fits = false;
                            break;
                        }
                        cur_load[placed] += c;
                        trial_assign_[s] = static_cast<uint8_t>(placed);
                    }
                    if (fits) {
                        hi = mid;
                        std::memcpy(best_assign_, trial_assign_, static_cast<size_t>(n));
                    } else {
                        lo = mid + 1ULL;
                    }
                }
            }
        }

        uint32_t counts[kMaxStaticWorkers]{};
        for (uint32_t s = 0u; s < n; ++s) {
            ++counts[best_assign_[s]];
        }
        uint32_t offsets[kMaxStaticWorkers]{};
        uint32_t cursor = 0u;
        for (uint32_t w = 0u; w < W; ++w) {
            offsets[w]             = cursor;
            slices_[w].slice_begin = cursor;
            slices_[w].slice_end   = cursor + counts[w];
            slices_[w].is_e_core   = (w >= num_p) ? 1u : 0u;
            cursor += counts[w];
        }
        for (uint32_t s = 0u; s < n; ++s) {
            const uint32_t w = best_assign_[s];
            static_order_[offsets[w]++] = static_cast<uint16_t>(s);
        }

        static_prefix_cost_[0] = 0ULL;
        for (uint32_t p = 0u; p < n; ++p) {
            static_prefix_cost_[p + 1u] =
                static_prefix_cost_[p] + static_cast<uint64_t>(slot_est_cost_[static_order_[p]]);
        }
        for (uint32_t w = 0u; w < W; ++w) {
            const uint64_t b = (static_cast<uint64_t>(slices_[w].slice_end) << 32) |
                               static_cast<uint64_t>(slices_[w].slice_begin);
            slices_[w].bounds.store(b, std::memory_order_release);
        }
    }

    [[nodiscard]] uint32_t EffPCores() const noexcept {
        return (p_cores_ != 0u) ? p_cores_ : 4u;
    }

    [[nodiscard]] uint32_t EffECores() const noexcept {
        return (p_cores_ != 0u) ? e_cores_ : 4u;
    }

    [[nodiscard]] uint32_t EffESpeedQ8() const noexcept {
        return (e_speed_q8_ != 0u) ? e_speed_q8_ : EwmaCostTable<kEwmaCap>::kDefaultECoreQ8;
    }

    alignas(64) std::atomic<uint64_t> packed_bounds_{0ULL};
    alignas(64) std::atomic<bool>     active_{false};
    std::atomic<bool>                 ready_{false};
    std::atomic<uint32_t>             n_{0u};
    std::atomic<uintptr_t>            capture_token_{0u};
    uint32_t                          p_cores_{0u};
    uint32_t                          e_cores_{0u};
    uint32_t                          e_speed_q8_{0u};
    DispatchMode                      dispatch_mode_{DispatchMode::DynamicDualEnd};
    DispatchMode                      active_mode_{DispatchMode::DynamicDualEnd};
    uint32_t                          static_worker_count_{0u};
    uint16_t                          perm_[kMaxItems]{};
    uintptr_t                         slot_keys_[kMaxItems]{};
    uint32_t                          slot_est_cost_[kMaxItems]{};
    uint32_t                          slot_est_mad_[kMaxItems]{};
    uint64_t                          prefix_cost_[kMaxItems + 1u]{};
    uint64_t                          prefix_mad_[kMaxItems + 1u]{};
    uint16_t                          static_order_[kMaxItems]{};
    uint64_t                          static_prefix_cost_[kMaxItems + 1u]{};
    uint8_t                           best_assign_[kMaxItems]{};
    uint8_t                           trial_assign_[kMaxItems]{};
    SortItem                          tmp_[kMaxItems]{};
    alignas(64) SlotMetrics           slot_metrics_[kMaxItems]{};
    WorkerSlice                       slices_[kMaxStaticWorkers]{};
    EwmaCostTable<kEwmaCap>           ewma_{};
};

} // namespace ckit::sched
