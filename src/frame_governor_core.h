#pragma once
#include <atomic>
#include <cstdint>

namespace ckit::frame {

struct GovernorPolicy {
    bool     unthrottle_background = true;
    bool     speed5_governor       = true;
    bool     fg_speed5_decouple    = true;
    double   speed5_yield_ms       = 25.0;
    double   fg_speed5_render_ms   = 66.0;
    double   bg_render_interval_ms = 350.0;
    uint32_t idle_input_grace_ms   = 250u;
    uint32_t fg_idle_grace_ms      = 300u;
};

struct WindowStateTransition {
    bool minimized          = false;
    bool unfocused          = false;
    bool became_active_fg   = false;
};

struct PacingTelemetry {
    uint64_t camera_events      = 0u;
    uint64_t interactive_frames = 0u;
    uint64_t throttled_frames   = 0u;
};

struct TickCadenceConfig {
    double ema_alpha               = 0.25;   // 75/25 EMA smoothing (HOI4 & Stellaris)
    double max_valid_period_ms     = 5000.0; // Ignore pause / menu gaps >= this
    double fast_period_threshold_ms = 450.0; // Period threshold for Speed-5 detection (HOI4: ~170ms, Stellaris: 450ms)
    double cpu_bound_work_ms       = 35.0;   // Late-game CPU-bound tick work threshold
    double cpu_bound_gap_ratio     = 2.5;    // Max inter-tick sleep gap ratio vs work_ms
    double cpu_bound_gap_bias_ms   = 80.0;   // Additive bias for CPU-bound gap check
    double heavy_tick_work_ms      = 80.0;   // Protect Speed-5 state across heavy late-game ticks
    int    fast_streak_activate    = 2;      // Consecutive fast ticks required to enter Speed-5
    int    slow_streak_deactivate  = 3;      // Consecutive slow light ticks required to exit Speed-5
    bool   use_ema_for_fast_check  = false;  // true: compare ema_period < threshold (HOI4); false: instant period (Stellaris)
};

// Lightweight header-only tick cadence & Speed-5 detector (matches HOI4 & Stellaris governors).
class TickCadenceTracker {
public:
    TickCadenceTracker() noexcept = default;
    explicit TickCadenceTracker(const TickCadenceConfig& cfg) noexcept : cfg_(cfg) {}

    void Configure(const TickCadenceConfig& cfg) noexcept {
        cfg_ = cfg;
        if (!(cfg_.ema_alpha > 0.0 && cfg_.ema_alpha <= 1.0)) cfg_.ema_alpha = 0.25;
        if (cfg_.fast_streak_activate < 1) cfg_.fast_streak_activate = 1;
        if (cfg_.slow_streak_deactivate < 1) cfg_.slow_streak_deactivate = 1;
    }

    void Reset(double init_period_ms = 300.0, double init_work_ms = 10.0) noexcept {
        speed5_active_.store(false, std::memory_order_relaxed);
        prev_start_ms_ = 0.0;
        prev_end_ms_   = 0.0;
        prev_work_ms_  = 0.0;
        ema_period_ms_ = init_period_ms;
        ema_work_ms_   = init_work_ms;
        fast_streak_   = 0;
        slow_streak_   = 0;
        tick_count_    = 0u;
    }

    // Records a completed simulation tick [start_ms, end_ms] and returns whether Speed-5 is active.
    bool OnTick(double start_ms, double end_ms) noexcept {
        ++tick_count_;
        const double work_ms = (end_ms > start_ms) ? (end_ms - start_ms) : 0.0;
        const double a = cfg_.ema_alpha;
        ema_work_ms_ = ema_work_ms_ * (1.0 - a) + work_ms * a;

        if (prev_start_ms_ > 0.0 && start_ms > prev_start_ms_) {
            const double period = start_ms - prev_start_ms_;
            const double gap    = (prev_end_ms_ > 0.0 && start_ms > prev_end_ms_)
                                  ? (start_ms - prev_end_ms_) : 0.0;
            if (period > 0.0 && period < cfg_.max_valid_period_ms) {
                ema_period_ms_ = ema_period_ms_ * (1.0 - a) + period * a;
                const double metric = cfg_.use_ema_for_fast_check ? ema_period_ms_ : period;
                const bool is_fast =
                    (metric <= cfg_.fast_period_threshold_ms) ||
                    (work_ms >= cfg_.cpu_bound_work_ms &&
                     gap <= (work_ms * cfg_.cpu_bound_gap_ratio + cfg_.cpu_bound_gap_bias_ms));
                if (is_fast) {
                    slow_streak_ = 0;
                    if (fast_streak_ < 64) ++fast_streak_;
                    if (fast_streak_ >= cfg_.fast_streak_activate) {
                        speed5_active_.store(true, std::memory_order_relaxed);
                    }
                } else {
                    const bool heavy_tick = (cfg_.heavy_tick_work_ms > 0.0) &&
                        ((work_ms > cfg_.heavy_tick_work_ms) || (prev_work_ms_ > cfg_.heavy_tick_work_ms));
                    if (!heavy_tick) {
                        fast_streak_ = 0;
                        if (slow_streak_ < 64) ++slow_streak_;
                        if (slow_streak_ >= cfg_.slow_streak_deactivate) {
                            speed5_active_.store(false, std::memory_order_relaxed);
                        }
                    }
                }
            }
        }

        prev_start_ms_ = start_ms;
        prev_end_ms_   = end_ms;
        prev_work_ms_  = work_ms;
        return speed5_active_.load(std::memory_order_relaxed);
    }

    [[nodiscard]] bool IsSpeed5Active() const noexcept {
        return speed5_active_.load(std::memory_order_relaxed);
    }
    [[nodiscard]] double   EmaPeriodMs() const noexcept { return ema_period_ms_; }
    [[nodiscard]] double   EmaWorkMs() const noexcept   { return ema_work_ms_; }
    [[nodiscard]] int      FastStreak() const noexcept  { return fast_streak_; }
    [[nodiscard]] int      SlowStreak() const noexcept  { return slow_streak_; }
    [[nodiscard]] uint64_t TickCount() const noexcept   { return tick_count_; }
    [[nodiscard]] const TickCadenceConfig& Config() const noexcept { return cfg_; }

private:
    TickCadenceConfig cfg_{};
    std::atomic<bool> speed5_active_{false};
    double            prev_start_ms_ = 0.0;
    double            prev_end_ms_   = 0.0;
    double            prev_work_ms_  = 0.0;
    double            ema_period_ms_ = 300.0;
    double            ema_work_ms_   = 10.0;
    int               fast_streak_   = 0;
    int               slow_streak_   = 0;
    uint64_t          tick_count_    = 0u;
};

struct HdrQuantile95Decaying {
    static constexpr uint32_t kMaxUs          = 250000u;
    static constexpr uint32_t kOverflowBin    = 240u;
    static constexpr uint32_t kBinCount       = 241u;
    static constexpr uint32_t kBinStorage     = 242u;
    static constexpr uint16_t kUnitWeight     = 16u;
    static constexpr uint32_t kDecayThreshold = 4096u;

    uint16_t bins[kBinStorage]{};
    uint32_t total_weight = 0u;
    uint32_t sample_count = 0u;
    uint16_t max_bin      = 0u;
    uint16_t pad          = 0u;

    void Reset() noexcept {
        for (uint32_t i = 0u; i < kBinStorage; ++i) {
            bins[i] = 0u;
        }
        total_weight = 0u;
        sample_count = 0u;
        max_bin      = 0u;
        pad          = 0u;
    }

    [[nodiscard]] static uint32_t MapBin(uint32_t x) noexcept;
    [[nodiscard]] static constexpr uint32_t BinMidpointUs(uint32_t b) noexcept {
        if (b < 32u) return b;
        const uint32_t clamped = (b > kOverflowBin) ? kOverflowBin : b;
        const uint32_t g = (clamped >> 4) - 1u;
        const uint32_t s = clamped & 15u;
        return ((16u + s) << g) + (1u << (g - 1u));
    }

    void ObserveUs(uint32_t val_us) noexcept;
    void Observe(double val_us) noexcept;
    [[nodiscard]] uint64_t EstimateUs() const noexcept;
    [[nodiscard]] double   EstimateP95Us() const noexcept;
};
static_assert(sizeof(HdrQuantile95Decaying) == 496u, "HdrQuantile95Decaying must be 496 bytes");
static_assert(alignof(HdrQuantile95Decaying) <= 8u, "HdrQuantile95Decaying must not require >8B alignment");

class GovernorCore {
public:
    void Init(const GovernorPolicy& policy);

    double NowMs() const noexcept;

    void NotifySimActive() noexcept;
    void NotifySimActiveAt(double now_ms) noexcept;
    void NotifyRenderCompleted() noexcept;
    void NotifyRenderCompletedAt(double now_ms) noexcept;
    void ResetRenderThrottle() noexcept;

    // Cross-thread UI input heartbeat for decoupled sim threads (avoids thread-local GetQueueStatus).
    void NotifyUiInput() noexcept;
    bool HasRecentUiInput(uint64_t window_ms) const noexcept;

    bool IsSimRecentlyActive(double now_ms, double window_ms = 2000.0) const noexcept;
    bool HasPendingUserInputMessage() const noexcept;
    uint32_t GetInputIdleMs() const noexcept;
    bool IsProcessForeground(bool fallback_val) const noexcept;

    // Cached foreground-window check (avoids calling GetForegroundWindow on every hot call).
    bool IsGameForegroundCached(double now_ms, double cache_ms = 100.0) noexcept;

    // Zero-hook user-interactivity check: HasPendingUserInputMessage() || GetInputIdleMs() < grace_ms,
    // automatically stamping NotifyCameraInput(now_ms) when interactive.
    bool IsUserInteractiveZeroHook(double now_ms,
                                   double grace_ms,
                                   bool require_foreground = true) noexcept;

    // Convenience millisecond wrapper over notify_camera_input(uint64_t now_us).
    void NotifyCameraInput(double now_ms) noexcept;

    bool IsUserIdle(double now_ms, uint32_t grace_ms, bool instant_queue_check) noexcept;

    WindowStateTransition UpdateWindowState(bool minimized) noexcept;
    bool IsMinimized() const noexcept { return app_minimized_.load(std::memory_order_relaxed); }
    bool IsUnfocused() const noexcept { return app_unfocused_.load(std::memory_order_relaxed); }
    bool IsBackground() const noexcept { return IsMinimized() || IsUnfocused(); }

    bool ShouldSkipBackgroundYield(double now_ms, bool force_flag) noexcept;

    bool ShouldSkipSpeed5Yield(double now_ms, bool force_flag, bool& out_nudge_render_clock) noexcept;

    // Evaluates whether foreground visuals (Render / HUD updates) are within the coalescing window.
    // Caller must verify game-specific invariants (Speed 5, unpaused, device ready, no modal/popup) first.
    bool ShouldSkipForegroundVisuals(double now_ms) const noexcept;

    bool ShouldSkipForegroundVisualsPure(double now_ms, uint32_t idle_ms, bool pending_input) const noexcept;

    const GovernorPolicy& Policy() const noexcept { return policy_; }

    // Input-first pacing: keeps camera pan/zoom responsive on main thread.
    void notify_camera_input(uint64_t now_us) noexcept;
    [[nodiscard]] bool is_camera_interactive(uint64_t now_us, uint64_t hold_window_us = 250000ULL) const noexcept;
    [[nodiscard]] uint32_t recommended_present_interval_ms(
        uint64_t now_us,
        uint32_t idle_interval_ms,
        uint32_t interactive_interval_ms = 16u,
        uint64_t hold_window_us = 250000ULL) const noexcept;
    [[nodiscard]] PacingTelemetry pacing_telemetry() const noexcept;
    void reset_pacing_telemetry() noexcept;

    // Optional closed-loop IMC-PI + HDR p95 telemetry feeders (defaults to caller policy when unused).
    void RecordFrameRenderUs(uint64_t render_us) noexcept;
    void RecordFrameRenderUs(uint64_t now_us, uint64_t render_us) noexcept;
    void RecordSimTickUs(uint64_t sim_us) noexcept;
    void SetControllerBounds(uint32_t min_ms,
                             uint32_t max_ms,
                             uint32_t target_duty_pct = 20u,
                             uint64_t hold_window_us = 250000ULL) noexcept;
    [[nodiscard]] uint64_t NowUs() const noexcept;
    [[nodiscard]] uint64_t SmoothedRenderUs() const noexcept;
    [[nodiscard]] uint64_t SmoothedSimUs() const noexcept;
    [[nodiscard]] uint64_t RenderP95Us() const noexcept;
    [[nodiscard]] uint64_t ImcTargetIntervalUs() const noexcept;
    // Flash-Hogan C^2 minimum-jerk quintic weight w(s) = 10*s^3 - 15*s^4 + 6*s^5 in Q16 [0..65536].
    [[nodiscard]] static uint32_t EvalMinJerkQ16(uint64_t dt_us, uint64_t ramp_dur_us) noexcept;
    [[nodiscard]] uint32_t ComputeAdaptiveIntervalMs(
        uint64_t now_us,
        uint32_t min_ms,
        uint32_t max_ms,
        uint32_t interactive_ms = 16u,
        uint64_t hold_window_us = 250000ULL,
        uint64_t ramp_tau_us = 500000ULL,
        uint32_t target_duty_pct = 20u) const noexcept;

private:
    static constexpr uint64_t kNoCameraInputUs = ~0ULL;

    static uint64_t DoubleToBits(double d) noexcept;
    static double   BitsToDouble(uint64_t u) noexcept;

    GovernorPolicy        policy_{};
    double                qpc_to_ms_ = 0.0;
    uint32_t              cur_pid_   = 0;
    std::atomic<uint64_t> last_sim_active_ms_bits_{0};
    std::atomic<uint64_t> last_render_ms_bits_{0};
    std::atomic<uint64_t> last_bg_yield_ms_bits_{0};
    std::atomic<uint64_t> last_peek_ms_bits_{0};
    std::atomic<bool>     app_minimized_{false};
    std::atomic<bool>     app_unfocused_{false};
    std::atomic<uint64_t> last_ui_input_tick_ms_{0};
    std::atomic<uint64_t> last_camera_input_us_{kNoCameraInputUs};
    std::atomic<uint64_t> pacing_camera_events_{0};
    mutable std::atomic<uint64_t> pacing_interactive_frames_{0};
    mutable std::atomic<uint64_t> pacing_throttled_frames_{0};
    std::atomic<uint64_t>         ewma_render_us_{0};
    std::atomic<uint64_t>         ewma_sim_us_{0};
    std::atomic<int32_t>          pi_integral_ms_{0};
    mutable std::atomic<uint32_t> last_applied_interval_ms_{0};

    // Tail-appended IMC-PI + HDR p95 state (all <= 8B aligned).
    int64_t                       qpc_freq_ = 0;
    std::atomic<uint64_t>         last_render_us_{~0ULL};
    std::atomic<uint64_t>         imc_output_us_{0};
    std::atomic<uint64_t>         p95_render_us_{0};
    mutable std::atomic<uint32_t> ctrl_min_ms_{16u};
    mutable std::atomic<uint32_t> ctrl_max_ms_{125u};
    mutable std::atomic<uint32_t> ctrl_duty_pct_{20u};
    mutable std::atomic<uint64_t> ctrl_hold_us_{250000ULL};
    std::atomic_flag              ctrl_lock_ = ATOMIC_FLAG_INIT;
    int64_t                       imc_ef_us_q16_  = 0;
    int64_t                       imc_int_us_q16_ = 0;
    bool                          imc_initialized_ = false;
    HdrQuantile95Decaying         hdr_render_p95_{};

    std::atomic<uint64_t>         fg_cache_packed_{0};
    std::atomic<uint64_t>         last_zero_hook_input_ms_bits_{0};
};

using FrameGovernorCore = GovernorCore;

}
