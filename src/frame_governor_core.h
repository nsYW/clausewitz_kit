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

    // Optional closed-loop IMC-PI + P^2 p95 telemetry feeders (defaults to caller policy when unused).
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

    // Lightweight 40-byte Jain-Chlamtac 5-marker P^2 streaming p95 quantile estimator (align <= 4).
    struct P2Quantile95 {
        float    q[5]{};
        uint32_t n[5]{};

        void Reset() noexcept {
            for (uint32_t i = 0u; i < 5u; ++i) {
                q[i] = 0.0f;
                n[i] = 0u;
            }
        }
        void Observe(float x) noexcept;
        [[nodiscard]] uint64_t EstimateUs() const noexcept;
    };
    static_assert(sizeof(P2Quantile95) == 40u, "P2Quantile95 must remain compact 40 bytes");
    static_assert(alignof(P2Quantile95) <= 8u, "P2Quantile95 must not require >8B alignment");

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

    // Tail-appended IMC-PI + P^2 p95 state (all <= 8B aligned).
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
    P2Quantile95                  p2_render_p95_{};
};

using FrameGovernorCore = GovernorCore;

}
