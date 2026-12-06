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

    // Input-First Pacing (FrameGovernor v2): keeps camera pan/zoom/scroll/drag
    // responsive without moving CSession::Update off the main thread (100% SP + MP safe).
    void notify_camera_input(uint64_t now_us) noexcept;
    [[nodiscard]] bool is_camera_interactive(uint64_t now_us, uint64_t hold_window_us = 250000ULL) const noexcept;
    [[nodiscard]] uint32_t recommended_present_interval_ms(
        uint64_t now_us,
        uint32_t idle_interval_ms,
        uint32_t interactive_interval_ms = 16u,
        uint64_t hold_window_us = 250000ULL) const noexcept;
    [[nodiscard]] PacingTelemetry pacing_telemetry() const noexcept;
    void reset_pacing_telemetry() noexcept;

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
};

}
