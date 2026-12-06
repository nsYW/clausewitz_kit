#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include "frame_governor_core.h"
#include <cstring>

namespace ckit::frame {

uint64_t GovernorCore::DoubleToBits(double d) noexcept {
    uint64_t u = 0;
    std::memcpy(&u, &d, sizeof(u));
    return u;
}

double GovernorCore::BitsToDouble(uint64_t u) noexcept {
    double d = 0.0;
    std::memcpy(&d, &u, sizeof(d));
    return d;
}

void GovernorCore::Init(const GovernorPolicy& policy) {
    policy_ = policy;
    if (!(policy_.fg_speed5_render_ms > 0.0)) {
        policy_.fg_speed5_render_ms = 66.0;
    } else if (policy_.fg_speed5_render_ms < 33.0) {
        policy_.fg_speed5_render_ms = 33.0;
    } else if (policy_.fg_speed5_render_ms > 125.0) {
        policy_.fg_speed5_render_ms = 125.0;
    }
    if (!(policy_.bg_render_interval_ms > 0.0)) {
        policy_.bg_render_interval_ms = 350.0;
    }
    if (!(policy_.speed5_yield_ms > 0.0)) {
        policy_.speed5_yield_ms = 25.0;
    }

    LARGE_INTEGER freq{};
    QueryPerformanceFrequency(&freq);
    qpc_to_ms_ = (freq.QuadPart > 0) ? (1000.0 / static_cast<double>(freq.QuadPart)) : 0.0;
    cur_pid_   = GetCurrentProcessId();

    last_sim_active_ms_bits_.store(0u, std::memory_order_relaxed);
    last_render_ms_bits_.store(0u, std::memory_order_relaxed);
    last_bg_yield_ms_bits_.store(0u, std::memory_order_relaxed);
    last_peek_ms_bits_.store(0u, std::memory_order_relaxed);
    app_minimized_.store(false, std::memory_order_relaxed);
    app_unfocused_.store(false, std::memory_order_relaxed);
    last_ui_input_tick_ms_.store(0ULL, std::memory_order_relaxed);
    last_camera_input_us_.store(kNoCameraInputUs, std::memory_order_relaxed);
    pacing_camera_events_.store(0u, std::memory_order_relaxed);
    pacing_interactive_frames_.store(0u, std::memory_order_relaxed);
    pacing_throttled_frames_.store(0u, std::memory_order_relaxed);
}

double GovernorCore::NowMs() const noexcept {
    LARGE_INTEGER li{};
    QueryPerformanceCounter(&li);
    return static_cast<double>(li.QuadPart) * qpc_to_ms_;
}

void GovernorCore::NotifySimActive() noexcept {
    if (qpc_to_ms_ > 0.0) {
        last_sim_active_ms_bits_.store(DoubleToBits(NowMs()), std::memory_order_relaxed);
    }
}

void GovernorCore::NotifySimActiveAt(double now_ms) noexcept {
    last_sim_active_ms_bits_.store(DoubleToBits(now_ms), std::memory_order_relaxed);
}

void GovernorCore::NotifyRenderCompleted() noexcept {
    if (qpc_to_ms_ > 0.0) {
        last_render_ms_bits_.store(DoubleToBits(NowMs()), std::memory_order_relaxed);
    }
}

void GovernorCore::NotifyRenderCompletedAt(double now_ms) noexcept {
    last_render_ms_bits_.store(DoubleToBits(now_ms), std::memory_order_relaxed);
}

void GovernorCore::ResetRenderThrottle() noexcept {
    last_render_ms_bits_.store(0u, std::memory_order_relaxed);
    last_bg_yield_ms_bits_.store(0u, std::memory_order_relaxed);
}

void GovernorCore::NotifyUiInput() noexcept {
    const uint64_t now = GetTickCount64();
    last_ui_input_tick_ms_.store(now ? now : 1ULL, std::memory_order_release);
}

bool GovernorCore::HasRecentUiInput(uint64_t window_ms) const noexcept {
    if (window_ms == 0ULL) return false;
    const uint64_t last = last_ui_input_tick_ms_.load(std::memory_order_acquire);
    if (last == 0ULL) return false;
    const uint64_t now = GetTickCount64();
    return (now >= last) && ((now - last) < window_ms);
}

bool GovernorCore::IsSimRecentlyActive(double now_ms, double window_ms) const noexcept {
    const double last_sim = BitsToDouble(last_sim_active_ms_bits_.load(std::memory_order_relaxed));
    const double dt = now_ms - last_sim;
    return (last_sim > 0.0) && (dt >= 0.0) && (dt < window_ms);
}

bool GovernorCore::HasPendingUserInputMessage() const noexcept {
    return (HIWORD(GetQueueStatus(QS_KEY | QS_MOUSE)) & (QS_KEY | QS_MOUSE)) != 0;
}

uint32_t GovernorCore::GetInputIdleMs() const noexcept {
    LASTINPUTINFO lii{};
    lii.cbSize = sizeof(lii);
    if (!GetLastInputInfo(&lii)) return 0xFFFFFFFFu;
    const int32_t diff = static_cast<int32_t>(GetTickCount() - lii.dwTime);
    return (diff < 0) ? 0u : static_cast<uint32_t>(diff);
}

bool GovernorCore::IsProcessForeground(bool fallback_val) const noexcept {
    HWND fg = GetForegroundWindow();
    if (!fg) return fallback_val;
    DWORD fg_pid = 0;
    GetWindowThreadProcessId(fg, &fg_pid);
    return fg_pid == cur_pid_;
}

bool GovernorCore::IsUserIdle(double now_ms, uint32_t grace_ms, bool instant_queue_check) noexcept {
    if (GetInputIdleMs() < grace_ms) {
        return false;
    }
    if (instant_queue_check) {
        return !HasPendingUserInputMessage();
    }
    const double last_peek = BitsToDouble(last_peek_ms_bits_.load(std::memory_order_relaxed));
    const double dt = now_ms - last_peek;
    if (dt < 0.0 || dt >= 25.0) {
        last_peek_ms_bits_.store(DoubleToBits(now_ms), std::memory_order_relaxed);
        if (HasPendingUserInputMessage()) {
            return false;
        }
    }
    return true;
}

WindowStateTransition GovernorCore::UpdateWindowState(bool minimized) noexcept {
    WindowStateTransition tr{};
    tr.minimized = minimized;
    const bool prev_min = app_minimized_.exchange(minimized, std::memory_order_relaxed);
    const bool bg_unfocused = !IsProcessForeground(!app_unfocused_.load(std::memory_order_relaxed));
    const bool prev_unf = app_unfocused_.exchange(bg_unfocused, std::memory_order_relaxed);
    tr.unfocused = bg_unfocused;
    tr.became_active_fg = (prev_min && !minimized) || (prev_unf && !bg_unfocused);
    if (tr.became_active_fg) {
        ResetRenderThrottle();
    }
    return tr;
}

bool GovernorCore::ShouldSkipBackgroundYield(double now_ms, bool force_flag) noexcept {
    if (!policy_.unthrottle_background || force_flag || !IsBackground()) {
        return false;
    }
    const double last_r  = BitsToDouble(last_render_ms_bits_.load(std::memory_order_relaxed));
    const double last_by = BitsToDouble(last_bg_yield_ms_bits_.load(std::memory_order_relaxed));
    const double last_bg = (last_by > last_r) ? last_by : last_r;
    const double dt = now_ms - last_bg;
    if (last_bg > 0.0 && dt >= 0.0 && dt < policy_.bg_render_interval_ms) {
        return true;
    }
    if (IsProcessForeground(false)) {
        app_minimized_.store(false, std::memory_order_relaxed);
        app_unfocused_.store(false, std::memory_order_relaxed);
        ResetRenderThrottle();
    } else {
        last_bg_yield_ms_bits_.store(DoubleToBits(now_ms), std::memory_order_relaxed);
    }
    return false;
}

bool GovernorCore::ShouldSkipSpeed5Yield(double now_ms, bool force_flag, bool& out_nudge_render_clock) noexcept {
    out_nudge_render_clock = false;
    if (!policy_.speed5_governor && !policy_.fg_speed5_decouple) {
        return false;
    }
    const uint32_t grace_ms = policy_.fg_speed5_decouple ? policy_.fg_idle_grace_ms : policy_.idle_input_grace_ms;
    const bool idle = IsUserIdle(now_ms, grace_ms, policy_.fg_speed5_decouple);
    const double idle_ms = policy_.fg_speed5_decouple ? policy_.fg_speed5_render_ms : policy_.speed5_yield_ms;
    const double target_ms = idle ? idle_ms : 16.0;
    const double last_r = BitsToDouble(last_render_ms_bits_.load(std::memory_order_relaxed));

    if (last_r > 0.0) {
        const double dt = now_ms - last_r;
        if (dt >= 0.0 && dt < target_ms && !force_flag) {
            return true;
        }
        if ((dt < 0.0 || dt >= target_ms) && target_ms < 50.0) {
            out_nudge_render_clock = true;
        }
    }
    return false;
}

bool GovernorCore::ShouldSkipForegroundVisualsPure(double now_ms, uint32_t idle_ms, bool pending_input) const noexcept {
    if (!policy_.fg_speed5_decouple || pending_input) return false;
    if (idle_ms < policy_.fg_idle_grace_ms) return false;
    const double last_r = BitsToDouble(last_render_ms_bits_.load(std::memory_order_relaxed));
    const double dt = now_ms - last_r;
    if (last_r <= 0.0 || dt < 0.0 || dt >= policy_.fg_speed5_render_ms) {
        return false;
    }
    return true;
}

bool GovernorCore::ShouldSkipForegroundVisuals(double now_ms) const noexcept {
    return ShouldSkipForegroundVisualsPure(now_ms, GetInputIdleMs(), HasPendingUserInputMessage());
}

void GovernorCore::notify_camera_input(uint64_t now_us) noexcept {
    const uint64_t stamped = (now_us == kNoCameraInputUs) ? (kNoCameraInputUs - 1ULL) : now_us;
    uint64_t cur = last_camera_input_us_.load(std::memory_order_acquire);
    while (cur == kNoCameraInputUs || stamped > cur) {
        if (last_camera_input_us_.compare_exchange_weak(
                cur, stamped, std::memory_order_acq_rel, std::memory_order_acquire)) {
            break;
        }
    }
    pacing_camera_events_.fetch_add(1u, std::memory_order_relaxed);
}

bool GovernorCore::is_camera_interactive(uint64_t now_us, uint64_t hold_window_us) const noexcept {
    if (hold_window_us == 0ULL) {
        return false;
    }
    const uint64_t last = last_camera_input_us_.load(std::memory_order_acquire);
    if (last == kNoCameraInputUs) {
        return false;
    }
    return (now_us >= last) && ((now_us - last) < hold_window_us);
}

uint32_t GovernorCore::recommended_present_interval_ms(
    uint64_t now_us,
    uint32_t idle_interval_ms,
    uint32_t interactive_interval_ms,
    uint64_t hold_window_us) const noexcept {
    if (is_camera_interactive(now_us, hold_window_us)) {
        pacing_interactive_frames_.fetch_add(1u, std::memory_order_relaxed);
        return (interactive_interval_ms < idle_interval_ms)
            ? interactive_interval_ms
            : idle_interval_ms;
    }
    pacing_throttled_frames_.fetch_add(1u, std::memory_order_relaxed);
    return idle_interval_ms;
}

PacingTelemetry GovernorCore::pacing_telemetry() const noexcept {
    PacingTelemetry t{};
    t.camera_events      = pacing_camera_events_.load(std::memory_order_relaxed);
    t.interactive_frames = pacing_interactive_frames_.load(std::memory_order_relaxed);
    t.throttled_frames   = pacing_throttled_frames_.load(std::memory_order_relaxed);
    return t;
}

void GovernorCore::reset_pacing_telemetry() noexcept {
    pacing_camera_events_.store(0u, std::memory_order_relaxed);
    pacing_interactive_frames_.store(0u, std::memory_order_relaxed);
    pacing_throttled_frames_.store(0u, std::memory_order_relaxed);
}

}
