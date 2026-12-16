#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <immintrin.h>
#include "frame_governor_core.h"
#include <algorithm>
#include <cstring>

namespace ckit::frame {

namespace {
constexpr uint64_t kNoRenderTsUs = ~0ULL;
constexpr int64_t  kImcKiQ16     = 13107LL; // 0.20 * 65536 (exact pole at z = 0.80)
constexpr int64_t  kImcKpQ16     = 91750LL; // 1.40 * 65536 (cancels alpha_f = 7/8 filter pole)
} // namespace

void GovernorCore::P2Quantile95::Observe(float x) noexcept {
    if (!(x >= 0.0f)) return;
    if (n[4] < 5u) {
        const uint32_t cnt = n[4];
        q[cnt] = x;
        n[4]   = cnt + 1u;
        if (n[4] == 5u) {
            std::sort(q, q + 5);
            for (uint32_t i = 0u; i < 5u; ++i) {
                n[i] = i + 1u;
            }
        }
        return;
    }

    uint32_t k = 0u;
    if (x < q[0]) {
        q[0] = x;
        k = 0u;
    } else if (x < q[1]) {
        k = 0u;
    } else if (x < q[2]) {
        k = 1u;
    } else if (x < q[3]) {
        k = 2u;
    } else if (x <= q[4]) {
        k = 3u;
    } else {
        q[4] = x;
        k = 3u;
    }

    for (uint32_t i = k + 1u; i < 5u; ++i) {
        ++n[i];
    }

    if (n[4] >= 512u) {
        n[0] = 1u;
        for (uint32_t i = 1u; i < 5u; ++i) {
            uint32_t scaled = (n[i] + 1u) >> 1;
            if (scaled <= n[i - 1u]) scaled = n[i - 1u] + 1u;
            n[i] = scaled;
        }
        q[0] += 0.125f * (q[1] - q[0]);
        q[4] -= 0.125f * (q[4] - q[3]);
    }

    const double span = static_cast<double>(n[4] - 1u);
    const double np[5] = {
        1.0,
        1.0 + 0.475 * span,
        1.0 + 0.950 * span,
        1.0 + 0.975 * span,
        static_cast<double>(n[4])
    };

    for (uint32_t i = 1u; i <= 3u; ++i) {
        const double d = np[i] - static_cast<double>(n[i]);
        const bool step_up   = (d >= 1.0) && (n[i + 1u] - n[i] > 1u);
        const bool step_down = (d <= -1.0) && (n[i] - n[i - 1u] > 1u);
        if (!step_up && !step_down) continue;

        const double s = step_up ? 1.0 : -1.0;
        const double ni   = static_cast<double>(n[i]);
        const double nim1 = static_cast<double>(n[i - 1u]);
        const double nip1 = static_cast<double>(n[i + 1u]);
        const double qi   = static_cast<double>(q[i]);
        const double qim1 = static_cast<double>(q[i - 1u]);
        const double qip1 = static_cast<double>(q[i + 1u]);

        const double num1 = (ni - nim1 + s) * (qip1 - qi) / (nip1 - ni);
        const double num2 = (nip1 - ni - s) * (qi - qim1) / (ni - nim1);
        const double q_par = qi + (s / (nip1 - nim1)) * (num1 + num2);

        if (q_par > qim1 && q_par < qip1) {
            q[i] = static_cast<float>(q_par);
        } else {
            const double q_lin = step_up
                ? (qi + (qip1 - qi) / (nip1 - ni))
                : (qi - (qi - qim1) / (ni - nim1));
            q[i] = static_cast<float>(q_lin);
        }
        n[i] = step_up ? (n[i] + 1u) : (n[i] - 1u);
    }
}

uint64_t GovernorCore::P2Quantile95::EstimateUs() const noexcept {
    if (n[4] == 0u) return 0ULL;
    if (n[4] < 5u) {
        float mx = q[0];
        for (uint32_t i = 1u; i < n[4]; ++i) {
            if (q[i] > mx) mx = q[i];
        }
        return (mx > 0.0f) ? static_cast<uint64_t>(mx + 0.5f) : 0ULL;
    }
    return (q[2] > 0.0f) ? static_cast<uint64_t>(q[2] + 0.5f) : 0ULL;
}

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
    } else if (policy_.fg_speed5_render_ms < 4.0) {
        policy_.fg_speed5_render_ms = 4.0;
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
    qpc_freq_  = freq.QuadPart;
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
    ewma_render_us_.store(0ULL, std::memory_order_relaxed);
    ewma_sim_us_.store(0ULL, std::memory_order_relaxed);
    pi_integral_ms_.store(0, std::memory_order_relaxed);
    last_applied_interval_ms_.store(0u, std::memory_order_relaxed);
    last_render_us_.store(kNoRenderTsUs, std::memory_order_relaxed);
    imc_output_us_.store(0ULL, std::memory_order_relaxed);
    p95_render_us_.store(0ULL, std::memory_order_relaxed);
    ctrl_min_ms_.store(16u, std::memory_order_relaxed);
    ctrl_max_ms_.store(static_cast<uint32_t>(policy_.fg_speed5_render_ms + 0.5), std::memory_order_relaxed);
    ctrl_duty_pct_.store(20u, std::memory_order_relaxed);
    ctrl_hold_us_.store(250000ULL, std::memory_order_relaxed);
    while (ctrl_lock_.test_and_set(std::memory_order_acquire)) _mm_pause();
    imc_ef_us_q16_   = 0;
    imc_int_us_q16_  = 0;
    imc_initialized_ = false;
    p2_render_p95_.Reset();
    ctrl_lock_.clear(std::memory_order_release);
    fg_cache_packed_.store(0ULL, std::memory_order_relaxed);
    last_zero_hook_input_ms_bits_.store(0u, std::memory_order_relaxed);
}

double GovernorCore::NowMs() const noexcept {
    LARGE_INTEGER li{};
    QueryPerformanceCounter(&li);
    double to_ms = qpc_to_ms_;
    if (!(to_ms > 0.0)) {
        int64_t freq = qpc_freq_;
        if (freq <= 0) {
            LARGE_INTEGER f{};
            QueryPerformanceFrequency(&f);
            freq = f.QuadPart;
        }
        if (freq <= 0) return 0.0;
        to_ms = 1000.0 / static_cast<double>(freq);
    }
    return static_cast<double>(li.QuadPart) * to_ms;
}

uint64_t GovernorCore::NowUs() const noexcept {
    LARGE_INTEGER li{};
    QueryPerformanceCounter(&li);
    int64_t freq = qpc_freq_;
    if (freq <= 0) {
        LARGE_INTEGER f{};
        QueryPerformanceFrequency(&f);
        freq = f.QuadPart;
    }
    if (freq <= 0 || li.QuadPart <= 0) return 0ULL;
    const uint64_t ticks = static_cast<uint64_t>(li.QuadPart);
    const uint64_t fq    = static_cast<uint64_t>(freq);
    return (ticks / fq) * 1000000ULL + ((ticks % fq) * 1000000ULL) / fq;
}

void GovernorCore::NotifySimActive() noexcept {
    const double now = NowMs();
    if (now > 0.0) {
        last_sim_active_ms_bits_.store(DoubleToBits(now), std::memory_order_relaxed);
    }
}

void GovernorCore::NotifySimActiveAt(double now_ms) noexcept {
    last_sim_active_ms_bits_.store(DoubleToBits(now_ms), std::memory_order_relaxed);
}

void GovernorCore::NotifyRenderCompleted() noexcept {
    const double now = NowMs();
    if (now > 0.0) {
        last_render_ms_bits_.store(DoubleToBits(now), std::memory_order_relaxed);
    }
}

void GovernorCore::NotifyRenderCompletedAt(double now_ms) noexcept {
    last_render_ms_bits_.store(DoubleToBits(now_ms), std::memory_order_relaxed);
}

void GovernorCore::ResetRenderThrottle() noexcept {
    last_render_ms_bits_.store(0u, std::memory_order_relaxed);
    last_bg_yield_ms_bits_.store(0u, std::memory_order_relaxed);
    last_applied_interval_ms_.store(0u, std::memory_order_relaxed);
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
    return static_cast<uint32_t>(GetTickCount()) - static_cast<uint32_t>(lii.dwTime);
}

bool GovernorCore::IsProcessForeground(bool fallback_val) const noexcept {
    HWND fg = GetForegroundWindow();
    if (!fg) return fallback_val;
    DWORD fg_pid = 0;
    GetWindowThreadProcessId(fg, &fg_pid);
    const uint32_t self_pid = (cur_pid_ != 0u) ? cur_pid_ : static_cast<uint32_t>(GetCurrentProcessId());
    return fg_pid == self_pid;
}

bool GovernorCore::IsGameForegroundCached(double now_ms, double cache_ms) noexcept {
    const uint64_t cur_ms = (now_ms > 0.0) ? static_cast<uint64_t>(now_ms) : 0ULL;
    if (cache_ms > 0.0) {
        const uint64_t packed = fg_cache_packed_.load(std::memory_order_acquire);
        if (packed != 0ULL) {
            const uint64_t cached_ms = (packed >> 1u) - 1ULL;
            if (cur_ms >= cached_ms && static_cast<double>(cur_ms - cached_ms) < cache_ms) {
                return (packed & 1ULL) != 0ULL;
            }
        }
    }
    const bool is_fg = IsProcessForeground(false);
    const uint64_t stored_ms = (cur_ms < 0x7FFFFFFFFFFFFFFEULL) ? (cur_ms + 1ULL) : 0x7FFFFFFFFFFFFFFFULL;
    const uint64_t packed = (stored_ms << 1u) | (is_fg ? 1ULL : 0ULL);
    fg_cache_packed_.store(packed, std::memory_order_release);
    return is_fg;
}

void GovernorCore::NotifyCameraInput(double now_ms) noexcept {
    const uint64_t now_us = (now_ms > 0.0)
        ? static_cast<uint64_t>(now_ms * 1000.0)
        : NowUs();
    notify_camera_input(now_us);
}

bool GovernorCore::IsUserInteractiveZeroHook(double now_ms,
                                             double grace_ms,
                                             bool require_foreground) noexcept {
    if (require_foreground && !IsGameForegroundCached(now_ms)) {
        return false;
    }
    const uint32_t grace_u32 = (grace_ms > 0.0)
        ? ((grace_ms >= 4294967295.0) ? 0xFFFFFFFFu : static_cast<uint32_t>(grace_ms))
        : 0u;
    if (HasPendingUserInputMessage() || (grace_u32 > 0u && GetInputIdleMs() < grace_u32)) {
        last_zero_hook_input_ms_bits_.store(DoubleToBits(now_ms), std::memory_order_relaxed);
        NotifyCameraInput(now_ms);
        return true;
    }
    const double last_in = BitsToDouble(last_zero_hook_input_ms_bits_.load(std::memory_order_relaxed));
    return (last_in > 0.0) && (grace_ms > 0.0) && (now_ms >= last_in) && ((now_ms - last_in) < grace_ms);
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

uint32_t GovernorCore::EvalMinJerkQ16(uint64_t dt_us, uint64_t ramp_dur_us) noexcept {
    if (ramp_dur_us == 0ULL || dt_us >= ramp_dur_us) {
        return 65536u;
    }
    if (dt_us == 0ULL) {
        return 0u;
    }
    // Flash-Hogan C^2 minimum-jerk quintic: w(s) = s^3 * (10 - 15*s + 6*s^2) in Q16.
    uint64_t s_q16 = 0ULL;
    if (dt_us < (1ULL << 48)) {
        s_q16 = (dt_us << 16) / ramp_dur_us;
    } else {
        s_q16 = static_cast<uint64_t>((static_cast<double>(dt_us) / static_cast<double>(ramp_dur_us)) * 65536.0);
    }
    if (s_q16 >= 65536ULL) return 65536u;

    const uint64_t s2   = (s_q16 * s_q16 + 32768ULL) >> 16;
    const uint64_t s3   = (s2 * s_q16 + 32768ULL) >> 16;
    const int64_t  t1   = 15LL * static_cast<int64_t>(s_q16);
    const int64_t  t2   = 6LL  * static_cast<int64_t>(s2);
    const int64_t  poly = 655360LL - t1 + t2;
    const int64_t  w    = (static_cast<int64_t>(s3) * poly + 32768LL) >> 16;
    if (w <= 0LL) return 0u;
    if (w >= 65536LL) return 65536u;
    return static_cast<uint32_t>(w);
}

void GovernorCore::SetControllerBounds(uint32_t min_ms,
                                       uint32_t max_ms,
                                       uint32_t target_duty_pct,
                                       uint64_t hold_window_us) noexcept {
    if (max_ms < min_ms) max_ms = min_ms;
    const uint32_t duty = (target_duty_pct >= 5u && target_duty_pct <= 80u) ? target_duty_pct : 20u;
    ctrl_min_ms_.store(min_ms, std::memory_order_relaxed);
    ctrl_max_ms_.store(max_ms, std::memory_order_relaxed);
    ctrl_duty_pct_.store(duty, std::memory_order_relaxed);
    ctrl_hold_us_.store(hold_window_us, std::memory_order_relaxed);
}

void GovernorCore::RecordFrameRenderUs(uint64_t render_us) noexcept {
    RecordFrameRenderUs(NowUs(), render_us);
}

void GovernorCore::RecordFrameRenderUs(uint64_t now_us, uint64_t render_us) noexcept {
    if (render_us == 0ULL) return;
    // Clamp extreme single-frame stall spikes (e.g. shader compile / alt-tab) at 250ms.
    const uint64_t sample = (render_us > 250000ULL) ? 250000ULL : render_us;

    uint64_t prev = ewma_render_us_.load(std::memory_order_relaxed);
    for (;;) {
        const uint64_t next = (prev == 0ULL) ? sample : ((prev * 7ULL + sample) >> 3);
        if (ewma_render_us_.compare_exchange_weak(prev, next,
                                                  std::memory_order_relaxed,
                                                  std::memory_order_relaxed)) {
            break;
        }
    }

    const uint64_t stamped_ts = (now_us == kNoRenderTsUs) ? (kNoRenderTsUs - 1ULL) : now_us;
    const uint64_t prev_ts    = last_render_us_.exchange(stamped_ts, std::memory_order_acq_rel);

    while (ctrl_lock_.test_and_set(std::memory_order_acquire)) {
        _mm_pause();
    }

    p2_render_p95_.Observe(static_cast<float>(sample));
    const uint64_t p95_est = p2_render_p95_.EstimateUs();
    p95_render_us_.store(p95_est, std::memory_order_relaxed);

    // Feedback-linearized IMC-PI (alpha_f=7/8, K_i=0.20, K_p=1.40, K_aw=0.5).
    const uint32_t duty_pct = ctrl_duty_pct_.load(std::memory_order_relaxed);
    const uint32_t eff_duty = (duty_pct >= 5u && duty_pct <= 80u) ? duty_pct : 20u;
    const uint32_t min_ms   = ctrl_min_ms_.load(std::memory_order_relaxed);
    const uint32_t max_ms   = std::max<uint32_t>(min_ms, ctrl_max_ms_.load(std::memory_order_relaxed));
    const uint64_t hold_us  = ctrl_hold_us_.load(std::memory_order_relaxed);

    if (prev_ts != kNoRenderTsUs && stamped_ts > prev_ts) {
        const uint64_t raw_dt = stamped_ts - prev_ts;
        // Ignore long pause / alt-tab gaps > 2s and freeze integrator while camera is interactive.
        if (raw_dt <= 2000000ULL && !is_camera_interactive(stamped_ts, hold_us)) {
            if (!imc_initialized_) {
                imc_int_us_q16_  = static_cast<int64_t>(raw_dt) << 16;
                imc_ef_us_q16_   = 0LL;
                imc_initialized_ = true;
            }
            const int64_t desired_us = static_cast<int64_t>((sample * 100ULL) / static_cast<uint64_t>(eff_duty));
            const int64_t e_us       = desired_us - static_cast<int64_t>(raw_dt);
            const int64_t e_q16      = e_us << 16;

            imc_ef_us_q16_ = (imc_ef_us_q16_ * 7LL + e_q16) / 8LL;

            const int64_t i_delta = (kImcKiQ16 * imc_ef_us_q16_) / 65536LL;
            const int64_t p_term  = (kImcKpQ16 * imc_ef_us_q16_) / 65536LL;
            imc_int_us_q16_ += i_delta;

            const int64_t u_raw_q16 = imc_int_us_q16_ + p_term;
            const int64_t min_q16   = (static_cast<int64_t>(min_ms) * 1000LL) << 16;
            const int64_t max_q16   = (static_cast<int64_t>(max_ms) * 1000LL) << 16;

            int64_t u_sat_q16 = u_raw_q16;
            if (u_sat_q16 < min_q16) u_sat_q16 = min_q16;
            if (u_sat_q16 > max_q16) u_sat_q16 = max_q16;

            if (u_sat_q16 != u_raw_q16) {
                imc_int_us_q16_ += (u_sat_q16 - u_raw_q16) / 2LL;
            }

            const int64_t out_us = (u_sat_q16 + 32768LL) / 65536LL;
            imc_output_us_.store((out_us > 0LL) ? static_cast<uint64_t>(out_us) : 0ULL,
                                 std::memory_order_relaxed);
            const int64_t int_ms = imc_int_us_q16_ / (65536LL * 1000LL);
            pi_integral_ms_.store(static_cast<int32_t>(std::clamp<int64_t>(int_ms, -1000LL, 1000LL)),
                                  std::memory_order_relaxed);
        }
    }

    ctrl_lock_.clear(std::memory_order_release);
}

void GovernorCore::RecordSimTickUs(uint64_t sim_us) noexcept {
    if (sim_us == 0ULL) return;
    const uint64_t sample = (sim_us > 1000000ULL) ? 1000000ULL : sim_us;
    uint64_t prev = ewma_sim_us_.load(std::memory_order_relaxed);
    for (;;) {
        const uint64_t next = (prev == 0ULL) ? sample : ((prev * 7ULL + sample) >> 3);
        if (ewma_sim_us_.compare_exchange_weak(prev, next,
                                               std::memory_order_relaxed,
                                               std::memory_order_relaxed)) {
            break;
        }
    }
}

uint64_t GovernorCore::SmoothedRenderUs() const noexcept {
    return ewma_render_us_.load(std::memory_order_relaxed);
}

uint64_t GovernorCore::SmoothedSimUs() const noexcept {
    return ewma_sim_us_.load(std::memory_order_relaxed);
}

uint64_t GovernorCore::RenderP95Us() const noexcept {
    return p95_render_us_.load(std::memory_order_relaxed);
}

uint64_t GovernorCore::ImcTargetIntervalUs() const noexcept {
    return imc_output_us_.load(std::memory_order_relaxed);
}

uint32_t GovernorCore::ComputeAdaptiveIntervalMs(
    uint64_t now_us,
    uint32_t min_ms,
    uint32_t max_ms,
    uint32_t interactive_ms,
    uint64_t hold_window_us,
    uint64_t ramp_tau_us,
    uint32_t target_duty_pct) const noexcept {
    if (max_ms < min_ms) max_ms = min_ms;
    const uint32_t duty_pct = (target_duty_pct >= 5u && target_duty_pct <= 80u) ? target_duty_pct : 20u;

    const uint32_t prev_duty = ctrl_duty_pct_.exchange(duty_pct, std::memory_order_relaxed);
    ctrl_min_ms_.store(min_ms, std::memory_order_relaxed);
    ctrl_max_ms_.store(max_ms, std::memory_order_relaxed);
    ctrl_hold_us_.store(hold_window_us, std::memory_order_relaxed);

    const uint64_t p95_us      = p95_render_us_.load(std::memory_order_relaxed);
    const uint32_t p95_ceil_ms = (p95_us > 0ULL) ? static_cast<uint32_t>((p95_us + 999ULL) / 1000ULL) : 0u;
    const uint32_t chance_int  = (p95_ceil_ms > interactive_ms) ? p95_ceil_ms : interactive_ms;
    const uint32_t eff_interactive = (chance_int < max_ms) ? chance_int : max_ms;

    if (is_camera_interactive(now_us, hold_window_us)) {
        last_applied_interval_ms_.store(eff_interactive, std::memory_order_relaxed);
        return eff_interactive;
    }

    const uint64_t imc_us = imc_output_us_.load(std::memory_order_relaxed);
    const uint64_t r_us   = ewma_render_us_.load(std::memory_order_relaxed);

    uint32_t i_star = max_ms;
    if (imc_us > 0ULL && prev_duty == duty_pct) {
        const uint64_t ms = (imc_us + 500ULL) / 1000ULL;
        i_star = static_cast<uint32_t>(std::clamp<uint64_t>(ms, min_ms, max_ms));
    } else if (r_us > 0ULL) {
        const uint64_t denom = static_cast<uint64_t>(duty_pct) * 1000ULL;
        const uint64_t base  = (r_us * 100ULL + (denom >> 1)) / denom;
        i_star = static_cast<uint32_t>(std::clamp<uint64_t>(base, min_ms, max_ms));
    }

    uint32_t raw_ms = i_star;
    const uint64_t last_cam = last_camera_input_us_.load(std::memory_order_acquire);
    if (last_cam != kNoCameraInputUs && i_star > eff_interactive) {
        const uint64_t hold_end = last_cam + hold_window_us;
        if (now_us >= hold_end) {
            const uint64_t dt_us = now_us - hold_end;
            const uint32_t w_q16 = EvalMinJerkQ16(dt_us, ramp_tau_us);
            const uint32_t delta = static_cast<uint32_t>(
                (static_cast<uint64_t>(i_star - eff_interactive) * static_cast<uint64_t>(w_q16) + 32768ULL) >> 16);
            raw_ms = eff_interactive + delta;
        }
    }

    // Schmitt deadband hysteresis to eliminate steady-state frame-to-frame interval jitter (P0-6).
    const uint32_t prev = last_applied_interval_ms_.load(std::memory_order_relaxed);
    if (prev != 0u && prev >= min_ms && prev <= max_ms && raw_ms != eff_interactive) {
        const uint32_t deadband = (prev >= 32u) ? (prev >> 4) : 2u;
        const uint32_t diff     = (raw_ms > prev) ? (raw_ms - prev) : (prev - raw_ms);
        if (diff <= deadband) {
            return prev;
        }
    }

    last_applied_interval_ms_.store(raw_ms, std::memory_order_relaxed);
    return raw_ms;
}

uint32_t GovernorCore::recommended_present_interval_ms(
    uint64_t now_us,
    uint32_t idle_interval_ms,
    uint32_t interactive_interval_ms,
    uint64_t hold_window_us) const noexcept {
    if (is_camera_interactive(now_us, hold_window_us)) {
        pacing_interactive_frames_.fetch_add(1u, std::memory_order_relaxed);
        const uint32_t out = (interactive_interval_ms < idle_interval_ms)
            ? interactive_interval_ms
            : idle_interval_ms;
        last_applied_interval_ms_.store(out, std::memory_order_relaxed);
        return out;
    }
    pacing_throttled_frames_.fetch_add(1u, std::memory_order_relaxed);
    if (ewma_render_us_.load(std::memory_order_relaxed) == 0ULL) {
        last_applied_interval_ms_.store(idle_interval_ms, std::memory_order_relaxed);
        return idle_interval_ms;
    }
    const uint32_t min_ms = (interactive_interval_ms < idle_interval_ms)
        ? interactive_interval_ms
        : idle_interval_ms;
    return ComputeAdaptiveIntervalMs(
        now_us, min_ms, idle_interval_ms, interactive_interval_ms, hold_window_us);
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
    ewma_render_us_.store(0ULL, std::memory_order_relaxed);
    ewma_sim_us_.store(0ULL, std::memory_order_relaxed);
    pi_integral_ms_.store(0, std::memory_order_relaxed);
    last_applied_interval_ms_.store(0u, std::memory_order_relaxed);
    last_render_us_.store(kNoRenderTsUs, std::memory_order_relaxed);
    imc_output_us_.store(0ULL, std::memory_order_relaxed);
    p95_render_us_.store(0ULL, std::memory_order_relaxed);
    while (ctrl_lock_.test_and_set(std::memory_order_acquire)) _mm_pause();
    imc_ef_us_q16_   = 0;
    imc_int_us_q16_  = 0;
    imc_initialized_ = false;
    p2_render_p95_.Reset();
    ctrl_lock_.clear(std::memory_order_release);
    fg_cache_packed_.store(0ULL, std::memory_order_relaxed);
    last_zero_hook_input_ms_bits_.store(0u, std::memory_order_relaxed);
}

}
