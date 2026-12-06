#pragma once
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include "compat_shield.h"
#include "sig_engine.h"
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

namespace ckit::caps {

constexpr uint8_t  kMaxSubsystems = 64u;
constexpr uint8_t  kNoParent      = 0xFFu;
constexpr uint16_t kNoId          = 0xFFFFu;

enum class CapDisableReason : uint8_t {
    None           = 0,
    Unregistered   = 1,
    ForceDisabled  = 2,
    ParentMissing  = 3,
    MissingSym     = 4,
    MissingOff     = 5,
    ExtraCheck     = 6,
    UnsafePrologue = 7,
    ForeignHook    = 8
};

using ExtraCheckFn = bool (*)(const uint32_t* sym_rvas,
                              size_t sym_count,
                              const uint32_t* off_vals,
                              size_t off_count,
                              void* user_ctx);

struct SubsystemSpec {
    uint8_t         id                        = 0;
    const char*     name                      = nullptr;
    uint8_t         parent_cap_id             = kNoParent;
    const uint16_t* req_syms                  = nullptr;
    size_t          req_sym_count             = 0;
    const uint16_t* req_offs                  = nullptr;
    size_t          req_off_count             = 0;
    ExtraCheckFn    extra_check               = nullptr;
    // Tail-appended Wave 1/2/3 & Prologue Safety Gate fields (preserves aggregate-init ABI):
    uint8_t         wave_tier                 = 2u;
    const uint16_t* req_inline_hook_syms      = nullptr;
    size_t          req_inline_hook_sym_count = 0u;
};

struct SafetyGateConfig {
    const sig_engine::PeView* pe                 = nullptr;
    uintptr_t                 host_base          = 0;
    size_t                    min_inline_bytes   = 5u;
    bool                      allow_relocatable  = true;
    bool                      live_mt_patch      = false;
    uint8_t                   max_wave_tier      = 3u;
    bool                      check_foreign_hook = true;
};

class SubsystemCapRegistry {
public:
    struct SlotState {
        SubsystemSpec    spec{};
        bool             registered     = false;
        bool             force_disabled = false;
        bool             enabled        = false;
        CapDisableReason reason         = CapDisableReason::Unregistered;
        uint16_t         failed_id      = kNoId;
    };

    void Reset() noexcept {
        AcquireSRWLockExclusive(&lock_);
        for (uint8_t i = 0; i < kMaxSubsystems; ++i) {
            slots_[i] = SlotState{};
        }
        force_disabled_names_.clear();
        registered_mask_.store(0ULL, std::memory_order_release);
        enabled_mask_.store(0ULL, std::memory_order_release);
        ReleaseSRWLockExclusive(&lock_);
    }

    bool Register(const SubsystemSpec& spec) noexcept {
        if (spec.id >= kMaxSubsystems || !spec.name || spec.name[0] == '\0') {
            return false;
        }
        if (spec.parent_cap_id != kNoParent &&
            (spec.parent_cap_id >= kMaxSubsystems || spec.parent_cap_id == spec.id)) {
            return false;
        }

        AcquireSRWLockExclusive(&lock_);
        if (WouldCreateParentCycleLocked(spec.id, spec.parent_cap_id)) {
            ReleaseSRWLockExclusive(&lock_);
            return false;
        }

        SlotState& s = slots_[spec.id];
        const bool was_force_disabled = IsNameForceDisabledLocked(spec.name);
        s.spec           = spec;
        s.registered     = true;
        s.force_disabled = was_force_disabled;
        s.enabled        = false;
        s.reason         = was_force_disabled ? CapDisableReason::ForceDisabled : CapDisableReason::None;
        s.failed_id      = kNoId;

        const uint64_t new_reg = registered_mask_.load(std::memory_order_relaxed) | (1ULL << spec.id);
        registered_mask_.store(new_reg, std::memory_order_release);
        const uint64_t new_en = enabled_mask_.load(std::memory_order_relaxed) & ~(1ULL << spec.id);
        enabled_mask_.store(new_en, std::memory_order_release);
        ReleaseSRWLockExclusive(&lock_);
        return true;
    }

    bool ForceDisable(uint8_t cap_id) noexcept {
        if (cap_id >= kMaxSubsystems) return false;
        AcquireSRWLockExclusive(&lock_);
        if (!slots_[cap_id].registered) {
            ReleaseSRWLockExclusive(&lock_);
            return false;
        }
        SlotState& s = slots_[cap_id];
        s.force_disabled = true;
        s.enabled        = false;
        s.reason         = CapDisableReason::ForceDisabled;
        s.failed_id      = kNoId;
        PropagateParentDisablesLocked();
        ReleaseSRWLockExclusive(&lock_);
        return true;
    }

    size_t ApplyForceDisables(const sig_engine::OverrideTable& overrides) noexcept {
        if (!overrides.matched_pe) return 0u;
        AcquireSRWLockExclusive(&lock_);
        for (const auto& nm : overrides.force_disable_subsystems) {
            if (!nm.empty() && !IsNameForceDisabledLocked(nm.c_str())) {
                try {
                    force_disabled_names_.push_back(nm);
                } catch (...) {
                }
            }
        }
        size_t disabled_cnt = 0u;
        for (uint8_t i = 0; i < kMaxSubsystems; ++i) {
            SlotState& s = slots_[i];
            if (!s.registered || !s.spec.name) continue;
            if (overrides.IsSubsystemForceDisabled(s.spec.name) || IsNameForceDisabledLocked(s.spec.name)) {
                s.force_disabled = true;
                s.enabled        = false;
                s.reason         = CapDisableReason::ForceDisabled;
                s.failed_id      = kNoId;
                ++disabled_cnt;
            }
        }
        if (disabled_cnt > 0u) {
            PropagateParentDisablesLocked();
        }
        ReleaseSRWLockExclusive(&lock_);
        return disabled_cnt;
    }

    uint64_t EvaluateAll(const uint32_t* sym_rvas,
                         size_t sym_count,
                         const uint32_t* off_vals,
                         size_t off_count,
                         void* user_ctx = nullptr) noexcept {
        return EvaluateAllImpl(sym_rvas, sym_count, off_vals, off_count, nullptr, user_ctx);
    }

    uint64_t EvaluateAll(const std::vector<uint32_t>& sym_rvas,
                         const std::vector<uint32_t>& off_vals,
                         void* user_ctx = nullptr) noexcept {
        return EvaluateAllImpl(sym_rvas.data(), sym_rvas.size(),
                               off_vals.data(), off_vals.size(), nullptr, user_ctx);
    }

    uint64_t EvaluateAll(const uint32_t* sym_rvas,
                         size_t sym_count,
                         const uint32_t* off_vals,
                         size_t off_count,
                         const SafetyGateConfig& gate,
                         void* user_ctx = nullptr) noexcept {
        return EvaluateAllImpl(sym_rvas, sym_count, off_vals, off_count, &gate, user_ctx);
    }

    uint64_t EvaluateAll(const std::vector<uint32_t>& sym_rvas,
                         const std::vector<uint32_t>& off_vals,
                         const SafetyGateConfig& gate,
                         void* user_ctx = nullptr) noexcept {
        return EvaluateAllImpl(sym_rvas.data(), sym_rvas.size(),
                               off_vals.data(), off_vals.size(), &gate, user_ctx);
    }

    bool IsEnabled(uint8_t cap_id) const noexcept {
        return (cap_id < kMaxSubsystems) &&
               ((enabled_mask_.load(std::memory_order_acquire) & (1ULL << cap_id)) != 0ULL);
    }

    bool IsEnabledForWave(uint8_t cap_id, uint8_t max_wave_tier) const noexcept {
        if (!IsEnabled(cap_id)) return false;
        if (max_wave_tier == 0u) return true;
        AcquireSRWLockShared(&lock_);
        const bool ok = slots_[cap_id].registered && slots_[cap_id].enabled &&
                        slots_[cap_id].spec.wave_tier <= max_wave_tier;
        ReleaseSRWLockShared(&lock_);
        return ok;
    }

    uint64_t EnabledMaskForWave(uint8_t max_wave_tier) const noexcept {
        const uint64_t mask = enabled_mask_.load(std::memory_order_acquire);
        if (max_wave_tier == 0u || mask == 0ULL) return mask;
        AcquireSRWLockShared(&lock_);
        uint64_t out = 0ULL;
        for (uint8_t i = 0; i < kMaxSubsystems; ++i) {
            if ((mask & (1ULL << i)) != 0ULL && slots_[i].spec.wave_tier <= max_wave_tier) {
                out |= (1ULL << i);
            }
        }
        ReleaseSRWLockShared(&lock_);
        return out;
    }

    uint64_t EnabledMask() const noexcept { return enabled_mask_.load(std::memory_order_acquire); }
    uint64_t RegisteredMask() const noexcept { return registered_mask_.load(std::memory_order_acquire); }

    const SlotState* GetSlot(uint8_t cap_id) const noexcept {
        if (cap_id >= kMaxSubsystems) return nullptr;
        AcquireSRWLockShared(&lock_);
        const SlotState* ptr = slots_[cap_id].registered ? &slots_[cap_id] : nullptr;
        ReleaseSRWLockShared(&lock_);
        return ptr;
    }

    size_t FormatStatusSummary(char* out_buf, size_t out_cap) const noexcept {
        if (!out_buf || out_cap == 0u) return 0u;
        out_buf[0] = '\0';

        AcquireSRWLockShared(&lock_);
        uint32_t reg_cnt = 0u;
        uint32_t on_cnt  = 0u;
        for (uint8_t i = 0; i < kMaxSubsystems; ++i) {
            if (!slots_[i].registered) continue;
            ++reg_cnt;
            if (slots_[i].enabled) ++on_cnt;
        }

        size_t pos = 0u;
        auto append_fmt = [&](int written) {
            if (written <= 0) return;
            const size_t w = static_cast<size_t>(written);
            if (pos + w >= out_cap) {
                pos = out_cap - 1u;
            } else {
                pos += w;
            }
        };

        append_fmt(std::snprintf(out_buf + pos, out_cap - pos, "caps=%u/%u [", on_cnt, reg_cnt));
        bool first = true;
        for (uint8_t i = 0; i < kMaxSubsystems && pos + 1u < out_cap; ++i) {
            const SlotState& s = slots_[i];
            if (!s.registered) continue;
            const char* nm = s.spec.name ? s.spec.name : "?";
            if (!first) {
                append_fmt(std::snprintf(out_buf + pos, out_cap - pos, ", "));
            }
            first = false;
            if (s.enabled) {
                append_fmt(std::snprintf(out_buf + pos, out_cap - pos, "%s:ON", nm));
            } else if (s.failed_id != kNoId) {
                append_fmt(std::snprintf(out_buf + pos, out_cap - pos, "%s:OFF(%s#%u)",
                                         nm, ReasonStr(s.reason), static_cast<unsigned>(s.failed_id)));
            } else {
                append_fmt(std::snprintf(out_buf + pos, out_cap - pos, "%s:OFF(%s)",
                                         nm, ReasonStr(s.reason)));
            }
        }
        if (pos + 1u < out_cap) {
            append_fmt(std::snprintf(out_buf + pos, out_cap - pos, "]"));
        }
        out_buf[pos] = '\0';
        ReleaseSRWLockShared(&lock_);
        return pos;
    }

    std::string FormatStatusSummary() const {
        char buf[2048]{};
        const size_t n = FormatStatusSummary(buf, sizeof(buf));
        return std::string(buf, n);
    }

private:
    static bool AsciiEqualsIgnoreCase(const char* a, const char* b) noexcept {
        if (!a || !b) return false;
        while (*a && *b) {
            char ca = (*a >= 'A' && *a <= 'Z') ? static_cast<char>(*a + 32) : *a;
            char cb = (*b >= 'A' && *b <= 'Z') ? static_cast<char>(*b + 32) : *b;
            if (ca != cb) return false;
            ++a;
            ++b;
        }
        return *a == '\0' && *b == '\0';
    }

    bool IsNameForceDisabledLocked(const char* name) const noexcept {
        if (!name || !name[0]) return false;
        for (const auto& disabled_nm : force_disabled_names_) {
            if (AsciiEqualsIgnoreCase(disabled_nm.c_str(), name)) return true;
        }
        return false;
    }

    bool WouldCreateParentCycleLocked(uint8_t new_id, uint8_t new_parent) const noexcept {
        uint8_t cur = new_parent;
        uint8_t hops = 0u;
        while (cur != kNoParent) {
            if (cur == new_id) return true;
            if (cur >= kMaxSubsystems || hops >= kMaxSubsystems) return true;
            if (!slots_[cur].registered) break;
            cur = slots_[cur].spec.parent_cap_id;
            ++hops;
        }
        return false;
    }

    uint64_t EvaluateAllImpl(const uint32_t* sym_rvas,
                             size_t sym_count,
                             const uint32_t* off_vals,
                             size_t off_count,
                             const SafetyGateConfig* gate,
                             void* user_ctx) noexcept {
        AcquireSRWLockExclusive(&lock_);
        for (uint8_t i = 0; i < kMaxSubsystems; ++i) {
            SlotState& s = slots_[i];
            if (!s.registered) continue;

            s.enabled   = false;
            s.reason    = CapDisableReason::None;
            s.failed_id = kNoId;

            if (s.force_disabled || (gate && gate->max_wave_tier != 0u && s.spec.wave_tier > gate->max_wave_tier)) {
                s.reason = CapDisableReason::ForceDisabled;
                continue;
            }

            bool ok = true;
            if (s.spec.req_sym_count > 0u) {
                if (!s.spec.req_syms || !sym_rvas) {
                    s.reason = CapDisableReason::MissingSym;
                    ok = false;
                } else {
                    for (size_t k = 0; k < s.spec.req_sym_count; ++k) {
                        const uint16_t sid = s.spec.req_syms[k];
                        if (sid >= sym_count || sym_rvas[sid] == 0u) {
                            s.reason    = CapDisableReason::MissingSym;
                            s.failed_id = sid;
                            ok = false;
                            break;
                        }
                    }
                }
            }
            if (!ok) continue;

            if (s.spec.req_off_count > 0u) {
                if (!s.spec.req_offs || !off_vals) {
                    s.reason = CapDisableReason::MissingOff;
                    ok = false;
                } else {
                    for (size_t k = 0; k < s.spec.req_off_count; ++k) {
                        const uint16_t oid = s.spec.req_offs[k];
                        if (oid >= off_count || off_vals[oid] == 0u) {
                            s.reason    = CapDisableReason::MissingOff;
                            s.failed_id = oid;
                            ok = false;
                            break;
                        }
                    }
                }
            }
            if (!ok) continue;

            if (s.spec.req_inline_hook_sym_count > 0u) {
                if (!s.spec.req_inline_hook_syms || !sym_rvas) {
                    s.reason = CapDisableReason::MissingSym;
                    ok = false;
                } else {
                    for (size_t k = 0; k < s.spec.req_inline_hook_sym_count; ++k) {
                        const uint16_t sid = s.spec.req_inline_hook_syms[k];
                        if (sid >= sym_count || sym_rvas[sid] == 0u) {
                            s.reason    = CapDisableReason::MissingSym;
                            s.failed_id = sid;
                            ok = false;
                            break;
                        }
                        const uint32_t rva = sym_rvas[sid];
                        if (gate && gate->check_foreign_hook && gate->host_base != 0u) {
                            const auto ti = eng::compat::InspectTargetOwnership(
                                gate->host_base + static_cast<uintptr_t>(rva), gate->host_base);
                            if (ti.kind == eng::compat::OwnerKind::ForeignModule ||
                                ti.kind == eng::compat::OwnerKind::ForeignAnonymous ||
                                ti.kind == eng::compat::OwnerKind::Unreadable) {
                                s.reason    = CapDisableReason::ForeignHook;
                                s.failed_id = sid;
                                ok = false;
                                break;
                            }
                        }
                        if (gate && gate->pe && gate->pe->valid) {
                            size_t patch_off = 0u;
                            size_t patch_len = 0u;
                            sig_engine::PatchSafetyStatus pst = sig_engine::PatchSafetyStatus::DecodeFailed;
                            try {
                                pst = sig_engine::VerifySafeProloguePatchEx(
                                    *gate->pe, rva,
                                    gate->min_inline_bytes ? gate->min_inline_bytes : 5u,
                                    gate->allow_relocatable,
                                    gate->live_mt_patch,
                                    patch_off, patch_len);
                            } catch (...) {
                                pst = sig_engine::PatchSafetyStatus::DecodeFailed;
                            }
                            if (pst != sig_engine::PatchSafetyStatus::Ok) {
                                s.reason    = CapDisableReason::UnsafePrologue;
                                s.failed_id = sid;
                                ok = false;
                                break;
                            }
                        }
                    }
                }
            }
            if (!ok) continue;

            if (s.spec.extra_check &&
                !s.spec.extra_check(sym_rvas, sym_count, off_vals, off_count, user_ctx)) {
                s.reason = CapDisableReason::ExtraCheck;
                continue;
            }

            s.enabled = true;
        }

        const uint64_t published = PropagateParentDisablesLocked();
        ReleaseSRWLockExclusive(&lock_);
        return published;
    }

    static const char* ReasonStr(CapDisableReason r) noexcept {
        switch (r) {
            case CapDisableReason::None:           return "ok";
            case CapDisableReason::Unregistered:   return "unreg";
            case CapDisableReason::ForceDisabled:  return "override";
            case CapDisableReason::ParentMissing:  return "parent";
            case CapDisableReason::MissingSym:     return "sym";
            case CapDisableReason::MissingOff:     return "off";
            case CapDisableReason::ExtraCheck:     return "check";
            case CapDisableReason::UnsafePrologue: return "prologue";
            case CapDisableReason::ForeignHook:    return "foreign";
            default:                               return "unknown";
        }
    }

    uint64_t PropagateParentDisablesLocked() noexcept {
        for (uint8_t i = 0; i < kMaxSubsystems; ++i) {
            SlotState& s = slots_[i];
            if (!s.registered || !s.enabled) continue;
            uint8_t cur = s.spec.parent_cap_id;
            uint8_t hops = 0u;
            bool parent_ok = true;
            uint16_t root_cause = kNoId;
            while (cur != kNoParent) {
                if (cur >= kMaxSubsystems || hops >= kMaxSubsystems) {
                    parent_ok = false;
                    root_cause = cur;
                    break;
                }
                if (!slots_[cur].registered || !slots_[cur].enabled) {
                    parent_ok = false;
                    if (slots_[cur].registered &&
                        slots_[cur].reason == CapDisableReason::ParentMissing &&
                        slots_[cur].failed_id != kNoId) {
                        root_cause = slots_[cur].failed_id;
                    } else {
                        root_cause = cur;
                    }
                    break;
                }
                cur = slots_[cur].spec.parent_cap_id;
                ++hops;
            }
            if (!parent_ok) {
                s.enabled   = false;
                s.reason    = CapDisableReason::ParentMissing;
                s.failed_id = (root_cause != kNoId) ? root_cause : static_cast<uint16_t>(s.spec.parent_cap_id);
            }
        }

        uint64_t mask = 0ULL;
        for (uint8_t i = 0; i < kMaxSubsystems; ++i) {
            if (slots_[i].registered && slots_[i].enabled) {
                mask |= (1ULL << i);
            }
        }
        enabled_mask_.store(mask, std::memory_order_release);
        return mask;
    }

    mutable SRWLOCK          lock_ = SRWLOCK_INIT;
    SlotState                slots_[kMaxSubsystems]{};
    std::vector<std::string> force_disabled_names_;
    std::atomic<uint64_t>    registered_mask_{0ULL};
    std::atomic<uint64_t>    enabled_mask_{0ULL};
};

} // namespace ckit::caps
