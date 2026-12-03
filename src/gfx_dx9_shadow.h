#pragma once
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <cstdint>
#include <cstring>

namespace ckit::gfx_dx9 {

struct VbShadow {
    const void* d3d_vb = nullptr;
    uint32_t    offset = 0;
    uint32_t    stride = 0;
    bool        valid  = false;
};

struct TexShadow {
    const void* d3d_tex = nullptr;
    uint8_t     srgb    = 0;
    bool        valid   = false;
};

constexpr uint32_t kMaxVbStreams = 8;
constexpr uint32_t kMaxPsTex     = 16;
constexpr uint32_t kMaxPsRegs    = 224;
constexpr uint32_t kMaxVsRegs    = 256;

struct D3D9ShadowState {
    const void* active_ctx = nullptr;

    bool     scissor_valid = false;
    uint64_t last_scissor  = 0;

    bool        ib_valid = false;
    const void* last_ib  = nullptr;

    VbShadow  vb[kMaxVbStreams]{};
    TexShadow ps_tex[kMaxPsTex]{};

    uint64_t ps_valid_bits[4]{};
    uint64_t vs_valid_bits[4]{};
    alignas(16) float ps_regs[kMaxPsRegs * 4]{};
    alignas(16) float vs_regs[kMaxVsRegs * 4]{};

    void InvalidateAll() noexcept {
        active_ctx    = nullptr;
        scissor_valid = false;
        ib_valid      = false;
        for (uint32_t i = 0; i < kMaxVbStreams; ++i) vb[i].valid = false;
        for (uint32_t i = 0; i < kMaxPsTex; ++i) ps_tex[i].valid = false;
        std::memset(ps_valid_bits, 0, sizeof(ps_valid_bits));
        std::memset(vs_valid_bits, 0, sizeof(vs_valid_bits));
    }

    __forceinline void EnsureContext(const void* ctx) noexcept {
        if (active_ctx != ctx) {
            InvalidateAll();
            active_ctx = ctx;
        }
    }
};

__forceinline bool AreRegBitsSet(const uint64_t bits[4], uint32_t start, uint32_t cnt) noexcept {
    for (uint32_t i = 0; i < cnt; ++i) {
        uint32_t r = start + i;
        if ((bits[r >> 6] & (1ULL << (r & 63u))) == 0ULL) return false;
    }
    return true;
}

__forceinline void SetRegBits(uint64_t bits[4], uint32_t start, uint32_t cnt) noexcept {
    for (uint32_t i = 0; i < cnt; ++i) {
        uint32_t r = start + i;
        bits[r >> 6] |= (1ULL << (r & 63u));
    }
}

__forceinline void ClearRegBits(uint64_t bits[4], uint32_t start, uint32_t cnt, uint32_t max_regs) noexcept {
    for (uint32_t i = 0; i < cnt && (start + i) < max_regs; ++i) {
        uint32_t r = start + i;
        bits[r >> 6] &= ~(1ULL << (r & 63u));
    }
}

inline bool SafeReadSlot64(uintptr_t addr, LONG64& out) noexcept {
    if (!addr) return false;
    __try {
        out = *reinterpret_cast<const volatile LONG64*>(addr);
        return true;
    } __except (EXCEPTION_EXECUTE_HANDLER) {
        return false;
    }
}

template <typename FnPtr>
inline bool SwapDataTableSlot(uintptr_t module_base, uintptr_t slot_rva, uintptr_t expected_fn_rva,
                              FnPtr detour, FnPtr* out_orig) {
    if (!module_base || !slot_rva || !expected_fn_rva) return false;
    const uintptr_t slot_addr = module_base + slot_rva;
    const LONG64 expected = static_cast<LONG64>(module_base + expected_fn_rva);
    LONG64 cur = 0;
    if (!SafeReadSlot64(slot_addr, cur) || cur != expected) return false;
    if (out_orig) *out_orig = reinterpret_cast<FnPtr>(cur);
    MemoryBarrier();
    auto* slot = reinterpret_cast<volatile LONG64*>(slot_addr);
    const LONG64 prev = InterlockedCompareExchange64(slot, reinterpret_cast<LONG64>(detour), expected);
    if (prev != expected) {
        if (out_orig) *out_orig = nullptr;
        return false;
    }
    return true;
}

template <typename FnPtr>
inline void RestoreDataTableSlot(uintptr_t module_base, uintptr_t slot_rva, FnPtr& orig) {
    if (!module_base || !slot_rva || !orig) return;
    auto* slot = reinterpret_cast<volatile LONG64*>(module_base + slot_rva);
    InterlockedExchange64(slot, reinterpret_cast<LONG64>(orig));
    orig = nullptr;
}

}
