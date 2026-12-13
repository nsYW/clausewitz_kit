#pragma once
// W^X dual-mapped micro-JIT slab pool & compact x86-64 trigger emitter (JCC erratum pad + SEH unwind).

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <intrin.h>

#include "compat_shield.h"
#include "virtual_arena.h"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

namespace ckit::jit {

inline bool NeedsJccErratumPad() noexcept {
    static std::atomic<int> s_needs{-1};
    const int cached = s_needs.load(std::memory_order_acquire);
    if (cached >= 0) return cached != 0;
    int regs[4]{};
    __cpuidex(regs, 0, 0);
    char vendor[13]{};
    std::memcpy(vendor + 0, &regs[1], 4);
    std::memcpy(vendor + 4, &regs[3], 4);
    std::memcpy(vendor + 8, &regs[2], 4);
    bool needs = false;
    if (std::strcmp(vendor, "GenuineIntel") == 0 && regs[0] >= 1) {
        __cpuidex(regs, 1, 0);
        const uint32_t eax = static_cast<uint32_t>(regs[0]);
        const uint32_t fam = (eax >> 8) & 0xFu;
        const uint32_t mod = ((eax >> 4) & 0xFu) | (((eax >> 16) & 0xFu) << 4);
        if (fam == 6u && (mod == 0x4Eu || mod == 0x55u || mod == 0x5Eu || mod == 0x8Eu ||
                          mod == 0x9Eu || mod == 0xA5u || mod == 0xA6u)) {
            needs = true;
        }
    }
    s_needs.store(needs ? 1 : 0, std::memory_order_release);
    return needs;
}

class DualMapWxCodeSlabPool {
public:
    static constexpr size_t kDefaultSlabBytes  = 4u * 1024u * 1024u;
    static constexpr size_t kDefaultMaxSlabs   = 12u;
    static constexpr DWORD  kMaxFuncsPerSlab   = 16384u;

    void* Commit(const uint8_t* code_bytes, size_t len, bool is_leaf) {
        if (!code_bytes || len == 0u) return nullptr;
        AcquireSRWLockExclusive(&lock_);
        size_t aligned = cur_slab_ ? ((cur_slab_->used + 31u) & ~size_t(31u)) : 0u;
        if (!cur_slab_ || aligned + len > cur_slab_->cap ||
            (cur_slab_->grow_tbl && cur_slab_->rf_cnt >= cur_slab_->rf_max)) {
            cur_slab_ = CreateNewSlabLocked(len + 128u);
            if (!cur_slab_) {
                ReleaseSRWLockExclusive(&lock_);
                return nullptr;
            }
            aligned = (cur_slab_->used + 31u) & ~size_t(31u);
        }

        uint8_t* const rw_dst = cur_slab_->rw_base + aligned;
        uint8_t* const rx_dst = cur_slab_->rx_base + aligned;
        std::memcpy(rw_dst, code_bytes, len);
        cur_slab_->used = aligned + len;
#if defined(_M_X64) || defined(__x86_64__)
        // x86-64 maintains hardware D-cache/I-cache coherence; avoid per-function NtFlushInstructionCache
        // syscalls that trigger heavy HVCI/VBS overhead on 40k+ trigger mods (paired with reader acquire).
        std::atomic_thread_fence(std::memory_order_release);
#else
        FlushInstructionCache(GetCurrentProcess(), rx_dst, len);
#endif

        if (cur_slab_->grow_tbl && cur_slab_->rf_arr && cur_slab_->rf_cnt < cur_slab_->rf_max) {
            RUNTIME_FUNCTION& rf = cur_slab_->rf_arr[cur_slab_->rf_cnt++];
            rf.BeginAddress = static_cast<DWORD>(aligned);
            rf.EndAddress   = static_cast<DWORD>(aligned + len);
            rf.UnwindData   = is_leaf ? cur_slab_->unwind_leaf_rva : cur_slab_->unwind_l2_rva;
            if (rtl_grow_gft_) {
                rtl_grow_gft_(cur_slab_->grow_tbl, cur_slab_->rf_cnt);
            }
        }

        ReleaseSRWLockExclusive(&lock_);
        return rx_dst;
    }

    void ReleaseAll() noexcept {
        std::vector<Slab*> slabs;
        AcquireSRWLockExclusive(&lock_);
        slabs.swap(all_slabs_);
        cur_slab_ = nullptr;
        ReleaseSRWLockExclusive(&lock_);

        for (Slab* slab : slabs) {
            if (!slab) continue;
            if (slab->grow_tbl && rtl_del_gft_) {
                rtl_del_gft_(slab->grow_tbl);
                slab->grow_tbl = nullptr;
            }
            delete[] slab->rf_arr;
            slab->rf_arr = nullptr;
            eng::mem::FreeWxDualMap(slab->mem);
            delete slab;
        }
    }

    bool VerifyCurrentSlabRxProtection() noexcept {
        bool wx_ok = true;
        AcquireSRWLockShared(&lock_);
        if (cur_slab_ && cur_slab_->rx_base) {
            MEMORY_BASIC_INFORMATION mbi{};
            if (VirtualQuery(cur_slab_->rx_base, &mbi, sizeof(mbi))) {
                wx_ok = (mbi.Protect == PAGE_EXECUTE_READ);
            }
        }
        ReleaseSRWLockShared(&lock_);
        return wx_ok;
    }

private:
    using FnRtlAddGrowableFunctionTable    = DWORD(NTAPI*)(PVOID*, PRUNTIME_FUNCTION, DWORD, DWORD, ULONG_PTR, ULONG_PTR);
    using FnRtlGrowFunctionTable           = VOID(NTAPI*)(PVOID, DWORD);
    using FnRtlDeleteGrowableFunctionTable = VOID(NTAPI*)(PVOID);

    struct Slab {
        eng::mem::WxDualMap mem{};
        uint8_t*            rw_base         = nullptr;
        uint8_t*            rx_base         = nullptr;
        size_t              cap             = 0u;
        size_t              used            = 0u;
        PVOID               grow_tbl        = nullptr;
        RUNTIME_FUNCTION*   rf_arr          = nullptr;
        DWORD               rf_cnt          = 0u;
        DWORD               rf_max          = 0u;
        uint32_t            unwind_l2_rva   = 0u;
        uint32_t            unwind_leaf_rva = 0u;
    };

    struct UnwindInfoProlog {
        uint8_t  ver_flags;
        uint8_t  prolog_sz;
        uint8_t  code_cnt;
        uint8_t  frame_reg;
        uint16_t codes[4];
    };

    struct UnwindInfoLeaf {
        uint8_t ver_flags;
        uint8_t prolog_sz;
        uint8_t code_cnt;
        uint8_t frame_reg;
    };

    static inline uint16_t MakeUnwindCode(uint8_t prolog_off, uint8_t op, uint8_t info) noexcept {
        return static_cast<uint16_t>(prolog_off) |
               static_cast<uint16_t>((op & 0x0Fu) << 8) |
               static_cast<uint16_t>((info & 0x0Fu) << 12);
    }

    void EnsureUnwindApisLocked() noexcept {
        if (rtl_probed_) return;
        rtl_probed_ = true;
        HMODULE hNt = GetModuleHandleW(L"ntdll.dll");
        if (hNt) {
            rtl_add_gft_  = reinterpret_cast<FnRtlAddGrowableFunctionTable>(GetProcAddress(hNt, "RtlAddGrowableFunctionTable"));
            rtl_grow_gft_ = reinterpret_cast<FnRtlGrowFunctionTable>(GetProcAddress(hNt, "RtlGrowFunctionTable"));
            rtl_del_gft_  = reinterpret_cast<FnRtlDeleteGrowableFunctionTable>(GetProcAddress(hNt, "RtlDeleteGrowableFunctionTable"));
        }
    }

    Slab* CreateNewSlabLocked(size_t min_bytes) {
        if (all_slabs_.size() >= kDefaultMaxSlabs) return nullptr;
        const size_t sz = (min_bytes > kDefaultSlabBytes)
            ? ((min_bytes + 65535u) & ~size_t(65535u))
            : kDefaultSlabBytes;
        auto* slab = new Slab();

        eng::mem::WxDualMap reg{};
        // Strict W^X dual-mapping: PAGE_READWRITE + PAGE_EXECUTE_READ (zero RWX, zero VirtualProtect race)
        if (!eng::mem::AllocWxDualMap(sz, true, reg, true) || !reg.rx_base || !reg.rw_base || !reg.wx_dual) {
            delete slab;
            return nullptr;
        }

        slab->mem     = reg;
        slab->rw_base = reg.rw_base;
        slab->rx_base = reg.rx_base;
        slab->cap     = reg.size;

        // Matches CompactX64Asm::EmitPrologue(): endbr64(4); push rbx(5); push rsi(6); push rdi(7); sub rsp, 0x20(11)
        UnwindInfoProlog uil2{};
        uil2.ver_flags = 1u;
        uil2.prolog_sz = 11u;
        uil2.code_cnt  = 4u;
        uil2.frame_reg = 0u;
        uil2.codes[0]  = MakeUnwindCode(11u, 2u, (0x20u / 8u) - 1u); // UWOP_ALLOC_SMALL 0x20
        uil2.codes[1]  = MakeUnwindCode(7u,  0u, 7u);                // UWOP_PUSH_NONVOL RDI
        uil2.codes[2]  = MakeUnwindCode(6u,  0u, 6u);                // UWOP_PUSH_NONVOL RSI
        uil2.codes[3]  = MakeUnwindCode(5u,  0u, 3u);                // UWOP_PUSH_NONVOL RBX

        UnwindInfoLeaf uileaf{};
        uileaf.ver_flags = 1u;
        uileaf.prolog_sz = 0u;
        uileaf.code_cnt  = 0u;
        uileaf.frame_reg = 0u;

        slab->unwind_l2_rva = 0u;
        std::memcpy(slab->rw_base + 0u, &uil2, sizeof(uil2));
        slab->unwind_leaf_rva = 16u;
        std::memcpy(slab->rw_base + 16u, &uileaf, sizeof(uileaf));
        slab->used = 32u;

        eng::compat::RegisterSelfCodeRange(reinterpret_cast<uintptr_t>(slab->rx_base), slab->cap);

        EnsureUnwindApisLocked();
        if (rtl_add_gft_) {
            slab->rf_arr = new RUNTIME_FUNCTION[kMaxFuncsPerSlab]{};
            slab->rf_max = kMaxFuncsPerSlab;
            slab->rf_cnt = 0u;
            const uintptr_t rx_u = reinterpret_cast<uintptr_t>(slab->rx_base);
            if (rtl_add_gft_(&slab->grow_tbl, slab->rf_arr, 0u, slab->rf_max, rx_u, rx_u + slab->cap) != 0u) {
                delete[] slab->rf_arr;
                slab->rf_arr   = nullptr;
                slab->grow_tbl = nullptr;
            }
        }

        all_slabs_.push_back(slab);
        return slab;
    }

    SRWLOCK                          lock_         = SRWLOCK_INIT;
    Slab*                            cur_slab_     = nullptr;
    std::vector<Slab*>               all_slabs_;
    FnRtlAddGrowableFunctionTable    rtl_add_gft_  = nullptr;
    FnRtlGrowFunctionTable           rtl_grow_gft_ = nullptr;
    FnRtlDeleteGrowableFunctionTable rtl_del_gft_  = nullptr;
    bool                             rtl_probed_   = false;
};

// Compact x86-64 emitter with rel32 labels, cold block out-of-line stubs, and JCC erratum mitigation.
struct CompactX64Asm {
    static constexpr uint8_t RAX = 0u;
    static constexpr uint8_t RCX = 1u;
    static constexpr uint8_t RDX = 2u;
    static constexpr uint8_t RBX = 3u;
    static constexpr uint8_t RSI = 6u;
    static constexpr uint8_t RDI = 7u;
    static constexpr uint8_t R8  = 8u;

    static constexpr uint8_t CC_E  = 0x84u; // jz / je
    static constexpr uint8_t CC_NE = 0x85u; // jnz / jne
    static constexpr uint8_t CC_AE = 0x83u; // jae / jnb (unsigned >=)
    static constexpr uint8_t CC_LE = 0x8Eu; // jle (signed <=)
    static constexpr uint8_t CC_G  = 0x8Fu; // jg  (signed >)

    struct Fixup {
        size_t   disp32_off;
        uint32_t label_id;
    };

    std::vector<uint8_t> code;
    std::vector<size_t>  labels;
    std::vector<Fixup>   fixups;
    bool                 pad_jcc_erratum = NeedsJccErratumPad();
    bool                 failed          = false;

    static constexpr size_t kUnbound = ~size_t(0u);

    uint32_t NewLabel() {
        const uint32_t id = static_cast<uint32_t>(labels.size());
        labels.push_back(kUnbound);
        return id;
    }

    void Bind(uint32_t lbl) {
        if (lbl < labels.size()) {
            labels[lbl] = code.size();
        }
    }

    void B(uint8_t b0) { code.push_back(b0); }
    void B(uint8_t b0, uint8_t b1) { code.push_back(b0); code.push_back(b1); }
    void B(uint8_t b0, uint8_t b1, uint8_t b2) { code.push_back(b0); code.push_back(b1); code.push_back(b2); }
    void B(uint8_t b0, uint8_t b1, uint8_t b2, uint8_t b3) {
        code.push_back(b0); code.push_back(b1); code.push_back(b2); code.push_back(b3);
    }
    void B(uint8_t b0, uint8_t b1, uint8_t b2, uint8_t b3, uint8_t b4) {
        code.push_back(b0); code.push_back(b1); code.push_back(b2); code.push_back(b3); code.push_back(b4);
    }

    void I32(int32_t v) {
        const uint32_t u = static_cast<uint32_t>(v);
        B(static_cast<uint8_t>(u & 0xFFu),
          static_cast<uint8_t>((u >> 8) & 0xFFu),
          static_cast<uint8_t>((u >> 16) & 0xFFu),
          static_cast<uint8_t>((u >> 24) & 0xFFu));
    }

    void U64(uint64_t u) {
        I32(static_cast<int32_t>(u & 0xFFFFFFFFu));
        I32(static_cast<int32_t>(u >> 32));
    }

    void GuardJccBoundary(size_t insn_len) {
        if (!pad_jcc_erratum) return;
        const size_t pos = code.size();
        const size_t end = pos + insn_len;
        if ((end & 31u) == 0u || ((pos >> 5) != ((end - 1u) >> 5))) {
            size_t pad = 32u - (pos & 31u);
            while (pad > 0u) {
                B(0x90u);
                --pad;
            }
        }
    }

    void EmitJmp(uint32_t lbl) {
        GuardJccBoundary(5u);
        B(0xE9u);
        fixups.push_back({code.size(), lbl});
        I32(0);
    }

    void EmitJcc(uint8_t cc2, uint32_t lbl) {
        GuardJccBoundary(6u);
        B(0x0Fu, cc2);
        fixups.push_back({code.size(), lbl});
        I32(0);
    }

    bool ResolveFixups() {
        if (failed) return false;
        for (const Fixup& fx : fixups) {
            if (fx.label_id >= labels.size() || labels[fx.label_id] == kUnbound) {
                failed = true;
                return false;
            }
            const intptr_t rel = static_cast<intptr_t>(labels[fx.label_id]) -
                                 static_cast<intptr_t>(fx.disp32_off + 4u);
            if (rel < -2147483647LL || rel > 2147483647LL) {
                failed = true;
                return false;
            }
            const int32_t r32 = static_cast<int32_t>(rel);
            std::memcpy(code.data() + fx.disp32_off, &r32, 4u);
        }
        return true;
    }

    // Emits REX (if needed) + op + ModRM + disp for base in {RAX,RCX,RDX,RBX,RSI,RDI,R8} (never RSP/RBP)
    void EmitRmDisp(bool rex_w, uint8_t op, uint8_t reg_field, uint8_t base, int32_t disp) {
        const uint8_t rex = static_cast<uint8_t>(
            (rex_w ? 0x48u : 0x40u) | ((reg_field >> 3) << 2) | (base >> 3));
        if (rex != 0x40u) B(rex);
        B(op);
        const uint8_t r3 = static_cast<uint8_t>((reg_field & 7u) << 3);
        const uint8_t b3 = static_cast<uint8_t>(base & 7u);
        if (disp == 0) {
            B(static_cast<uint8_t>(0x00u | r3 | b3));
        } else if (disp >= -128 && disp <= 127) {
            B(static_cast<uint8_t>(0x40u | r3 | b3), static_cast<uint8_t>(static_cast<int8_t>(disp)));
        } else {
            B(static_cast<uint8_t>(0x80u | r3 | b3));
            I32(disp);
        }
    }

    void MovR64Imm64(uint8_t dst, uint64_t imm) {
        const uint8_t rex = static_cast<uint8_t>(0x48u | (dst >> 3));
        B(rex, static_cast<uint8_t>(0xB8u + (dst & 7u)));
        U64(imm);
    }

    void MovR64Mem(uint8_t dst, uint8_t base, int32_t disp) {
        EmitRmDisp(true, 0x8Bu, dst, base, disp);
    }

    void MovR32Mem(uint8_t dst, uint8_t base, int32_t disp) {
        EmitRmDisp(false, 0x8Bu, dst, base, disp);
    }

    void CmpMem32Imm32(uint8_t base, int32_t disp, int32_t imm) {
        if (imm >= -128 && imm <= 127) {
            EmitRmDisp(false, 0x83u, 7u, base, disp);
            B(static_cast<uint8_t>(static_cast<int8_t>(imm)));
        } else {
            EmitRmDisp(false, 0x81u, 7u, base, disp);
            I32(imm);
        }
    }

    void CmpMem64Zero(uint8_t base, int32_t disp) {
        EmitRmDisp(true, 0x83u, 7u, base, disp);
        B(0x00u);
    }

    void CmpMem8Imm8(uint8_t base, int32_t disp, uint8_t imm) {
        EmitRmDisp(false, 0x80u, 7u, base, disp);
        B(imm);
    }

    void EmitPrologue() {
        B(0xF3u, 0x0Fu, 0x1Eu, 0xFAu); // endbr64 (4)
        B(0x53u);                      // push rbx (5)
        B(0x56u);                      // push rsi (6)
        B(0x57u);                      // push rdi (7)
        B(0x48u, 0x83u, 0xECu, 0x20u); // sub rsp, 0x20 (11)
        B(0x48u, 0x89u, 0xD3u);        // mov rbx, rdx (scope)
        B(0x31u, 0xF6u);               // xor esi, esi
        B(0x31u, 0xFFu);               // xor edi, edi
    }

    void EmitEpilogue() {
        B(0x48u, 0x83u, 0xC4u, 0x20u); // add rsp, 0x20
        B(0x5Fu);                      // pop rdi
        B(0x5Eu);                      // pop rsi
        B(0x5Bu);                      // pop rbx
        B(0xC3u);                      // ret
    }
};

} // namespace ckit::jit
