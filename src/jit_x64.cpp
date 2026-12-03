#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <intrin.h>
#include "jit_x64.h"
#include "fixed_point.h"
#include "os_tune.h"
#include "compat_shield.h"
#include "virtual_arena.h"
#include <atomic>
#include <cstddef>
#include <cstring>
#include <vector>

namespace eu4_jit {

using namespace eu4_accel;

namespace {

static_assert(sizeof(std::atomic<VarChunk*>) == 8, "atomic ptr must be 8 bytes");
static_assert(sizeof(std::atomic<uint8_t>) == 1, "atomic u8 must be 1 byte");

constexpr int32_t kOffHasDirty = static_cast<int32_t>(offsetof(FlatTable, has_dirty));
static_assert(kOffHasDirty >= 0 && kOffHasDirty < 128, "has_dirty must fit in disp8");
constexpr int32_t kOffChunks   = static_cast<int32_t>(offsetof(FlatTable, chunks));
constexpr int32_t kOffPresent  = static_cast<int32_t>(offsetof(VarChunk, present));
constexpr int32_t kOffDirty    = static_cast<int32_t>(offsetof(VarChunk, dirty));

constexpr int32_t kRtAllocChunk  = static_cast<int32_t>(offsetof(JitRuntime, alloc_chunk));
constexpr int32_t kRtDivZero     = static_cast<int32_t>(offsetof(JitRuntime, div_zero_cb));
constexpr int32_t kRtNativeChild = static_cast<int32_t>(offsetof(JitRuntime, native_child_cb));
constexpr int32_t kRtNativeTrig  = static_cast<int32_t>(offsetof(JitRuntime, native_trig_cb));
constexpr int32_t kRtProvFlag    = static_cast<int32_t>(offsetof(JitRuntime, prov_flag_cb));
constexpr int32_t kRtCountryFlag = static_cast<int32_t>(offsetof(JitRuntime, country_flag_cb));
constexpr int32_t kRtSqrt        = static_cast<int32_t>(offsetof(JitRuntime, sqrt_cb));

bool NeedsJccErratumPad() {
    static std::atomic<int> s_needs{-1};
    int cached = s_needs.load(std::memory_order_acquire);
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
        uint32_t eax = static_cast<uint32_t>(regs[0]);
        uint32_t fam = (eax >> 8) & 0xFu;
        uint32_t mod = ((eax >> 4) & 0xFu) | (((eax >> 16) & 0xFu) << 4);
        if (fam == 6u && (mod == 0x4Eu || mod == 0x5Eu || mod == 0x8Eu ||
                          mod == 0x9Eu || mod == 0xA5u || mod == 0xA6u)) {
            needs = true;
        }
    }
    s_needs.store(needs ? 1 : 0, std::memory_order_release);
    return needs;
}

// W^X Dual-Mapped JIT Code Slab (backed by eng::mem::WxDualMap)
struct JitSlab {
    eng::mem::WxDualMap mem{};
    uint8_t* rw_base = nullptr;
    uint8_t* rx_base = nullptr;
    size_t   cap     = 0;
    size_t   used    = 0;
    bool     wx_dual = false;

    PVOID            grow_tbl   = nullptr;
    RUNTIME_FUNCTION* rf_arr    = nullptr;
    DWORD            rf_cnt     = 0;
    DWORD            rf_max     = 0;
    uint32_t         unwind_block_rva = 0;
    uint32_t         unwind_trig_rva  = 0;
};

using FnRtlAddGrowableFunctionTable  = DWORD(NTAPI*)(PVOID*, PRUNTIME_FUNCTION, DWORD, DWORD, ULONG_PTR, ULONG_PTR);
using FnRtlGrowFunctionTable         = VOID(NTAPI*)(PVOID, DWORD);

FnRtlAddGrowableFunctionTable g_fn_rtl_add_gft  = nullptr;
FnRtlGrowFunctionTable        g_fn_rtl_grow_gft = nullptr;
bool                          g_rtl_gft_probed  = false;

void EnsureRtlGrowableTableProbedLocked() noexcept {
    if (g_rtl_gft_probed) return;
    g_rtl_gft_probed = true;
    HMODULE hNt = GetModuleHandleW(L"ntdll.dll");
    if (hNt) {
        g_fn_rtl_add_gft  = reinterpret_cast<FnRtlAddGrowableFunctionTable>(GetProcAddress(hNt, "RtlAddGrowableFunctionTable"));
        g_fn_rtl_grow_gft = reinterpret_cast<FnRtlGrowFunctionTable>(GetProcAddress(hNt, "RtlGrowFunctionTable"));
    }
}

SRWLOCK g_code_lock = SRWLOCK_INIT;
JitSlab* g_cur_slab = nullptr;
std::vector<JitSlab*> g_all_slabs;
constexpr size_t kCodeSlabBytes = 2 * 1024 * 1024;
constexpr DWORD  kMaxFuncsPerSlab = 8192;

std::atomic<uint64_t> g_jit_compiled{0};
std::atomic<uint64_t> g_jit_trig_compiled{0};
std::atomic<uint64_t> g_jit_bytes{0};
std::atomic<bool>     g_wx_dual_active{false};

struct UnwindInfoBlock {
    uint8_t  ver_flags;
    uint8_t  prolog_sz;
    uint8_t  code_cnt;
    uint8_t  frame_reg;
    uint16_t codes[10];
};

struct UnwindInfoTrig {
    uint8_t  ver_flags;
    uint8_t  prolog_sz;
    uint8_t  code_cnt;
    uint8_t  frame_reg;
    uint16_t codes[4];
};

static inline uint16_t MakeUnwindCode(uint8_t prolog_off, uint8_t op, uint8_t info) {
    return static_cast<uint16_t>(prolog_off) | (static_cast<uint16_t>(op & 0x0F) << 8) | (static_cast<uint16_t>(info & 0x0F) << 12);
}

JitSlab* CreateNewSlabLocked(size_t min_bytes) {
    size_t sz = (min_bytes > kCodeSlabBytes) ? ((min_bytes + 65535) & ~size_t(65535)) : kCodeSlabBytes;
    auto* slab = new JitSlab();

    eng::mem::WxDualMap reg{};
    if (!eng::mem::AllocWxDualMap(sz, true, reg) || !reg.rx_base) {
        delete slab;
        return nullptr;
    }
    slab->mem     = reg;
    slab->cap     = reg.size;
    slab->rw_base = reg.rw_base;
    slab->rx_base = reg.rx_base;
    slab->wx_dual = reg.wx_dual;
    if (reg.wx_dual) {
        g_wx_dual_active.store(true, std::memory_order_release);
    }

    UnwindInfoBlock uib{};
    uib.ver_flags = 1;
    uib.prolog_sz = 16;
    uib.code_cnt  = 9;
    uib.frame_reg = 0;
    uib.codes[0] = MakeUnwindCode(16, 2 , (0x38 / 8) - 1);
    uib.codes[1] = MakeUnwindCode(12, 0 , 15);
    uib.codes[2] = MakeUnwindCode(10, 0, 14);
    uib.codes[3] = MakeUnwindCode(8,  0, 13);
    uib.codes[4] = MakeUnwindCode(6,  0, 12);
    uib.codes[5] = MakeUnwindCode(4,  0, 7);
    uib.codes[6] = MakeUnwindCode(3,  0, 6);
    uib.codes[7] = MakeUnwindCode(2,  0, 5);
    uib.codes[8] = MakeUnwindCode(1,  0, 3);
    uib.codes[9] = 0;

    UnwindInfoTrig uit{};
    uit.ver_flags = 1;
    uit.prolog_sz = 9;
    uit.code_cnt  = 4;
    uit.frame_reg = 0;
    uit.codes[0] = MakeUnwindCode(9, 2 , (0x20 / 8) - 1);
    uit.codes[1] = MakeUnwindCode(5, 0, 14);
    uit.codes[2] = MakeUnwindCode(3, 0, 13);
    uit.codes[3] = MakeUnwindCode(1, 0, 3);

    slab->unwind_block_rva = 0;
    memcpy(slab->rw_base + 0, &uib, sizeof(uib));
    slab->unwind_trig_rva = 32;
    memcpy(slab->rw_base + 32, &uit, sizeof(uit));
    slab->used = 64;

    eu4_compat::RegisterSelfCodeRange(reinterpret_cast<uintptr_t>(slab->rx_base), slab->cap);

    EnsureRtlGrowableTableProbedLocked();
    if (g_fn_rtl_add_gft) {
        slab->rf_arr = new RUNTIME_FUNCTION[kMaxFuncsPerSlab]{};
        slab->rf_max = kMaxFuncsPerSlab;
        slab->rf_cnt = 0;
        uintptr_t rx_u = reinterpret_cast<uintptr_t>(slab->rx_base);
        if (g_fn_rtl_add_gft(&slab->grow_tbl, slab->rf_arr, 0, slab->rf_max, rx_u, rx_u + slab->cap) != 0) {
            delete[] slab->rf_arr;
            slab->rf_arr = nullptr;
            slab->grow_tbl = nullptr;
        }
    }

    g_all_slabs.push_back(slab);
    return slab;
}

void* CommitJitCode(const uint8_t* code_bytes, size_t len, bool is_trig) {
    AcquireSRWLockExclusive(&g_code_lock);
    size_t aligned = g_cur_slab ? ((g_cur_slab->used + 31) & ~size_t(31)) : 0;
    if (!g_cur_slab || aligned + len > g_cur_slab->cap ||
        (g_cur_slab->grow_tbl && g_cur_slab->rf_cnt >= g_cur_slab->rf_max)) {
        g_cur_slab = CreateNewSlabLocked(len + 128);
        if (!g_cur_slab) {
            ReleaseSRWLockExclusive(&g_code_lock);
            return nullptr;
        }
        aligned = (g_cur_slab->used + 31) & ~size_t(31);
    }

    uint8_t* rw_dst = g_cur_slab->rw_base + aligned;
    uint8_t* rx_dst = g_cur_slab->rx_base + aligned;
    memcpy(rw_dst, code_bytes, len);
    g_cur_slab->used = aligned + len;
    FlushInstructionCache(GetCurrentProcess(), rx_dst, len);

    if (g_cur_slab->grow_tbl && g_cur_slab->rf_arr && g_cur_slab->rf_cnt < g_cur_slab->rf_max) {
        RUNTIME_FUNCTION& rf = g_cur_slab->rf_arr[g_cur_slab->rf_cnt++];
        rf.BeginAddress = static_cast<DWORD>(aligned);
        rf.EndAddress   = static_cast<DWORD>(aligned + len);
        rf.UnwindData   = is_trig ? g_cur_slab->unwind_trig_rva : g_cur_slab->unwind_block_rva;
        if (g_fn_rtl_grow_gft) g_fn_rtl_grow_gft(g_cur_slab->grow_tbl, g_cur_slab->rf_cnt);
    }

    ReleaseSRWLockExclusive(&g_code_lock);
    return rx_dst;
}

inline eng::fixed::SignedDivMagic ComputeSignedMagicPos(uint64_t d) {
    return eng::fixed::ComputeSignedDivMagic64(d);
}

struct X64Asm {
    std::vector<uint8_t> code;
    std::vector<uint8_t> cold;

    int32_t cached_dst_ci = -1;
    bool    cached_dst_nonnull = false;
    int32_t cached_rd_ci = -1;
    int32_t live_dst_var_id = -1;
    bool    has_cold_oom_ret = false;
    size_t  cold_oom_ret_off = 0;
    bool    pad_jcc_erratum  = NeedsJccErratumPad();

    // Pending single-writer bitmap coalescing inside a basic block
    int32_t  dirty_ci = -1;
    uint64_t dirty_bits[kChunkWords]{};
    bool     block_wrote_any = false;

    struct Fixup {
        size_t   disp32_off;
        uint32_t target_ip;
    };
    std::vector<Fixup> fixups;

    struct HotColdFixup {
        bool   from_cold;
        size_t disp32_off;
        size_t target_off;
    };
    std::vector<HotColdFixup> hc_fixups;

    void FlushPendingDirtyBits() {
        if (dirty_ci < 0) return;
        for (uint32_t w = 0; w < kChunkWords; ++w) {
            uint64_t mask = dirty_bits[w];
            if (mask == 0) continue;
            int32_t pres_off  = kOffPresent + static_cast<int32_t>(w * 8);
            int32_t dirty_off = kOffDirty   + static_cast<int32_t>(w * 8);
            // Single-writer: NO 0xF0 LOCK prefix! Plain L1 store-forwarding OR!
            if (mask < 0x80000000ULL) {
                B(0x49, 0x81, 0x8A); I32(pres_off);  I32(static_cast<int32_t>(mask));
                B(0x49, 0x81, 0x8A); I32(dirty_off); I32(static_cast<int32_t>(mask));
            } else {
                B(0x48, 0xB9); U64(mask);
                B(0x49, 0x09, 0x8A); I32(pres_off);
                B(0x49, 0x09, 0x8A); I32(dirty_off);
            }
            dirty_bits[w] = 0;
        }
        B(0x41, 0xC6, 0x44, 0x24); B(static_cast<uint8_t>(kOffHasDirty), 1);
        dirty_ci = -1;
    }

    void InvalidateChunkCache() {
        FlushPendingDirtyBits();
        cached_dst_ci = -1;
        cached_dst_nonnull = false;
        cached_rd_ci = -1;
        live_dst_var_id = -1;
    }

    void B(uint8_t b) { code.push_back(b); }
    void B(uint8_t b0, uint8_t b1) { code.push_back(b0); code.push_back(b1); }
    void B(uint8_t b0, uint8_t b1, uint8_t b2) { code.push_back(b0); code.push_back(b1); code.push_back(b2); }
    void B(uint8_t b0, uint8_t b1, uint8_t b2, uint8_t b3) {
        code.push_back(b0); code.push_back(b1); code.push_back(b2); code.push_back(b3);
    }
    void B(uint8_t b0, uint8_t b1, uint8_t b2, uint8_t b3, uint8_t b4) {
        code.push_back(b0); code.push_back(b1); code.push_back(b2); code.push_back(b3); code.push_back(b4);
    }
    void I32(int32_t v) {
        uint32_t u = static_cast<uint32_t>(v);
        B(static_cast<uint8_t>(u), static_cast<uint8_t>(u >> 8),
          static_cast<uint8_t>(u >> 16), static_cast<uint8_t>(u >> 24));
    }
    void U64(uint64_t u) {
        I32(static_cast<int32_t>(u & 0xFFFFFFFFu));
        I32(static_cast<int32_t>(u >> 32));
    }

    void CB(uint8_t b) { cold.push_back(b); }
    void CB(uint8_t b0, uint8_t b1) { cold.push_back(b0); cold.push_back(b1); }
    void CB(uint8_t b0, uint8_t b1, uint8_t b2) { cold.push_back(b0); cold.push_back(b1); cold.push_back(b2); }
    void CB(uint8_t b0, uint8_t b1, uint8_t b2, uint8_t b3) {
        cold.push_back(b0); cold.push_back(b1); cold.push_back(b2); cold.push_back(b3);
    }
    void CI32(int32_t v) {
        uint32_t u = static_cast<uint32_t>(v);
        CB(static_cast<uint8_t>(u), static_cast<uint8_t>(u >> 8),
           static_cast<uint8_t>(u >> 16), static_cast<uint8_t>(u >> 24));
    }
    size_t ColdJcc8(uint8_t op) { CB(op, 0); return cold.size() - 1; }
    size_t ColdJmp8() { CB(0xEB, 0); return cold.size() - 1; }
    void ColdPatch8(size_t disp_off) {
        intptr_t diff = static_cast<intptr_t>(cold.size()) - static_cast<intptr_t>(disp_off + 1);
        cold[disp_off] = static_cast<uint8_t>(static_cast<int8_t>(diff));
    }

    // Intel JCC Erratum (Skylake/CoffeeLake/CometLake) 32-byte boundary mitigation:
    // ensure a jump instruction of `insn_len` bytes never ends on or crosses a 32-byte boundary!
    void GuardJccBoundary(size_t insn_len) {
        if (!pad_jcc_erratum) return;
        size_t pos = code.size();
        size_t end = pos + insn_len;
        if ((end & 31u) == 0u || ((pos >> 5) != ((end - 1u) >> 5))) {
            size_t pad = 32u - (pos & 31u);
            while (pad > 0) {
                B(0x90);
                --pad;
            }
        }
    }

    size_t EmitJcc8(uint8_t op) { GuardJccBoundary(2); B(op, 0); return code.size() - 1; }
    size_t EmitJmp8() { GuardJccBoundary(2); B(0xEB, 0); return code.size() - 1; }
    void Patch8(size_t disp_off) {
        intptr_t diff = static_cast<intptr_t>(code.size()) - static_cast<intptr_t>(disp_off + 1);
        code[disp_off] = static_cast<uint8_t>(static_cast<int8_t>(diff));
    }

    void EmitJmpIp(uint32_t target_ip) {
        GuardJccBoundary(5);
        B(0xE9);
        fixups.push_back({code.size(), target_ip});
        I32(0);
    }
    void EmitJccIp(uint8_t op2, uint32_t target_ip) {
        GuardJccBoundary(6);
        B(0x0F, op2);
        fixups.push_back({code.size(), target_ip});
        I32(0);
    }

    void EmitHotJccToCold(uint8_t op2, size_t cold_target) {
        GuardJccBoundary(6);
        B(0x0F, op2);
        hc_fixups.push_back({false, code.size(), cold_target});
        I32(0);
    }

    void EmitColdJmpToHot(size_t hot_target) {
        CB(0xE9);
        hc_fixups.push_back({true, cold.size(), hot_target});
        CI32(0);
    }

    void EmitPrologue() {
        B(0x53);
        B(0x55);
        B(0x56);
        B(0x57);
        B(0x41, 0x54);
        B(0x41, 0x55);
        B(0x41, 0x56);
        B(0x41, 0x57);
        B(0x48, 0x83, 0xEC, 0x38);
        B(0x49, 0x89, 0xCC);
        B(0x49, 0x89, 0xD5);
        B(0x4D, 0x89, 0xC6);
        B(0x4D, 0x89, 0xCF);
        B(0x48, 0x8B, 0x9C, 0x24); I32(0xA0);
    }

    void EmitEpilogue() {
        FlushPendingDirtyBits();
        B(0x48, 0x83, 0xC4, 0x38);
        B(0x41, 0x5F);
        B(0x41, 0x5E);
        B(0x41, 0x5D);
        B(0x41, 0x5C);
        B(0x5F);
        B(0x5E);
        B(0x5D);
        B(0x5B);
        B(0xC3);
    }

    void EmitLoadValFromReg(bool is_r11, int32_t val_off) {
        uint8_t rm = is_r11 ? 3 : 2;
        if (val_off == 0) {
            B(0x41, 0x8B, rm);
        } else if (val_off >= -128 && val_off <= 127) {
            B(0x41, 0x8B, static_cast<uint8_t>(0x40 | rm), static_cast<uint8_t>(val_off));
        } else {
            B(0x41, 0x8B, static_cast<uint8_t>(0x80 | rm)); I32(val_off);
        }
    }

    void EmitStoreValToR10(int32_t val_off) {
        if (val_off == 0) {
            B(0x41, 0x89, 0x02);
        } else if (val_off >= -128 && val_off <= 127) {
            B(0x41, 0x89, 0x42, static_cast<uint8_t>(val_off));
        } else {
            B(0x41, 0x89, 0x82); I32(val_off);
        }
    }

    void EmitReadVar(bool use_rd, uint16_t var_id) {
        if (!use_rd && live_dst_var_id == static_cast<int32_t>(var_id)) {
            return;
        }
        live_dst_var_id = -1;

        int32_t ci = static_cast<int32_t>(var_id >> kChunkShift);
        int32_t val_off = static_cast<int32_t>((var_id & kChunkMask) * 4);
        int32_t ch_off = kOffChunks + ci * 8;

        if (!use_rd) {
            if (cached_dst_ci == ci) {
                if (cached_dst_nonnull) {
                    EmitLoadValFromReg(false, val_off);
                    return;
                }
                B(0x31, 0xC0);
                B(0x4D, 0x85, 0xD2);
                size_t jz = EmitJcc8(0x74);
                EmitLoadValFromReg(false, val_off);
                Patch8(jz);
                return;
            }
            if (dirty_ci >= 0 && dirty_ci != ci) FlushPendingDirtyBits();
            B(0x4D, 0x8B, 0x94, 0x24); I32(ch_off);
            cached_dst_ci = ci;
            cached_dst_nonnull = false;
            B(0x31, 0xC0);
            B(0x4D, 0x85, 0xD2);
            size_t jz = EmitJcc8(0x74);
            EmitLoadValFromReg(false, val_off);
            Patch8(jz);
            return;
        }

        if (cached_rd_ci == ci) {
            B(0x31, 0xC0);
            B(0x4D, 0x85, 0xDB);
            size_t jz = EmitJcc8(0x74);
            EmitLoadValFromReg(true, val_off);
            Patch8(jz);
            return;
        }

        B(0x45, 0x31, 0xDB);
        B(0x4D, 0x85, 0xED);
        size_t jz_rd = EmitJcc8(0x74);
        B(0x4D, 0x8B, 0x9D); I32(ch_off);
        Patch8(jz_rd);
        cached_rd_ci = ci;

        B(0x31, 0xC0);
        B(0x4D, 0x85, 0xDB);
        size_t jz_ch = EmitJcc8(0x74);
        EmitLoadValFromReg(true, val_off);
        Patch8(jz_ch);
    }

    // Hot path: if r10 == null -> jump to cold alloc_chunk stub (never executed after warm-up!).
    // Coalesces non-atomic present/dirty bit writes across consecutive ops in the same chunk!
    void EmitWriteVar(uint16_t var_id) {
        int32_t ci = static_cast<int32_t>(var_id >> kChunkShift);
        uint32_t slot = var_id & kChunkMask;
        int32_t ch_off = kOffChunks + ci * 8;
        int32_t val_off = static_cast<int32_t>(slot * 4);
        uint32_t w = slot >> 6;
        uint64_t bit = 1ULL << (slot & 63);

        if (dirty_ci >= 0 && dirty_ci != ci) {
            FlushPendingDirtyBits();
        }

        bool already_nonnull = (cached_dst_ci == ci && cached_dst_nonnull);
        if (!already_nonnull) {
            if (cached_dst_ci != ci) {
                B(0x4D, 0x8B, 0x94, 0x24); I32(ch_off);
            }
            size_t cold_alloc = cold.size();
            B(0x4D, 0x85, 0xD2);
            EmitHotJccToCold(0x84, cold_alloc);
            size_t hot_resume = code.size();

            CB(0x89, 0xC5);
            CB(0x4C, 0x89, 0xE1);
            CB(0xBA); CI32(ci);
            CB(0xFF, 0x53, static_cast<uint8_t>(kRtAllocChunk));
            CB(0x49, 0x89, 0xC2);
            CB(0x89, 0xE8);
            CB(0x4D, 0x85, 0xD2);
            size_t cold_jz_fail = ColdJcc8(0x74);
            EmitColdJmpToHot(hot_resume);
            ColdPatch8(cold_jz_fail);
            if (!has_cold_oom_ret) {
                has_cold_oom_ret = true;
                cold_oom_ret_off = cold.size();
                CB(0x48, 0x83, 0xC4, 0x38);
                CB(0x41, 0x5F);
                CB(0x41, 0x5E);
                CB(0x41, 0x5D);
                CB(0x41, 0x5C);
                CB(0x5F);
                CB(0x5E);
                CB(0x5D);
                CB(0x5B);
                CB(0xC3);
            } else {
                intptr_t rel = static_cast<intptr_t>(cold_oom_ret_off) - static_cast<intptr_t>(cold.size() + 5);
                CB(0xE9); CI32(static_cast<int32_t>(rel));
            }

            EmitStoreValToR10(val_off);

            cached_dst_ci = ci;
            cached_dst_nonnull = true;
            cached_rd_ci = -1;
        } else {
            EmitStoreValToR10(val_off);
        }

        dirty_ci = ci;
        dirty_bits[w] |= bit;
        block_wrote_any = true;
        live_dst_var_id = static_cast<int32_t>(var_id);
    }

    void EmitFixedAdd() {
        B(0x89, 0xC1);
        B(0x01, 0xD0);
        size_t cold_ov = cold.size();
        EmitHotJccToCold(0x80, cold_ov);
        size_t hot_done = code.size();

        CB(0x85, 0xC9);
        size_t jle_neg = ColdJcc8(0x7E);
        CB(0xB8); CI32(0x7FFFFFFF);
        EmitColdJmpToHot(hot_done);
        ColdPatch8(jle_neg);
        CB(0x85, 0xC0);
        size_t jle_done = ColdJcc8(0x7E);
        CB(0xB8); CI32(static_cast<int32_t>(0x80000000u));
        ColdPatch8(jle_done);
        EmitColdJmpToHot(hot_done);
    }

    void EmitFixedSub() {
        B(0x89, 0xC1);
        B(0x29, 0xD0);
        size_t cold_ov = cold.size();
        EmitHotJccToCold(0x80, cold_ov);
        size_t hot_done = code.size();

        CB(0x85, 0xC9);
        size_t jle_neg = ColdJcc8(0x7E);
        CB(0xB8); CI32(0x7FFFFFFF);
        EmitColdJmpToHot(hot_done);
        ColdPatch8(jle_neg);
        CB(0x85, 0xC0);
        size_t jle_done = ColdJcc8(0x7E);
        CB(0xB8); CI32(static_cast<int32_t>(0x80000000u));
        ColdPatch8(jle_done);
        EmitColdJmpToHot(hot_done);
    }

    void EmitMulDivColdClamp(bool check_b_zero, size_t hot_done) {
        if (check_b_zero) {
            CB(0x85, 0xF6);
            size_t jz1 = ColdJcc8(0x74);
            CB(0x85, 0xFF);
            size_t jz2 = ColdJcc8(0x74);
            CB(0x89, 0xF1);
            CB(0x31, 0xF9);
            size_t js_diff = ColdJcc8(0x78);
            CB(0x85, 0xC0);
            size_t jge_d = ColdJcc8(0x7D);
            CB(0xB8); CI32(0x7FFFFFFF);
            EmitColdJmpToHot(hot_done);
            ColdPatch8(js_diff);
            CB(0x85, 0xC0);
            size_t jle_d = ColdJcc8(0x7E);
            CB(0xB8); CI32(static_cast<int32_t>(0x80000000u));
            ColdPatch8(jle_d);
            ColdPatch8(jge_d);
            ColdPatch8(jz2);
            ColdPatch8(jz1);
            EmitColdJmpToHot(hot_done);
        } else {
            CB(0x85, 0xF6);
            size_t jz1 = ColdJcc8(0x74);
            CB(0x89, 0xF1);
            CB(0x31, 0xF9);
            size_t js_diff = ColdJcc8(0x78);
            CB(0x85, 0xC0);
            size_t jge_d = ColdJcc8(0x7D);
            CB(0xB8); CI32(0x7FFFFFFF);
            EmitColdJmpToHot(hot_done);
            ColdPatch8(js_diff);
            CB(0x85, 0xC0);
            size_t jle_d = ColdJcc8(0x7E);
            CB(0xB8); CI32(static_cast<int32_t>(0x80000000u));
            ColdPatch8(jle_d);
            ColdPatch8(jge_d);
            ColdPatch8(jz1);
            EmitColdJmpToHot(hot_done);
        }
    }

    void EmitFixedMul() {
        constexpr auto kGm1000 = eng::fixed::ComputeSignedDivMagic64(1000ULL);
        B(0x89, 0xC6);
        B(0x48, 0x63, 0xC0);
        B(0x48, 0x63, 0xD7);
        B(0x48, 0x0F, 0xAF, 0xC2);
        B(0x49, 0x89, 0xC0);
        B(0x48, 0xB9); U64(kGm1000.magic);
        B(0x48, 0xF7, 0xE9);
        B(0x48, 0xC1, 0xFA, kGm1000.shift);
        B(0x49, 0xC1, 0xE8, 0x3F);
        B(0x4A, 0x8D, 0x04, 0x02);
        B(0x48, 0x63, 0xC8);
        B(0x48, 0x39, 0xC1);
        size_t cold_ov = cold.size();
        EmitHotJccToCold(0x85, cold_ov);
        size_t hot_done = code.size();
        EmitMulDivColdClamp(true, hot_done);
    }

    void EmitFixedDivImm(int32_t d_in) {
        int32_t d = (d_in == 0) ? 1 : d_in;
        if (d == 1000) {
            return;
        }
        B(0x89, 0xC6);
        B(0xBF); I32(d);

        uint64_t abs_d = (d < 0) ? static_cast<uint64_t>(-static_cast<int64_t>(d)) : static_cast<uint64_t>(d);
        bool neg_d = (d < 0);

        if ((1000ULL % abs_d) == 0ULL) {
            int32_t k = static_cast<int32_t>(1000ULL / abs_d);
            if (neg_d) k = -k;
            B(0x48, 0x63, 0xC0);
            B(0x48, 0x69, 0xC0); I32(k);
        } else {
            B(0x48, 0x63, 0xC0);
            B(0x48, 0x69, 0xC0); I32(1000);
            if ((abs_d & (abs_d - 1ULL)) == 0ULL) {
                unsigned long k = 0;
                _BitScanForward64(&k, abs_d);
                B(0x48, 0x99);
                B(0x48, 0xC1, 0xEA, static_cast<uint8_t>(64 - k));
                B(0x48, 0x01, 0xD0);
                B(0x48, 0xC1, 0xF8, static_cast<uint8_t>(k));
            } else {
                const auto sm = ComputeSignedMagicPos(abs_d);
                B(0x49, 0x89, 0xC0);
                B(0x48, 0xB9); U64(sm.magic);
                B(0x48, 0xF7, 0xE9);
                if (sm.add_num) {
                    B(0x4C, 0x01, 0xC2);
                }
                if (sm.shift > 0) {
                    B(0x48, 0xC1, 0xFA, sm.shift);
                }
                B(0x49, 0xC1, 0xE8, 0x3F);
                B(0x4A, 0x8D, 0x04, 0x02);
            }
            if (neg_d) {
                B(0x48, 0xF7, 0xD8);
            }
        }

        if (abs_d <= 1000ULL) {
            if (abs_d <= 999ULL) {
                B(0x48, 0x63, 0xC8);
                B(0x48, 0x39, 0xC1);
                size_t cold_ov = cold.size();
                EmitHotJccToCold(0x85, cold_ov);
                size_t hot_done = code.size();
                EmitMulDivColdClamp(false, hot_done);
            }
        }
    }

    void EmitFixedDivNonZero() {
        B(0x89, 0xC6);
        B(0x48, 0x63, 0xC0);
        B(0x48, 0x69, 0xC0); I32(1000);
        B(0x48, 0x99);
        B(0x48, 0x63, 0xCF);
        B(0x48, 0xF7, 0xF9);
        B(0x8D, 0x8F); I32(999);
        B(0x81, 0xF9); I32(1998);
        size_t ja_ok = EmitJcc8(0x77);
        B(0x48, 0x63, 0xC8);
        B(0x48, 0x39, 0xC1);
        size_t cold_ov = cold.size();
        EmitHotJccToCold(0x85, cold_ov);
        Patch8(ja_ok);
        size_t hot_done = code.size();
        EmitMulDivColdClamp(false, hot_done);
    }

    void EmitFixedRoundImm(int32_t mode) {
        constexpr auto kGm1000 = eng::fixed::ComputeSignedDivMagic64(1000ULL);
        if (mode == 0) {
            B(0x8D, 0x90); I32(500);
            B(0x8D, 0x88); I32(-500);
            B(0x85, 0xC0);
            B(0x0F, 0x48, 0xD1);
            B(0x48, 0x63, 0xC2);
            B(0x49, 0x89, 0xC0);
            B(0x48, 0xB9); U64(kGm1000.magic);
            B(0x48, 0xF7, 0xE9);
            B(0x48, 0xC1, 0xFA, kGm1000.shift);
            B(0x49, 0xC1, 0xE8, 0x3F);
            B(0x4A, 0x8D, 0x04, 0x02);
            B(0x69, 0xC0); I32(1000);
            return;
        }
        B(0x89, 0xC6);
        B(0x48, 0x63, 0xC0);
        B(0x49, 0x89, 0xC0);
        B(0x48, 0xB9); U64(kGm1000.magic);
        B(0x48, 0xF7, 0xE9);
        B(0x48, 0xC1, 0xFA, kGm1000.shift);
        B(0x49, 0xC1, 0xE8, 0x3F);
        B(0x4A, 0x8D, 0x04, 0x02);
        B(0x69, 0xC0); I32(1000);
        B(0x89, 0xF2);
        B(0x29, 0xC2);
        if (mode > 0) {
            B(0x85, 0xD2);
            size_t jle_skip = EmitJcc8(0x7E);
            B(0x05); I32(1000);
            Patch8(jle_skip);
        } else {
            B(0x85, 0xD2);
            size_t jge_skip = EmitJcc8(0x7D);
            B(0x2D); I32(1000);
            Patch8(jge_skip);
        }
    }

    void EmitFixedMod() {
        B(0x85, 0xFF);
        size_t jnz1 = EmitJcc8(0x75);
        B(0x31, 0xC0);
        size_t jmp_done1 = EmitJmp8();
        Patch8(jnz1);
        B(0x83, 0xFF, 0xFF);
        size_t jne2 = EmitJcc8(0x75);
        B(0x3D); I32(static_cast<int32_t>(0x80000000u));
        size_t jne3 = EmitJcc8(0x75);
        B(0x31, 0xC0);
        size_t jmp_done2 = EmitJmp8();
        Patch8(jne2);
        Patch8(jne3);
        B(0x99);
        B(0xF7, 0xFF);
        B(0x89, 0xD0);
        Patch8(jmp_done2);
        Patch8(jmp_done1);
    }

    void EmitCall5Helper(void* first_arg_ptr, uint8_t rt_off) {
        FlushPendingDirtyBits();
        B(0x48, 0xB9); U64(reinterpret_cast<uint64_t>(first_arg_ptr));
        B(0x4C, 0x89, 0xF2);
        B(0x4D, 0x89, 0xF8);
        B(0x4D, 0x89, 0xE1);
        B(0x4C, 0x89, 0x6C, 0x24, 0x20);
        B(0xFF, 0x53, rt_off);
        InvalidateChunkCache();
    }

    void FinalizeColdSplit() {
        if (cold.empty()) return;
        while ((code.size() & 15u) != 0u) B(0xCC);
        size_t cold_base = code.size();
        code.insert(code.end(), cold.begin(), cold.end());

        for (const auto& f : hc_fixups) {
            size_t src_disp_off = f.from_cold ? (cold_base + f.disp32_off) : f.disp32_off;
            size_t dst_off      = f.from_cold ? f.target_off : (cold_base + f.target_off);
            int32_t rel = static_cast<int32_t>(static_cast<intptr_t>(dst_off) - static_cast<intptr_t>(src_disp_off + 4));
            memcpy(code.data() + src_disp_off, &rel, 4);
        }
    }
};

// Basic-Block Mini-SSA Constant Folding (sound even when dst_tbl != rd_tbl!)
// Never alters control flow or target_ip indices (marks dead ops as MOP_JMP to self+1? No, uses skip bitmap!).
void OptimizeBlockMiniSsa(const MicroOp* in_ops, uint32_t count, const std::vector<uint8_t>& is_target,
                          std::vector<MicroOp>& out_ops, std::vector<uint8_t>& out_dead) {
    out_ops.assign(in_ops, in_ops + count);
    out_dead.assign(count, 0);

    struct KnownVar { uint16_t id; int32_t val; uint32_t def_ip; bool valid; };
    KnownVar kv[16]{};
    uint32_t kv_cnt = 0;

    auto clear_known = [&]() { kv_cnt = 0; };
    auto find_known = [&](uint16_t id) -> KnownVar* {
        for (uint32_t i = 0; i < kv_cnt; ++i) {
            if (kv[i].valid && kv[i].id == id) return &kv[i];
        }
        return nullptr;
    };
    auto set_known = [&](uint16_t id, int32_t val, uint32_t ip) {
        if (auto* p = find_known(id)) {
            p->val = val;
            p->def_ip = ip;
            return;
        }
        if (kv_cnt < 16) {
            kv[kv_cnt++] = {id, val, ip, true};
        }
    };
    auto kill_known = [&](uint16_t id) {
        if (auto* p = find_known(id)) p->valid = false;
    };

    for (uint32_t i = 0; i < count; ++i) {
        if (is_target[i]) clear_known();
        MicroOp& m = out_ops[i];
        switch (m.op) {
            case MOP_SET_IMM:
                if (auto* p = find_known(m.lhs_id)) {
                    out_dead[p->def_ip] = 1;
                }
                set_known(m.lhs_id, m.imm, i);
                break;

            case MOP_ADD_IMM:
                if (auto* p = find_known(m.lhs_id)) {
                    out_dead[p->def_ip] = 1;
                    m.op  = MOP_SET_IMM;
                    m.imm = eng::fixed::FixedAdd(p->val, m.imm);
                    p->val = m.imm;
                    p->def_ip = i;
                }
                break;

            case MOP_SUB_IMM:
                if (auto* p = find_known(m.lhs_id)) {
                    out_dead[p->def_ip] = 1;
                    m.op  = MOP_SET_IMM;
                    m.imm = eng::fixed::FixedSub(p->val, m.imm);
                    p->val = m.imm;
                    p->def_ip = i;
                }
                break;

            case MOP_MUL_IMM:
                if (auto* p = find_known(m.lhs_id)) {
                    out_dead[p->def_ip] = 1;
                    m.op  = MOP_SET_IMM;
                    m.imm = eng::fixed::FixedMul(p->val, m.imm);
                    p->val = m.imm;
                    p->def_ip = i;
                }
                break;

            case MOP_DIV_IMM:
                if (auto* p = find_known(m.lhs_id)) {
                    out_dead[p->def_ip] = 1;
                    int32_t d = (m.imm == 0) ? 1 : m.imm;
                    m.op  = MOP_SET_IMM;
                    m.imm = eng::fixed::FixedDiv(p->val, d);
                    p->val = m.imm;
                    p->def_ip = i;
                }
                break;

            case MOP_ROUND_IMM:
                if (auto* p = find_known(m.lhs_id)) {
                    out_dead[p->def_ip] = 1;
                    m.op  = MOP_SET_IMM;
                    m.imm = eng::fixed::FixedRound(p->val, m.imm);
                    p->val = m.imm;
                    p->def_ip = i;
                }
                break;

            case MOP_MOD_IMM:
                if (auto* p = find_known(m.lhs_id)) {
                    out_dead[p->def_ip] = 1;
                    m.op  = MOP_SET_IMM;
                    m.imm = eng::fixed::FixedMod(p->val, m.imm);
                    p->val = m.imm;
                    p->def_ip = i;
                }
                break;

            case MOP_SQRT:
                if (auto* p = find_known(m.lhs_id)) {
                    out_dead[p->def_ip] = 1;
                    m.op  = MOP_SET_IMM;
                    m.imm = eng::fixed::FixedSqrt(p->val);
                    p->val = m.imm;
                    p->def_ip = i;
                }
                break;

            case MOP_SET_VAR:
            case MOP_ADD_VAR:
            case MOP_SUB_VAR:
            case MOP_MUL_VAR:
            case MOP_DIV_VAR:
            case MOP_MOD_VAR:
                // Reading rhs_id from rd_tbl (which may alias dst_tbl) means rhs_id's prior store MUST survive!
                if (auto* pr = find_known(m.rhs_id)) pr->valid = false;
                kill_known(m.lhs_id);
                break;

            case MOP_JZ_CHECK_IMM:
            case MOP_JZ_ISEQ_IMM:
            case MOP_JZ_CHECK_VAR:
            case MOP_JZ_ISEQ_VAR:
            case MOP_JZ_PROV_FLAG:
            case MOP_JZ_COUNTRY_FLAG:
            case MOP_JZ_NATIVE_TRIG:
            case MOP_NATIVE_CHILD:
            case MOP_JMP:
                clear_known();
                break;

            default:
                clear_known();
                break;
        }
    }
}

}

JitBlockFn CompileBlockToX64(const MicroOp* ops, uint32_t count, bool direct_native_calls) {
    if (!ops || count == 0 || count > 16384) return nullptr;

    std::vector<uint8_t> is_target(count + 1, 0);
    for (uint32_t i = 0; i < count; ++i) {
        if (IsBranchMicroOp(ops[i].op, ops[i].flags)) {
            if (ops[i].target_ip <= count) is_target[ops[i].target_ip] = 1;
        }
    }

    std::vector<MicroOp> opt_ops;
    std::vector<uint8_t> dead;
    OptimizeBlockMiniSsa(ops, count, is_target, opt_ops, dead);

    X64Asm a;
    a.code.reserve(count * 24 + 64);
    a.cold.reserve(count * 16 + 64);
    std::vector<size_t> op_offsets(count + 1, 0);

    a.EmitPrologue();

    for (uint32_t i = 0; i < count; ++i) {
        if (is_target[i]) a.InvalidateChunkCache();
        op_offsets[i] = a.code.size();
        if (dead[i]) continue;
        const MicroOp& m = opt_ops[i];

        switch (m.op) {
            case MOP_SET_IMM:
                a.live_dst_var_id = -1;
                a.B(0xB8); a.I32(m.imm);
                a.EmitWriteVar(m.lhs_id);
                break;

            case MOP_SET_VAR:
                a.EmitReadVar(true, m.rhs_id);
                a.EmitWriteVar(m.lhs_id);
                break;

            case MOP_ADD_IMM:
                a.EmitReadVar(false, m.lhs_id);
                a.B(0xBA); a.I32(m.imm);
                a.EmitFixedAdd();
                a.EmitWriteVar(m.lhs_id);
                break;

            case MOP_ADD_VAR:
                a.EmitReadVar(true, m.rhs_id);
                a.B(0x89, 0xC7);
                a.EmitReadVar(false, m.lhs_id);
                a.B(0x89, 0xFA);
                a.EmitFixedAdd();
                a.EmitWriteVar(m.lhs_id);
                break;

            case MOP_SUB_IMM:
                a.EmitReadVar(false, m.lhs_id);
                a.B(0xBA); a.I32(m.imm);
                a.EmitFixedSub();
                a.EmitWriteVar(m.lhs_id);
                break;

            case MOP_SUB_VAR:
                a.EmitReadVar(true, m.rhs_id);
                a.B(0x89, 0xC7);
                a.EmitReadVar(false, m.lhs_id);
                a.B(0x89, 0xFA);
                a.EmitFixedSub();
                a.EmitWriteVar(m.lhs_id);
                break;

            case MOP_MUL_IMM:
                a.EmitReadVar(false, m.lhs_id);
                a.B(0xBF); a.I32(m.imm);
                a.EmitFixedMul();
                a.EmitWriteVar(m.lhs_id);
                break;

            case MOP_MUL_VAR:
                a.EmitReadVar(true, m.rhs_id);
                a.B(0x89, 0xC7);
                a.EmitReadVar(false, m.lhs_id);
                a.EmitFixedMul();
                a.EmitWriteVar(m.lhs_id);
                break;

            case MOP_DIV_IMM:
                a.EmitReadVar(false, m.lhs_id);
                a.EmitFixedDivImm(m.imm);
                a.EmitWriteVar(m.lhs_id);
                break;

            case MOP_DIV_VAR:
                a.EmitReadVar(true, m.rhs_id);
                a.B(0x89, 0xC7);
                a.B(0xB9); a.I32(1);
                a.B(0x85, 0xFF);
                a.B(0x0F, 0x44, 0xF9);
                a.EmitReadVar(false, m.lhs_id);
                a.EmitFixedDivNonZero();
                a.EmitWriteVar(m.lhs_id);
                break;

            case MOP_ROUND_IMM:
                a.EmitReadVar(false, m.lhs_id);
                a.EmitFixedRoundImm(m.imm);
                a.EmitWriteVar(m.lhs_id);
                break;

            case MOP_MOD_IMM:
                a.EmitReadVar(false, m.lhs_id);
                a.B(0xBF); a.I32(m.imm);
                a.EmitFixedMod();
                a.EmitWriteVar(m.lhs_id);
                break;

            case MOP_MOD_VAR:
                a.EmitReadVar(true, m.rhs_id);
                a.B(0x89, 0xC7);
                a.EmitReadVar(false, m.lhs_id);
                a.EmitFixedMod();
                a.EmitWriteVar(m.lhs_id);
                break;

            case MOP_SQRT:
                a.EmitReadVar(false, m.lhs_id);
                a.FlushPendingDirtyBits();
                a.B(0x89, 0xC1);
                a.B(0xFF, 0x53, static_cast<uint8_t>(kRtSqrt));
                a.cached_dst_ci = -1;
                a.cached_dst_nonnull = false;
                a.cached_rd_ci = -1;
                a.live_dst_var_id = -1;
                a.EmitWriteVar(m.lhs_id);
                break;

            case MOP_LOOP_INIT:
                a.B(0xC7, 0x44, 0x24, 0x30); a.I32(m.imm);
                break;

            case MOP_LOOP_DEC_JNZ:
                a.FlushPendingDirtyBits();
                a.B(0xFF, 0x4C, 0x24, 0x30);
                a.EmitJccIp(0x85, m.target_ip);
                a.InvalidateChunkCache();
                break;

            case MOP_NATIVE_CHILD:
                a.EmitCall5Helper(m.native_ptr, static_cast<uint8_t>(kRtNativeChild));
                break;

            case MOP_JZ_CHECK_IMM: {
                a.FlushPendingDirtyBits();
                bool inv = (m.flags & MOP_FLAG_INVERT) != 0;
                a.EmitReadVar(true, m.lhs_id);
                a.B(0x3D); a.I32(m.imm);
                a.EmitJccIp(inv ? 0x8D : 0x8C, m.target_ip);
                break;
            }

            case MOP_JZ_CHECK_VAR: {
                a.FlushPendingDirtyBits();
                bool inv = (m.flags & MOP_FLAG_INVERT) != 0;
                a.EmitReadVar(true, m.rhs_id);
                a.B(0x89, 0xC7);
                a.EmitReadVar(true, m.lhs_id);
                a.B(0x39, 0xF8);
                a.EmitJccIp(inv ? 0x8D : 0x8C, m.target_ip);
                break;
            }

            case MOP_JZ_ISEQ_IMM: {
                a.FlushPendingDirtyBits();
                bool inv = (m.flags & MOP_FLAG_INVERT) != 0;
                a.EmitReadVar(true, m.lhs_id);
                a.B(0x3D); a.I32(m.imm);
                a.EmitJccIp(inv ? 0x84 : 0x85, m.target_ip);
                break;
            }

            case MOP_JZ_ISEQ_VAR: {
                a.FlushPendingDirtyBits();
                bool inv = (m.flags & MOP_FLAG_INVERT) != 0;
                a.EmitReadVar(true, m.rhs_id);
                a.B(0x89, 0xC7);
                a.EmitReadVar(true, m.lhs_id);
                a.B(0x39, 0xF8);
                a.EmitJccIp(inv ? 0x84 : 0x85, m.target_ip);
                break;
            }

            case MOP_JZ_PROV_FLAG: {
                a.FlushPendingDirtyBits();
                bool inv = (m.flags & MOP_FLAG_INVERT) != 0;
                a.B(0x4C, 0x89, 0xF1);
                a.B(0xBA); a.I32(static_cast<int32_t>(m.lhs_id));
                a.B(0xFF, 0x53, static_cast<uint8_t>(kRtProvFlag));
                a.InvalidateChunkCache();
                a.B(0x84, 0xC0);
                a.EmitJccIp(inv ? 0x85 : 0x84, m.target_ip);
                break;
            }

            case MOP_JZ_COUNTRY_FLAG: {
                a.FlushPendingDirtyBits();
                bool inv = (m.flags & MOP_FLAG_INVERT) != 0;
                a.B(0x4C, 0x89, 0xF1);
                a.B(0xBA); a.I32(static_cast<int32_t>(m.lhs_id));
                a.B(0xFF, 0x53, static_cast<uint8_t>(kRtCountryFlag));
                a.InvalidateChunkCache();
                a.B(0x84, 0xC0);
                a.EmitJccIp(inv ? 0x85 : 0x84, m.target_ip);
                break;
            }

            case MOP_JZ_NATIVE_TRIG: {
                a.FlushPendingDirtyBits();
                bool inv = (m.flags & MOP_FLAG_INVERT) != 0;
                a.B(0x48, 0xB9); a.U64(reinterpret_cast<uint64_t>(m.native_ptr));
                a.B(0x4C, 0x89, 0xF2);
                if (direct_native_calls && m.direct_fn) {
                    a.B(0x45, 0x31, 0xC0);
                    a.B(0x45, 0x31, 0xC9);
                    a.B(0x48, 0xB8); a.U64(reinterpret_cast<uint64_t>(m.direct_fn));
                    a.B(0xFF, 0xD0);
                } else {
                    a.B(0x49, 0xB8); a.U64(reinterpret_cast<uint64_t>(m.direct_fn));
                    a.B(0xFF, 0x53, static_cast<uint8_t>(kRtNativeTrig));
                }
                a.InvalidateChunkCache();
                a.B(0x84, 0xC0);
                a.EmitJccIp(inv ? 0x85 : 0x84, m.target_ip);
                break;
            }

            case MOP_JZ_DIRECT_BOOL2: {
                if (!m.direct_fn) return nullptr;
                a.FlushPendingDirtyBits();
                bool inv = (m.flags & MOP_FLAG_INVERT) != 0;
                a.B(0x48, 0xB9); a.U64(reinterpret_cast<uint64_t>(m.native_ptr));
                a.B(0x4C, 0x89, 0xF2);
                a.B(0x48, 0xB8); a.U64(reinterpret_cast<uint64_t>(m.direct_fn));
                a.B(0xFF, 0xD0);
                a.InvalidateChunkCache();
                a.B(0x84, 0xC0);
                a.EmitJccIp(inv ? 0x85 : 0x84, m.target_ip);
                break;
            }

            case MOP_JZ_MEM_I32_EQ:
            case MOP_JZ_MEM_I32_GE: {
                a.FlushPendingDirtyBits();
                bool inv = (m.flags & MOP_FLAG_INVERT) != 0;
                if (m.direct_fn) {
                    a.B(0x48, 0xB8); a.U64(reinterpret_cast<uint64_t>(m.direct_fn) + static_cast<uint64_t>(m.lhs_id));
                    a.B(0x8B, 0x00);
                } else {
                    a.B(0x41, 0x8B, 0x86); a.I32(static_cast<int32_t>(m.lhs_id));
                }
                a.live_dst_var_id = -1;
                a.B(0x3D); a.I32(m.imm);
                if (m.op == MOP_JZ_MEM_I32_EQ) {
                    a.EmitJccIp(inv ? 0x84 : 0x85, m.target_ip);
                } else {
                    a.EmitJccIp(inv ? 0x8D : 0x8C, m.target_ip);
                }
                break;
            }

            case MOP_JMP:
                a.FlushPendingDirtyBits();
                a.EmitJmpIp(m.target_ip);
                a.InvalidateChunkCache();
                break;

            default:
                return nullptr;
        }
    }

    a.FlushPendingDirtyBits();
    op_offsets[count] = a.code.size();
    a.EmitEpilogue();
    a.FinalizeColdSplit();

    for (const auto& fx : a.fixups) {
        if (fx.target_ip > count) return nullptr;
        intptr_t diff = static_cast<intptr_t>(op_offsets[fx.target_ip]) - static_cast<intptr_t>(fx.disp32_off + 4);
        int32_t rel = static_cast<int32_t>(diff);
        memcpy(a.code.data() + fx.disp32_off, &rel, 4);
    }

    void* mem = CommitJitCode(a.code.data(), a.code.size(), false);
    if (!mem) return nullptr;

    g_jit_compiled.fetch_add(1, std::memory_order_relaxed);
    g_jit_bytes.fetch_add(a.code.size(), std::memory_order_relaxed);
    return reinterpret_cast<JitBlockFn>(mem);
}

JitTrigFn CompileTriggerToX64(const MicroOp* ops, uint32_t count, bool direct_native_calls) {
    if (!ops || count == 0 || count > 2048) return nullptr;

    std::vector<uint8_t> is_target(count + 2, 0);
    for (uint32_t i = 0; i < count; ++i) {
        if (IsBranchMicroOp(ops[i].op, ops[i].flags)) {
            if (ops[i].target_ip <= count + 1) is_target[ops[i].target_ip] = 1;
        }
    }

    X64Asm a;
    a.code.reserve(count * 24 + 48);
    std::vector<size_t> op_offsets(count + 2, 0);

    a.B(0x53);
    a.B(0x41, 0x55);
    a.B(0x41, 0x56);
    a.B(0x48, 0x83, 0xEC, 0x20);
    a.B(0x49, 0x89, 0xCD);
    a.B(0x49, 0x89, 0xD6);
    a.B(0x4C, 0x89, 0xC3);

    for (uint32_t i = 0; i < count; ++i) {
        if (is_target[i]) a.InvalidateChunkCache();
        op_offsets[i] = a.code.size();
        const MicroOp& m = ops[i];
        bool inv = (m.flags & MOP_FLAG_INVERT) != 0;

        switch (m.op) {
            case MOP_JZ_CHECK_IMM:
                a.EmitReadVar(true, m.lhs_id);
                a.B(0x3D); a.I32(m.imm);
                a.EmitJccIp(inv ? 0x8D : 0x8C, m.target_ip);
                break;

            case MOP_JZ_CHECK_VAR:
                a.EmitReadVar(true, m.rhs_id);
                a.B(0x89, 0xC1);
                a.EmitReadVar(true, m.lhs_id);
                a.B(0x39, 0xC8);
                a.EmitJccIp(inv ? 0x8D : 0x8C, m.target_ip);
                break;

            case MOP_JZ_ISEQ_IMM:
                a.EmitReadVar(true, m.lhs_id);
                a.B(0x3D); a.I32(m.imm);
                a.EmitJccIp(inv ? 0x84 : 0x85, m.target_ip);
                break;

            case MOP_JZ_ISEQ_VAR:
                a.EmitReadVar(true, m.rhs_id);
                a.B(0x89, 0xC1);
                a.EmitReadVar(true, m.lhs_id);
                a.B(0x39, 0xC8);
                a.EmitJccIp(inv ? 0x84 : 0x85, m.target_ip);
                break;

            case MOP_JZ_PROV_FLAG:
                a.B(0x4C, 0x89, 0xF1);
                a.B(0xBA); a.I32(static_cast<int32_t>(m.lhs_id));
                a.B(0xFF, 0x53, static_cast<uint8_t>(kRtProvFlag));
                a.InvalidateChunkCache();
                a.B(0x84, 0xC0);
                a.EmitJccIp(inv ? 0x85 : 0x84, m.target_ip);
                break;

            case MOP_JZ_COUNTRY_FLAG:
                a.B(0x4C, 0x89, 0xF1);
                a.B(0xBA); a.I32(static_cast<int32_t>(m.lhs_id));
                a.B(0xFF, 0x53, static_cast<uint8_t>(kRtCountryFlag));
                a.InvalidateChunkCache();
                a.B(0x84, 0xC0);
                a.EmitJccIp(inv ? 0x85 : 0x84, m.target_ip);
                break;

            case MOP_JZ_NATIVE_TRIG:
                a.B(0x48, 0xB9); a.U64(reinterpret_cast<uint64_t>(m.native_ptr));
                a.B(0x4C, 0x89, 0xF2);
                if (direct_native_calls && m.direct_fn) {
                    a.B(0x45, 0x31, 0xC0);
                    a.B(0x45, 0x31, 0xC9);
                    a.B(0x48, 0xB8); a.U64(reinterpret_cast<uint64_t>(m.direct_fn));
                    a.B(0xFF, 0xD0);
                } else {
                    a.B(0x49, 0xB8); a.U64(reinterpret_cast<uint64_t>(m.direct_fn));
                    a.B(0xFF, 0x53, static_cast<uint8_t>(kRtNativeTrig));
                }
                a.InvalidateChunkCache();
                a.B(0x84, 0xC0);
                a.EmitJccIp(inv ? 0x85 : 0x84, m.target_ip);
                break;

            case MOP_JZ_DIRECT_BOOL2:
                if (!m.direct_fn) return nullptr;
                a.B(0x48, 0xB9); a.U64(reinterpret_cast<uint64_t>(m.native_ptr));
                a.B(0x4C, 0x89, 0xF2);
                a.B(0x48, 0xB8); a.U64(reinterpret_cast<uint64_t>(m.direct_fn));
                a.B(0xFF, 0xD0);
                a.InvalidateChunkCache();
                a.B(0x84, 0xC0);
                a.EmitJccIp(inv ? 0x85 : 0x84, m.target_ip);
                break;

            case MOP_JZ_MEM_I32_EQ:
            case MOP_JZ_MEM_I32_GE:
                if (m.direct_fn) {
                    a.B(0x48, 0xB8); a.U64(reinterpret_cast<uint64_t>(m.direct_fn) + static_cast<uint64_t>(m.lhs_id));
                    a.B(0x8B, 0x00);
                } else {
                    a.B(0x41, 0x8B, 0x86); a.I32(static_cast<int32_t>(m.lhs_id));
                }
                a.B(0x3D); a.I32(m.imm);
                if (m.op == MOP_JZ_MEM_I32_EQ) {
                    a.EmitJccIp(inv ? 0x84 : 0x85, m.target_ip);
                } else {
                    a.EmitJccIp(inv ? 0x8D : 0x8C, m.target_ip);
                }
                break;

            case MOP_JMP:
                a.EmitJmpIp(m.target_ip);
                a.InvalidateChunkCache();
                break;

            default:
                return nullptr;
        }
    }

    op_offsets[count] = a.code.size();
    a.B(0xB8); a.I32(1);
    size_t jmp_epi = a.EmitJmp8();

    op_offsets[count + 1] = a.code.size();
    a.B(0x31, 0xC0);

    a.Patch8(jmp_epi);
    a.B(0x48, 0x83, 0xC4, 0x20);
    a.B(0x41, 0x5E);
    a.B(0x41, 0x5D);
    a.B(0x5B);
    a.B(0xC3);

    for (const auto& fx : a.fixups) {
        if (fx.target_ip > count + 1) return nullptr;
        intptr_t diff = static_cast<intptr_t>(op_offsets[fx.target_ip]) - static_cast<intptr_t>(fx.disp32_off + 4);
        int32_t rel = static_cast<int32_t>(diff);
        memcpy(a.code.data() + fx.disp32_off, &rel, 4);
    }

    void* mem = CommitJitCode(a.code.data(), a.code.size(), true);
    if (!mem) return nullptr;

    g_jit_trig_compiled.fetch_add(1, std::memory_order_relaxed);
    g_jit_bytes.fetch_add(a.code.size(), std::memory_order_relaxed);
    return reinterpret_cast<JitTrigFn>(mem);
}

uint64_t GetJitCompiledCount()     { return g_jit_compiled.load(std::memory_order_relaxed); }
uint64_t GetJitTrigCompiledCount() { return g_jit_trig_compiled.load(std::memory_order_relaxed); }
uint64_t GetJitBytesEmitted()      { return g_jit_bytes.load(std::memory_order_relaxed); }
bool     IsJitWxDualMapped()       { return g_wx_dual_active.load(std::memory_order_relaxed); }

uint32_t GetJitCodeProtectionForTest(const void* fn_ptr) {
    if (!fn_ptr) return 0;
    MEMORY_BASIC_INFORMATION mbi{};
    if (!VirtualQuery(fn_ptr, &mbi, sizeof(mbi))) return 0;
    return static_cast<uint32_t>(mbi.Protect);
}

}
