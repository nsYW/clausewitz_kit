#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <intrin.h>
#include "jit_x64.h"
#include "fixed_point.h"
#include "os_tune.h"
#include "compat_shield.h"
#include "virtual_arena.h"
#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstring>
#include <vector>

namespace ckit::jit {

using namespace ckit::ir;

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
        if (fam == 6u && (mod == 0x4Eu || mod == 0x55u || mod == 0x5Eu || mod == 0x8Eu ||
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
    uint8_t* rw_base   = nullptr;
    uint8_t* rx_base   = nullptr;
    size_t   cap       = 0;
    size_t   hot_cap   = 0; // BOLT Dual-Zone W^X split: Hot [0, 3 MiB), Cold [3 MiB, 4 MiB)
    size_t   used      = 0;
    size_t   cold_base = 0;
    size_t   cold_used = 0;
    bool     wx_dual   = false;

    PVOID             grow_tbl      = nullptr;
    RUNTIME_FUNCTION* rf_arr        = nullptr;
    DWORD             rf_cnt        = 0;
    DWORD             rf_max        = 0;
    PVOID             cold_grow_tbl = nullptr;
    RUNTIME_FUNCTION* cold_rf_arr   = nullptr;
    DWORD             cold_rf_cnt   = 0;
    DWORD             cold_rf_max   = 0;
    uint32_t          unwind_block_rva   = 0;
    uint32_t          unwind_trig_rva    = 0;
    uint32_t          unwind_leaf_rva    = 0;
    uint32_t          unwind_formula_rva = 0;
};

SRWLOCK g_code_lock = SRWLOCK_INIT;
JitSlab* g_cur_slab = nullptr;
std::vector<JitSlab*> g_all_slabs;
constexpr size_t kCodeSlabBytes   = 4 * 1024 * 1024; // 4 MiB BOLT Dual-Zone W^X Slab (3 MiB Hot + 1 MiB Cold)
constexpr size_t kHotZoneBytes    = 3 * 1024 * 1024;
constexpr DWORD  kMaxFuncsPerSlab = 8192;

std::atomic<uint64_t>  g_jit_compiled{0};
std::atomic<uint64_t>  g_jit_trig_compiled{0};
std::atomic<uint64_t>  g_jit_bytes{0};
std::atomic<bool>      g_wx_dual_active{false};
std::atomic<uintptr_t> g_jit_code_anchor{0};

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

struct UnwindInfoLeaf {
    uint8_t ver_flags;
    uint8_t prolog_sz;
    uint8_t code_cnt;
    uint8_t frame_reg;
};

struct UnwindInfoFormula {
    uint8_t  ver_flags;
    uint8_t  prolog_sz;
    uint8_t  code_cnt;
    uint8_t  frame_reg;
    uint16_t codes[6];
};

enum class UnwindKind : uint8_t {
    Block   = 0,
    Trig    = 1,
    Leaf    = 2,
    Formula = 3
};

static inline uint16_t MakeUnwindCode(uint8_t prolog_off, uint8_t op, uint8_t info) {
    return static_cast<uint16_t>(prolog_off) | (static_cast<uint16_t>(op & 0x0F) << 8) | (static_cast<uint16_t>(info & 0x0F) << 12);
}

struct HotColdFixup {
    bool   from_cold;
    size_t disp32_off;
    size_t target_off;
};

struct AbsCallFixup {
    bool      in_cold    = false;
    size_t    disp32_off = 0u;
    uintptr_t target_va  = 0u;
};

JitSlab* CreateNewSlabLocked(size_t min_hot_bytes, uintptr_t hint_anchor_va = 0u, size_t min_cold_bytes = 0u) {
    if (min_hot_bytes > SIZE_MAX - 65535u || min_cold_bytes > SIZE_MAX - 65535u) return nullptr;
    size_t hot_sz  = (min_hot_bytes > kHotZoneBytes) ? ((min_hot_bytes + 65535u) & ~size_t(65535u)) : kHotZoneBytes;
    size_t cold_sz = (min_cold_bytes > (kCodeSlabBytes - kHotZoneBytes))
                         ? ((min_cold_bytes + 65535u) & ~size_t(65535u))
                         : (kCodeSlabBytes - kHotZoneBytes);
    if (hot_sz > SIZE_MAX - cold_sz) return nullptr;
    size_t sz = hot_sz + cold_sz;
    auto* slab = new JitSlab();

    eng::mem::WxDualMap reg{};
    uintptr_t anchor = hint_anchor_va ? hint_anchor_va : g_jit_code_anchor.load(std::memory_order_acquire);
    bool mapped = false;
    if (anchor != 0u) {
        if (eng::mem::AllocNearWxDualMap(anchor, sz, reg, true)) {
            if (reg.rx_base != nullptr && reg.wx_dual) {
                mapped = true;
            } else {
                eng::mem::FreeWxDualMap(reg);
                reg = {};
            }
        }
    }
    if (!mapped) {
        if (eng::mem::AllocWxDualMap(sz, true, reg, true)) {
            if (reg.rx_base != nullptr && reg.wx_dual) {
                mapped = true;
            } else {
                eng::mem::FreeWxDualMap(reg);
                reg = {};
            }
        }
    }
    if (!mapped) {
        delete slab;
        return nullptr;
    }
    slab->mem       = reg;
    slab->cap       = reg.size;
    slab->hot_cap   = hot_sz;
    slab->cold_base = hot_sz;
    slab->rw_base   = reg.rw_base;
    slab->rx_base   = reg.rx_base;
    slab->wx_dual   = reg.wx_dual;

    // +4 offset for leading Intel CET ENDBR64 (F3 0F 1E FA) in EmitPrologue()
    UnwindInfoBlock uib{};
    uib.ver_flags = 1;
    uib.prolog_sz = 20;
    uib.code_cnt  = 9;
    uib.frame_reg = 0;
    uib.codes[0] = MakeUnwindCode(20, 2, (0x38 / 8) - 1);
    uib.codes[1] = MakeUnwindCode(16, 0, 15);
    uib.codes[2] = MakeUnwindCode(14, 0, 14);
    uib.codes[3] = MakeUnwindCode(12, 0, 13);
    uib.codes[4] = MakeUnwindCode(10, 0, 12);
    uib.codes[5] = MakeUnwindCode(8,  0, 7);
    uib.codes[6] = MakeUnwindCode(7,  0, 6);
    uib.codes[7] = MakeUnwindCode(6,  0, 5);
    uib.codes[8] = MakeUnwindCode(5,  0, 3);
    uib.codes[9] = 0;

    // +4 offset for leading Intel CET ENDBR64 (F3 0F 1E FA) in CompileTriggerToX64()
    UnwindInfoTrig uit{};
    uit.ver_flags = 1;
    uit.prolog_sz = 13;
    uit.code_cnt  = 4;
    uit.frame_reg = 0;
    uit.codes[0] = MakeUnwindCode(13, 2, (0x20 / 8) - 1);
    uit.codes[1] = MakeUnwindCode(9,  0, 14);
    uit.codes[2] = MakeUnwindCode(7,  0, 13);
    uit.codes[3] = MakeUnwindCode(5,  0, 3);

    UnwindInfoLeaf uil{};
    uil.ver_flags = 1;
    uil.prolog_sz = 0;
    uil.code_cnt  = 0;
    uil.frame_reg = 0;

    // +4 offset for leading Intel CET ENDBR64 (F3 0F 1E FA) in CompileFormulaToX64()
    UnwindInfoFormula uif{};
    uif.ver_flags = 1;
    uif.prolog_sz = 14;
    uif.code_cnt  = 6;
    uif.frame_reg = 0;
    uif.codes[0] = MakeUnwindCode(14, 2, (0x50 / 8) - 1);
    uif.codes[1] = MakeUnwindCode(10, 0, 12);
    uif.codes[2] = MakeUnwindCode(8,  0, 7);
    uif.codes[3] = MakeUnwindCode(7,  0, 6);
    uif.codes[4] = MakeUnwindCode(6,  0, 5);
    uif.codes[5] = MakeUnwindCode(5,  0, 3);

    slab->unwind_block_rva = 0;
    memcpy(slab->rw_base + 0, &uib, sizeof(uib));
    slab->unwind_trig_rva = 32;
    memcpy(slab->rw_base + 32, &uit, sizeof(uit));
    slab->unwind_leaf_rva = 48;
    memcpy(slab->rw_base + 48, &uil, sizeof(uil));
    slab->unwind_formula_rva = 64;
    memcpy(slab->rw_base + 64, &uif, sizeof(uif));
    slab->used = 96;

    // Mirror UNWIND_INFO table at the head of Cold Zone so RtlVirtualUnwind resolves cold stubs cleanly.
    UnwindInfoBlock uib_cold = uib;
    uib_cold.prolog_sz = 0;
    for (uint16_t& code : uib_cold.codes) code = static_cast<uint16_t>(code & 0xFF00u);
    UnwindInfoTrig uit_cold = uit;
    uit_cold.prolog_sz = 0;
    for (uint16_t& code : uit_cold.codes) code = static_cast<uint16_t>(code & 0xFF00u);
    UnwindInfoFormula uif_cold = uif;
    uif_cold.prolog_sz = 0;
    for (uint16_t& code : uif_cold.codes) code = static_cast<uint16_t>(code & 0xFF00u);
    memcpy(slab->rw_base + slab->cold_base + 0,  &uib_cold, sizeof(uib_cold));
    memcpy(slab->rw_base + slab->cold_base + 32, &uit_cold, sizeof(uit_cold));
    memcpy(slab->rw_base + slab->cold_base + 48, &uil, sizeof(uil));
    memcpy(slab->rw_base + slab->cold_base + 64, &uif_cold, sizeof(uif_cold));
    slab->cold_used = slab->cold_base + 96;

    eng::compat::RegisterSelfCodeRange(reinterpret_cast<uintptr_t>(slab->rx_base), slab->cap);

    const auto& gft = eng::mem::GetGrowableFunctionTableApi();
    if (gft.add_table) {
        slab->rf_arr = new RUNTIME_FUNCTION[kMaxFuncsPerSlab]{};
        slab->rf_max = kMaxFuncsPerSlab;
        slab->rf_cnt = 0;
        uintptr_t rx_u = reinterpret_cast<uintptr_t>(slab->rx_base);
        if (gft.add_table(&slab->grow_tbl, slab->rf_arr, 0, slab->rf_max, rx_u, rx_u + slab->hot_cap) != 0) {
            delete[] slab->rf_arr;
            slab->rf_arr = nullptr;
            slab->grow_tbl = nullptr;
        }
        slab->cold_rf_arr = new RUNTIME_FUNCTION[kMaxFuncsPerSlab]{};
        slab->cold_rf_max = kMaxFuncsPerSlab;
        slab->cold_rf_cnt = 0;
        uintptr_t cold_rx_u = rx_u + slab->cold_base;
        if (gft.add_table(&slab->cold_grow_tbl, slab->cold_rf_arr, 0, slab->cold_rf_max, cold_rx_u, rx_u + slab->cap) != 0) {
            delete[] slab->cold_rf_arr;
            slab->cold_rf_arr = nullptr;
            slab->cold_grow_tbl = nullptr;
        }
    }

    g_all_slabs.push_back(slab);
    bool all_wx_dual = !g_all_slabs.empty();
    for (const JitSlab* s : g_all_slabs) {
        if (!s->wx_dual) {
            all_wx_dual = false;
            break;
        }
    }
    g_wx_dual_active.store(all_wx_dual, std::memory_order_release);
    return slab;
}

uintptr_t EnsureSlabRxForAnchor(uintptr_t hint_anchor_va, size_t min_bytes = 256u) {
    if (min_bytes > SIZE_MAX - 128u) return 0u;
    AcquireSRWLockExclusive(&g_code_lock);
    if (!g_cur_slab) {
        JitSlab* next = CreateNewSlabLocked(min_bytes + 128u, hint_anchor_va);
        if (next) g_cur_slab = next;
    }
    const uintptr_t rx = g_cur_slab ? reinterpret_cast<uintptr_t>(g_cur_slab->rx_base) : 0u;
    ReleaseSRWLockExclusive(&g_code_lock);
    return rx;
}

void* CommitJitCode(const uint8_t* code_bytes,
                    size_t len,
                    UnwindKind uw_kind,
                    const std::vector<AbsCallFixup>* call_fixups = nullptr,
                    uintptr_t hint_anchor_va = 0u,
                    bool* out_rel32_out_of_range = nullptr) {
    if (out_rel32_out_of_range) *out_rel32_out_of_range = false;
    if (!code_bytes || len == 0u || len > SIZE_MAX - 128u) return nullptr;
    AcquireSRWLockExclusive(&g_code_lock);
    size_t aligned = g_cur_slab ? ((g_cur_slab->used + 31u) & ~size_t(31u)) : 0u;
    if (!g_cur_slab || len > g_cur_slab->hot_cap || aligned > g_cur_slab->hot_cap - len ||
        (g_cur_slab->grow_tbl && g_cur_slab->rf_cnt >= g_cur_slab->rf_max)) {
        JitSlab* next = CreateNewSlabLocked(len + 128u, hint_anchor_va);
        if (!next) {
            ReleaseSRWLockExclusive(&g_code_lock);
            return nullptr;
        }
        g_cur_slab = next;
        aligned = (g_cur_slab->used + 31u) & ~size_t(31u);
        if (len > g_cur_slab->hot_cap || aligned > g_cur_slab->hot_cap - len) {
            ReleaseSRWLockExclusive(&g_code_lock);
            return nullptr;
        }
    }

    uint8_t* rw_dst = g_cur_slab->rw_base + aligned;
    uint8_t* rx_dst = g_cur_slab->rx_base + aligned;
    const uintptr_t rx_u = reinterpret_cast<uintptr_t>(rx_dst);

    if (call_fixups && !call_fixups->empty()) {
        for (const auto& fx : *call_fixups) {
            if (fx.disp32_off + 4u > len) {
                ReleaseSRWLockExclusive(&g_code_lock);
                return nullptr;
            }
            const uintptr_t next_ip = rx_u + fx.disp32_off + 4u;
            const int64_t rel = static_cast<int64_t>(fx.target_va) - static_cast<int64_t>(next_ip);
            if (rel < INT32_MIN || rel > INT32_MAX) {
                if (out_rel32_out_of_range) *out_rel32_out_of_range = true;
                ReleaseSRWLockExclusive(&g_code_lock);
                return nullptr;
            }
        }
    }

    memcpy(rw_dst, code_bytes, len);
    if (call_fixups && !call_fixups->empty()) {
        for (const auto& fx : *call_fixups) {
            const uintptr_t next_ip = rx_u + fx.disp32_off + 4u;
            const int32_t rel = static_cast<int32_t>(
                static_cast<int64_t>(fx.target_va) - static_cast<int64_t>(next_ip));
            memcpy(rw_dst + fx.disp32_off, &rel, 4u);
        }
    }
    g_cur_slab->used = aligned + len;
    FlushInstructionCache(GetCurrentProcess(), rx_dst, len);

    if (g_cur_slab->grow_tbl && g_cur_slab->rf_arr && g_cur_slab->rf_cnt < g_cur_slab->rf_max) {
        RUNTIME_FUNCTION& rf = g_cur_slab->rf_arr[g_cur_slab->rf_cnt++];
        rf.BeginAddress = static_cast<DWORD>(aligned);
        rf.EndAddress   = static_cast<DWORD>(aligned + len);
        if (uw_kind == UnwindKind::Trig) rf.UnwindData = g_cur_slab->unwind_trig_rva;
        else if (uw_kind == UnwindKind::Leaf) rf.UnwindData = g_cur_slab->unwind_leaf_rva;
        else if (uw_kind == UnwindKind::Formula) rf.UnwindData = g_cur_slab->unwind_formula_rva;
        else rf.UnwindData = g_cur_slab->unwind_block_rva;
        const auto& gft = eng::mem::GetGrowableFunctionTableApi();
        if (gft.grow_table) gft.grow_table(g_cur_slab->grow_tbl, g_cur_slab->rf_cnt);
    }

    ReleaseSRWLockExclusive(&g_code_lock);
    return rx_dst;
}

// BOLT True Dual-Zone W^X Commit: places hot body in Hot Zone [0, 3 MiB) and cold stubs in Cold Zone [3 MiB, 4 MiB)
// on physically separate 4 KB pages / iTLB entries, patching cross-zone rel32 jumps & registering dual UNWIND tables.
void* CommitJitCodeDualZone(const uint8_t* hot_bytes,
                            size_t hot_len,
                            const uint8_t* cold_bytes,
                            size_t cold_len,
                            const std::vector<HotColdFixup>* hc_fixups,
                            UnwindKind uw_kind,
                            const std::vector<AbsCallFixup>* call_fixups = nullptr,
                            uintptr_t hint_anchor_va = 0u,
                            bool* out_rel32_out_of_range = nullptr) {
    if (cold_len == 0u || !cold_bytes) {
        return CommitJitCode(hot_bytes, hot_len, uw_kind, call_fixups, hint_anchor_va, out_rel32_out_of_range);
    }
    if (out_rel32_out_of_range) *out_rel32_out_of_range = false;
    if (!hot_bytes || hot_len == 0u || hot_len > SIZE_MAX - 128u || cold_len > SIZE_MAX - 128u) {
        return nullptr;
    }
    AcquireSRWLockExclusive(&g_code_lock);

    size_t hot_al  = g_cur_slab ? ((g_cur_slab->used + 31u) & ~size_t(31u)) : 0u;
    size_t cold_al = g_cur_slab ? ((g_cur_slab->cold_used + 15u) & ~size_t(15u)) : 0u;
    if (!g_cur_slab ||
        hot_len > g_cur_slab->hot_cap || hot_al > g_cur_slab->hot_cap - hot_len ||
        cold_len > g_cur_slab->cap || cold_al > g_cur_slab->cap - cold_len ||
        (g_cur_slab->grow_tbl && g_cur_slab->rf_cnt >= g_cur_slab->rf_max) ||
        (g_cur_slab->cold_grow_tbl && g_cur_slab->cold_rf_cnt >= g_cur_slab->cold_rf_max)) {
        JitSlab* next = CreateNewSlabLocked(hot_len + 128u, hint_anchor_va, cold_len + 128u);
        if (!next) {
            ReleaseSRWLockExclusive(&g_code_lock);
            return nullptr;
        }
        g_cur_slab = next;
        hot_al  = (g_cur_slab->used + 31u) & ~size_t(31u);
        cold_al = (g_cur_slab->cold_used + 15u) & ~size_t(15u);
        if (hot_len > g_cur_slab->hot_cap || hot_al > g_cur_slab->hot_cap - hot_len ||
            cold_len > g_cur_slab->cap || cold_al > g_cur_slab->cap - cold_len) {
            ReleaseSRWLockExclusive(&g_code_lock);
            return nullptr;
        }
    }

    uint8_t* const hot_rw  = g_cur_slab->rw_base + hot_al;
    uint8_t* const hot_rx  = g_cur_slab->rx_base + hot_al;
    uint8_t* const cold_rw = g_cur_slab->rw_base + cold_al;
    uint8_t* const cold_rx = g_cur_slab->rx_base + cold_al;
    const uintptr_t hot_rx_u  = reinterpret_cast<uintptr_t>(hot_rx);
    const uintptr_t cold_rx_u = reinterpret_cast<uintptr_t>(cold_rx);

    if (call_fixups && !call_fixups->empty()) {
        for (const auto& fx : *call_fixups) {
            const size_t lim = fx.in_cold ? cold_len : hot_len;
            if (fx.disp32_off + 4u > lim) {
                ReleaseSRWLockExclusive(&g_code_lock);
                return nullptr;
            }
            const uintptr_t next_ip = (fx.in_cold ? cold_rx_u : hot_rx_u) + fx.disp32_off + 4u;
            const int64_t rel = static_cast<int64_t>(fx.target_va) - static_cast<int64_t>(next_ip);
            if (rel < INT32_MIN || rel > INT32_MAX) {
                if (out_rel32_out_of_range) *out_rel32_out_of_range = true;
                ReleaseSRWLockExclusive(&g_code_lock);
                return nullptr;
            }
        }
    }

    memcpy(hot_rw, hot_bytes, hot_len);
    memcpy(cold_rw, cold_bytes, cold_len);

    if (hc_fixups) {
        for (const auto& f : *hc_fixups) {
            const size_t src_off = f.from_cold ? (cold_al + f.disp32_off) : (hot_al + f.disp32_off);
            const size_t dst_off = f.from_cold ? (hot_al + f.target_off) : (cold_al + f.target_off);
            const int32_t rel = static_cast<int32_t>(
                static_cast<intptr_t>(dst_off) - static_cast<intptr_t>(src_off + 4u));
            memcpy(g_cur_slab->rw_base + src_off, &rel, 4u);
        }
    }
    if (call_fixups && !call_fixups->empty()) {
        for (const auto& fx : *call_fixups) {
            const uintptr_t next_ip = (fx.in_cold ? cold_rx_u : hot_rx_u) + fx.disp32_off + 4u;
            const int32_t rel = static_cast<int32_t>(
                static_cast<int64_t>(fx.target_va) - static_cast<int64_t>(next_ip));
            memcpy((fx.in_cold ? cold_rw : hot_rw) + fx.disp32_off, &rel, 4u);
        }
    }

    g_cur_slab->used      = hot_al + hot_len;
    g_cur_slab->cold_used = cold_al + cold_len;
    FlushInstructionCache(GetCurrentProcess(), hot_rx, hot_len);
    FlushInstructionCache(GetCurrentProcess(), cold_rx, cold_len);

    const uint32_t uw_rva = (uw_kind == UnwindKind::Trig) ? g_cur_slab->unwind_trig_rva
                          : (uw_kind == UnwindKind::Leaf) ? g_cur_slab->unwind_leaf_rva
                          : (uw_kind == UnwindKind::Formula) ? g_cur_slab->unwind_formula_rva
                          : g_cur_slab->unwind_block_rva;

    const auto& gft = eng::mem::GetGrowableFunctionTableApi();
    if (g_cur_slab->grow_tbl && g_cur_slab->rf_arr && g_cur_slab->rf_cnt < g_cur_slab->rf_max) {
        RUNTIME_FUNCTION& rf = g_cur_slab->rf_arr[g_cur_slab->rf_cnt++];
        rf.BeginAddress = static_cast<DWORD>(hot_al);
        rf.EndAddress   = static_cast<DWORD>(hot_al + hot_len);
        rf.UnwindData   = uw_rva;
        if (gft.grow_table) gft.grow_table(g_cur_slab->grow_tbl, g_cur_slab->rf_cnt);
    }
    if (g_cur_slab->cold_grow_tbl && g_cur_slab->cold_rf_arr && g_cur_slab->cold_rf_cnt < g_cur_slab->cold_rf_max) {
        RUNTIME_FUNCTION& rf = g_cur_slab->cold_rf_arr[g_cur_slab->cold_rf_cnt++];
        rf.BeginAddress = static_cast<DWORD>(cold_al - g_cur_slab->cold_base);
        rf.EndAddress   = static_cast<DWORD>((cold_al - g_cur_slab->cold_base) + cold_len);
        rf.UnwindData   = uw_rva;
        if (gft.grow_table) gft.grow_table(g_cur_slab->cold_grow_tbl, g_cur_slab->cold_rf_cnt);
    }

    ReleaseSRWLockExclusive(&g_code_lock);
    return hot_rx;
}

int64_t __fastcall FixedMulScaleSatI64Fallback(int64_t a, int64_t b, int64_t scale) noexcept {
    if (scale <= 0LL || a == 0LL || b == 0LL) return 0LL;
    if (scale == 100000LL) return eng::fixed::Fixed1e5::Mul(a, b);
    if (scale == 1000LL)   return eng::fixed::Fixed1e3I64::Mul(a, b);
    const bool neg = (a < 0LL) != (b < 0LL);
    const uint64_t q = eng::fixed::detail::MulDivU64Sat(
        eng::fixed::detail::AbsToU64(a),
        eng::fixed::detail::AbsToU64(b),
        static_cast<uint64_t>(scale));
    if (!neg) {
        constexpr uint64_t kMaxPos = 0x7FFFFFFFFFFFFFFFULL;
        return (q >= kMaxPos) ? static_cast<int64_t>(kMaxPos) : static_cast<int64_t>(q);
    }
    constexpr uint64_t kMaxNeg = 0x8000000000000000ULL;
    return (q >= kMaxNeg) ? static_cast<int64_t>(kMaxNeg) : static_cast<int64_t>(0ULL - q);
}

inline eng::fixed::SignedDivMagic ComputeSignedMagicPos(uint64_t d) {
    return eng::fixed::ComputeSignedDivMagic64(d);
}

struct X64Asm {
    std::vector<uint8_t> code;
    std::vector<uint8_t> cold;

    int32_t   cached_dst_ci = -1;
    bool      cached_dst_nonnull = false;
    int32_t   cached_rd_ci = -1;
    int32_t   live_dst_var_id = -1;
    bool      same_tbl_mode = false;
    bool      has_cold_oom_ret = false;
    size_t    cold_oom_ret_off = 0;
    bool      pad_jcc_erratum  = NeedsJccErratumPad();
    bool      overflowed       = false;
    uintptr_t rel32_slab_rx    = 0u;

    // Optional loop-scoped multi-GPR promotion inside same_tbl_mode
    struct PromotedRegSlot {
        uint16_t var_id = 0u;
        uint8_t  reg_id = 0u; // 9=r9d, 13=r13d, 14=r14d, 15=r15d
        bool     dirty  = false;
    };
    PromotedRegSlot promo_slots[4]{};
    uint32_t        promo_cnt = 0u;

    int32_t FindPromotedSlot(uint16_t var_id) const noexcept {
        for (uint32_t i = 0u; i < promo_cnt; ++i) {
            if (promo_slots[i].var_id == var_id) return static_cast<int32_t>(i);
        }
        return -1;
    }

    void EmitMovEaxFromGpr32(uint8_t reg_id) {
        // mov eax, r{8+k}d  -> 44 89 (C0 | k<<3)
        const uint8_t k = static_cast<uint8_t>(reg_id & 7u);
        B(0x44, 0x89, static_cast<uint8_t>(0xC0u | (k << 3u)));
    }

    void EmitMovGpr32FromEax(uint8_t reg_id) {
        // mov r{8+k}d, eax  -> 41 89 (C0 | k)
        const uint8_t k = static_cast<uint8_t>(reg_id & 7u);
        B(0x41, 0x89, static_cast<uint8_t>(0xC0u | k));
    }

    // Pending single-writer bitmap coalescing inside a basic block
    int32_t  dirty_ci = -1;
    uint64_t dirty_bits[kChunkWords]{};
    bool     block_wrote_any = false;

    struct Fixup {
        size_t   disp32_off;
        uint32_t target_ip;
    };
    std::vector<Fixup> fixups;

    std::vector<HotColdFixup> hc_fixups;
    std::vector<AbsCallFixup> abs_call_fixups;

    [[nodiscard]] bool CanUseRel32Call(uintptr_t target_va) const noexcept {
        if (rel32_slab_rx == 0u || target_va == 0u) return false;
        const int64_t diff = static_cast<int64_t>(target_va) - static_cast<int64_t>(rel32_slab_rx);
        constexpr int64_t kSafeMargin = 0x7E000000LL; // +/- (2 GiB - 32 MiB) safe slab margin
        return diff >= -kSafeMargin && diff <= kSafeMargin;
    }

    void EmitDirectCall(uintptr_t target_va) {
        if (CanUseRel32Call(target_va)) {
            GuardJccBoundary(5);
            B(0xE8);
            abs_call_fixups.push_back(AbsCallFixup{false, code.size(), target_va});
            I32(0);
        } else {
            B(0x48, 0xB8); U64(target_va);
            B(0xFF, 0xD0);
        }
    }

    void EmitColdDirectCall(uintptr_t target_va) {
        if (CanUseRel32Call(target_va)) {
            CB(0xE8);
            abs_call_fixups.push_back(AbsCallFixup{true, cold.size(), target_va});
            CI32(0);
        } else {
            CB(0x48, 0xB8); CU64(target_va);
            CB(0xFF, 0xD0);
        }
    }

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
    void CU64(uint64_t u) {
        CI32(static_cast<int32_t>(u & 0xFFFFFFFFu));
        CI32(static_cast<int32_t>(u >> 32));
    }
    size_t ColdJcc8(uint8_t op) { CB(op, 0); return cold.size() - 1; }
    size_t ColdJmp8() { CB(0xEB, 0); return cold.size() - 1; }
    void ColdPatch8(size_t disp_off) {
        intptr_t diff = static_cast<intptr_t>(cold.size()) - static_cast<intptr_t>(disp_off + 1);
        if (diff < -128 || diff > 127) {
            overflowed = true;
            return;
        }
        cold[disp_off] = static_cast<uint8_t>(static_cast<int8_t>(diff));
    }

    // Intel JCC Erratum (Skylake/Skylake-X/CoffeeLake/CometLake) 32-byte boundary mitigation:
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
        if (diff < -128 || diff > 127) {
            overflowed = true;
            return;
        }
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

    void EmitColdJccToHot(uint8_t op2, size_t hot_target) {
        CB(0x0F, op2);
        hc_fixups.push_back({true, cold.size(), hot_target});
        CI32(0);
    }

    void EmitPrologue() {
        B(0xF3, 0x0F, 0x1E, 0xFA); // ENDBR64 (Intel CET IBT landing pad)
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
        if (use_rd && same_tbl_mode) {
            use_rd = false;
        }
        if (!use_rd && promo_cnt > 0u) {
            const int32_t ps = FindPromotedSlot(var_id);
            if (ps >= 0) {
                if (live_dst_var_id == static_cast<int32_t>(var_id)) {
                    return;
                }
                EmitMovEaxFromGpr32(promo_slots[ps].reg_id);
                live_dst_var_id = static_cast<int32_t>(var_id);
                return;
            }
        }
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
        if (same_tbl_mode && promo_cnt > 0u) {
            const int32_t ps = FindPromotedSlot(var_id);
            if (ps >= 0) {
                EmitMovGpr32FromEax(promo_slots[ps].reg_id);
                promo_slots[ps].dirty = true;
                live_dst_var_id = static_cast<int32_t>(var_id);
                return;
            }
        }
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

            CB(0x89, 0x44, 0x24, 0x28); // mov [rsp+0x28], eax (preserves callee-saved ebp loop counter)
            CB(0x4C, 0x89, 0xE1);
            CB(0xBA); CI32(ci);
            CB(0xFF, 0x53, static_cast<uint8_t>(kRtAllocChunk));
            CB(0x49, 0x89, 0xC2);
            CB(0x8B, 0x44, 0x24, 0x28); // mov eax, [rsp+0x28]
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

    // Additive 64-bit scaled fixed-point multiply helper (e.g. Jomini 1e5 = 100000).
    // Inputs: rax = int64_t a, r9 = int64_t b (preserves rcx/rdx until after IMUL overflow check).
    // Output: rax = trunc((a * b) / scale); on 64-bit product overflow, jumps to cold_ov_target if provided.
    bool EmitFixedMulScale(int64_t scale, bool has_cold_ov = false, size_t cold_ov_target = 0) {
        if (scale <= 0LL) return false;
        B(0x49, 0x0F, 0xAF, 0xC1); // imul rax, r9
        if (has_cold_ov) {
            EmitHotJccToCold(0x80, cold_ov_target); // jo cold_ov_target
        }
        if (scale == 1LL) return true;
        const uint64_t uscale = static_cast<uint64_t>(scale);
        if ((uscale & (uscale - 1ULL)) == 0ULL) {
            unsigned long k = 0;
            _BitScanForward64(&k, uscale);
            B(0x48, 0x99);                                   // cqo
            B(0x48, 0xC1, 0xEA, static_cast<uint8_t>(64 - k)); // shr rdx, 64 - k
            B(0x48, 0x01, 0xD0);                             // add rax, rdx
            B(0x48, 0xC1, 0xF8, static_cast<uint8_t>(k));    // sar rax, k
            return true;
        }
        const auto gm = ComputeSignedMagicPos(uscale);
        if (gm.magic == 0ULL) return false;
        B(0x49, 0x89, 0xC0);                // mov r8, rax
        B(0x48, 0xB9); U64(gm.magic);       // mov rcx, gm.magic
        B(0x48, 0xF7, 0xE9);                // imul rcx (rdx:rax = rax * rcx)
        if (gm.add_num) {
            B(0x4C, 0x01, 0xC2);            // add rdx, r8
        }
        if (gm.shift > 0u) {
            B(0x48, 0xC1, 0xFA, gm.shift);  // sar rdx, gm.shift
        }
        B(0x49, 0xC1, 0xE8, 0x3F);          // shr r8, 63
        B(0x4A, 0x8D, 0x04, 0x02);          // lea rax, [rdx + r8]
        return true;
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
        if (same_tbl_mode) {
            B(0x4C, 0x89, 0x64, 0x24, 0x20); // mov [rsp+0x20], r12 (same as rd_tbl; keeps r13 free)
        } else {
            B(0x4C, 0x89, 0x6C, 0x24, 0x20); // mov [rsp+0x20], r13
        }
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
        for (auto& fx : abs_call_fixups) {
            if (fx.in_cold) {
                fx.disp32_off += cold_base;
                fx.in_cold = false;
            }
        }
    }
};

// Basic-Block Mini-SSA Constant Folding & Algebraic Identity Optimizer (sound even when dst_tbl != rd_tbl!)
// Preserves KnownVar values across read-only conditional branches (disabling dead-store kill of pre-branch defs).
void OptimizeBlockMiniSsa(const MicroOp* in_ops, uint32_t count, const std::vector<uint8_t>& is_target,
                          std::vector<MicroOp>& out_ops, std::vector<uint8_t>& out_dead) {
    out_ops.assign(in_ops, in_ops + count);
    out_dead.assign(count, 0);

    struct KnownVar { uint16_t id; int32_t val; uint32_t def_ip; bool valid; bool can_kill; };
    struct PendingAddSub { uint16_t id; int64_t delta; uint32_t op_ip; bool valid; };
    KnownVar kv[16]{};
    uint32_t kv_cnt = 0;
    PendingAddSub pa[16]{};
    uint32_t pa_cnt = 0;
    uint16_t present_ids[32]{};
    uint32_t present_cnt = 0;

    auto clear_present = [&]() { present_cnt = 0; };
    auto is_present = [&](uint16_t id) -> bool {
        for (uint32_t i = 0; i < present_cnt; ++i) {
            if (present_ids[i] == id) return true;
        }
        return false;
    };
    auto mark_present = [&](uint16_t id) {
        if (is_present(id)) return;
        if (present_cnt < 32u) present_ids[present_cnt++] = id;
    };

    auto clear_known = [&]() { kv_cnt = 0; };
    auto freeze_known_defs = [&]() {
        for (uint32_t i = 0; i < kv_cnt; ++i) {
            kv[i].can_kill = false;
        }
    };
    auto find_known = [&](uint16_t id) -> KnownVar* {
        for (uint32_t i = 0; i < kv_cnt; ++i) {
            if (kv[i].valid && kv[i].id == id) return &kv[i];
        }
        return nullptr;
    };
    auto set_known = [&](uint16_t id, int32_t val, uint32_t ip, bool can_kill) {
        KnownVar* free_slot = nullptr;
        for (uint32_t i = 0; i < kv_cnt; ++i) {
            if (kv[i].valid) {
                if (kv[i].id == id) {
                    kv[i].val = val;
                    kv[i].def_ip = ip;
                    kv[i].can_kill = can_kill;
                    return;
                }
            } else if (!free_slot) {
                free_slot = &kv[i];
            }
        }
        if (free_slot) {
            *free_slot = {id, val, ip, true, can_kill};
        } else if (kv_cnt < 16u) {
            kv[kv_cnt++] = {id, val, ip, true, can_kill};
        }
    };
    auto kill_known = [&](uint16_t id) {
        if (auto* p = find_known(id)) p->valid = false;
    };

    auto clear_pending = [&]() { pa_cnt = 0; };
    auto find_pending = [&](uint16_t id) -> PendingAddSub* {
        for (uint32_t i = 0; i < pa_cnt; ++i) {
            if (pa[i].valid && pa[i].id == id) return &pa[i];
        }
        return nullptr;
    };
    auto set_pending = [&](uint16_t id, int64_t delta, uint32_t ip) {
        PendingAddSub* free_slot = nullptr;
        for (uint32_t i = 0; i < pa_cnt; ++i) {
            if (pa[i].valid) {
                if (pa[i].id == id) {
                    pa[i].delta = delta;
                    pa[i].op_ip = ip;
                    return;
                }
            } else if (!free_slot) {
                free_slot = &pa[i];
            }
        }
        if (free_slot) {
            *free_slot = {id, delta, ip, true};
        } else if (pa_cnt < 16u) {
            pa[pa_cnt++] = {id, delta, ip, true};
        }
    };
    auto kill_pending = [&](uint16_t id) {
        if (auto* p = find_pending(id)) p->valid = false;
    };

    for (uint32_t i = 0; i < count; ++i) {
        if (is_target[i]) {
            clear_known();
            clear_pending();
            clear_present();
        }
        MicroOp& m = out_ops[i];
        switch (m.op) {
            case MOP_SET_IMM:
                kill_pending(m.lhs_id);
                if (auto* p = find_known(m.lhs_id)) {
                    if (p->can_kill) out_dead[p->def_ip] = 1;
                }
                set_known(m.lhs_id, m.imm, i, true);
                mark_present(m.lhs_id);
                break;

            case MOP_ADD_IMM:
                if (auto* p = find_known(m.lhs_id)) {
                    kill_pending(m.lhs_id);
                    if (p->can_kill) out_dead[p->def_ip] = 1;
                    m.op  = MOP_SET_IMM;
                    m.imm = eng::fixed::FixedAdd(p->val, m.imm);
                    p->val = m.imm;
                    p->def_ip = i;
                    p->can_kill = true;
                    mark_present(m.lhs_id);
                } else if (m.imm == 0) {
                    if (is_present(m.lhs_id)) {
                        out_dead[i] = 1;
                    } else {
                        kill_pending(m.lhs_id);
                        mark_present(m.lhs_id);
                    }
                } else {
                    const int64_t d = static_cast<int64_t>(m.imm);
                    if (auto* pd = find_pending(m.lhs_id)) {
                        const bool same_sign = (pd->delta >= 0 && d >= 0) || (pd->delta <= 0 && d <= 0);
                        const int64_t sum = pd->delta + d;
                        if (same_sign && sum > INT32_MIN && sum <= INT32_MAX) {
                            out_dead[pd->op_ip] = 1;
                            if (sum >= 0) {
                                m.op  = MOP_ADD_IMM;
                                m.imm = static_cast<int32_t>(sum);
                            } else {
                                m.op  = MOP_SUB_IMM;
                                m.imm = static_cast<int32_t>(-sum);
                            }
                            pd->delta = sum;
                            pd->op_ip = i;
                        } else {
                            pd->delta = d;
                            pd->op_ip = i;
                        }
                    } else {
                        set_pending(m.lhs_id, d, i);
                    }
                    mark_present(m.lhs_id);
                }
                break;

            case MOP_SUB_IMM:
                if (auto* p = find_known(m.lhs_id)) {
                    kill_pending(m.lhs_id);
                    if (p->can_kill) out_dead[p->def_ip] = 1;
                    m.op  = MOP_SET_IMM;
                    m.imm = eng::fixed::FixedSub(p->val, m.imm);
                    p->val = m.imm;
                    p->def_ip = i;
                    p->can_kill = true;
                    mark_present(m.lhs_id);
                } else if (m.imm == 0) {
                    if (is_present(m.lhs_id)) {
                        out_dead[i] = 1;
                    } else {
                        kill_pending(m.lhs_id);
                        mark_present(m.lhs_id);
                    }
                } else {
                    const int64_t d = -static_cast<int64_t>(m.imm);
                    if (auto* pd = find_pending(m.lhs_id)) {
                        const bool same_sign = (pd->delta >= 0 && d >= 0) || (pd->delta <= 0 && d <= 0);
                        const int64_t sum = pd->delta + d;
                        if (same_sign && sum > INT32_MIN && sum <= INT32_MAX) {
                            out_dead[pd->op_ip] = 1;
                            if (sum >= 0) {
                                m.op  = MOP_ADD_IMM;
                                m.imm = static_cast<int32_t>(sum);
                            } else {
                                m.op  = MOP_SUB_IMM;
                                m.imm = static_cast<int32_t>(-sum);
                            }
                            pd->delta = sum;
                            pd->op_ip = i;
                        } else {
                            pd->delta = d;
                            pd->op_ip = i;
                        }
                    } else {
                        set_pending(m.lhs_id, d, i);
                    }
                    mark_present(m.lhs_id);
                }
                break;

            case MOP_MUL_IMM:
                if (auto* p = find_known(m.lhs_id)) {
                    kill_pending(m.lhs_id);
                    if (p->can_kill) out_dead[p->def_ip] = 1;
                    m.op  = MOP_SET_IMM;
                    m.imm = eng::fixed::FixedMul(p->val, m.imm);
                    p->val = m.imm;
                    p->def_ip = i;
                    p->can_kill = true;
                    mark_present(m.lhs_id);
                } else if (m.imm == 1000) {
                    if (is_present(m.lhs_id)) {
                        out_dead[i] = 1;
                    } else {
                        kill_pending(m.lhs_id);
                        mark_present(m.lhs_id);
                    }
                } else if (m.imm == 0) {
                    kill_pending(m.lhs_id);
                    m.op  = MOP_SET_IMM;
                    m.imm = 0;
                    set_known(m.lhs_id, 0, i, true);
                    mark_present(m.lhs_id);
                } else {
                    kill_pending(m.lhs_id);
                    mark_present(m.lhs_id);
                }
                break;

            case MOP_DIV_IMM:
                if (m.imm == 0 && m.div_fallback_eff != nullptr) {
                    clear_known();
                    clear_pending();
                    clear_present();
                    break;
                }
                if (auto* p = find_known(m.lhs_id)) {
                    kill_pending(m.lhs_id);
                    if (p->can_kill) out_dead[p->def_ip] = 1;
                    int32_t d = (m.imm == 0) ? 1 : m.imm;
                    m.op  = MOP_SET_IMM;
                    m.imm = eng::fixed::FixedDiv(p->val, d);
                    p->val = m.imm;
                    p->def_ip = i;
                    p->can_kill = true;
                    mark_present(m.lhs_id);
                } else if (m.imm == 1000) {
                    if (is_present(m.lhs_id)) {
                        out_dead[i] = 1;
                    } else {
                        kill_pending(m.lhs_id);
                        mark_present(m.lhs_id);
                    }
                } else {
                    kill_pending(m.lhs_id);
                    mark_present(m.lhs_id);
                }
                break;

            case MOP_ROUND_IMM:
                kill_pending(m.lhs_id);
                if (auto* p = find_known(m.lhs_id)) {
                    if (p->can_kill) out_dead[p->def_ip] = 1;
                    m.op  = MOP_SET_IMM;
                    m.imm = eng::fixed::FixedRound(p->val, m.imm);
                    p->val = m.imm;
                    p->def_ip = i;
                    p->can_kill = true;
                }
                mark_present(m.lhs_id);
                break;

            case MOP_MOD_IMM:
                kill_pending(m.lhs_id);
                if (auto* p = find_known(m.lhs_id)) {
                    if (p->can_kill) out_dead[p->def_ip] = 1;
                    m.op  = MOP_SET_IMM;
                    m.imm = eng::fixed::FixedMod(p->val, m.imm);
                    p->val = m.imm;
                    p->def_ip = i;
                    p->can_kill = true;
                }
                mark_present(m.lhs_id);
                break;

            case MOP_SQRT:
                kill_pending(m.lhs_id);
                if (auto* p = find_known(m.lhs_id)) {
                    if (p->can_kill) out_dead[p->def_ip] = 1;
                    m.op  = MOP_SET_IMM;
                    m.imm = eng::fixed::FixedSqrt(p->val);
                    p->val = m.imm;
                    p->def_ip = i;
                    p->can_kill = true;
                }
                mark_present(m.lhs_id);
                break;

            case MOP_DIV_VAR:
                if (m.div_fallback_eff != nullptr) {
                    clear_known();
                    clear_pending();
                    clear_present();
                    break;
                }
                [[fallthrough]];
            case MOP_SET_VAR:
            case MOP_ADD_VAR:
            case MOP_SUB_VAR:
            case MOP_MUL_VAR:
            case MOP_MOD_VAR:
                kill_pending(m.rhs_id);
                kill_pending(m.lhs_id);
                if (auto* pr = find_known(m.rhs_id)) pr->can_kill = false;
                kill_known(m.lhs_id);
                mark_present(m.lhs_id);
                break;

            case MOP_JZ_CHECK_IMM:
            case MOP_JZ_ISEQ_IMM:
            case MOP_JZ_CHECK_VAR:
            case MOP_JZ_ISEQ_VAR:
            case MOP_JZ_MEM_I32_EQ:
            case MOP_JZ_MEM_I32_GE:
                freeze_known_defs();
                clear_pending();
                break;

            case MOP_JZ_PROV_FLAG:
            case MOP_JZ_COUNTRY_FLAG:
            case MOP_JZ_NATIVE_TRIG:
            case MOP_JZ_DIRECT_BOOL2:
            case MOP_NATIVE_CHILD:
                if ((m.flags & MOP_FLAG_PURE_CALL) != 0u) {
                    freeze_known_defs();
                    clear_pending();
                } else {
                    clear_known();
                    clear_pending();
                    clear_present();
                }
                break;

            case MOP_JMP:
            case MOP_LOOP_INIT:
            case MOP_LOOP_DEC_JNZ:
                clear_known();
                clear_pending();
                clear_present();
                break;

            default:
                clear_known();
                clear_pending();
                clear_present();
                break;
        }
    }
}

// CFG-level forward constant/copy propagation & GVN (cross-var copy-prop/CSE enabled in same_tbl mode).
void OptimizeBlockCfgGvn(const std::vector<uint8_t>& is_target,
                         bool same_tbl,
                         std::vector<MicroOp>& ops,
                         std::vector<uint8_t>& dead) {
    const uint32_t count = static_cast<uint32_t>(ops.size());
    if (count == 0u) return;

    struct VarFact {
        uint16_t var_id        = 0u;
        bool     is_const      = false;
        bool     known_present = false;
        int32_t  const_val     = 0;
        uint32_t vn            = 0u;
    };
    struct ExprKey {
        uint8_t  op     = 0u;
        uint32_t lhs_vn = 0u;
        uint32_t rhs_vn = 0u;
        int32_t  imm    = 0;
        uint32_t res_vn = 0u;
        uint16_t holder = 0u;
    };

    // Build basic blocks and predecessor graph for CFG-level constant intersection at join points.
    std::vector<uint32_t> bb_of(count, 0u);
    std::vector<uint32_t> bb_start;
    std::vector<uint32_t> bb_end;
    for (uint32_t i = 0u; i < count; ++i) {
        if (i == 0u || is_target[i] ||
            (i > 0u && (ops[i - 1u].op == MOP_JMP || IsBranchMicroOp(ops[i - 1u].op, ops[i - 1u].flags)))) {
            if (!bb_start.empty()) bb_end.push_back(i);
            bb_start.push_back(i);
        }
        bb_of[i] = static_cast<uint32_t>(bb_start.size() - 1u);
    }
    if (!bb_start.empty()) bb_end.push_back(count);
    const uint32_t num_bb = static_cast<uint32_t>(bb_start.size());

    std::vector<std::vector<uint32_t>> preds(num_bb);
    for (uint32_t b = 0u; b < num_bb; ++b) {
        const uint32_t last = bb_end[b] - 1u;
        const MicroOp& term = ops[last];
        if (!dead[last] && IsBranchMicroOp(term.op, term.flags)) {
            if (term.target_ip < count) {
                preds[bb_of[term.target_ip]].push_back(b);
            }
            if (term.op != MOP_JMP && b + 1u < num_bb) {
                preds[b + 1u].push_back(b);
            }
        } else if (b + 1u < num_bb) {
            preds[b + 1u].push_back(b);
        }
    }

    // Track per-block exit facts (small bounded table <= 32 vars per block).
    std::vector<std::vector<VarFact>> bb_out_facts(num_bb);
    std::vector<uint8_t>              bb_visited(num_bb, 0u);
    uint32_t next_vn = 1u;

    for (uint32_t b = 0u; b < num_bb; ++b) {
        std::vector<VarFact> facts;
        std::vector<ExprKey> exprs;

        // Intersect facts from predecessors if all predecessors are forward-visited (no back-edge).
        if (!preds[b].empty()) {
            bool all_vis = true;
            for (uint32_t p : preds[b]) {
                if (!bb_visited[p] || p >= b) {
                    all_vis = false;
                    break;
                }
            }
            if (all_vis) {
                if (preds[b].size() == 1u) {
                    facts = bb_out_facts[preds[b][0]];
                } else {
                    const auto& base = bb_out_facts[preds[b][0]];
                    for (const auto& f : base) {
                        if (!f.is_const && !f.known_present) continue;
                        bool agree_const   = f.is_const;
                        bool agree_present = f.known_present;
                        for (size_t pi = 1u; pi < preds[b].size(); ++pi) {
                            bool found_const   = false;
                            bool found_present = false;
                            for (const auto& of : bb_out_facts[preds[b][pi]]) {
                                if (of.var_id == f.var_id) {
                                    if (of.is_const && of.const_val == f.const_val) found_const = true;
                                    if (of.known_present) found_present = true;
                                    break;
                                }
                            }
                            if (!found_const)   agree_const   = false;
                            if (!found_present) agree_present = false;
                            if (!agree_const && !agree_present) break;
                        }
                        if (agree_const || agree_present) {
                            VarFact merged{};
                            merged.var_id        = f.var_id;
                            merged.is_const      = agree_const;
                            merged.known_present = agree_present;
                            merged.const_val     = agree_const ? f.const_val : 0;
                            merged.vn            = next_vn++;
                            facts.push_back(merged);
                        }
                    }
                }
            }
        }

        auto find_fact = [&](uint16_t id) -> VarFact* {
            for (auto& f : facts) {
                if (f.var_id == id) return &f;
            }
            return nullptr;
        };
        auto get_or_alloc_vn = [&](uint16_t id) -> uint32_t {
            if (auto* f = find_fact(id)) return f->vn;
            const uint32_t vn = next_vn++;
            if (facts.size() < 32u) {
                facts.push_back(VarFact{id, false, false, 0, vn});
            }
            return vn;
        };
        auto set_const = [&](uint16_t id, int32_t val) {
            if (auto* f = find_fact(id)) {
                f->is_const      = true;
                f->known_present = true;
                f->const_val     = val;
                f->vn            = next_vn++;
            } else if (facts.size() < 32u) {
                facts.push_back(VarFact{id, true, true, val, next_vn++});
            }
        };
        auto set_vn = [&](uint16_t id, uint32_t vn) {
            if (auto* f = find_fact(id)) {
                f->is_const      = false;
                f->known_present = true;
                f->const_val     = 0;
                f->vn            = vn;
            } else if (facts.size() < 32u) {
                facts.push_back(VarFact{id, false, true, 0, vn});
            }
        };
        auto find_holder = [&](uint32_t vn) -> int32_t {
            for (const auto& f : facts) {
                if (f.vn == vn) return static_cast<int32_t>(f.var_id);
            }
            return -1;
        };
        auto lookup_expr = [&](uint8_t op, uint32_t lvn, uint32_t rvn, int32_t imm) -> const ExprKey* {
            if (op == MOP_ADD_VAR || op == MOP_MUL_VAR) {
                if (lvn > rvn) std::swap(lvn, rvn);
            }
            for (const auto& e : exprs) {
                if (e.op == op && e.lhs_vn == lvn && e.rhs_vn == rvn && e.imm == imm) {
                    return &e;
                }
            }
            return nullptr;
        };
        auto record_expr = [&](uint8_t op, uint32_t lvn, uint32_t rvn, int32_t imm, uint32_t res_vn, uint16_t holder) {
            if (op == MOP_ADD_VAR || op == MOP_MUL_VAR) {
                if (lvn > rvn) std::swap(lvn, rvn);
            }
            if (exprs.size() < 64u) {
                exprs.push_back(ExprKey{op, lvn, rvn, imm, res_vn, holder});
            }
        };

        for (uint32_t i = bb_start[b]; i < bb_end[b]; ++i) {
            if (dead[i]) continue;
            MicroOp& m = ops[i];

            switch (m.op) {
                case MOP_SET_IMM:
                    set_const(m.lhs_id, m.imm);
                    break;

                case MOP_SET_VAR:
                    if (same_tbl) {
                        if (auto* rf = find_fact(m.rhs_id)) {
                            if (rf->is_const) {
                                m.op  = MOP_SET_IMM;
                                m.imm = rf->const_val;
                                set_const(m.lhs_id, m.imm);
                                break;
                            }
                            if (auto* lf = find_fact(m.lhs_id)) {
                                if (lf->vn == rf->vn && lf->known_present) {
                                    dead[i] = 1u;
                                    break;
                                }
                            }
                            const uint32_t rvn = rf->vn;
                            set_vn(m.lhs_id, rvn);
                        } else {
                            const uint32_t rvn = get_or_alloc_vn(m.rhs_id);
                            set_vn(m.lhs_id, rvn);
                        }
                    } else {
                        set_vn(m.lhs_id, next_vn++);
                    }
                    break;

                case MOP_ADD_IMM:
                case MOP_SUB_IMM:
                case MOP_MUL_IMM:
                case MOP_DIV_IMM:
                case MOP_ROUND_IMM:
                case MOP_MOD_IMM:
                case MOP_SQRT: {
                    if (m.op == MOP_DIV_IMM && m.imm == 0 && m.div_fallback_eff != nullptr) {
                        facts.clear();
                        exprs.clear();
                        break;
                    }
                    if (auto* lf = find_fact(m.lhs_id)) {
                        if (lf->is_const) {
                            int32_t folded = lf->const_val;
                            if (m.op == MOP_ADD_IMM) folded = eng::fixed::FixedAdd(folded, m.imm);
                            else if (m.op == MOP_SUB_IMM) folded = eng::fixed::FixedSub(folded, m.imm);
                            else if (m.op == MOP_MUL_IMM) folded = eng::fixed::FixedMul(folded, m.imm);
                            else if (m.op == MOP_DIV_IMM) folded = eng::fixed::FixedDiv(folded, m.imm == 0 ? 1 : m.imm);
                            else if (m.op == MOP_ROUND_IMM) folded = eng::fixed::FixedRound(folded, m.imm);
                            else if (m.op == MOP_MOD_IMM) folded = eng::fixed::FixedMod(folded, m.imm);
                            else if (m.op == MOP_SQRT) folded = eng::fixed::FixedSqrt(folded);
                            m.op  = MOP_SET_IMM;
                            m.imm = folded;
                            set_const(m.lhs_id, folded);
                            break;
                        }
                    }
                    const auto* lf_pre = find_fact(m.lhs_id);
                    const bool lhs_known_present = (lf_pre != nullptr && lf_pre->known_present);
                    const uint32_t lvn = get_or_alloc_vn(m.lhs_id);
                    if (same_tbl) {
                        if (const auto* ex = lookup_expr(m.op, lvn, 0u, m.imm)) {
                            const int32_t h = find_holder(ex->res_vn);
                            if (h >= 0) {
                                if (static_cast<uint16_t>(h) == m.lhs_id) {
                                    if (lhs_known_present) {
                                        dead[i] = 1u;
                                        set_vn(m.lhs_id, ex->res_vn);
                                        break;
                                    }
                                } else {
                                    m.op     = MOP_SET_VAR;
                                    m.rhs_id = static_cast<uint16_t>(h);
                                    set_vn(m.lhs_id, ex->res_vn);
                                    break;
                                }
                            }
                        }
                    }
                    const uint32_t rvn = next_vn++;
                    set_vn(m.lhs_id, rvn);
                    if (same_tbl) record_expr(m.op, lvn, 0u, m.imm, rvn, m.lhs_id);
                    break;
                }

                case MOP_ADD_VAR:
                case MOP_SUB_VAR:
                case MOP_MUL_VAR:
                case MOP_DIV_VAR:
                case MOP_MOD_VAR: {
                    if (m.op == MOP_DIV_VAR && m.div_fallback_eff != nullptr) {
                        facts.clear();
                        exprs.clear();
                        break;
                    }
                    if (same_tbl) {
                        if (auto* rf = find_fact(m.rhs_id); rf && rf->is_const) {
                            const int32_t c = rf->const_val;
                            if (m.op == MOP_ADD_VAR) m.op = MOP_ADD_IMM;
                            else if (m.op == MOP_SUB_VAR) m.op = MOP_SUB_IMM;
                            else if (m.op == MOP_MUL_VAR) m.op = MOP_MUL_IMM;
                            else if (m.op == MOP_DIV_VAR) m.op = MOP_DIV_IMM;
                            else if (m.op == MOP_MOD_VAR) m.op = MOP_MOD_IMM;
                            m.imm = (m.op == MOP_DIV_IMM && c == 0) ? 1 : c;
                            auto* lf = find_fact(m.lhs_id);
                            const bool lhs_known_present = (lf != nullptr && lf->known_present);
                            if (lf && lf->is_const) {
                                int32_t folded = lf->const_val;
                                if (m.op == MOP_ADD_IMM) folded = eng::fixed::FixedAdd(folded, m.imm);
                                else if (m.op == MOP_SUB_IMM) folded = eng::fixed::FixedSub(folded, m.imm);
                                else if (m.op == MOP_MUL_IMM) folded = eng::fixed::FixedMul(folded, m.imm);
                                else if (m.op == MOP_DIV_IMM) folded = eng::fixed::FixedDiv(folded, m.imm);
                                else if (m.op == MOP_MOD_IMM) folded = eng::fixed::FixedMod(folded, m.imm);
                                m.op  = MOP_SET_IMM;
                                m.imm = folded;
                                set_const(m.lhs_id, folded);
                                break;
                            }
                            if (lhs_known_present && (m.op == MOP_ADD_IMM || m.op == MOP_SUB_IMM) && m.imm == 0) {
                                dead[i] = 1u;
                                break;
                            }
                            if (lhs_known_present && (m.op == MOP_MUL_IMM || m.op == MOP_DIV_IMM) && m.imm == 1000) {
                                dead[i] = 1u;
                                break;
                            }
                            if (m.op == MOP_MUL_IMM && m.imm == 0) {
                                m.op  = MOP_SET_IMM;
                                m.imm = 0;
                                set_const(m.lhs_id, 0);
                                break;
                            }
                            const uint32_t lvn = get_or_alloc_vn(m.lhs_id);
                            const uint32_t out_vn = next_vn++;
                            set_vn(m.lhs_id, out_vn);
                            record_expr(m.op, lvn, 0u, m.imm, out_vn, m.lhs_id);
                            break;
                        }

                        const auto* lf_pre = find_fact(m.lhs_id);
                        const bool lhs_known_present = (lf_pre != nullptr && lf_pre->known_present);
                        const uint32_t lvn = get_or_alloc_vn(m.lhs_id);
                        const uint32_t rvn = get_or_alloc_vn(m.rhs_id);
                        // Unconditional identity: FixedSub(x, x) == 0 for all int32_t including INT32_MIN.
                        if (m.op == MOP_SUB_VAR && lvn == rvn) {
                            m.op  = MOP_SET_IMM;
                            m.imm = 0;
                            set_const(m.lhs_id, 0);
                            break;
                        }
                        if (const auto* ex = lookup_expr(m.op, lvn, rvn, 0)) {
                            const int32_t h = find_holder(ex->res_vn);
                            if (h >= 0) {
                                if (static_cast<uint16_t>(h) == m.lhs_id) {
                                    if (lhs_known_present) {
                                        dead[i] = 1u;
                                        set_vn(m.lhs_id, ex->res_vn);
                                        break;
                                    }
                                } else {
                                    m.op     = MOP_SET_VAR;
                                    m.rhs_id = static_cast<uint16_t>(h);
                                    set_vn(m.lhs_id, ex->res_vn);
                                    break;
                                }
                            }
                        }
                        const uint32_t out_vn = next_vn++;
                        set_vn(m.lhs_id, out_vn);
                        record_expr(m.op, lvn, rvn, 0, out_vn, m.lhs_id);
                    } else {
                        set_vn(m.lhs_id, next_vn++);
                    }
                    break;
                }

                case MOP_JZ_CHECK_IMM:
                case MOP_JZ_ISEQ_IMM:
                    if (same_tbl) {
                        if (auto* lf = find_fact(m.lhs_id); lf && lf->is_const) {
                            const bool inv = (m.flags & MOP_FLAG_INVERT) != 0u;
                            bool taken = false;
                            if (m.op == MOP_JZ_CHECK_IMM) {
                                taken = inv ? (lf->const_val >= m.imm) : (lf->const_val < m.imm);
                            } else {
                                taken = inv ? (lf->const_val == m.imm) : (lf->const_val != m.imm);
                            }
                            if (taken) {
                                m.op = MOP_JMP;
                            } else {
                                dead[i] = 1u;
                            }
                        }
                    }
                    break;

                case MOP_JZ_CHECK_VAR:
                case MOP_JZ_ISEQ_VAR:
                    if (same_tbl) {
                        if (auto* rf = find_fact(m.rhs_id); rf && rf->is_const) {
                            m.op  = (m.op == MOP_JZ_CHECK_VAR) ? MOP_JZ_CHECK_IMM : MOP_JZ_ISEQ_IMM;
                            m.imm = rf->const_val;
                            if (auto* lf = find_fact(m.lhs_id); lf && lf->is_const) {
                                const bool inv = (m.flags & MOP_FLAG_INVERT) != 0u;
                                bool taken = (m.op == MOP_JZ_CHECK_IMM)
                                    ? (inv ? (lf->const_val >= m.imm) : (lf->const_val < m.imm))
                                    : (inv ? (lf->const_val == m.imm) : (lf->const_val != m.imm));
                                if (taken) m.op = MOP_JMP;
                                else dead[i] = 1u;
                            }
                        }
                    }
                    break;

                case MOP_JZ_PROV_FLAG:
                case MOP_JZ_COUNTRY_FLAG:
                case MOP_JZ_NATIVE_TRIG:
                case MOP_JZ_DIRECT_BOOL2:
                case MOP_NATIVE_CHILD:
                    if ((m.flags & MOP_FLAG_PURE_CALL) == 0u) {
                        facts.clear();
                        exprs.clear();
                    }
                    break;

                case MOP_JZ_MEM_I32_EQ:
                case MOP_JZ_MEM_I32_GE:
                case MOP_JMP:
                case MOP_LOOP_INIT:
                case MOP_LOOP_DEC_JNZ:
                    break;

                default:
                    facts.clear();
                    exprs.clear();
                    break;
            }
        }

        bb_out_facts[b] = std::move(facts);
        bb_visited[b]   = 1u;
    }
}

// Confluent interval-guarded bounded E-Graph optimizer (kMaxENodes=256, kMaxIters=4).
// Enforces sum > INT32_MIN for legacy wrap parity and forbids unsound truncated mul/div reassociation.
void OptimizeBlockBoundedEGraph(const std::vector<uint8_t>& is_target,
                                bool same_tbl,
                                std::vector<MicroOp>& ops,
                                std::vector<uint8_t>& dead) {
    static constexpr uint32_t kMaxENodes = 256u;
    static constexpr uint32_t kMaxIters  = 4u;

    const uint32_t count = static_cast<uint32_t>(ops.size());
    if (count == 0u) return;

    enum class EKind : uint8_t {
        VarInit = 0,
        Const   = 1,
        Add     = 2,
        Sub     = 3,
        Mul     = 4,
        Div     = 5,
        Mod     = 6,
        Round   = 7,
        Sqrt    = 8
    };
    struct ENode {
        EKind    kind   = EKind::Const;
        uint32_t a      = 0u; // child e-class, or var_id for VarInit, or uint32(imm) for Const
        uint32_t b      = 0u; // child e-class (or 0 for unary)
        uint32_t eclass = 0u;
        bool     no_sat = false;
    };
    struct EClass {
        uint32_t parent    = 0u;
        int64_t  lo        = INT32_MIN;
        int64_t  hi        = INT32_MAX;
        bool     has_const = false;
        int32_t  const_val = 0;
        int32_t  init_var  = -1; // >= 0 if class represents initial VarInit(var_id)
    };

    auto is_pure_arith_op = [](uint8_t op) noexcept -> bool {
        return (op >= MOP_SET_IMM && op <= MOP_DIV_VAR) ||
               (op >= MOP_ROUND_IMM && op <= MOP_SQRT);
    };

    uint16_t present_ids[64]{};
    uint32_t present_cnt = 0u;
    auto clear_present = [&]() noexcept { present_cnt = 0u; };
    auto is_present = [&](uint16_t id) noexcept -> bool {
        for (uint32_t i = 0u; i < present_cnt; ++i) {
            if (present_ids[i] == id) return true;
        }
        return false;
    };
    auto mark_present = [&](uint16_t id) noexcept {
        if (is_present(id)) return;
        if (present_cnt < 64u) present_ids[present_cnt++] = id;
    };

    uint32_t bb_begin = 0u;
    while (bb_begin < count) {
        if (is_target[bb_begin]) clear_present();
        if (dead[bb_begin] || !is_pure_arith_op(ops[bb_begin].op)) {
            if (!dead[bb_begin]) {
                const MicroOp& nm = ops[bb_begin];
                const bool preserves_present =
                    nm.op == MOP_JZ_CHECK_IMM || nm.op == MOP_JZ_ISEQ_IMM ||
                    nm.op == MOP_JZ_CHECK_VAR || nm.op == MOP_JZ_ISEQ_VAR ||
                    nm.op == MOP_JZ_MEM_I32_EQ || nm.op == MOP_JZ_MEM_I32_GE ||
                    ((nm.op == MOP_JZ_PROV_FLAG || nm.op == MOP_JZ_COUNTRY_FLAG ||
                      nm.op == MOP_JZ_NATIVE_TRIG || nm.op == MOP_JZ_DIRECT_BOOL2 ||
                      nm.op == MOP_NATIVE_CHILD) && (nm.flags & MOP_FLAG_PURE_CALL) != 0u);
                if (!preserves_present) clear_present();
            }
            ++bb_begin;
            continue;
        }
        uint32_t bb_end = bb_begin + 1u;
        while (bb_end < count && !is_target[bb_end] &&
               (dead[bb_end] || is_pure_arith_op(ops[bb_end].op))) {
            ++bb_end;
        }

        // Build bounded E-Graph over straight-line arithmetic segment [bb_begin, bb_end).
        std::vector<ENode>  nodes;
        std::vector<EClass> classes;
        nodes.reserve(64u);
        classes.reserve(64u);

        auto find_ec = [&](uint32_t c) noexcept -> uint32_t {
            while (classes[c].parent != c) {
                classes[c].parent = classes[classes[c].parent].parent;
                c = classes[c].parent;
            }
            return c;
        };
        auto union_ec = [&](uint32_t x, uint32_t y) noexcept -> uint32_t {
            x = find_ec(x);
            y = find_ec(y);
            if (x == y) return x;
            if (x > y) std::swap(x, y);
            classes[y].parent = x;
            classes[x].lo = std::max<int64_t>(classes[x].lo, classes[y].lo);
            classes[x].hi = std::min<int64_t>(classes[x].hi, classes[y].hi);
            if (classes[x].lo > classes[x].hi) {
                classes[x].lo = INT32_MIN;
                classes[x].hi = INT32_MAX;
            }
            if (!classes[x].has_const && classes[y].has_const) {
                classes[x].has_const = true;
                classes[x].const_val = classes[y].const_val;
                classes[x].lo        = classes[y].const_val;
                classes[x].hi        = classes[y].const_val;
            }
            if (classes[x].init_var < 0 && classes[y].init_var >= 0) {
                classes[x].init_var = classes[y].init_var;
            }
            return x;
        };
        auto add_node = [&](EKind kind, uint32_t a, uint32_t b, bool no_sat,
                            int64_t lo, int64_t hi, bool is_c, int32_t cval, int32_t init_v) -> uint32_t {
            if (kind == EKind::Add || kind == EKind::Mul) {
                a = find_ec(a);
                b = find_ec(b);
                if (a > b) std::swap(a, b);
            } else if (kind != EKind::VarInit && kind != EKind::Const) {
                a = find_ec(a);
                if (kind != EKind::Sqrt) b = find_ec(b);
            }
            for (const auto& n : nodes) {
                if (n.kind == kind && n.a == a && n.b == b) {
                    return find_ec(n.eclass);
                }
            }
            if (nodes.size() >= kMaxENodes) {
                return UINT32_MAX;
            }
            const uint32_t ec = static_cast<uint32_t>(classes.size());
            classes.push_back(EClass{ec, lo, hi, is_c, cval, init_v});
            nodes.push_back(ENode{kind, a, b, ec, no_sat});
            return ec;
        };
        auto add_const = [&](int32_t v) -> uint32_t {
            return add_node(EKind::Const, static_cast<uint32_t>(v), 0u, true,
                            static_cast<int64_t>(v), static_cast<int64_t>(v), true, v, -1);
        };
        auto add_var_init = [&](uint16_t vid) -> uint32_t {
            return add_node(EKind::VarInit, static_cast<uint32_t>(vid), 0u, false,
                            INT32_MIN, INT32_MAX, false, 0, static_cast<int32_t>(vid));
        };

        struct VarTrack {
            uint16_t var_id = 0u;
            uint32_t cur_ec = UINT32_MAX;
            uint32_t init_ec = UINT32_MAX;
            std::vector<uint32_t> write_ips;
            bool read_after_write = false;
        };
        std::vector<VarTrack> tracks;
        auto find_track = [&](uint16_t vid) -> VarTrack* {
            for (auto& t : tracks) {
                if (t.var_id == vid) return &t;
            }
            return nullptr;
        };
        auto get_track = [&](uint16_t vid) -> VarTrack* {
            if (auto* t = find_track(vid)) return t;
            const uint32_t init_ec = add_var_init(vid);
            if (init_ec == UINT32_MAX) return nullptr;
            tracks.push_back(VarTrack{vid, init_ec, init_ec, {}, false});
            return &tracks.back();
        };
        auto get_read_ec = [&](uint16_t vid, bool from_rd) -> uint32_t {
            if (from_rd && !same_tbl) {
                // Separate rd_tbl value: encode with high bit 0x10000 so it never aliases dst_tbl[vid].
                return add_node(EKind::VarInit, 0x10000u | static_cast<uint32_t>(vid), 0u, false,
                                INT32_MIN, INT32_MAX, false, 0, -1);
            }
            auto* t = get_track(vid);
            if (!t) return UINT32_MAX;
            if (!t->write_ips.empty()) t->read_after_write = true;
            return find_ec(t->cur_ec);
        };

        bool overflowed_budget = false;
        for (uint32_t ip = bb_begin; ip < bb_end; ++ip) {
            if (dead[ip]) continue;
            const MicroOp& m = ops[ip];
            const bool no_sat = (m.flags & MOP_FLAG_NO_SAT_OVERFLOW) != 0u;
            uint32_t new_ec = UINT32_MAX;

            switch (m.op) {
                case MOP_SET_IMM:
                    new_ec = add_const(m.imm);
                    break;
                case MOP_SET_VAR:
                    new_ec = get_read_ec(m.rhs_id, true);
                    break;
                case MOP_ADD_IMM:
                case MOP_SUB_IMM:
                case MOP_MUL_IMM:
                case MOP_DIV_IMM:
                case MOP_MOD_IMM:
                case MOP_ROUND_IMM: {
                    if (m.op == MOP_DIV_IMM && m.imm == 0 && m.div_fallback_eff != nullptr) {
                        overflowed_budget = true;
                        break;
                    }
                    auto* lt = get_track(m.lhs_id);
                    if (!lt) { overflowed_budget = true; break; }
                    const uint32_t lec = find_ec(lt->cur_ec);
                    const uint32_t rec = add_const(m.imm);
                    if (rec == UINT32_MAX) { overflowed_budget = true; break; }
                    EKind ek = EKind::Add;
                    if (m.op == MOP_SUB_IMM) ek = EKind::Sub;
                    else if (m.op == MOP_MUL_IMM) ek = EKind::Mul;
                    else if (m.op == MOP_DIV_IMM) ek = EKind::Div;
                    else if (m.op == MOP_MOD_IMM) ek = EKind::Mod;
                    else if (m.op == MOP_ROUND_IMM) ek = EKind::Round;
                    int64_t lo = INT32_MIN, hi = INT32_MAX;
                    if (ek == EKind::Add) {
                        lo = std::clamp<int64_t>(classes[lec].lo + static_cast<int64_t>(m.imm), INT32_MIN, INT32_MAX);
                        hi = std::clamp<int64_t>(classes[lec].hi + static_cast<int64_t>(m.imm), INT32_MIN, INT32_MAX);
                        if (m.imm == INT32_MIN && classes[lec].lo == INT32_MIN) {
                            hi = std::max<int64_t>(hi, 0);
                        }
                    } else if (ek == EKind::Sub) {
                        lo = std::clamp<int64_t>(classes[lec].lo - static_cast<int64_t>(m.imm), INT32_MIN, INT32_MAX);
                        hi = std::clamp<int64_t>(classes[lec].hi - static_cast<int64_t>(m.imm), INT32_MIN, INT32_MAX);
                        if (m.imm == INT32_MIN && classes[lec].lo <= 0 && classes[lec].hi >= 0) {
                            lo = INT32_MIN;
                        }
                    }
                    new_ec = add_node(ek, lec, rec, no_sat, lo, hi, false, 0, -1);
                    break;
                }
                case MOP_SQRT: {
                    auto* lt = get_track(m.lhs_id);
                    if (!lt) { overflowed_budget = true; break; }
                    new_ec = add_node(EKind::Sqrt, find_ec(lt->cur_ec), 0u, no_sat, 0, INT32_MAX, false, 0, -1);
                    break;
                }
                case MOP_ADD_VAR:
                case MOP_SUB_VAR:
                case MOP_MUL_VAR:
                case MOP_DIV_VAR:
                case MOP_MOD_VAR: {
                    if (m.op == MOP_DIV_VAR && m.div_fallback_eff != nullptr) {
                        overflowed_budget = true;
                        break;
                    }
                    const uint32_t rec = get_read_ec(m.rhs_id, true);
                    auto* lt = get_track(m.lhs_id);
                    if (!lt || rec == UINT32_MAX) { overflowed_budget = true; break; }
                    const uint32_t lec = find_ec(lt->cur_ec);
                    EKind ek = EKind::Add;
                    if (m.op == MOP_SUB_VAR) ek = EKind::Sub;
                    else if (m.op == MOP_MUL_VAR) ek = EKind::Mul;
                    else if (m.op == MOP_DIV_VAR) ek = EKind::Div;
                    else if (m.op == MOP_MOD_VAR) ek = EKind::Mod;
                    new_ec = add_node(ek, lec, rec, no_sat, INT32_MIN, INT32_MAX, false, 0, -1);
                    break;
                }
                default:
                    overflowed_budget = true;
                    break;
            }
            if (overflowed_budget || new_ec == UINT32_MAX) {
                overflowed_budget = true;
                break;
            }
            auto* dst_t = get_track(m.lhs_id);
            if (!dst_t) { overflowed_budget = true; break; }
            dst_t->cur_ec = find_ec(new_ec);
            dst_t->write_ips.push_back(ip);
        }

        if (!overflowed_budget && !nodes.empty()) {
            for (uint32_t iter = 0u; iter < kMaxIters; ++iter) {
                bool changed = false;

                for (size_t i = 0u; i < nodes.size(); ++i) {
                    ENode& ni = nodes[i];
                    ni.eclass = find_ec(ni.eclass);
                    if (ni.kind != EKind::VarInit && ni.kind != EKind::Const) {
                        ni.a = find_ec(ni.a);
                        if (ni.kind != EKind::Sqrt) ni.b = find_ec(ni.b);
                        if ((ni.kind == EKind::Add || ni.kind == EKind::Mul) && ni.a > ni.b) {
                            std::swap(ni.a, ni.b);
                        }
                    }
                }
                for (size_t i = 0u; i < nodes.size(); ++i) {
                    for (size_t j = i + 1u; j < nodes.size(); ++j) {
                        if (nodes[i].kind == nodes[j].kind &&
                            nodes[i].a == nodes[j].a &&
                            nodes[i].b == nodes[j].b &&
                            find_ec(nodes[i].eclass) != find_ec(nodes[j].eclass)) {
                            union_ec(nodes[i].eclass, nodes[j].eclass);
                            changed = true;
                        }
                    }
                }

                const size_t snap_n = nodes.size();
                for (size_t i = 0u; i < snap_n; ++i) {
                    const ENode n = nodes[i];
                    const uint32_t ec = find_ec(n.eclass);
                    if (n.kind == EKind::VarInit || n.kind == EKind::Const) continue;

                    const uint32_t ca = find_ec(n.a);
                    const uint32_t cb = (n.kind != EKind::Sqrt) ? find_ec(n.b) : 0u;
                    const bool a_const = classes[ca].has_const;
                    const bool b_const = (n.kind != EKind::Sqrt) && classes[cb].has_const;

                    if (n.kind == EKind::Sqrt && a_const) {
                        const uint32_t c_ec = add_const(eng::fixed::FixedSqrt(classes[ca].const_val));
                        if (c_ec != UINT32_MAX && find_ec(c_ec) != ec) { union_ec(ec, c_ec); changed = true; }
                        continue;
                    }
                    if (a_const && b_const) {
                        const int32_t va = classes[ca].const_val;
                        const int32_t vb = classes[cb].const_val;
                        int32_t r = 0;
                        if (n.kind == EKind::Add) r = eng::fixed::FixedAdd(va, vb);
                        else if (n.kind == EKind::Sub) r = eng::fixed::FixedSub(va, vb);
                        else if (n.kind == EKind::Mul) r = eng::fixed::FixedMul(va, vb);
                        else if (n.kind == EKind::Div) r = eng::fixed::FixedDiv(va, vb == 0 ? 1 : vb);
                        else if (n.kind == EKind::Mod) r = eng::fixed::FixedMod(va, vb);
                        else if (n.kind == EKind::Round) r = eng::fixed::FixedRound(va, vb);
                        const uint32_t c_ec = add_const(r);
                        if (c_ec != UINT32_MAX && find_ec(c_ec) != ec) { union_ec(ec, c_ec); changed = true; }
                        continue;
                    }

                    if (n.kind == EKind::Add) {
                        if (a_const && classes[ca].const_val == 0 && cb != ec) { union_ec(ec, cb); changed = true; }
                        if (b_const && classes[cb].const_val == 0 && ca != ec) { union_ec(ec, ca); changed = true; }
                    } else if (n.kind == EKind::Sub) {
                        if (b_const && classes[cb].const_val == 0 && ca != ec) { union_ec(ec, ca); changed = true; }
                        if (ca == cb) {
                            const uint32_t z_ec = add_const(0);
                            if (z_ec != UINT32_MAX && find_ec(z_ec) != ec) { union_ec(ec, z_ec); changed = true; }
                        }
                    } else if (n.kind == EKind::Mul) {
                        if ((a_const && classes[ca].const_val == 0) || (b_const && classes[cb].const_val == 0)) {
                            const uint32_t z_ec = add_const(0);
                            if (z_ec != UINT32_MAX && find_ec(z_ec) != ec) { union_ec(ec, z_ec); changed = true; }
                        }
                        if (a_const && classes[ca].const_val == 1000 && cb != ec) { union_ec(ec, cb); changed = true; }
                        if (b_const && classes[cb].const_val == 1000 && ca != ec) { union_ec(ec, ca); changed = true; }
                    } else if (n.kind == EKind::Div) {
                        if (a_const && classes[ca].const_val == 0) {
                            const uint32_t z_ec = add_const(0);
                            if (z_ec != UINT32_MAX && find_ec(z_ec) != ec) { union_ec(ec, z_ec); changed = true; }
                        }
                        if (b_const && classes[cb].const_val == 1000 && ca != ec) { union_ec(ec, ca); changed = true; }
                        if (b_const && classes[cb].const_val > 0 && classes[cb].const_val < 1000 &&
                            (1000 % classes[cb].const_val) == 0) {
                            const int32_t m_imm = 1000000 / classes[cb].const_val;
                            const uint32_t m_c = add_const(m_imm);
                            if (m_c != UINT32_MAX) {
                                const uint32_t mul_ec = add_node(EKind::Mul, ca, m_c, n.no_sat, INT32_MIN, INT32_MAX, false, 0, -1);
                                if (mul_ec != UINT32_MAX && find_ec(mul_ec) != ec) { union_ec(ec, mul_ec); changed = true; }
                            }
                        }
                    }

                    // Legacy-safe Add/Sub imm coalescing (strictly sum > INT32_MIN) & interval-guarded cancellation.
                    if ((n.kind == EKind::Add || n.kind == EKind::Sub) && (a_const || b_const)) {
                        const uint32_t x_ec = (n.kind == EKind::Add && a_const) ? cb : ca;
                        const int64_t  d2   = (n.kind == EKind::Sub)
                            ? -static_cast<int64_t>(classes[cb].const_val)
                            : static_cast<int64_t>(a_const ? classes[ca].const_val : classes[cb].const_val);

                        for (size_t k = 0u; k < snap_n; ++k) {
                            const ENode& inner = nodes[k];
                            if (find_ec(inner.eclass) != x_ec) continue;
                            if (inner.kind != EKind::Add && inner.kind != EKind::Sub) continue;
                            const uint32_t ia = find_ec(inner.a);
                            const uint32_t ib = find_ec(inner.b);
                            const bool ia_c = classes[ia].has_const;
                            const bool ib_c = classes[ib].has_const;
                            if (!ia_c && !ib_c) continue;
                            if (inner.kind == EKind::Sub && !ib_c) continue;

                            const uint32_t base_ec = (inner.kind == EKind::Add && ia_c) ? ib : ia;
                            const int64_t  d1      = (inner.kind == EKind::Sub)
                                ? -static_cast<int64_t>(classes[ib].const_val)
                                : static_cast<int64_t>(ia_c ? classes[ia].const_val : classes[ib].const_val);

                            const bool same_sign = (d1 >= 0 && d2 >= 0) || (d1 <= 0 && d2 <= 0);
                            const int64_t sum = d1 + d2;
                            const bool safe_interval = (n.no_sat && inner.no_sat) ||
                                ((classes[base_ec].lo + d1) > INT32_MIN && (classes[base_ec].hi + d1) <= INT32_MAX &&
                                 (classes[base_ec].lo + sum) > INT32_MIN && (classes[base_ec].hi + sum) <= INT32_MAX);

                            if (sum == 0 && safe_interval) {
                                if (find_ec(base_ec) != ec) { union_ec(ec, base_ec); changed = true; }
                            } else if ((same_sign || safe_interval) && sum > INT32_MIN && sum <= INT32_MAX) {
                                const uint32_t c_ec = add_const(static_cast<int32_t>(sum >= 0 ? sum : -sum));
                                if (c_ec != UINT32_MAX) {
                                    const uint32_t fused = add_node(
                                        (sum >= 0) ? EKind::Add : EKind::Sub,
                                        base_ec, c_ec, n.no_sat && inner.no_sat,
                                        INT32_MIN, INT32_MAX, false, 0, -1);
                                    if (fused != UINT32_MAX && find_ec(fused) != ec) {
                                        union_ec(ec, fused);
                                        changed = true;
                                    }
                                }
                            }
                        }
                    }
                }
                if (!changed) break;
            }

            for (const auto& t : tracks) {
                if (t.write_ips.empty() || t.read_after_write) continue;
                const uint32_t final_ec = find_ec(t.cur_ec);
                const uint32_t last_ip  = t.write_ips.back();

                if (final_ec == find_ec(t.init_ec)) {
                    if (is_present(t.var_id)) {
                        for (uint32_t wip : t.write_ips) dead[wip] = 1u;
                    }
                    continue;
                }
                if (classes[final_ec].has_const) {
                    for (size_t wi = 0u; wi + 1u < t.write_ips.size(); ++wi) dead[t.write_ips[wi]] = 1u;
                    ops[last_ip].op  = MOP_SET_IMM;
                    ops[last_ip].imm = classes[final_ec].const_val;
                    continue;
                }
                if (same_tbl && t.write_ips.size() >= 1u) {
                    bool replaced_by_var = false;
                    for (const auto& other : tracks) {
                        if (other.var_id == t.var_id) break;
                        if (find_ec(other.cur_ec) == final_ec &&
                            (!other.write_ips.empty() && other.write_ips.back() < last_ip)) {
                            const bool expensive = (t.write_ips.size() > 1u) ||
                                                   (ops[last_ip].op != MOP_SET_VAR && ops[last_ip].op != MOP_SET_IMM);
                            if (expensive) {
                                for (size_t wi = 0u; wi + 1u < t.write_ips.size(); ++wi) dead[t.write_ips[wi]] = 1u;
                                ops[last_ip].op     = MOP_SET_VAR;
                                ops[last_ip].rhs_id = other.var_id;
                                replaced_by_var = true;
                                break;
                            }
                        }
                    }
                    if (replaced_by_var) continue;
                }
                if (t.write_ips.size() > 1u) {
                    const uint32_t init_root = find_ec(t.init_ec);
                    for (const auto& n : nodes) {
                        if (find_ec(n.eclass) != final_ec) continue;
                        if (n.kind == EKind::Add || n.kind == EKind::Sub || n.kind == EKind::Mul) {
                            const uint32_t na = find_ec(n.a);
                            const uint32_t nb = find_ec(n.b);
                            if (na == init_root && classes[nb].has_const) {
                                for (size_t wi = 0u; wi + 1u < t.write_ips.size(); ++wi) dead[t.write_ips[wi]] = 1u;
                                ops[last_ip].op  = (n.kind == EKind::Add) ? MOP_ADD_IMM
                                                   : ((n.kind == EKind::Sub) ? MOP_SUB_IMM : MOP_MUL_IMM);
                                ops[last_ip].imm = classes[nb].const_val;
                                break;
                            }
                            if ((n.kind == EKind::Add || n.kind == EKind::Mul) &&
                                nb == init_root && classes[na].has_const) {
                                for (size_t wi = 0u; wi + 1u < t.write_ips.size(); ++wi) dead[t.write_ips[wi]] = 1u;
                                ops[last_ip].op  = (n.kind == EKind::Add) ? MOP_ADD_IMM : MOP_MUL_IMM;
                                ops[last_ip].imm = classes[na].const_val;
                                break;
                            }
                        }
                    }
                }
            }
        }

        for (uint32_t ip = bb_begin; ip < bb_end; ++ip) {
            if (dead[ip]) continue;
            const MicroOp& m = ops[ip];
            if ((m.op == MOP_DIV_IMM && m.imm == 0 && m.div_fallback_eff != nullptr) ||
                (m.op == MOP_DIV_VAR && m.div_fallback_eff != nullptr)) {
                clear_present();
            } else if (is_pure_arith_op(m.op)) {
                mark_present(m.lhs_id);
            }
        }

        bb_begin = bb_end;
    }
}

struct LoopPromoPlan {
    uint32_t loop_head_ip = 0u;
    uint32_t loop_end_ip  = 0u;
    uint32_t var_cnt      = 0u;
    uint16_t var_ids[4]{};
    uint8_t  reg_ids[4]{};
};

// Detects clean inner counted loops eligible for multi-GPR promotion in same_tbl_mode.
std::vector<LoopPromoPlan> AnalyzeLoopPromotions(const std::vector<MicroOp>& ops,
                                                 const std::vector<uint8_t>& dead,
                                                 const std::vector<uint8_t>& is_target) {
    std::vector<LoopPromoPlan> plans;
    const uint32_t count = static_cast<uint32_t>(ops.size());
    if (count < 3u) return plans;

    // Determine which callee-saved GPRs are completely free across the entire block in same_tbl_mode.
    bool block_uses_scope = false;
    bool block_uses_arg3  = false;
    for (uint32_t i = 0u; i < count; ++i) {
        if (dead[i]) continue;
        switch (ops[i].op) {
            case MOP_NATIVE_CHILD:
                block_uses_scope = true;
                block_uses_arg3  = true;
                break;
            case MOP_JZ_PROV_FLAG:
            case MOP_JZ_COUNTRY_FLAG:
            case MOP_JZ_NATIVE_TRIG:
            case MOP_JZ_DIRECT_BOOL2:
                block_uses_scope = true;
                break;
            case MOP_JZ_MEM_I32_EQ:
            case MOP_JZ_MEM_I32_GE:
                if (!ops[i].direct_fn) block_uses_scope = true;
                break;
            case MOP_DIV_IMM:
                if (ops[i].imm == 0 && ops[i].div_fallback_eff != nullptr) {
                    block_uses_scope = true;
                    block_uses_arg3  = true;
                }
                break;
            case MOP_DIV_VAR:
                if (ops[i].div_fallback_eff != nullptr) {
                    block_uses_scope = true;
                    block_uses_arg3  = true;
                }
                break;
            default:
                break;
        }
    }

    uint8_t avail_regs[4]{};
    uint32_t avail_cnt = 0u;
    avail_regs[avail_cnt++] = 13u; // r13d is always free in same_tbl_mode (rd_tbl == dst_tbl == r12)
    if (!block_uses_arg3)  avail_regs[avail_cnt++] = 15u; // r15d
    if (!block_uses_scope) avail_regs[avail_cnt++] = 14u; // r14d

    uint32_t i = 0u;
    while (i < count) {
        if (dead[i] || ops[i].op != MOP_LOOP_INIT) {
            ++i;
            continue;
        }
        const uint32_t head = i + 1u;
        uint32_t end_ip = count;
        bool valid_loop = (head < count);
        for (uint32_t k = head; k < count; ++k) {
            if (dead[k]) continue;
            const MicroOp& m = ops[k];
            if (m.op == MOP_LOOP_DEC_JNZ) {
                if (m.target_ip == head) {
                    end_ip = k;
                } else {
                    valid_loop = false;
                }
                break;
            }
            if (m.op == MOP_LOOP_INIT || m.op == MOP_NATIVE_CHILD || m.op == MOP_SQRT ||
                m.op == MOP_JZ_PROV_FLAG || m.op == MOP_JZ_COUNTRY_FLAG ||
                m.op == MOP_JZ_NATIVE_TRIG || m.op == MOP_JZ_DIRECT_BOOL2 ||
                (m.op == MOP_DIV_IMM && m.imm == 0 && m.div_fallback_eff != nullptr) ||
                (m.op == MOP_DIV_VAR && m.div_fallback_eff != nullptr)) {
                valid_loop = false;
                break;
            }
            if (IsBranchMicroOp(m.op, m.flags)) {
                if (m.target_ip < head) {
                    valid_loop = false;
                    break;
                }
            }
        }
        if (!valid_loop || end_ip >= count) {
            ++i;
            continue;
        }
        // Require straight-line inner loop body (no internal branches skipping writes) for exact present/dirty parity.
        for (uint32_t k = head; k < end_ip; ++k) {
            if (!dead[k] && IsBranchMicroOp(ops[k].op, ops[k].flags)) {
                valid_loop = false;
                break;
            }
        }
        for (uint32_t k = 0u; k < count && valid_loop; ++k) {
            if (k >= head && k <= end_ip) continue;
            if (!dead[k] && IsBranchMicroOp(ops[k].op, ops[k].flags)) {
                if (ops[k].target_ip >= head && ops[k].target_ip <= end_ip) {
                    valid_loop = false;
                }
            }
        }
        // Ensure loop_head is not targeted by anything other than end_ip, and exit isn't jumped into weirdly.
        (void)is_target;
        if (!valid_loop) {
            ++i;
            continue;
        }

        // Count variable accesses & writes inside [head, end_ip).
        struct VarFreq { uint16_t id; uint32_t refs; bool written; };
        std::vector<VarFreq> freqs;
        auto add_ref = [&](uint16_t vid, bool wr) {
            for (auto& f : freqs) {
                if (f.id == vid) {
                    ++f.refs;
                    if (wr) f.written = true;
                    return;
                }
            }
            freqs.push_back(VarFreq{vid, 1u, wr});
        };

        for (uint32_t k = head; k < end_ip; ++k) {
            if (dead[k]) continue;
            const MicroOp& m = ops[k];
            switch (m.op) {
                case MOP_SET_IMM:
                case MOP_ADD_IMM:
                case MOP_SUB_IMM:
                case MOP_MUL_IMM:
                case MOP_DIV_IMM:
                case MOP_ROUND_IMM:
                case MOP_MOD_IMM:
                    add_ref(m.lhs_id, true);
                    break;
                case MOP_SET_VAR:
                case MOP_ADD_VAR:
                case MOP_SUB_VAR:
                case MOP_MUL_VAR:
                case MOP_DIV_VAR:
                case MOP_MOD_VAR:
                    add_ref(m.rhs_id, false);
                    add_ref(m.lhs_id, true);
                    break;
                case MOP_JZ_CHECK_IMM:
                case MOP_JZ_ISEQ_IMM:
                    add_ref(m.lhs_id, false);
                    break;
                case MOP_JZ_CHECK_VAR:
                case MOP_JZ_ISEQ_VAR:
                    add_ref(m.lhs_id, false);
                    add_ref(m.rhs_id, false);
                    break;
                default:
                    break;
            }
        }

        if (!freqs.empty()) {
            std::sort(freqs.begin(), freqs.end(), [](const VarFreq& a, const VarFreq& b) {
                if (a.refs != b.refs) return a.refs > b.refs;
                return a.id < b.id;
            });

            // Count how many distinct variables are written in the loop.
            uint32_t written_vars = 0u;
            for (const auto& f : freqs) {
                if (f.written) ++written_vars;
            }
            // If all written vars fit in avail_cnt + 1, we can also use volatile r9d safely (0 alloc_chunk calls in loop!).
            uint8_t local_regs[4]{};
            uint32_t local_cap = avail_cnt;
            for (uint32_t r = 0u; r < avail_cnt; ++r) local_regs[r] = avail_regs[r];
            if (local_cap < 4u && written_vars <= local_cap + 1u && freqs.size() <= local_cap + 1u) {
                local_regs[local_cap++] = 9u; // r9d
            }

            const uint32_t promote_n = std::min<uint32_t>(static_cast<uint32_t>(freqs.size()), local_cap);
            if (promote_n > 0u) {
                LoopPromoPlan plan{};
                plan.loop_head_ip = head;
                plan.loop_end_ip  = end_ip;
                plan.var_cnt      = promote_n;
                for (uint32_t p = 0u; p < promote_n; ++p) {
                    plan.var_ids[p] = freqs[p].id;
                    plan.reg_ids[p] = local_regs[p];
                }
                plans.push_back(plan);
            }
        }
        i = end_ip + 1u;
    }
    return plans;
}

}

JitBlockFn CompileBlockToX64(const MicroOp* ops, uint32_t count, bool direct_native_calls) {
    return CompileBlockToX64Ex(ops, count, direct_native_calls, BlockOptTier::MiniSsa);
}

JitBlockFn CompileBlockToX64Ex(const MicroOp* ops, uint32_t count, bool direct_native_calls, BlockOptTier tier) {
    if (!ops || count == 0 || count > 65535u) return nullptr;
    // Giant blocks (>16K ops) use O(N) MiniSsa linear pass to keep JIT compile time < 2 ms & low peak memory.
    if (count > 16384u && tier != BlockOptTier::MiniSsa) {
        tier = BlockOptTier::MiniSsa;
    }

    std::vector<uint8_t> is_target(count + 1, 0);
    uintptr_t hint_anchor = 0u;
    bool has_rd_ops = false;
    bool has_loops  = false;
    for (uint32_t i = 0; i < count; ++i) {
        if (IsBranchMicroOp(ops[i].op, ops[i].flags)) {
            if (ops[i].target_ip <= count) is_target[ops[i].target_ip] = 1;
        }
        if (ops[i].op == MOP_LOOP_INIT || ops[i].op == MOP_LOOP_DEC_JNZ) {
            has_loops = true;
        }
        if (hint_anchor == 0u && ops[i].direct_fn &&
            ((ops[i].op == MOP_JZ_NATIVE_TRIG && direct_native_calls) || ops[i].op == MOP_JZ_DIRECT_BOOL2)) {
            hint_anchor = reinterpret_cast<uintptr_t>(ops[i].direct_fn);
        }
        switch (ops[i].op) {
            case MOP_SET_VAR:
            case MOP_ADD_VAR:
            case MOP_SUB_VAR:
            case MOP_MUL_VAR:
            case MOP_DIV_VAR:
            case MOP_MOD_VAR:
            case MOP_JZ_CHECK_IMM:
            case MOP_JZ_CHECK_VAR:
            case MOP_JZ_ISEQ_IMM:
            case MOP_JZ_ISEQ_VAR:
                has_rd_ops = true;
                break;
            default:
                break;
        }
    }

    std::vector<MicroOp> base_opt_ops;
    std::vector<uint8_t> base_dead;
    OptimizeBlockMiniSsa(ops, count, is_target, base_opt_ops, base_dead);

    const bool use_same_tbl_fast_path = (has_rd_ops || (has_loops && tier != BlockOptTier::MiniSsa)) && (count <= 256u);

    std::vector<MicroOp> same_opt_ops = base_opt_ops;
    std::vector<uint8_t> same_dead    = base_dead;
    std::vector<MicroOp> gen_opt_ops  = base_opt_ops;
    std::vector<uint8_t> gen_dead     = base_dead;

    if (tier != BlockOptTier::MiniSsa) {
        OptimizeBlockCfgGvn(is_target, false, gen_opt_ops, gen_dead);
        if (tier == BlockOptTier::BoundedEGraph) {
            OptimizeBlockBoundedEGraph(is_target, false, gen_opt_ops, gen_dead);
        }
        if (use_same_tbl_fast_path) {
            OptimizeBlockCfgGvn(is_target, true, same_opt_ops, same_dead);
            if (tier == BlockOptTier::BoundedEGraph) {
                OptimizeBlockBoundedEGraph(is_target, true, same_opt_ops, same_dead);
            }
        }
    }

    const std::vector<LoopPromoPlan> same_loop_plans =
        (use_same_tbl_fast_path && tier != BlockOptTier::MiniSsa)
            ? AnalyzeLoopPromotions(same_opt_ops, same_dead, is_target)
            : std::vector<LoopPromoPlan>{};

    const uintptr_t slab_rx_hint = hint_anchor ? EnsureSlabRxForAnchor(hint_anchor, count * 24u + 64u) : 0u;

    for (int attempt = 0; attempt < 2; ++attempt) {
        X64Asm a;
        a.rel32_slab_rx = (attempt == 0) ? slab_rx_hint : 0u;
        a.code.reserve(count * (use_same_tbl_fast_path ? 40u : 24u) + 64u);
        a.cold.reserve(count * 16u + 64u);

        auto emit_body = [&](bool same_tbl) -> bool {
            const std::vector<MicroOp>& opt_ops = same_tbl ? same_opt_ops : gen_opt_ops;
            const std::vector<uint8_t>& dead    = same_tbl ? same_dead : gen_dead;

            a.same_tbl_mode = same_tbl;
            a.promo_cnt     = 0u;
            a.InvalidateChunkCache();
            std::vector<size_t> op_offsets(count + 1, 0);
            const size_t fixup_start = a.fixups.size();
            const LoopPromoPlan* active_plan = nullptr;

            auto find_plan_by_head = [&](uint32_t ip) -> const LoopPromoPlan* {
                if (!same_tbl) return nullptr;
                for (const auto& p : same_loop_plans) {
                    if (p.loop_head_ip == ip) return &p;
                }
                return nullptr;
            };

            auto flush_active_plan = [&]() {
                if (!active_plan) return;
                // Disable promotion first so EmitWriteVar writes back to VarChunk in memory!
                const uint32_t pcnt = a.promo_cnt;
                X64Asm::PromotedRegSlot saved[4]{};
                for (uint32_t k = 0u; k < pcnt; ++k) saved[k] = a.promo_slots[k];
                a.promo_cnt = 0u;
                a.live_dst_var_id = -1;
                for (uint32_t k = 0u; k < pcnt; ++k) {
                    if (saved[k].dirty && saved[k].reg_id == 9u) {
                        a.EmitMovEaxFromGpr32(saved[k].reg_id);
                        a.EmitWriteVar(saved[k].var_id);
                    }
                }
                for (uint32_t k = 0u; k < pcnt; ++k) {
                    if (saved[k].dirty && saved[k].reg_id != 9u) {
                        a.EmitMovEaxFromGpr32(saved[k].reg_id);
                        a.EmitWriteVar(saved[k].var_id);
                    }
                }
                active_plan = nullptr;
            };

            for (uint32_t i = 0; i < count; ++i) {
                // If exiting an active promoted loop (at loop_end_ip + 1), land exit target here and flush GPRs.
                if (active_plan && i == active_plan->loop_end_ip + 1u) {
                    flush_active_plan();
                    if (is_target[i]) a.InvalidateChunkCache();
                    op_offsets[i] = a.code.size();
                } else {
                    if (const LoopPromoPlan* lp = find_plan_by_head(i)) {
                        // Pre-header loads BEFORE loop_head label (so backedge jumps straight into promoted loop!).
                        a.FlushPendingDirtyBits();
                        a.promo_cnt = 0u;
                        for (uint32_t p = 0u; p < lp->var_cnt; ++p) {
                            a.EmitReadVar(false, lp->var_ids[p]);
                            a.EmitMovGpr32FromEax(lp->reg_ids[p]);
                            a.promo_slots[p] = {lp->var_ids[p], lp->reg_ids[p], false};
                        }
                        a.promo_cnt   = lp->var_cnt;
                        active_plan   = lp;
                        a.live_dst_var_id = -1;
                    }
                    if (is_target[i]) a.InvalidateChunkCache();
                    op_offsets[i] = a.code.size();
                }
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
                        if (m.imm == 0 && m.div_fallback_eff != nullptr) {
                            a.EmitCall5Helper(m.div_fallback_eff, static_cast<uint8_t>(kRtDivZero));
                        } else {
                            a.EmitReadVar(false, m.lhs_id);
                            a.EmitFixedDivImm(m.imm);
                            a.EmitWriteVar(m.lhs_id);
                        }
                        break;

                    case MOP_DIV_VAR:
                        if (m.div_fallback_eff != nullptr) {
                            a.FlushPendingDirtyBits();
                            a.InvalidateChunkCache();
                            a.EmitReadVar(true, m.rhs_id);
                            a.B(0x89, 0xC7);                         // mov edi, eax
                            a.B(0x85, 0xFF);                         // test edi, edi
                            a.B(0x0F, 0x85); size_t jnz_off = a.code.size(); a.I32(0); // jnz nonzero
                            a.EmitCall5Helper(m.div_fallback_eff, static_cast<uint8_t>(kRtDivZero));
                            a.B(0xE9); size_t jmp_done = a.code.size(); a.I32(0);      // jmp done
                            size_t nz_pos = a.code.size();
                            int32_t rel_nz = static_cast<int32_t>(nz_pos - (jnz_off + 4u));
                            std::memcpy(a.code.data() + jnz_off, &rel_nz, 4u);
                            a.InvalidateChunkCache();
                            a.EmitReadVar(false, m.lhs_id);
                            a.EmitFixedDivNonZero();
                            a.EmitWriteVar(m.lhs_id);
                            a.FlushPendingDirtyBits();
                            a.InvalidateChunkCache();
                            size_t done_pos = a.code.size();
                            int32_t rel_done = static_cast<int32_t>(done_pos - (jmp_done + 4u));
                            std::memcpy(a.code.data() + jmp_done, &rel_done, 4u);
                        } else {
                            a.EmitReadVar(true, m.rhs_id);
                            a.B(0x89, 0xC7);
                            a.B(0xB9); a.I32(1);
                            a.B(0x85, 0xFF);
                            a.B(0x0F, 0x44, 0xF9);
                            a.EmitReadVar(false, m.lhs_id);
                            a.EmitFixedDivNonZero();
                            a.EmitWriteVar(m.lhs_id);
                        }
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
                        // Promoted into already-saved callee-saved ebp (zero stack traffic).
                        a.B(0xBD); a.I32(m.imm); // mov ebp, imm32
                        break;

                    case MOP_LOOP_DEC_JNZ:
                        a.FlushPendingDirtyBits();
                        a.B(0xFF, 0xCD); // dec ebp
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
                            a.EmitDirectCall(reinterpret_cast<uintptr_t>(m.direct_fn));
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
                        if (!m.direct_fn) return false;
                        a.FlushPendingDirtyBits();
                        bool inv = (m.flags & MOP_FLAG_INVERT) != 0;
                        a.B(0x48, 0xB9); a.U64(reinterpret_cast<uint64_t>(m.native_ptr));
                        a.B(0x4C, 0x89, 0xF2);
                        a.EmitDirectCall(reinterpret_cast<uintptr_t>(m.direct_fn));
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
                        return false;
                }
            }

            flush_active_plan();
            a.FlushPendingDirtyBits();
            op_offsets[count] = a.code.size();
            a.EmitEpilogue();

            for (size_t fi = fixup_start; fi < a.fixups.size(); ++fi) {
                const auto& fx = a.fixups[fi];
                if (fx.target_ip > count) return false;
                intptr_t diff = static_cast<intptr_t>(op_offsets[fx.target_ip]) - static_cast<intptr_t>(fx.disp32_off + 4);
                int32_t rel = static_cast<int32_t>(diff);
                memcpy(a.code.data() + fx.disp32_off, &rel, 4);
            }
            return true;
        };

        a.EmitPrologue();

        if (use_same_tbl_fast_path) {
            // Single-check dst_tbl == rd_tbl && dst_tbl != nullptr fast path:
            // shares r10 chunk cache and live eax across reads & writes with zero rd_tbl null checks.
            a.B(0x4D, 0x39, 0xEC); // cmp r12, r13
            a.GuardJccBoundary(6);
            a.B(0x0F, 0x85);       // jne rel32 slow_entry
            const size_t jne_slow_disp = a.code.size();
            a.I32(0);

            a.B(0x4D, 0x85, 0xE4); // test r12, r12
            a.GuardJccBoundary(6);
            a.B(0x0F, 0x84);       // jz rel32 slow_entry
            const size_t jz_slow_disp = a.code.size();
            a.I32(0);

            if (!emit_body(true)) return nullptr;

            const size_t slow_entry = a.code.size();
            const int32_t rel_jne = static_cast<int32_t>(
                static_cast<intptr_t>(slow_entry) - static_cast<intptr_t>(jne_slow_disp + 4u));
            const int32_t rel_jz = static_cast<int32_t>(
                static_cast<intptr_t>(slow_entry) - static_cast<intptr_t>(jz_slow_disp + 4u));
            memcpy(a.code.data() + jne_slow_disp, &rel_jne, 4);
            memcpy(a.code.data() + jz_slow_disp, &rel_jz, 4);

            if (!emit_body(false)) return nullptr;
        } else {
            if (!emit_body(false)) return nullptr;
        }

        if (a.overflowed) return nullptr;

        bool rel32_oor = false;
        void* mem = CommitJitCodeDualZone(
            a.code.data(), a.code.size(),
            a.cold.empty() ? nullptr : a.cold.data(), a.cold.size(),
            a.hc_fixups.empty() ? nullptr : &a.hc_fixups,
            UnwindKind::Block,
            a.abs_call_fixups.empty() ? nullptr : &a.abs_call_fixups,
            hint_anchor, &rel32_oor);
        if (mem) {
            g_jit_compiled.fetch_add(1, std::memory_order_relaxed);
            g_jit_bytes.fetch_add(a.code.size() + a.cold.size(), std::memory_order_relaxed);
            return reinterpret_cast<JitBlockFn>(mem);
        }
        if (!rel32_oor) return nullptr;
    }
    return nullptr;
}

JitTrigFn CompileTriggerToX64(const MicroOp* ops, uint32_t count, bool direct_native_calls) {
    if (!ops || count == 0 || count > 2048) return nullptr;

    std::vector<uint8_t> is_target(count + 2, 0);
    uintptr_t hint_anchor = 0u;
    for (uint32_t i = 0; i < count; ++i) {
        if (IsBranchMicroOp(ops[i].op, ops[i].flags)) {
            if (ops[i].target_ip <= count + 1) is_target[ops[i].target_ip] = 1;
        }
        if (hint_anchor == 0u && ops[i].direct_fn &&
            ((ops[i].op == MOP_JZ_NATIVE_TRIG && direct_native_calls) || ops[i].op == MOP_JZ_DIRECT_BOOL2)) {
            hint_anchor = reinterpret_cast<uintptr_t>(ops[i].direct_fn);
        }
    }

    const uintptr_t slab_rx_hint = hint_anchor ? EnsureSlabRxForAnchor(hint_anchor, count * 24u + 48u) : 0u;

    for (int attempt = 0; attempt < 2; ++attempt) {
        X64Asm a;
        a.rel32_slab_rx = (attempt == 0) ? slab_rx_hint : 0u;
        a.code.reserve(count * 24 + 48);
        std::vector<size_t> op_offsets(count + 2, 0);

        a.B(0xF3, 0x0F, 0x1E, 0xFA); // ENDBR64 (Intel CET IBT landing pad)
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
                        a.EmitDirectCall(reinterpret_cast<uintptr_t>(m.direct_fn));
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
                    a.EmitDirectCall(reinterpret_cast<uintptr_t>(m.direct_fn));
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
        if (a.overflowed) return nullptr;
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

        bool rel32_oor = false;
        void* mem = CommitJitCode(
            a.code.data(), a.code.size(), UnwindKind::Trig,
            a.abs_call_fixups.empty() ? nullptr : &a.abs_call_fixups,
            hint_anchor, &rel32_oor);
        if (mem) {
            g_jit_trig_compiled.fetch_add(1, std::memory_order_relaxed);
            g_jit_bytes.fetch_add(a.code.size(), std::memory_order_relaxed);
            return reinterpret_cast<JitTrigFn>(mem);
        }
        if (!rel32_oor) return nullptr;
    }
    return nullptr;
}

JitFixedMulI64Fn CompileFixedMulScaleI64(int64_t scale) {
    if (scale <= 0LL) return nullptr;
    X64Asm a;
    a.code.reserve(128);
    a.cold.reserve(64);

    // Cold overflow path: rcx=a, rdx=b intact; tail-call FixedMulScaleSatI64Fallback(a, b, scale)
    const size_t cold_ov = a.cold.size();
    a.CB(0x49, 0xB8); // mov r8, scale
    const uint64_t scale_u = static_cast<uint64_t>(scale);
    a.CI32(static_cast<int32_t>(scale_u & 0xFFFFFFFFULL));
    a.CI32(static_cast<int32_t>(scale_u >> 32));
    a.CB(0x48, 0xB8); // mov rax, &FixedMulScaleSatI64Fallback
    const uint64_t fb_addr = reinterpret_cast<uint64_t>(&FixedMulScaleSatI64Fallback);
    a.CI32(static_cast<int32_t>(fb_addr & 0xFFFFFFFFULL));
    a.CI32(static_cast<int32_t>(fb_addr >> 32));
    a.CB(0xFF, 0xE0); // jmp rax

    // Hot leaf function:
    a.B(0xF3, 0x0F, 0x1E, 0xFA); // ENDBR64
    a.B(0x48, 0x89, 0xC8);       // mov rax, rcx
    a.B(0x49, 0x89, 0xD1);       // mov r9, rdx
    if (!a.EmitFixedMulScale(scale, true, cold_ov)) return nullptr;
    a.B(0xC3);                   // ret
    if (a.overflowed) return nullptr;

    void* mem = CommitJitCodeDualZone(
        a.code.data(), a.code.size(),
        a.cold.empty() ? nullptr : a.cold.data(), a.cold.size(),
        a.hc_fixups.empty() ? nullptr : &a.hc_fixups,
        UnwindKind::Leaf);
    if (!mem) return nullptr;

    g_jit_bytes.fetch_add(a.code.size() + a.cold.size(), std::memory_order_relaxed);
    return reinterpret_cast<JitFixedMulI64Fn>(mem);
}

JitFormulaFn CompileFormulaToX64(const FormulaDesc& desc) {
    if (desc.node_count > 128u) return nullptr;
    if (desc.node_count > 0u && !desc.nodes) return nullptr;

    // Zero-node constant leaf: *out_val = base_val; return out_val;
    if (desc.node_count == 0u) {
        X64Asm a;
        a.code.reserve(32u);
        a.B(0xF3, 0x0F, 0x1E, 0xFA); // ENDBR64
        a.B(0x48, 0xB8); a.U64(static_cast<uint64_t>(desc.base_val)); // mov rax, base_val
        a.B(0x48, 0x89, 0x02);       // mov [rdx], rax
        a.B(0x48, 0x89, 0xD0);       // mov rax, rdx
        a.B(0xC3);                   // ret
        void* mem = CommitJitCode(a.code.data(), a.code.size(), UnwindKind::Leaf);
        if (!mem) return nullptr;
        g_jit_compiled.fetch_add(1u, std::memory_order_relaxed);
        g_jit_bytes.fetch_add(a.code.size(), std::memory_order_relaxed);
        return reinterpret_cast<JitFormulaFn>(mem);
    }

    bool need_magic_div = false;
    bool need_eval_sv   = false;
    uintptr_t hint_anchor = desc.eval_sv_fn ? desc.eval_sv_fn
                                            : (desc.scope_guard_ctor ? desc.scope_guard_ctor : desc.scope_guard_dtor);
    for (uint32_t i = 0; i < desc.node_count; ++i) {
        const auto& n = desc.nodes[i];
        if (hint_anchor == 0u && n.trigger_fn != 0u) hint_anchor = n.trigger_fn;
        if (!n.mul_is_const) {
            need_eval_sv   = true;
            need_magic_div = true;
        } else if (n.mul_const != 100000LL && n.mul_const != 0LL) {
            need_magic_div = true;
        }
        if (!n.add_is_const) {
            need_eval_sv = true;
        }
    }
    if (need_eval_sv && desc.eval_sv_fn == 0u) return nullptr;

    const uintptr_t slab_rx_hint = hint_anchor ? EnsureSlabRxForAnchor(hint_anchor, 64u + desc.node_count * 96u) : 0u;

    for (int attempt = 0; attempt < 2; ++attempt) {
        X64Asm a;
        a.rel32_slab_rx = (attempt == 0) ? slab_rx_hint : 0u;
        a.code.reserve(64u + static_cast<size_t>(desc.node_count) * 96u);
        if (need_magic_div) {
            a.cold.reserve(static_cast<size_t>(desc.node_count) * 32u + 32u);
        }

        // Prologue matching UnwindInfoFormula (14 bytes total, 16-byte stack aligned):
        a.B(0xF3, 0x0F, 0x1E, 0xFA); // ENDBR64 (4)
        a.B(0x53);                   // push rbx (5)
        a.B(0x55);                   // push rbp (6)
        a.B(0x56);                   // push rsi (7)
        a.B(0x57);                   // push rdi (8)
        a.B(0x41, 0x54);             // push r12 (10)
        a.B(0x48, 0x83, 0xEC, 0x50); // sub rsp, 0x50 (14)

        a.B(0x48, 0x89, 0xD7);       // mov rdi, rdx (out_val)
        a.B(0x4C, 0x89, 0xC5);       // mov rbp, r8  (scope_ctx)
        a.B(0x49, 0xBC); a.U64(static_cast<uint64_t>(desc.base_val)); // mov r12, base_val
        if (need_magic_div) {
            a.B(0x48, 0xBB); a.U64(0x29F16B11C6D1E109ULL); // mov rbx, signed /100000 magic
        }
        if (need_eval_sv) {
            a.B(0x48, 0xBE); a.U64(desc.eval_sv_fn);       // mov rsi, eval_sv_fn
        }

        if (desc.scope_guard_ctor != 0u) {
            a.B(0x48, 0x8D, 0x4C, 0x24, 0x30); // lea rcx, [rsp+0x30]
            a.B(0x48, 0x89, 0xEA);             // mov rdx, rbp
            a.B(0x45, 0x31, 0xC0);             // xor r8d, r8d
            a.EmitDirectCall(desc.scope_guard_ctor);
        }

        std::vector<size_t> early_exit_disp32s;
        early_exit_disp32s.reserve(desc.node_count);

        // Multiplies rcx * r12 with JO overflow guard into cold exact 128-bit saturated fallback,
        // then divides 64-bit product by 100000 via preloaded magic in rbx into r12.
        auto emit_mul_div_100k_rcx_r12 = [&]() {
            const size_t cold_ov = a.cold.size();
            a.CB(0x4C, 0x89, 0xE2);                   // mov rdx, r12 (rcx still holds mul operand)
            a.CB(0x49, 0xC7, 0xC0); a.CI32(100000);   // mov r8, 100000
            a.EmitColdDirectCall(reinterpret_cast<uintptr_t>(&FixedMulScaleSatI64Fallback));
            a.CB(0x49, 0x89, 0xC4);                   // mov r12, rax
            const size_t fix_ov_ret = a.hc_fixups.size();
            a.EmitColdJmpToHot(0u);                   // jmp hot_mul_done (patched below)

            a.B(0x48, 0x89, 0xC8);       // mov rax, rcx
            a.B(0x49, 0x0F, 0xAF, 0xC4); // imul rax, r12 (OF=1 on 64-bit signed overflow)
            a.EmitHotJccToCold(0x80, cold_ov); // jo cold_ov
            a.B(0x48, 0xF7, 0xEB);       // imul rbx (rdx:rax = rax * magic)
            a.B(0x48, 0xC1, 0xFA, 0x0E); // sar rdx, 14
            a.B(0x48, 0x89, 0xD0);       // mov rax, rdx
            a.B(0x48, 0xC1, 0xE8, 0x3F); // shr rax, 63
            a.B(0x4C, 0x8D, 0x24, 0x02); // lea r12, [rdx + rax]
            a.hc_fixups[fix_ov_ret].target_off = a.code.size();
        };

        for (uint32_t i = 0; i < desc.node_count; ++i) {
            const auto& n = desc.nodes[i];
            size_t skip_disp32 = 0;
            bool has_skip = false;

            if (n.trigger_fn != 0u) {
                a.B(0x48, 0xB9); a.U64(n.node_ptr);   // mov rcx, node_ptr
                a.B(0x48, 0x89, 0xEA);                // mov rdx, rbp
                a.EmitDirectCall(n.trigger_fn);
                a.B(0x84, 0xC0);                      // test al, al
                a.GuardJccBoundary(6);
                a.B(0x0F, 0x84);                      // jz rel32 skip_node
                skip_disp32 = a.code.size();
                a.I32(0);
                has_skip = true;
            }

            // Multiply step: acc = (mul * acc) / 100000
            if (n.mul_is_const) {
                if (n.mul_const == 0LL) {
                    a.B(0x45, 0x31, 0xE4); // xor r12d, r12d
                } else if (n.mul_const != 100000LL) {
                    a.B(0x48, 0xB9); a.U64(static_cast<uint64_t>(n.mul_const)); // mov rcx, mul_const
                    emit_mul_div_100k_rcx_r12();
                }
            } else {
                a.B(0x48, 0xB9); a.U64(n.mul_sv_ptr);        // mov rcx, mul_sv_ptr
                a.B(0x48, 0x8D, 0x54, 0x24, 0x28);           // lea rdx, [rsp+0x28]
                a.B(0x49, 0x89, 0xE8);                       // mov r8, rbp
                a.B(0x45, 0x31, 0xC9);                       // xor r9d, r9d
                a.B(0xC6, 0x44, 0x24, 0x20, 0x00);           // mov byte ptr [rsp+0x20], 0
                a.B(0xFF, 0xD6);                             // call rsi
                a.B(0x48, 0x8B, 0x4C, 0x24, 0x28);           // mov rcx, [rsp+0x28]
                emit_mul_div_100k_rcx_r12();
            }

            // Add step: acc += add; if (acc == 0) break;
            const bool is_last = (i + 1u == desc.node_count);
            if (n.add_is_const) {
                if (n.add_const == 0LL) {
                    if (!is_last) {
                        a.B(0x4D, 0x85, 0xE4); // test r12, r12
                    }
                } else if (n.add_const >= -2147483648LL && n.add_const <= 2147483647LL) {
                    a.B(0x49, 0x81, 0xC4); a.I32(static_cast<int32_t>(n.add_const)); // add r12, imm32
                } else {
                    a.B(0x48, 0xB8); a.U64(static_cast<uint64_t>(n.add_const));      // mov rax, imm64
                    a.B(0x49, 0x01, 0xC4);                                           // add r12, rax
                }
            } else {
                a.B(0x48, 0xB9); a.U64(n.add_sv_ptr);        // mov rcx, add_sv_ptr
                a.B(0x48, 0x8D, 0x54, 0x24, 0x28);           // lea rdx, [rsp+0x28]
                a.B(0x49, 0x89, 0xE8);                       // mov r8, rbp
                a.B(0x45, 0x31, 0xC9);                       // xor r9d, r9d
                a.B(0xC6, 0x44, 0x24, 0x20, 0x00);           // mov byte ptr [rsp+0x20], 0
                a.B(0xFF, 0xD6);                             // call rsi
                a.B(0x4C, 0x03, 0x64, 0x24, 0x28);           // add r12, [rsp+0x28]
            }

            if (!is_last) {
                a.GuardJccBoundary(6);
                a.B(0x0F, 0x84); // jz rel32 epilogue_exit
                early_exit_disp32s.push_back(a.code.size());
                a.I32(0);
            }

            if (has_skip) {
                const int32_t rel = static_cast<int32_t>(
                    static_cast<intptr_t>(a.code.size()) - static_cast<intptr_t>(skip_disp32 + 4u));
                std::memcpy(a.code.data() + skip_disp32, &rel, 4);
            }
        }

        const size_t epilogue_off = a.code.size();
        for (size_t d_off : early_exit_disp32s) {
            const int32_t rel = static_cast<int32_t>(
                static_cast<intptr_t>(epilogue_off) - static_cast<intptr_t>(d_off + 4u));
            std::memcpy(a.code.data() + d_off, &rel, 4);
        }

        a.B(0x4C, 0x89, 0x27); // mov [rdi], r12
        if (desc.scope_guard_dtor != 0u) {
            a.B(0x48, 0x8D, 0x4C, 0x24, 0x30); // lea rcx, [rsp+0x30]
            a.EmitDirectCall(desc.scope_guard_dtor);
        }
        a.B(0x48, 0x89, 0xF8);       // mov rax, rdi
        a.B(0x48, 0x83, 0xC4, 0x50); // add rsp, 0x50
        a.B(0x41, 0x5C);             // pop r12
        a.B(0x5F);                   // pop rdi
        a.B(0x5E);                   // pop rsi
        a.B(0x5D);                   // pop rbp
        a.B(0x5B);                   // pop rbx
        a.B(0xC3);                   // ret

        if (a.overflowed) return nullptr;

        bool rel32_oor = false;
        void* mem = CommitJitCodeDualZone(
            a.code.data(), a.code.size(),
            a.cold.empty() ? nullptr : a.cold.data(), a.cold.size(),
            a.hc_fixups.empty() ? nullptr : &a.hc_fixups,
            UnwindKind::Formula,
            a.abs_call_fixups.empty() ? nullptr : &a.abs_call_fixups,
            hint_anchor, &rel32_oor);
        if (mem) {
            g_jit_compiled.fetch_add(1u, std::memory_order_relaxed);
            g_jit_bytes.fetch_add(a.code.size() + a.cold.size(), std::memory_order_relaxed);
            return reinterpret_cast<JitFormulaFn>(mem);
        }
        if (!rel32_oor) return nullptr;
    }
    return nullptr;
}

namespace {

inline bool IsPureReorderableChild(const BoolTriggerChildDesc& c) noexcept {
    if (c.is_pure) return true;
    return (c.inline_kind != BoolTriggerInlineKind::None) &&
           (c.v23_fallback == 0u) &&
           (c.opt_fn == 0u);
}

inline uint64_t EstChildCostWeight(const BoolTriggerChildDesc& c) noexcept {
    if (c.est_cost != 0u) return static_cast<uint64_t>(c.est_cost);
    if (c.inline_kind != BoolTriggerInlineKind::None) {
        return (c.scope_mask != 0ULL) ? 14ULL : 8ULL;
    }
    if (c.opt_fn != 0u) return 64ULL;
    return (c.scope_mask != 0ULL) ? 24ULL : 40ULL;
}

} // namespace

void SortPureTriggerChildrenSmith(BoolTriggerChildDesc* children,
                                  uint32_t count,
                                  TrigBoolMode mode) noexcept {
    if (!children || count < 2u) return;

    // Short-circuit probability numerator in Q16:
    //   AND: short-circuits when child evaluates FALSE -> maximize q_i / w_i
    //   OR / NOR: short-circuits when child evaluates TRUE -> maximize p_i / w_i
    // Respects c.invert polarity unless caller already provided post-invert fail_prob_q16.
    const bool maximize_fail_prob = (mode == TrigBoolMode::And);
    auto short_circuit_prob_q16 = [maximize_fail_prob](const BoolTriggerChildDesc& c) noexcept -> uint64_t {
        uint64_t q = (c.fail_prob_q16 != 0u) ? static_cast<uint64_t>(c.fail_prob_q16) : 32768ULL;
        if (q > 65535ULL) q = 65535ULL;
        if (c.invert && !c.fail_prob_post_invert) {
            q = 65536ULL - q;
        }
        return maximize_fail_prob ? q : (65536ULL - q);
    };

    uint32_t i = 0u;
    while (i < count) {
        if (!IsPureReorderableChild(children[i])) {
            ++i;
            continue;
        }
        uint32_t j = i + 1u;
        while (j < count && IsPureReorderableChild(children[j])) {
            ++j;
        }
        if (j - i >= 2u) {
            std::stable_sort(children + i, children + j,
                [&](const BoolTriggerChildDesc& a, const BoolTriggerChildDesc& b) noexcept {
                    const uint64_t pa = short_circuit_prob_q16(a);
                    const uint64_t pb = short_circuit_prob_q16(b);
                    const uint64_t wa = EstChildCostWeight(a);
                    const uint64_t wb = EstChildCostWeight(b);
                    return (pa * wb) > (pb * wa);
                });
        }
        i = j;
    }
}

void SortPureTriggerChildrenCorrelated(BoolTriggerChildDesc* children,
                                       uint32_t count,
                                       TrigBoolMode mode,
                                       const CorrelatedTriggerProfile* profile) noexcept {
    if (!children || count < 2u) return;
    if (!profile || !profile->cont_masks || profile->sample_count == 0u) {
        SortPureTriggerChildrenSmith(children, count, mode);
        return;
    }

    const uint32_t capped_count = (count > 64u) ? 64u : count;
    const uint32_t samp_cnt     = (profile->sample_count > 128u) ? 128u : profile->sample_count;
    const uint64_t* const samp_base =
        (profile->sample_count > 128u)
            ? (profile->cont_masks + (profile->sample_count - 128u))
            : profile->cont_masks;

    uint32_t i = 0u;
    while (i < capped_count) {
        if (!IsPureReorderableChild(children[i])) {
            ++i;
            continue;
        }
        uint32_t j = i + 1u;
        while (j < capped_count && IsPureReorderableChild(children[j])) {
            ++j;
        }
        const uint32_t r = j - i;
        if (r <= 2u) {
            if (r == 2u) {
                SortPureTriggerChildrenSmith(children + i, r, mode);
            }
            i = j;
            continue;
        }

        uint64_t local_masks[128]{};
        const uint64_t run_mask = (r == 64u) ? ~0ULL : ((1ULL << r) - 1ULL);
        for (uint32_t t = 0u; t < samp_cnt; ++t) {
            local_masks[t] = (samp_base[t] >> i) & run_mask;
        }

        uint32_t weights[64]{};
        for (uint32_t k = 0u; k < r; ++k) {
            const uint64_t w = EstChildCostWeight(children[i + k]);
            weights[k] = (w > 0xFFFFFFFFULL) ? 0xFFFFFFFFu : static_cast<uint32_t>(w);
        }

        uint32_t order[64]{};
        bool ok = false;
        if (r <= 12u) {
            ok = eng::algo::SolveExactConjunctionDP(
                r, local_masks, samp_cnt, weights, order, profile->shrinkage_kappa);
        } else {
            ok = eng::algo::SolveGreedyConjunction4Approx(
                r, local_masks, samp_cnt, weights, order);
        }

        if (ok) {
            BoolTriggerChildDesc tmp[64]{};
            for (uint32_t k = 0u; k < r; ++k) {
                tmp[k] = children[i + order[k]];
            }
            for (uint32_t k = 0u; k < r; ++k) {
                children[i + k] = tmp[k];
            }
        } else {
            SortPureTriggerChildrenSmith(children + i, r, mode);
        }
        i = j;
    }
}

JitBoolTriggerFn CompileBoolTriggerToX64(const BoolTriggerChildDesc* children,
                                         uint32_t count,
                                         TrigBoolMode mode,
                                         const TriggerJitRuntimeEnv* env) {
    return CompileBoolTriggerToX64(children, count, mode, env, nullptr);
}

JitBoolTriggerFn CompileBoolTriggerToX64(const BoolTriggerChildDesc* children,
                                         uint32_t count,
                                         TrigBoolMode mode,
                                         const TriggerJitRuntimeEnv* env,
                                         const CorrelatedTriggerProfile* profile) {
    if (count > 64u) return nullptr;
    if (count > 0u && !children) return nullptr;

    const bool default_true = (mode != TrigBoolMode::Or);
    const bool skip_if_nz   = (mode == TrigBoolMode::And);

    if (count == 0u) {
        X64Asm a;
        a.B(0xF3, 0x0F, 0x1E, 0xFA); // ENDBR64
        if (default_true) {
            a.B(0xB8); a.I32(1);     // mov eax, 1
        } else {
            a.B(0x31, 0xC0);         // xor eax, eax
        }
        a.B(0xC3);                   // ret
        void* mem = CommitJitCode(a.code.data(), a.code.size(), UnwindKind::Leaf);
        if (!mem) return nullptr;
        g_jit_trig_compiled.fetch_add(1u, std::memory_order_relaxed);
        g_jit_bytes.fetch_add(a.code.size(), std::memory_order_relaxed);
        return reinterpret_cast<JitBoolTriggerFn>(mem);
    }

    BoolTriggerChildDesc ordered[64]{};
    for (uint32_t i = 0u; i < count; ++i) {
        ordered[i] = children[i];
    }
    if (profile && profile->cont_masks && profile->sample_count > 0u) {
        SortPureTriggerChildrenCorrelated(ordered, count, mode, profile);
    } else {
        SortPureTriggerChildrenSmith(ordered, count, mode);
    }

    const uint32_t scope_type_off          = env ? env->scope_type_off : 0x08u;
    const uint32_t scope_id_off            = env ? env->scope_id_off : 0x10u;
    const uint32_t scope_dptr_off          = env ? env->scope_dptr_off : 0x1Cu;
    const uint32_t scope_isvalid_vslot_off = env ? env->scope_isvalid_vslot_off : 0x38u;
    const uint32_t pool_entries_off        = env ? env->pool_entries_off : 0x18u;
    const uint32_t pool_cap_off            = env ? env->pool_cap_off : 0x20u;
    const uint32_t country_id_off          = env ? env->country_id_off : 0x20u;
    const uint32_t country_type_off        = env ? env->country_type_off : 0u;

    const bool scope_offs_valid = (scope_type_off <= 0x7FFFFFFFu &&
                                   scope_isvalid_vslot_off <= 0x7FFFFFFFu);

    // Fail-closed: IsCountryType inline leaf requires an explicit non-zero country_type_off.
    const bool has_ct_env = (env != nullptr &&
                             env->is_country_type_v3_va != 0u &&
                             env->get_country_fn_va != 0u &&
                             env->country_pool_slot_va != 0u &&
                             env->null_country_slot_va != 0u &&
                             country_type_off != 0u &&
                             country_type_off <= 0x7FFFFFFFu &&
                             country_id_off <= 0x7FFFFFFFu &&
                             scope_type_off <= 0x7FFFFFFFu &&
                             scope_id_off <= 0x7FFFFFFFu &&
                             scope_dptr_off <= 0x7FFFFFFFu &&
                             pool_entries_off <= 0x7FFFFFFFu &&
                             pool_cap_off <= 0x7FFFFFFFu);

    bool any_scope_mask = false;
    bool any_inline_ct  = false;
    uintptr_t hint_anchor = (env && env->get_country_fn_va) ? env->get_country_fn_va : 0u;
    for (uint32_t i = 0u; i < count; ++i) {
        const bool is_ct = has_ct_env && (ordered[i].inline_kind == BoolTriggerInlineKind::IsCountryType);
        if (!is_ct && (!ordered[i].child_ptr || !ordered[i].eval_fn)) return nullptr;
        if (ordered[i].scope_mask != 0ULL) any_scope_mask = true;
        if (is_ct) any_inline_ct = true;
        if (hint_anchor == 0u && ordered[i].eval_fn != 0u) hint_anchor = ordered[i].eval_fn;
    }
    if (any_scope_mask && !scope_offs_valid) return nullptr;

    const uintptr_t slab_rx_hint = hint_anchor ? EnsureSlabRxForAnchor(hint_anchor, 64u + count * 112u) : 0u;

    for (int attempt = 0; attempt < 2; ++attempt) {
        X64Asm a;
        a.rel32_slab_rx = (attempt == 0) ? slab_rx_hint : 0u;
        a.code.reserve(64u + static_cast<size_t>(count) * 112u);
        if (any_scope_mask || any_inline_ct) {
            a.cold.reserve(static_cast<size_t>(count) * 80u);
        }
        // Prologue matching UnwindInfoTrig (13 bytes, 16-byte aligned):
        a.B(0xF3, 0x0F, 0x1E, 0xFA); // ENDBR64 (4)
        a.B(0x53);                   // push rbx (5)
        a.B(0x41, 0x55);             // push r13 (7)
        a.B(0x41, 0x56);             // push r14 (9)
        a.B(0x48, 0x83, 0xEC, 0x20); // sub rsp, 0x20 (13)

        a.B(0x48, 0x89, 0xD3);       // mov rbx, rdx (scope_ctx)

        if (any_scope_mask) {
            // Load scope->bits (+scope_type_off) into r13 and initialize lazy IsValid cache r14d = -1.
            // Null-scope guard: if rbx == 0 -> r13 = 0, r14d = 0 (never dereferences nullptr).
            a.B(0x45, 0x31, 0xED);             // xor r13d, r13d
            a.B(0x45, 0x31, 0xF6);             // xor r14d, r14d
            a.B(0x48, 0x85, 0xDB);             // test rbx, rbx
            const size_t jz_null_scope = a.EmitJcc8(0x74);
            if (scope_type_off <= 0x7Fu) {
                a.B(0x4C, 0x8B, 0x6B, static_cast<uint8_t>(scope_type_off)); // mov r13, [rbx + disp8]
            } else {
                a.B(0x4C, 0x8B, 0xAB); a.I32(static_cast<int32_t>(scope_type_off)); // mov r13, [rbx + disp32]
            }
            a.B(0x41, 0xBE); a.I32(-1);        // mov r14d, -1 (uncached IsValid)
            a.Patch8(jz_null_scope);
        }

        std::vector<size_t> early_disp32s;
        early_disp32s.reserve(count);

        // Helper: emit inline CIsCountryTypeTrigger::Evaluate using volatile regs {rax, rcx, rdx}.
        // Preserves callee-saved {rbx, r13, r14} and 16-byte stack alignment + 0x20 shadow space.
        // Leaves flags set from `cmp qword ptr [rax + country_type_off], expected_imm64`.
        // When emit_sete_al is true, also emits `sete al` right after `cmp`.
        auto emit_inline_is_country_type = [&](uint64_t expected_type, bool emit_sete_al, bool need_rbx_null_guard) {
            // Cold path 1: slow_get_country (scope_bits != 4) -> call get_country_fn_va(rbx), jmp hot_have_country
            const size_t cold_slow_get = a.cold.size();
            a.CB(0x48, 0x89, 0xD9); // mov rcx, rbx
            a.EmitColdDirectCall(env->get_country_fn_va);
            const size_t fix_slow_have_idx = a.hc_fixups.size();
            a.EmitColdJmpToHot(0u); // jmp hot_have_country (patched below)

            // Cold path 2: null_country (null scope or pool lookup miss) -> rax = *null_country_slot_va
            const size_t cold_null_ctry = a.cold.size();
            a.CB(0x48, 0xB8); a.CU64(env->null_country_slot_va); // mov rax, null_country_slot_va
            a.CB(0x48, 0x8B, 0x00);                             // mov rax, [rax]
            const size_t fix_null_have_idx = a.hc_fixups.size();
            a.EmitColdJmpToHot(0u);                             // jmp hot_have_country (patched below)

            // Hot path:
            // 0. Null-check rbx before dereferencing [rbx + scope_type_off] when not already guaranteed non-null.
            if (need_rbx_null_guard) {
                a.B(0x48, 0x85, 0xDB);                    // test rbx, rbx
                a.EmitHotJccToCold(0x84, cold_null_ctry); // jz cold_null_ctry
            }
            // 1. Verify scope_bits == 4
            if (scope_type_off <= 0x7Fu) {
                a.B(0x48, 0x83, 0x7B, static_cast<uint8_t>(scope_type_off), 0x04); // cmp qword ptr [rbx + disp8], 4
            } else {
                a.B(0x48, 0x83, 0xBB); a.I32(static_cast<int32_t>(scope_type_off)); a.B(0x04); // cmp qword ptr [rbx + disp32], 4
            }
            a.EmitHotJccToCold(0x85, cold_slow_get);      // jne cold_slow_get

            // 2. Check cached object pointer at [rbx + scope_dptr_off]
            if (scope_dptr_off <= 0x7Fu) {
                a.B(0x48, 0x8B, 0x43, static_cast<uint8_t>(scope_dptr_off)); // mov rax, qword ptr [rbx + disp8]
            } else {
                a.B(0x48, 0x8B, 0x83); a.I32(static_cast<int32_t>(scope_dptr_off)); // mov rax, qword ptr [rbx + disp32]
            }
            a.B(0x48, 0x85, 0xC0);                        // test rax, rax
            a.GuardJccBoundary(6);
            a.B(0x0F, 0x85);                              // jnz rel32 hot_have_country
            const size_t jnz_have_disp32 = a.code.size();
            a.I32(0);

            // 3. Inline CountryPool lookup using parameterized pool & country offsets
            a.B(0x48, 0xB8); a.U64(env->country_pool_slot_va); // mov rax, country_pool_slot_va
            a.B(0x48, 0x8B, 0x00);                        // mov rax, [rax]
            a.B(0x48, 0x85, 0xC0);                        // test rax, rax
            a.EmitHotJccToCold(0x84, cold_null_ctry);     // jz cold_null_ctry
            if (scope_id_off <= 0x7Fu) {
                a.B(0x8B, 0x53, static_cast<uint8_t>(scope_id_off)); // mov edx, dword ptr [rbx + disp8]
            } else {
                a.B(0x8B, 0x93); a.I32(static_cast<int32_t>(scope_id_off)); // mov edx, dword ptr [rbx + disp32]
            }
            a.B(0x8B, 0xCA);                              // mov ecx, edx
            a.B(0x81, 0xE1); a.I32(0x00FFFFFF);           // and ecx, 0x00FFFFFF
            if (pool_cap_off <= 0x7Fu) {
                a.B(0x3B, 0x48, static_cast<uint8_t>(pool_cap_off)); // cmp ecx, dword ptr [rax + disp8]
            } else {
                a.B(0x3B, 0x88); a.I32(static_cast<int32_t>(pool_cap_off)); // cmp ecx, dword ptr [rax + disp32]
            }
            a.EmitHotJccToCold(0x83, cold_null_ctry);     // jae cold_null_ctry
            if (pool_entries_off <= 0x7Fu) {
                a.B(0x48, 0x8B, 0x40, static_cast<uint8_t>(pool_entries_off)); // mov rax, qword ptr [rax + disp8]
            } else {
                a.B(0x48, 0x8B, 0x80); a.I32(static_cast<int32_t>(pool_entries_off)); // mov rax, qword ptr [rax + disp32]
            }
            a.B(0x48, 0x03, 0xC9);                        // add rcx, rcx
            a.B(0x48, 0x8B, 0x44, 0xC8, 0x08);            // mov rax, qword ptr [rax + rcx*8 + 8]
            a.B(0x48, 0x85, 0xC0);                        // test rax, rax
            a.EmitHotJccToCold(0x84, cold_null_ctry);     // jz cold_null_ctry
            if (country_id_off <= 0x7Fu) {
                a.B(0x39, 0x50, static_cast<uint8_t>(country_id_off)); // cmp dword ptr [rax + disp8], edx
            } else {
                a.B(0x39, 0x90); a.I32(static_cast<int32_t>(country_id_off)); // cmp dword ptr [rax + disp32], edx
            }
            a.EmitHotJccToCold(0x85, cold_null_ctry);     // jne cold_null_ctry

            // hot_have_country:
            const size_t hot_have_country = a.code.size();
            a.hc_fixups[fix_slow_have_idx].target_off = hot_have_country;
            a.hc_fixups[fix_null_have_idx].target_off = hot_have_country;
            const int32_t rel_hc = static_cast<int32_t>(
                static_cast<intptr_t>(hot_have_country) - static_cast<intptr_t>(jnz_have_disp32 + 4u));
            std::memcpy(a.code.data() + jnz_have_disp32, &rel_hc, 4);

            a.B(0x48, 0xB9); a.U64(expected_type);        // mov rcx, expected_type
            if (country_type_off <= 0x7Fu) {
                a.B(0x48, 0x39, 0x48, static_cast<uint8_t>(country_type_off)); // cmp qword ptr [rax + disp8], rcx
            } else {
                a.B(0x48, 0x39, 0x88); a.I32(static_cast<int32_t>(country_type_off)); // cmp qword ptr [rax + disp32], rcx
            }
            if (emit_sete_al) {
                a.B(0x0F, 0x94, 0xC0);                    // sete al
            }
        };

        for (uint32_t i = 0u; i < count; ++i) {
            const auto& c = ordered[i];
            const bool child_skip_nz = skip_if_nz ^ c.invert;
            const bool inline_ct = has_ct_env && (c.inline_kind == BoolTriggerInlineKind::IsCountryType);
            bool direct_cmp_branch = false;

            if (c.scope_mask != 0ULL) {
                const size_t cold_call_v7 = a.cold.size();
                a.CB(0x48, 0x8B, 0x03);             // mov rax, [rbx]
                a.CB(0x48, 0x89, 0xD9);             // mov rcx, rbx
                if (scope_isvalid_vslot_off <= 0x7Fu) {
                    a.CB(0xFF, 0x50, static_cast<uint8_t>(scope_isvalid_vslot_off)); // call qword ptr [rax + disp8]
                } else {
                    a.CB(0xFF, 0x90); a.CI32(static_cast<int32_t>(scope_isvalid_vslot_off)); // call qword ptr [rax + disp32]
                }
                a.CB(0x44, 0x0F, 0xB6, 0xF0);       // movzx r14d, al
                a.CB(0x45, 0x85, 0xF6);             // test r14d, r14d
                const size_t fix_v7_ok_idx = a.hc_fixups.size();
                a.EmitColdJccToHot(0x85, 0u);       // jnz hot_scope_ok (patched below)

                const size_t cold_scope_fail = a.cold.size();
                size_t fix_v23_ok_idx    = SIZE_MAX;
                size_t fix_null_done_idx = SIZE_MAX;
                if (c.v23_fallback != 0u) {
                    a.CB(0x31, 0xC0);               // xor eax, eax
                    a.CB(0x48, 0x85, 0xDB);         // test rbx, rbx
                    fix_null_done_idx = a.hc_fixups.size();
                    a.EmitColdJccToHot(0x84, 0u);   // jz hot_eval_done (patched below)
                    a.CB(0x48, 0xB9); a.CU64(c.child_ptr);    // mov rcx, child_ptr
                    a.CB(0x48, 0x89, 0xDA);                   // mov rdx, rbx
                    a.EmitColdDirectCall(c.v23_fallback);
                    a.CB(0x84, 0xC0);                         // test al, al
                    fix_v23_ok_idx = a.hc_fixups.size();
                    a.EmitColdJccToHot(0x85, 0u);   // jnz hot_scope_ok (patched below)
                } else {
                    a.CB(0x31, 0xC0);               // xor eax, eax
                }
                const size_t fix_fail_done_idx = a.hc_fixups.size();
                a.EmitColdJmpToHot(0u);             // jmp hot_eval_done (patched below)

                // Hot path: inline scope_mask test + cached r14d IsValid check
                if (c.scope_mask <= 0x7FFFFFFFULL) {
                    a.B(0x49, 0xF7, 0xC5);
                    a.I32(static_cast<int32_t>(c.scope_mask)); // test r13, imm32
                } else {
                    a.B(0x48, 0xB8); a.U64(c.scope_mask);      // mov rax, imm64
                    a.B(0x4C, 0x85, 0xE8);                     // test rax, r13
                }
                a.EmitHotJccToCold(0x84, cold_scope_fail);     // jz cold_scope_fail
                a.B(0x45, 0x85, 0xF6);                         // test r14d, r14d
                a.EmitHotJccToCold(0x84, cold_scope_fail);     // jz cold_scope_fail (known invalid)
                a.EmitHotJccToCold(0x88, cold_call_v7);        // js cold_call_v7    (uncached == -1)

                const size_t hot_scope_ok = a.code.size();
                a.hc_fixups[fix_v7_ok_idx].target_off = hot_scope_ok;
                if (fix_v23_ok_idx != SIZE_MAX) {
                    a.hc_fixups[fix_v23_ok_idx].target_off = hot_scope_ok;
                }

                if (inline_ct) {
                    emit_inline_is_country_type(c.inline_imm64, true, false);
                } else {
                    a.B(0x48, 0xB9); a.U64(c.child_ptr); // mov rcx, child_ptr
                    a.B(0x48, 0x89, 0xDA);               // mov rdx, rbx
                    a.EmitDirectCall(c.eval_fn);
                }

                const size_t hot_eval_done = a.code.size();
                a.hc_fixups[fix_fail_done_idx].target_off = hot_eval_done;
                if (fix_null_done_idx != SIZE_MAX) {
                    a.hc_fixups[fix_null_done_idx].target_off = hot_eval_done;
                }
            } else if (inline_ct) {
                direct_cmp_branch = (c.opt_fn == 0u);
                emit_inline_is_country_type(c.inline_imm64, !direct_cmp_branch, true);
            } else {
                a.B(0x48, 0xB9); a.U64(c.child_ptr); // mov rcx, child_ptr
                a.B(0x48, 0x89, 0xDA);               // mov rdx, rbx
                a.EmitDirectCall(c.eval_fn);
            }

            if (direct_cmp_branch) {
                a.GuardJccBoundary(6);
                a.B(0x0F, child_skip_nz ? 0x85 : 0x84);
                early_disp32s.push_back(a.code.size());
                a.I32(0);
            } else {
                a.B(0x84, 0xC0);                     // test al, al

                if (c.opt_fn == 0u) {
                    a.GuardJccBoundary(6);
                    a.B(0x0F, child_skip_nz ? 0x84 : 0x85); // jz (skip_if_nz) or jnz (!skip_if_nz) early_ret
                    early_disp32s.push_back(a.code.size());
                    a.I32(0);
                } else {
                    a.GuardJccBoundary(6);
                    a.B(0x0F, child_skip_nz ? 0x85 : 0x84); // jnz or jz next_child
                    const size_t next_disp32 = a.code.size();
                    a.I32(0);

                    a.B(0x48, 0xB9); a.U64(c.child_ptr); // mov rcx, child_ptr
                    a.EmitDirectCall(c.opt_fn);
                    a.B(0x84, 0xC0);                     // test al, al
                    a.GuardJccBoundary(6);
                    a.B(0x0F, 0x84);                     // jz rel32 early_ret
                    early_disp32s.push_back(a.code.size());
                    a.I32(0);

                    const int32_t rel_next = static_cast<int32_t>(
                        static_cast<intptr_t>(a.code.size()) - static_cast<intptr_t>(next_disp32 + 4u));
                    std::memcpy(a.code.data() + next_disp32, &rel_next, 4);
                }
            }
        }

        // default_ret:
        if (default_true) {
            a.B(0xB8); a.I32(1);   // mov eax, 1
        } else {
            a.B(0x31, 0xC0);       // xor eax, eax
        }
        const size_t jmp_epi = a.EmitJmp8(); // GuardJccBoundary(2) + EB rel8

        const size_t early_off = a.code.size();
        for (size_t d_off : early_disp32s) {
            const int32_t rel_e = static_cast<int32_t>(
                static_cast<intptr_t>(early_off) - static_cast<intptr_t>(d_off + 4u));
            std::memcpy(a.code.data() + d_off, &rel_e, 4);
        }
        if (default_true) {
            a.B(0x31, 0xC0);       // xor eax, eax (AND/NOR early fail -> 0)
        } else {
            a.B(0xB8); a.I32(1);   // mov eax, 1   (OR early pass -> 1)
        }

        // epi:
        a.Patch8(jmp_epi);
        a.B(0x48, 0x83, 0xC4, 0x20); // add rsp, 0x20
        a.B(0x41, 0x5E);             // pop r14
        a.B(0x41, 0x5D);             // pop r13
        a.B(0x5B);                   // pop rbx
        a.B(0xC3);                   // ret

        if (a.overflowed) return nullptr;

        bool rel32_oor = false;
        void* mem = CommitJitCodeDualZone(
            a.code.data(), a.code.size(),
            a.cold.empty() ? nullptr : a.cold.data(), a.cold.size(),
            a.hc_fixups.empty() ? nullptr : &a.hc_fixups,
            UnwindKind::Trig,
            a.abs_call_fixups.empty() ? nullptr : &a.abs_call_fixups,
            hint_anchor, &rel32_oor);
        if (mem) {
            g_jit_trig_compiled.fetch_add(1u, std::memory_order_relaxed);
            g_jit_bytes.fetch_add(a.code.size() + a.cold.size(), std::memory_order_relaxed);
            return reinterpret_cast<JitBoolTriggerFn>(mem);
        }
        if (!rel32_oor) return nullptr;
    }
    return nullptr;
}

JitBoolTriggerFn CompileDecisionDagToX64(const eng::algo::DecisionDagNode* dag,
                                         uint32_t dag_count,
                                         const BoolTriggerChildDesc* leaves,
                                         uint32_t leaf_count,
                                         const TriggerJitRuntimeEnv* env,
                                         uint16_t root_node) {
    if (!dag || dag_count == 0u || dag_count > 256u) return nullptr;
    if (leaf_count > 64u) return nullptr;
    if (leaf_count > 0u && !leaves) return nullptr;

    // Resolve root node: auto-detect unique in-degree-0 internal node when root_node == 0xFFFFu.
    uint16_t root = root_node;
    if (root == 0xFFFFu) {
        std::vector<uint32_t> indeg(dag_count, 0u);
        for (uint32_t u = 0u; u < dag_count; ++u) {
            if (dag[u].pred_idx >= 0) {
                if (dag[u].on_false >= dag_count || dag[u].on_true >= dag_count) return nullptr;
                ++indeg[dag[u].on_false];
                ++indeg[dag[u].on_true];
            }
        }
        uint16_t found = 0xFFFFu;
        for (uint32_t u = 0u; u < dag_count; ++u) {
            if (dag[u].pred_idx >= 0 && indeg[u] == 0u) {
                found = static_cast<uint16_t>(u);
            }
        }
        root = (found != 0xFFFFu) ? found : static_cast<uint16_t>(dag_count - 1u);
    }
    if (root >= dag_count) return nullptr;

    // Terminal root fast path (constant 0 or 1 leaf function).
    if (dag[root].pred_idx < 0) {
        X64Asm a;
        a.B(0xF3, 0x0F, 0x1E, 0xFA); // ENDBR64
        if (dag[root].term_value != 0u) {
            a.B(0xB8); a.I32(1);     // mov eax, 1
        } else {
            a.B(0x31, 0xC0);         // xor eax, eax
        }
        a.B(0xC3);                   // ret
        void* mem = CommitJitCode(a.code.data(), a.code.size(), UnwindKind::Leaf);
        if (!mem) return nullptr;
        g_jit_trig_compiled.fetch_add(1u, std::memory_order_relaxed);
        g_jit_bytes.fetch_add(a.code.size(), std::memory_order_relaxed);
        return reinterpret_cast<JitBoolTriggerFn>(mem);
    }

    // DFS topological sort from root (verifies acyclicity & collects reachable internal nodes).
    std::vector<uint8_t>  color(dag_count, 0u); // 0=unvisited, 1=visiting, 2=done
    std::vector<uint16_t> post_order;
    post_order.reserve(dag_count);

    auto dfs = [&](auto&& self, uint16_t u) -> bool {
        if (u >= dag_count) return false;
        if (color[u] == 1u) return false; // cycle detected
        if (color[u] == 2u) return true;
        color[u] = 1u;
        if (dag[u].pred_idx >= 0) {
            const uint32_t p = static_cast<uint32_t>(dag[u].pred_idx);
            if (p >= leaf_count) return false;
            if (!self(self, dag[u].on_false)) return false;
            if (!self(self, dag[u].on_true))  return false;
            post_order.push_back(u);
        }
        color[u] = 2u;
        return true;
    };
    if (!dfs(dfs, root) || post_order.empty()) return nullptr;

    // Reverse post-order puts root first and every parent before its children.
    std::reverse(post_order.begin(), post_order.end());
    const size_t n_emit = post_order.size();

    const uint32_t scope_type_off          = env ? env->scope_type_off : 0x08u;
    const uint32_t scope_id_off            = env ? env->scope_id_off : 0x10u;
    const uint32_t scope_dptr_off          = env ? env->scope_dptr_off : 0x1Cu;
    const uint32_t scope_isvalid_vslot_off = env ? env->scope_isvalid_vslot_off : 0x38u;
    const uint32_t pool_entries_off        = env ? env->pool_entries_off : 0x18u;
    const uint32_t pool_cap_off            = env ? env->pool_cap_off : 0x20u;
    const uint32_t country_id_off          = env ? env->country_id_off : 0x20u;
    const uint32_t country_type_off        = env ? env->country_type_off : 0u;

    const bool scope_offs_valid = (scope_type_off <= 0x7FFFFFFFu &&
                                   scope_isvalid_vslot_off <= 0x7FFFFFFFu);
    const bool has_ct_env = (env != nullptr &&
                             env->is_country_type_v3_va != 0u &&
                             env->get_country_fn_va != 0u &&
                             env->country_pool_slot_va != 0u &&
                             env->null_country_slot_va != 0u &&
                             country_type_off != 0u &&
                             country_type_off <= 0x7FFFFFFFu &&
                             country_id_off <= 0x7FFFFFFFu &&
                             scope_type_off <= 0x7FFFFFFFu &&
                             scope_id_off <= 0x7FFFFFFFu &&
                             scope_dptr_off <= 0x7FFFFFFFu &&
                             pool_entries_off <= 0x7FFFFFFFu &&
                             pool_cap_off <= 0x7FFFFFFFu);

    bool any_scope_mask = false;
    bool any_inline_ct  = false;
    uintptr_t hint_anchor = (env && env->get_country_fn_va) ? env->get_country_fn_va : 0u;
    for (uint16_t u : post_order) {
        const auto& c = leaves[static_cast<uint32_t>(dag[u].pred_idx)];
        if (c.opt_fn != 0u) return nullptr;
        const bool is_ct = has_ct_env && (c.inline_kind == BoolTriggerInlineKind::IsCountryType);
        if (!is_ct && (!c.child_ptr || !c.eval_fn)) return nullptr;
        if (c.scope_mask != 0ULL) any_scope_mask = true;
        if (is_ct) any_inline_ct = true;
        if (hint_anchor == 0u && c.eval_fn != 0u) hint_anchor = c.eval_fn;
    }
    if (any_scope_mask && !scope_offs_valid) return nullptr;

    const uintptr_t slab_rx_hint = hint_anchor ? EnsureSlabRxForAnchor(hint_anchor, 64u + n_emit * 112u) : 0u;

    for (int attempt = 0; attempt < 2; ++attempt) {
        X64Asm a;
        a.rel32_slab_rx = (attempt == 0) ? slab_rx_hint : 0u;
        a.code.reserve(64u + n_emit * 112u);
        if (any_scope_mask || any_inline_ct) {
            a.cold.reserve(n_emit * 80u);
        }

        // Prologue matching UnwindKind::Trig (13 bytes, 16-byte aligned):
        a.B(0xF3, 0x0F, 0x1E, 0xFA); // ENDBR64
        a.B(0x53);                   // push rbx
        a.B(0x41, 0x55);             // push r13
        a.B(0x41, 0x56);             // push r14
        a.B(0x48, 0x83, 0xEC, 0x20); // sub rsp, 0x20
        a.B(0x48, 0x89, 0xD3);       // mov rbx, rdx (scope_ctx)

        if (any_scope_mask) {
            a.B(0x45, 0x31, 0xED);             // xor r13d, r13d
            a.B(0x45, 0x31, 0xF6);             // xor r14d, r14d
            a.B(0x48, 0x85, 0xDB);             // test rbx, rbx
            const size_t jz_null_scope = a.EmitJcc8(0x74);
            if (scope_type_off <= 0x7Fu) {
                a.B(0x4C, 0x8B, 0x6B, static_cast<uint8_t>(scope_type_off));
            } else {
                a.B(0x4C, 0x8B, 0xAB); a.I32(static_cast<int32_t>(scope_type_off));
            }
            a.B(0x41, 0xBE); a.I32(-1);        // mov r14d, -1
            a.Patch8(jz_null_scope);
        }

        auto emit_inline_ct = [&](uint64_t expected_type, bool need_rbx_null_guard) {
            const size_t cold_slow_get = a.cold.size();
            a.CB(0x48, 0x89, 0xD9);
            a.EmitColdDirectCall(env->get_country_fn_va);
            const size_t fix_slow_have = a.hc_fixups.size();
            a.EmitColdJmpToHot(0u);

            const size_t cold_null_ctry = a.cold.size();
            a.CB(0x48, 0xB8); a.CU64(env->null_country_slot_va);
            a.CB(0x48, 0x8B, 0x00);
            const size_t fix_null_have = a.hc_fixups.size();
            a.EmitColdJmpToHot(0u);

            if (need_rbx_null_guard) {
                a.B(0x48, 0x85, 0xDB);
                a.EmitHotJccToCold(0x84, cold_null_ctry);
            }
            if (scope_type_off <= 0x7Fu) {
                a.B(0x48, 0x83, 0x7B, static_cast<uint8_t>(scope_type_off), 0x04);
            } else {
                a.B(0x48, 0x83, 0xBB); a.I32(static_cast<int32_t>(scope_type_off)); a.B(0x04);
            }
            a.EmitHotJccToCold(0x85, cold_slow_get);

            if (scope_dptr_off <= 0x7Fu) {
                a.B(0x48, 0x8B, 0x43, static_cast<uint8_t>(scope_dptr_off));
            } else {
                a.B(0x48, 0x8B, 0x83); a.I32(static_cast<int32_t>(scope_dptr_off));
            }
            a.B(0x48, 0x85, 0xC0);
            a.GuardJccBoundary(6);
            a.B(0x0F, 0x85);
            const size_t jnz_have = a.code.size();
            a.I32(0);

            a.B(0x48, 0xB8); a.U64(env->country_pool_slot_va);
            a.B(0x48, 0x8B, 0x00);
            a.B(0x48, 0x85, 0xC0);
            a.EmitHotJccToCold(0x84, cold_null_ctry);
            if (scope_id_off <= 0x7Fu) {
                a.B(0x8B, 0x53, static_cast<uint8_t>(scope_id_off));
            } else {
                a.B(0x8B, 0x93); a.I32(static_cast<int32_t>(scope_id_off));
            }
            a.B(0x8B, 0xCA);
            a.B(0x81, 0xE1); a.I32(0x00FFFFFF);
            if (pool_cap_off <= 0x7Fu) {
                a.B(0x3B, 0x48, static_cast<uint8_t>(pool_cap_off));
            } else {
                a.B(0x3B, 0x88); a.I32(static_cast<int32_t>(pool_cap_off));
            }
            a.EmitHotJccToCold(0x83, cold_null_ctry);
            if (pool_entries_off <= 0x7Fu) {
                a.B(0x48, 0x8B, 0x40, static_cast<uint8_t>(pool_entries_off));
            } else {
                a.B(0x48, 0x8B, 0x80); a.I32(static_cast<int32_t>(pool_entries_off));
            }
            a.B(0x48, 0x03, 0xC9);
            a.B(0x48, 0x8B, 0x44, 0xC8, 0x08);
            a.B(0x48, 0x85, 0xC0);
            a.EmitHotJccToCold(0x84, cold_null_ctry);
            if (country_id_off <= 0x7Fu) {
                a.B(0x39, 0x50, static_cast<uint8_t>(country_id_off));
            } else {
                a.B(0x39, 0x90); a.I32(static_cast<int32_t>(country_id_off));
            }
            a.EmitHotJccToCold(0x85, cold_null_ctry);

            const size_t hot_have = a.code.size();
            a.hc_fixups[fix_slow_have].target_off = hot_have;
            a.hc_fixups[fix_null_have].target_off = hot_have;
            const int32_t rel_hc = static_cast<int32_t>(
                static_cast<intptr_t>(hot_have) - static_cast<intptr_t>(jnz_have + 4u));
            std::memcpy(a.code.data() + jnz_have, &rel_hc, 4);

            a.B(0x48, 0xB9); a.U64(expected_type);
            if (country_type_off <= 0x7Fu) {
                a.B(0x48, 0x39, 0x48, static_cast<uint8_t>(country_type_off));
            } else {
                a.B(0x48, 0x39, 0x88); a.I32(static_cast<int32_t>(country_type_off));
            }
            a.B(0x0F, 0x94, 0xC0); // sete al
        };

        // Synthetic target IDs: [0..dag_count-1] -> DAG nodes; dag_count -> term_false; dag_count+1 -> term_true.
        const uint32_t kTermFalseId = dag_count;
        const uint32_t kTermTrueId  = dag_count + 1u;
        auto resolve_target = [&](uint16_t nid) noexcept -> uint32_t {
            if (dag[nid].pred_idx < 0) {
                return (dag[nid].term_value != 0u) ? kTermTrueId : kTermFalseId;
            }
            return static_cast<uint32_t>(nid);
        };

        std::vector<size_t> node_offsets(dag_count + 2u, 0u);
        struct DagFixup {
            size_t   disp32_off = 0u;
            uint32_t target_id  = 0u;
        };
        std::vector<DagFixup> dag_fixups;
        dag_fixups.reserve(n_emit * 2u);

        auto emit_dag_jcc = [&](uint8_t cc_op2, uint32_t target_id) {
            a.GuardJccBoundary(6);
            a.B(0x0F, cc_op2);
            dag_fixups.push_back(DagFixup{a.code.size(), target_id});
            a.I32(0);
        };
        auto emit_dag_jmp = [&](uint32_t target_id) {
            a.GuardJccBoundary(5);
            a.B(0xE9);
            dag_fixups.push_back(DagFixup{a.code.size(), target_id});
            a.I32(0);
        };

        for (size_t idx = 0u; idx < n_emit; ++idx) {
            const uint16_t u = post_order[idx];
            node_offsets[u]  = a.code.size();
            const auto& nd   = dag[u];
            const auto& c    = leaves[static_cast<uint32_t>(nd.pred_idx)];
            const bool is_ct = has_ct_env && (c.inline_kind == BoolTriggerInlineKind::IsCountryType);

            if (c.scope_mask != 0ULL) {
                const size_t cold_call_v7 = a.cold.size();
                a.CB(0x48, 0x8B, 0x03);
                a.CB(0x48, 0x89, 0xD9);
                if (scope_isvalid_vslot_off <= 0x7Fu) {
                    a.CB(0xFF, 0x50, static_cast<uint8_t>(scope_isvalid_vslot_off));
                } else {
                    a.CB(0xFF, 0x90); a.CI32(static_cast<int32_t>(scope_isvalid_vslot_off));
                }
                a.CB(0x44, 0x0F, 0xB6, 0xF0);
                a.CB(0x45, 0x85, 0xF6);
                const size_t fix_v7_ok = a.hc_fixups.size();
                a.EmitColdJccToHot(0x85, 0u);

                const size_t cold_scope_fail = a.cold.size();
                size_t fix_v23_ok    = SIZE_MAX;
                size_t fix_null_done = SIZE_MAX;
                if (c.v23_fallback != 0u) {
                    a.CB(0x31, 0xC0);
                    a.CB(0x48, 0x85, 0xDB);
                    fix_null_done = a.hc_fixups.size();
                    a.EmitColdJccToHot(0x84, 0u);
                    a.CB(0x48, 0xB9); a.CU64(c.child_ptr);
                    a.CB(0x48, 0x89, 0xDA);
                    a.EmitColdDirectCall(c.v23_fallback);
                    a.CB(0x84, 0xC0);
                    fix_v23_ok = a.hc_fixups.size();
                    a.EmitColdJccToHot(0x85, 0u);
                } else {
                    a.CB(0x31, 0xC0);
                }
                const size_t fix_fail_done = a.hc_fixups.size();
                a.EmitColdJmpToHot(0u);

                if (c.scope_mask <= 0x7FFFFFFFULL) {
                    a.B(0x49, 0xF7, 0xC5); a.I32(static_cast<int32_t>(c.scope_mask));
                } else {
                    a.B(0x48, 0xB8); a.U64(c.scope_mask);
                    a.B(0x4C, 0x85, 0xE8);
                }
                a.EmitHotJccToCold(0x84, cold_scope_fail);
                a.B(0x45, 0x85, 0xF6);
                a.EmitHotJccToCold(0x84, cold_scope_fail);
                a.EmitHotJccToCold(0x88, cold_call_v7);

                const size_t hot_scope_ok = a.code.size();
                a.hc_fixups[fix_v7_ok].target_off = hot_scope_ok;
                if (fix_v23_ok != SIZE_MAX) a.hc_fixups[fix_v23_ok].target_off = hot_scope_ok;

                if (is_ct) {
                    emit_inline_ct(c.inline_imm64, false);
                } else {
                    a.B(0x48, 0xB9); a.U64(c.child_ptr);
                    a.B(0x48, 0x89, 0xDA);
                    a.EmitDirectCall(c.eval_fn);
                }

                const size_t hot_eval_done = a.code.size();
                a.hc_fixups[fix_fail_done].target_off = hot_eval_done;
                if (fix_null_done != SIZE_MAX) a.hc_fixups[fix_null_done].target_off = hot_eval_done;
            } else if (is_ct) {
                emit_inline_ct(c.inline_imm64, true);
            } else {
                a.B(0x48, 0xB9); a.U64(c.child_ptr); // mov rcx, child_ptr
                a.B(0x48, 0x89, 0xDA);               // mov rdx, rbx
                a.EmitDirectCall(c.eval_fn);
            }

            a.B(0x84, 0xC0); // test al, al

            const uint32_t t_true  = resolve_target(nd.on_true);
            const uint32_t t_false = resolve_target(nd.on_false);
            // Raw al != 0 branches to raw_nz; raw al == 0 branches to raw_z.
            const uint32_t raw_nz = c.invert ? t_false : t_true;
            const uint32_t raw_z  = c.invert ? t_true  : t_false;

            const uint32_t next_fallthrough =
                (idx + 1u < n_emit) ? static_cast<uint32_t>(post_order[idx + 1u]) : kTermTrueId;

            if (raw_nz == raw_z) {
                if (raw_nz != next_fallthrough) {
                    emit_dag_jmp(raw_nz);
                }
            } else if (raw_nz == next_fallthrough) {
                emit_dag_jcc(0x84 /* jz */, raw_z);
            } else if (raw_z == next_fallthrough) {
                emit_dag_jcc(0x85 /* jnz */, raw_nz);
            } else {
                emit_dag_jcc(0x85 /* jnz */, raw_nz);
                emit_dag_jmp(raw_z);
            }
        }

        node_offsets[kTermTrueId] = a.code.size();
        a.B(0xB8); a.I32(1); // mov eax, 1
        const size_t jmp_epi = a.EmitJmp8();

        node_offsets[kTermFalseId] = a.code.size();
        a.B(0x31, 0xC0); // xor eax, eax

        a.Patch8(jmp_epi);
        a.B(0x48, 0x83, 0xC4, 0x20); // add rsp, 0x20
        a.B(0x41, 0x5E);             // pop r14
        a.B(0x41, 0x5D);             // pop r13
        a.B(0x5B);                   // pop rbx
        a.B(0xC3);                   // ret

        for (const auto& fx : dag_fixups) {
            const int64_t rel = static_cast<int64_t>(node_offsets[fx.target_id]) -
                                static_cast<int64_t>(fx.disp32_off + 4u);
            if (rel < INT32_MIN || rel > INT32_MAX) {
                a.overflowed = true;
                break;
            }
            const int32_t r32 = static_cast<int32_t>(rel);
            std::memcpy(a.code.data() + fx.disp32_off, &r32, 4u);
        }

        if (a.overflowed) return nullptr;

        bool rel32_oor = false;
        void* mem = CommitJitCodeDualZone(
            a.code.data(), a.code.size(),
            a.cold.empty() ? nullptr : a.cold.data(), a.cold.size(),
            a.hc_fixups.empty() ? nullptr : &a.hc_fixups,
            UnwindKind::Trig,
            a.abs_call_fixups.empty() ? nullptr : &a.abs_call_fixups,
            hint_anchor, &rel32_oor);
        if (mem) {
            g_jit_trig_compiled.fetch_add(1u, std::memory_order_relaxed);
            g_jit_bytes.fetch_add(a.code.size() + a.cold.size(), std::memory_order_relaxed);
            return reinterpret_cast<JitBoolTriggerFn>(mem);
        }
        if (!rel32_oor) return nullptr;
    }
    return nullptr;
}

void SetJitCodeAnchor(uintptr_t anchor_va) noexcept {
    g_jit_code_anchor.store(anchor_va, std::memory_order_release);
}

uintptr_t GetJitCodeAnchor() noexcept {
    return g_jit_code_anchor.load(std::memory_order_acquire);
}

void ShutdownJit(bool process_terminating) noexcept {
    if (process_terminating) return;
    std::vector<JitSlab*> slabs;
    AcquireSRWLockExclusive(&g_code_lock);
    slabs.swap(g_all_slabs);
    g_cur_slab = nullptr;
    g_wx_dual_active.store(false, std::memory_order_release);
    ReleaseSRWLockExclusive(&g_code_lock);

    const auto& gft = eng::mem::GetGrowableFunctionTableApi();
    for (JitSlab* slab : slabs) {
        if (!slab) continue;
        if (slab->grow_tbl && gft.delete_table) {
            gft.delete_table(slab->grow_tbl);
            slab->grow_tbl = nullptr;
        }
        delete[] slab->rf_arr;
        slab->rf_arr = nullptr;
        if (slab->cold_grow_tbl && gft.delete_table) {
            gft.delete_table(slab->cold_grow_tbl);
            slab->cold_grow_tbl = nullptr;
        }
        delete[] slab->cold_rf_arr;
        slab->cold_rf_arr = nullptr;
        eng::mem::FreeWxDualMap(slab->mem);
        delete slab;
    }
}

uint64_t GetJitCompiledCount()     { return g_jit_compiled.load(std::memory_order_relaxed); }
uint64_t GetJitTrigCompiledCount() { return g_jit_trig_compiled.load(std::memory_order_relaxed); }
uint64_t GetJitBytesEmitted()      { return g_jit_bytes.load(std::memory_order_relaxed); }
bool     IsJitWxDualMapped()       { return g_wx_dual_active.load(std::memory_order_acquire); }
bool     NeedsIntelJccErratumPad() noexcept { return NeedsJccErratumPad(); }

uint32_t GetJitCodeProtectionForTest(const void* fn_ptr) {
    if (!fn_ptr) return 0;
    MEMORY_BASIC_INFORMATION mbi{};
    if (!VirtualQuery(fn_ptr, &mbi, sizeof(mbi))) return 0;
    return static_cast<uint32_t>(mbi.Protect);
}

}
