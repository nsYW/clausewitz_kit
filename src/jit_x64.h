#pragma once
#include "micro_ir.h"
#if defined(_MSC_VER)
#pragma push_macro("min")
#pragma push_macro("max")
#endif
#ifdef min
#undef min
#endif
#ifdef max
#undef max
#endif
#include "correlated_predicate_opt.h"
#if defined(_MSC_VER)
#pragma pop_macro("max")
#pragma pop_macro("min")
#endif

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

namespace ckit::jit {

enum class BlockOptTier : uint8_t {
    MiniSsa          = 0u,
    SsaGvnLinearScan = 1u,
    BoundedEGraph    = 2u
};

ckit::ir::JitBlockFn CompileBlockToX64(const ckit::ir::MicroOp* ops, uint32_t count, bool direct_native_calls = false);

ckit::ir::JitBlockFn CompileBlockToX64Ex(const ckit::ir::MicroOp* ops,
                                         uint32_t count,
                                         bool direct_native_calls = false,
                                         BlockOptTier tier = BlockOptTier::MiniSsa);

ckit::ir::JitTrigFn CompileTriggerToX64(const ckit::ir::MicroOp* ops, uint32_t count, bool direct_native_calls = false);

using JitFixedMulI64Fn = int64_t(__fastcall*)(int64_t a, int64_t b);
JitFixedMulI64Fn CompileFixedMulScaleI64(int64_t scale = 100000LL);

// Clausewitz CScriptedValueFormula::Evaluate x86-64 Micro-JIT (W^X PAGE_EXECUTE_READ sealed)
struct FormulaNodeDesc {
    uintptr_t node_ptr     = 0;
    uintptr_t trigger_fn   = 0;       // devirtualized node->vtable[3](node, scope)
    bool      mul_is_const = false;
    int64_t   mul_const    = 100000;  // fixed-point *100000 (100000 == 1.0 -> elided)
    uintptr_t mul_sv_ptr   = 0;       // node + 0x58
    bool      add_is_const = false;
    int64_t   add_const    = 0;       // fixed-point *100000 (0 -> elided)
    uintptr_t add_sv_ptr   = 0;       // node + 0x128
};

struct FormulaDesc {
    int64_t                    base_val         = 0;
    uintptr_t                  scope_guard_ctor = 0;
    uintptr_t                  scope_guard_dtor = 0;
    uintptr_t                  eval_sv_fn       = 0;
    const FormulaNodeDesc* nodes            = nullptr;
    uint32_t                   node_count       = 0;
};

using JitFormulaFn = int64_t*(__fastcall*)(const void* this_formula, int64_t* out_val, void* scope_ctx);
JitFormulaFn CompileFormulaToX64(const FormulaDesc& desc);

// Clausewitz CAndTrigger/CNorTrigger/COrTrigger::Evaluate x86-64 Micro-JIT (W^X PAGE_EXECUTE_READ)
enum class TrigBoolMode : uint8_t {
    And = 0, // fail on !eval && !opt -> return 0; default 1
    Nor = 1, // fail on  eval && !opt -> return 0; default 1
    Or  = 2  // pass on  eval && !opt -> return 1; default 0
};

enum class BoolTriggerInlineKind : uint8_t {
    None          = 0,
    IsCountryType = 1 // Inline CIsCountryTypeTrigger: GetCountry(scope)->type(+env->country_type_off) == inline_imm64
};

struct TriggerJitRuntimeEnv {
    uintptr_t is_country_type_v3_va   = 0;     // CIsCountryTypeTrigger::Evaluate (vtable[3])
    uintptr_t get_country_fn_va       = 0;     // CEventScope::GetCountry
    uintptr_t country_pool_slot_va    = 0;     // &g_CountryPool
    uintptr_t null_country_slot_va    = 0;     // &g_NullCountry
    uint32_t  country_type_off        = 0u;    // Game-specific country type field offset (0 = fail-closed)
    uint32_t  country_id_off          = 0x20u; // Object ID field offset on country instance
    uint32_t  scope_type_off          = 0x08u; // Scope type/bits field offset on CEventScope
    uint32_t  scope_id_off            = 0x10u; // Scope object ID field offset on CEventScope
    uint32_t  scope_dptr_off          = 0x1Cu; // Cached object pointer offset on CEventScope
    uint32_t  scope_isvalid_vslot_off = 0x38u; // Vtable byte offset for CEventScope::IsValid
    uint32_t  pool_entries_off        = 0x18u; // Pool entry array pointer offset
    uint32_t  pool_cap_off            = 0x20u; // Pool capacity field offset
};

struct BoolTriggerChildDesc {
    uintptr_t             child_ptr     = 0;
    uintptr_t             eval_fn       = 0; // vtable[3]: uint8_t(__fastcall*)(const void* child, void* scope)
    uintptr_t             opt_fn        = 0; // vtable[2]: uint8_t(__fastcall*)(const void* child), or 0 if always required
    bool                  invert        = false; // invert child boolean result (e.g. scripted_trigger = no / NOT)
    BoolTriggerInlineKind inline_kind   = BoolTriggerInlineKind::None;
    uint64_t              scope_mask    = 0; // If non-zero: inline (scope->bits & scope_mask) != 0 + lazy scope->IsValid() before eval_fn
    uintptr_t             v23_fallback  = 0; // Optional CheckScope (v[23]) fallback when scope_mask or scope->IsValid() fails
    uint64_t              inline_imm64  = 0; // Compile-time leaf operand for inline trigger evaluation
    // Additive trailing fields for Smith's-rule optimal short-circuit reordering:
    bool                  is_pure               = false; // True when child is proven read-only & order-independent
    uint16_t              fail_prob_q16         = 0u;    // Optional profiled P(false) in [1..65535]; 0 = static default (0.5)
    uint32_t              est_cost              = 0u;    // Optional profiled/static cost weight; 0 = static tier estimate
    bool                  fail_prob_post_invert = false; // If false (default), fail_prob_q16 is pre-invert raw P(false)
};

// Optional empirical correlation profile over contiguous child runs.
// Bit i of cont_masks[t] == 1 iff child i continued evaluation (did NOT short-circuit) on sample t.
struct CorrelatedTriggerProfile {
    const uint64_t* cont_masks      = nullptr;
    uint32_t        sample_count    = 0u;
    uint32_t        shrinkage_kappa = 4u;
};

// Reorders maximal contiguous runs of pure children using Smith's rule; preserves impure boundaries.
void SortPureTriggerChildrenSmith(BoolTriggerChildDesc* children,
                                  uint32_t count,
                                  TrigBoolMode mode = TrigBoolMode::And) noexcept;

// Correlated short-circuit reordering over maximal contiguous pure runs (SOS DP for r<=12, greedy for r<=64).
void SortPureTriggerChildrenCorrelated(BoolTriggerChildDesc* children,
                                       uint32_t count,
                                       TrigBoolMode mode = TrigBoolMode::And,
                                       const CorrelatedTriggerProfile* profile = nullptr) noexcept;

using JitBoolTriggerFn = uint8_t(__fastcall*)(const void* this_trig, void* scope_ctx);
JitBoolTriggerFn CompileBoolTriggerToX64(const BoolTriggerChildDesc* children,
                                         uint32_t count,
                                         TrigBoolMode mode = TrigBoolMode::And,
                                         const TriggerJitRuntimeEnv* env = nullptr);

JitBoolTriggerFn CompileBoolTriggerToX64(const BoolTriggerChildDesc* children,
                                         uint32_t count,
                                         TrigBoolMode mode,
                                         const TriggerJitRuntimeEnv* env,
                                         const CorrelatedTriggerProfile* profile);

// Compiles an adaptive Decision DAG to W^X x86-64; root_node == 0xFFFFu auto-detects the unique root.
JitBoolTriggerFn CompileDecisionDagToX64(const eng::algo::DecisionDagNode* dag,
                                         uint32_t dag_count,
                                         const BoolTriggerChildDesc* leaves,
                                         uint32_t leaf_count,
                                         const TriggerJitRuntimeEnv* env = nullptr,
                                         uint16_t root_node = 0xFFFFu);

// Optional anchor VA for near-range W^X dual-mapped JIT slabs (enables 5-byte E8 rel32 direct calls
// whenever target host functions fall within +/-2 GiB of the slab RX view).
void      SetJitCodeAnchor(uintptr_t anchor_va) noexcept;
uintptr_t GetJitCodeAnchor() noexcept;

void ShutdownJit(bool process_terminating = false) noexcept;

uint64_t GetJitCompiledCount();
uint64_t GetJitTrigCompiledCount();
uint64_t GetJitBytesEmitted();
bool     IsJitWxDualMapped();
bool     NeedsIntelJccErratumPad() noexcept;

uint32_t GetJitCodeProtectionForTest(const void* fn_ptr);

// Reusable header-only x86-64 code emitter with hot/cold split & Intel JCC erratum padding.
struct X64Emitter {
    struct HcFixup {
        bool   from_cold  = false;
        size_t disp32_off = 0u;
        size_t target_off = 0u;
    };

    std::vector<uint8_t> code;
    std::vector<uint8_t> cold;
    std::vector<HcFixup> hc_fixups;
    bool                 pad_jcc    = false;
    bool                 overflowed = false;

    explicit X64Emitter(bool enable_jcc_erratum_pad = false) noexcept
        : pad_jcc(enable_jcc_erratum_pad) {}

    void Reset() noexcept {
        code.clear();
        cold.clear();
        hc_fixups.clear();
        overflowed = false;
    }

    [[nodiscard]] size_t Pos() const noexcept { return code.size(); }
    [[nodiscard]] size_t ColdPos() const noexcept { return cold.size(); }

    void B(uint8_t b0) { code.push_back(b0); }
    void B(uint8_t b0, uint8_t b1) { code.push_back(b0); code.push_back(b1); }
    void B(uint8_t b0, uint8_t b1, uint8_t b2) { code.push_back(b0); code.push_back(b1); code.push_back(b2); }
    void B(uint8_t b0, uint8_t b1, uint8_t b2, uint8_t b3) {
        code.push_back(b0); code.push_back(b1); code.push_back(b2); code.push_back(b3);
    }
    void B(uint8_t b0, uint8_t b1, uint8_t b2, uint8_t b3, uint8_t b4) {
        code.push_back(b0); code.push_back(b1); code.push_back(b2); code.push_back(b3); code.push_back(b4);
    }
    void Bytes(const uint8_t* ptr, size_t len) {
        if (ptr && len > 0u) {
            code.insert(code.end(), ptr, ptr + len);
        }
    }
    void U32(uint32_t u) {
        B(static_cast<uint8_t>(u), static_cast<uint8_t>(u >> 8u),
          static_cast<uint8_t>(u >> 16u), static_cast<uint8_t>(u >> 24u));
    }
    void I32(int32_t v) { U32(static_cast<uint32_t>(v)); }
    void U64(uint64_t u) {
        U32(static_cast<uint32_t>(u & 0xFFFFFFFFu));
        U32(static_cast<uint32_t>(u >> 32u));
    }

    void CB(uint8_t b0) { cold.push_back(b0); }
    void CB(uint8_t b0, uint8_t b1) { cold.push_back(b0); cold.push_back(b1); }
    void CB(uint8_t b0, uint8_t b1, uint8_t b2) { cold.push_back(b0); cold.push_back(b1); cold.push_back(b2); }
    void CB(uint8_t b0, uint8_t b1, uint8_t b2, uint8_t b3) {
        cold.push_back(b0); cold.push_back(b1); cold.push_back(b2); cold.push_back(b3);
    }
    void CB(uint8_t b0, uint8_t b1, uint8_t b2, uint8_t b3, uint8_t b4) {
        cold.push_back(b0); cold.push_back(b1); cold.push_back(b2); cold.push_back(b3); cold.push_back(b4);
    }
    void CU32(uint32_t u) {
        CB(static_cast<uint8_t>(u), static_cast<uint8_t>(u >> 8u),
           static_cast<uint8_t>(u >> 16u), static_cast<uint8_t>(u >> 24u));
    }
    void CI32(int32_t v) { CU32(static_cast<uint32_t>(v)); }
    void CU64(uint64_t u) {
        CU32(static_cast<uint32_t>(u & 0xFFFFFFFFu));
        CU32(static_cast<uint32_t>(u >> 32u));
    }

    void GuardJccBoundary(size_t insn_len) {
        if (!pad_jcc) return;
        const size_t pos = code.size();
        const size_t end = pos + insn_len;
        if ((end & 31u) == 0u || ((pos >> 5u) != ((end - 1u) >> 5u))) {
            size_t pad = 32u - (pos & 31u);
            while (pad > 0u) {
                B(0x90u);
                --pad;
            }
        }
    }

    size_t EmitJcc8(uint8_t op) {
        GuardJccBoundary(2u);
        B(op, 0u);
        return code.size() - 1u;
    }

    size_t EmitJmp8() {
        GuardJccBoundary(2u);
        B(0xEBu, 0u);
        return code.size() - 1u;
    }

    void Patch8(size_t disp_off) {
        if (disp_off >= code.size()) {
            overflowed = true;
            return;
        }
        const intptr_t diff = static_cast<intptr_t>(code.size()) - static_cast<intptr_t>(disp_off + 1u);
        if (diff < -128 || diff > 127) {
            overflowed = true;
            return;
        }
        code[disp_off] = static_cast<uint8_t>(static_cast<int8_t>(diff));
    }

    bool Rel32(uintptr_t emit_base, uintptr_t target) {
        const uintptr_t next_ip = emit_base + code.size() + 4u;
        const int64_t rel = static_cast<int64_t>(target) - static_cast<int64_t>(next_ip);
        if (rel < INT32_MIN || rel > INT32_MAX) {
            overflowed = true;
            I32(0);
            return false;
        }
        I32(static_cast<int32_t>(rel));
        return true;
    }

    bool PatchRel32(size_t disp32_off, size_t target_off) {
        if (disp32_off + 4u > code.size()) {
            overflowed = true;
            return false;
        }
        const int64_t rel = static_cast<int64_t>(target_off) - static_cast<int64_t>(disp32_off + 4u);
        if (rel < INT32_MIN || rel > INT32_MAX) {
            overflowed = true;
            return false;
        }
        const int32_t r32 = static_cast<int32_t>(rel);
        std::memcpy(code.data() + disp32_off, &r32, 4u);
        return true;
    }

    bool PatchRel32Here(size_t disp32_off) {
        return PatchRel32(disp32_off, code.size());
    }

    size_t CallRel32Placeholder() {
        B(0xE8u);
        const size_t disp_off = code.size();
        I32(0);
        return disp_off;
    }

    bool CallRel32(uintptr_t emit_base, uintptr_t target) {
        B(0xE8u);
        return Rel32(emit_base, target);
    }

    size_t JmpRel32Placeholder() {
        GuardJccBoundary(5u);
        B(0xE9u);
        const size_t disp_off = code.size();
        I32(0);
        return disp_off;
    }

    bool JmpRel32(uintptr_t emit_base, uintptr_t target) {
        GuardJccBoundary(5u);
        B(0xE9u);
        return Rel32(emit_base, target);
    }

    size_t JccRel32Placeholder(uint8_t cc_op2) {
        GuardJccBoundary(6u);
        B(0x0Fu, cc_op2);
        const size_t disp_off = code.size();
        I32(0);
        return disp_off;
    }

    bool JccRel32(uint8_t cc_op2, uintptr_t emit_base, uintptr_t target) {
        GuardJccBoundary(6u);
        B(0x0Fu, cc_op2);
        return Rel32(emit_base, target);
    }

    void MovRegImm64(uint8_t reg, uint64_t imm) {
        const uint8_t rex = static_cast<uint8_t>(0x48u | ((reg >> 3u) & 1u));
        const uint8_t op  = static_cast<uint8_t>(0xB8u | (reg & 7u));
        B(rex, op);
        U64(imm);
    }

    bool LeaRipRel(uint8_t reg, uintptr_t emit_base, uintptr_t target) {
        const uint8_t rex   = static_cast<uint8_t>(0x48u | ((reg & 8u) ? 4u : 0u));
        const uint8_t modrm = static_cast<uint8_t>(((reg & 7u) << 3u) | 5u);
        B(rex, 0x8Du, modrm);
        return Rel32(emit_base, target);
    }

    void Endbr64() { B(0xF3u, 0x0Fu, 0x1Eu, 0xFAu); }
    void Nop(size_t count = 1u) {
        for (size_t i = 0u; i < count; ++i) B(0x90u);
    }
    void Ret() { B(0xC3u); }

    void EmitHotJccToCold(uint8_t op2, size_t cold_target) {
        GuardJccBoundary(6u);
        B(0x0Fu, op2);
        hc_fixups.push_back(HcFixup{false, code.size(), cold_target});
        I32(0);
    }

    void EmitColdJmpToHot(size_t hot_target) {
        CB(0xE9u);
        hc_fixups.push_back(HcFixup{true, cold.size(), hot_target});
        CI32(0);
    }

    void EmitColdJccToHot(uint8_t op2, size_t hot_target) {
        CB(0x0Fu, op2);
        hc_fixups.push_back(HcFixup{true, cold.size(), hot_target});
        CI32(0);
    }

    void FinalizeColdSplit() {
        if (cold.empty()) return;
        const size_t hot_sz = code.size();
        code.insert(code.end(), cold.begin(), cold.end());
        for (const auto& fx : hc_fixups) {
            const size_t site = fx.from_cold ? (hot_sz + fx.disp32_off) : fx.disp32_off;
            const size_t dst  = fx.from_cold ? fx.target_off : (hot_sz + fx.target_off);
            const int64_t rel = static_cast<int64_t>(dst) - static_cast<int64_t>(site + 4u);
            if (rel < INT32_MIN || rel > INT32_MAX) {
                overflowed = true;
                return;
            }
            const int32_t r32 = static_cast<int32_t>(rel);
            std::memcpy(code.data() + site, &r32, 4u);
        }
    }
};

using X64Buf = X64Emitter;

} // namespace ckit::jit

namespace ck {
using ckit::jit::X64Emitter;
using X64Buf = ckit::jit::X64Emitter;
using ckit::jit::NeedsIntelJccErratumPad;
} // namespace ck


