#pragma once
#include "micro_ir.h"

namespace eu4_jit {

eu4_accel::JitBlockFn CompileBlockToX64(const eu4_accel::MicroOp* ops, uint32_t count, bool direct_native_calls = false);

eu4_accel::JitTrigFn CompileTriggerToX64(const eu4_accel::MicroOp* ops, uint32_t count, bool direct_native_calls = false);

using JitFixedMulI64Fn = int64_t(__fastcall*)(int64_t a, int64_t b);
JitFixedMulI64Fn CompileFixedMulScaleI64(int64_t scale = 100000LL);

// HOI4 CScriptedValueFormula::Evaluate x86-64 Micro-JIT (W^X PAGE_EXECUTE_READ sealed)
struct Hoi4FormulaNodeDesc {
    uintptr_t node_ptr     = 0;
    uintptr_t trigger_fn   = 0;       // devirtualized node->vtable[3](node, scope)
    bool      mul_is_const = false;
    int64_t   mul_const    = 100000;  // fixed-point *100000 (100000 == 1.0 -> elided)
    uintptr_t mul_sv_ptr   = 0;       // node + 0x58
    bool      add_is_const = false;
    int64_t   add_const    = 0;       // fixed-point *100000 (0 -> elided)
    uintptr_t add_sv_ptr   = 0;       // node + 0x128
};

struct Hoi4FormulaDesc {
    int64_t                    base_val         = 0;
    uintptr_t                  scope_guard_ctor = 0;
    uintptr_t                  scope_guard_dtor = 0;
    uintptr_t                  eval_sv_fn       = 0;
    const Hoi4FormulaNodeDesc* nodes            = nullptr;
    uint32_t                   node_count       = 0;
};

using JitHoi4FormulaFn = int64_t*(__fastcall*)(const void* this_formula, int64_t* out_val, void* scope_ctx);
JitHoi4FormulaFn CompileHoi4FormulaToX64(const Hoi4FormulaDesc& desc);

// HOI4 CAndTrigger/CNorTrigger/COrTrigger::Evaluate x86-64 Micro-JIT (W^X PAGE_EXECUTE_READ)
enum class Hoi4TrigBoolMode : uint8_t {
    And = 0, // fail on !eval && !opt -> return 0; default 1
    Nor = 1, // fail on  eval && !opt -> return 0; default 1
    Or  = 2  // pass on  eval && !opt -> return 1; default 0
};

struct Hoi4AndChildDesc {
    uintptr_t child_ptr = 0;
    uintptr_t eval_fn   = 0; // vtable[3]: uint8_t(__fastcall*)(const void* child, void* scope)
    uintptr_t opt_fn    = 0; // vtable[2]: uint8_t(__fastcall*)(const void* child)
};

using JitHoi4AndTriggerFn = uint8_t(__fastcall*)(const void* this_trig, void* scope_ctx);
JitHoi4AndTriggerFn CompileHoi4AndTriggerToX64(const Hoi4AndChildDesc* children,
                                               uint32_t count,
                                               Hoi4TrigBoolMode mode = Hoi4TrigBoolMode::And);

void ShutdownJit(bool process_terminating = false) noexcept;

uint64_t GetJitCompiledCount();
uint64_t GetJitTrigCompiledCount();
uint64_t GetJitBytesEmitted();
bool     IsJitWxDualMapped();

uint32_t GetJitCodeProtectionForTest(const void* fn_ptr);

}

namespace ckit {
namespace jit = ::eu4_jit;
}
