#pragma once
#include "micro_ir.h"

namespace eu4_jit {

eu4_accel::JitBlockFn CompileBlockToX64(const eu4_accel::MicroOp* ops, uint32_t count, bool direct_native_calls = false);

eu4_accel::JitTrigFn CompileTriggerToX64(const eu4_accel::MicroOp* ops, uint32_t count, bool direct_native_calls = false);

uint64_t GetJitCompiledCount();
uint64_t GetJitTrigCompiledCount();
uint64_t GetJitBytesEmitted();
bool     IsJitWxDualMapped();

uint32_t GetJitCodeProtectionForTest(const void* fn_ptr);

}

namespace ckit {
namespace jit = ::eu4_jit;
}
