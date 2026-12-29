#pragma once
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <atomic>
#include <cstddef>
#include <cstring>
#include <cstdint>

namespace ckit::ir {

constexpr uint32_t kMaxProvinces     = 16384;
constexpr uint32_t kMaxCountries     = 4096;
constexpr uint32_t kChunkShift       = 7;
constexpr uint32_t kChunkSize        = 1u << kChunkShift;
constexpr uint32_t kChunkMask        = kChunkSize - 1;
constexpr uint32_t kChunkWords       = kChunkSize / 64;
constexpr uint32_t kMaxChunks        = 256;
constexpr uint32_t kMaxVarIds        = kMaxChunks * kChunkSize;

// Single-writer bitmaps avoid LOCK OR; non-sim UI reads sync under flush_lock without clearing dirty[].
struct alignas(64) VarChunk {
    int32_t  val[kChunkSize];
    uint64_t present[kChunkWords];
    uint64_t dirty[kChunkWords];
};

struct FlatTable {
    std::atomic<uintptr_t> bound_cv{0};
    std::atomic<uint64_t>  bound_head{0};
    std::atomic<uint8_t>   state{0};
    std::atomic<uint8_t>   has_dirty{0};
    std::atomic<uint16_t>  max_chunk{0};
    SRWLOCK                flush_lock = SRWLOCK_INIT;
    std::atomic<VarChunk*> chunks[kMaxChunks]{};
};

inline bool FlatHasAnyPresent(const FlatTable* tbl) noexcept {
    if (!tbl || tbl->state.load(std::memory_order_acquire) != 2) return false;
    uint16_t mc = tbl->max_chunk.load(std::memory_order_acquire);
    const uint32_t limit_mc = (mc <= kMaxChunks) ? mc : kMaxChunks;
    for (uint32_t ci = 0; ci < limit_mc; ++ci) {
        VarChunk* c = tbl->chunks[ci].load(std::memory_order_acquire);
        if (!c) continue;
        for (uint32_t w = 0; w < kChunkWords; ++w) {
            if (c->present[w] != 0) return true;
        }
    }
    return false;
}

inline void ClearTableChunks(FlatTable* tbl) noexcept {
    uint16_t mc = tbl->max_chunk.load(std::memory_order_acquire);
    for (uint32_t ci = 0; ci < mc; ++ci) {
        VarChunk* c = tbl->chunks[ci].load(std::memory_order_acquire);
        if (c) {
            std::memset(c->val, 0, sizeof(c->val));
            for (uint32_t w = 0; w < kChunkWords; ++w) {
                c->present[w] = 0;
                c->dirty[w]   = 0;
            }
        }
    }
    tbl->has_dirty.store(0, std::memory_order_relaxed);
}

__forceinline bool MatchesImportedTable(const FlatTable* tbl,
                                        uintptr_t cv_addr, uint64_t native_head) noexcept {
    return tbl->state.load(std::memory_order_acquire) == 2 &&
           tbl->bound_cv.load(std::memory_order_relaxed) == cv_addr &&
           tbl->bound_head.load(std::memory_order_relaxed) == native_head;
}

template <auto ImportSlow>
__forceinline void EnsureImportedSnapshot(FlatTable* tbl, uintptr_t cv_addr, uint64_t native_head) {
    if (!MatchesImportedTable(tbl, cv_addr, native_head))
        ImportSlow(tbl, cv_addr, native_head);
}

enum MicroOpCode : uint8_t {
    MOP_SET_IMM = 0,
    MOP_SET_VAR,
    MOP_ADD_IMM,
    MOP_ADD_VAR,
    MOP_SUB_IMM,
    MOP_SUB_VAR,
    MOP_MUL_IMM,
    MOP_MUL_VAR,
    MOP_DIV_IMM,
    MOP_DIV_VAR,
    MOP_NATIVE_CHILD,

    MOP_JZ_CHECK_IMM,
    MOP_JZ_CHECK_VAR,
    MOP_JZ_ISEQ_IMM,
    MOP_JZ_ISEQ_VAR,
    MOP_JZ_PROV_FLAG,
    MOP_JZ_COUNTRY_FLAG,
    MOP_JZ_NATIVE_TRIG,
    MOP_JMP,

    MOP_ROUND_IMM,
    MOP_MOD_IMM,
    MOP_MOD_VAR,

    MOP_SQRT,
    MOP_LOOP_INIT,
    MOP_LOOP_DEC_JNZ,

    MOP_JZ_DIRECT_BOOL2,
    MOP_JZ_MEM_I32_EQ,
    MOP_JZ_MEM_I32_GE,
};

constexpr uint8_t MOP_FLAG_INVERT          = 1u;
constexpr uint8_t MOP_FLAG_HAS_TARGET      = 2u;
constexpr uint8_t MOP_FLAG_NO_SAT_OVERFLOW = 4u;
constexpr uint8_t MOP_FLAG_PURE_CALL       = 8u;

constexpr bool IsBranchMicroOp(uint8_t op, uint8_t flags = 0u) noexcept {
    if ((flags & MOP_FLAG_HAS_TARGET) != 0u) return true;
    return (op >= MOP_JZ_CHECK_IMM && op <= MOP_JMP) ||
           op == MOP_LOOP_DEC_JNZ ||
           (op >= MOP_JZ_DIRECT_BOOL2 && op <= MOP_JZ_MEM_I32_GE);
}

struct MicroOp {
    uint8_t  op;
    uint8_t  flags;
    uint16_t lhs_id;
    uint16_t rhs_id;
    uint16_t target_ip;
    union {
        int32_t imm;
        void*   native_ptr;
    };
    union {
        void* div_fallback_eff;
        void* direct_fn;
    };
};
static_assert(sizeof(MicroOp) == 24u, "MicroOp ABI size must remain 24 bytes");

struct JitRuntime;
using JitBlockFn = void(__fastcall*)(FlatTable* dst_tbl, FlatTable* rd_tbl,
                                     void* scope, uint64_t arg3, const JitRuntime* rt);
using JitTrigFn  = bool(__fastcall*)(FlatTable* rd_tbl, void* scope, const JitRuntime* rt);

struct JitRuntime {
    VarChunk*(__fastcall* alloc_chunk)(FlatTable* tbl, uint32_t ci) = nullptr;
    void(__fastcall* div_zero_cb)(void* eff, void* scope, uint64_t arg3, FlatTable* dst_tbl, FlatTable* rd_tbl) = nullptr;
    void(__fastcall* native_child_cb)(void* child, void* scope, uint64_t arg3, FlatTable* dst_tbl, FlatTable* rd_tbl) = nullptr;
    bool(__fastcall* native_trig_cb)(void* trig, void* scope, void* direct_fn) = nullptr;
    bool(__fastcall* prov_flag_cb)(void* scope, uint16_t flag_id) = nullptr;
    bool(__fastcall* country_flag_cb)(void* scope, uint16_t flag_id) = nullptr;
    int32_t(__fastcall* sqrt_cb)(int32_t x) = nullptr;
    uint32_t struct_size    = static_cast<uint32_t>(sizeof(JitRuntime));
    uint32_t reserved_pad   = 0u;
    void*    game_ctx       = nullptr;
    void*    reserved_cb[4] = {};
};

struct CompiledBlock {
    uint32_t               count;
    uint32_t               pure_var_ops;
    uint32_t               if_branches;
    std::atomic<uint32_t>  exec_count{0};
    std::atomic<uint8_t>   jit_state{0};
    std::atomic<JitBlockFn> jit_fn{nullptr};
    MicroOp                ops[1];
};

struct CompiledTrigger {
    uint32_t               count;
    uint32_t               fused_ops;
    uint8_t                uses_vars;
    uint8_t                has_native_trig;
    uint8_t                const_result;
    uint8_t                pad_;
    std::atomic<uint32_t>  exec_count{0};
    std::atomic<uint8_t>   jit_state{0};
    std::atomic<JitTrigFn> jit_fn{nullptr};
    MicroOp                ops[1];
};

}

