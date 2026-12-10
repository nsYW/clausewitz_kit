#pragma once
#include "sig_engine.h"
#include "ctfi.h"
#include <cstddef>
#include <cstdint>
#include <vector>

namespace ckit::sig {

constexpr uint16_t kNoId = 0xFFFFu;

struct IatDesc       { uint16_t sym_id; const char* dll; const char* fn; };
struct StrDesc       { uint16_t sym_id; const char* str; uint16_t len_with_nul; };
struct SuffixStrDesc { uint16_t sym_id; const char* suffix; uint16_t suffix_len; };
struct CtfiKwDesc    { uint8_t is_trig; uint8_t occ; const char* keyword; };
struct CtfiSymDesc   { uint16_t sym_id; uint16_t kw_idx; uint16_t vtbl_off; uint8_t deref_fn; uint16_t bind_fn; };
struct AobDesc       { uint16_t fn_id; uint32_t blob_off; uint16_t len; };
struct FallbackDesc  { uint16_t fn_id; uint8_t is_body; uint32_t blob_off; uint16_t len; };
struct CallGraphDesc { uint16_t child_fn; uint16_t parent_fn; uint32_t blob_off; uint16_t len; uint8_t delta; uint8_t ord; uint8_t exp_cnt; };
struct RipRelDesc    { uint16_t sym_id; uint16_t parent_fn; uint32_t blob_off; uint16_t len; uint8_t delta; };
struct MidSiteDesc   { uint16_t sym_id; uint16_t parent_fn; uint32_t blob_off; uint16_t len; };
struct StructOffDesc { uint16_t off_id; uint16_t parent_fn; uint32_t blob_off; uint16_t len; uint8_t delta; };
struct TblBindDesc   { uint16_t slot_idx; uint16_t fn_id; uint16_t sym_id; };
struct FnSymBind     { uint16_t fn_id; uint16_t sym_id; };
struct VtblDerefDesc { uint16_t sym_id; uint16_t vtbl_sym; uint16_t off; uint16_t bind_fn; };
struct RevPtrDesc    { uint16_t sym_id; uint16_t ref_id; int16_t delta; };
struct RipXrefDesc   { uint16_t sym_id; uint16_t fn_id; uint16_t ref_sym_id; uint8_t ord; uint8_t exp_cnt; uint8_t use_insn; };

struct TableExpandSpec {
    uint16_t           table_sym_id = kNoId;
    const TblBindDesc* binds        = nullptr;
    size_t             bind_count   = 0;
};

struct MultiRevSlotSpec {
    uint16_t        ref_sym_id = kNoId;
    const uint16_t* dst_syms   = nullptr;
    size_t          expected_n = 0;
};

struct IatThunkDesc {
    uint16_t    sym_id        = kNoId;
    uint16_t    fn_id         = kNoId;
    const char* dll           = nullptr;
    const char* fn            = nullptr;
    uint8_t     ord           = 0;
    uint8_t     exp_cnt       = 0;
    uint8_t     use_insn      = 0; // 0 = fn_begin, 1 = insn_rva, 2 = thunk_rva
    uint8_t     require_pause = 0; // 1 = require F3 90 PAUSE inside caller function
    uint32_t    max_fn_size   = 0; // 0 = no limit
    uint32_t    require_imm32 = 0; // 0 = no filter
};

struct VtableSiblingDesc {
    uint16_t sym_id             = kNoId;
    uint16_t bind_fn            = kNoId;
    uint16_t slot_sym_id        = kNoId;
    uint16_t anchor_sym_id      = kNoId;
    uint16_t anchor_fn_id       = kNoId;
    uint16_t ref_wrapper_sym_id = kNoId;
    uint16_t ref_wrapper_fn_id  = kNoId;
    int32_t  rel_slot           = 1;
};

struct AffineOffsetDesc {
    uint16_t off_id             = kNoId;
    uint16_t parent_fn          = kNoId;
    uint16_t site_sym_id        = kNoId;   // if != kNoId, target_insn_rva = sym_rvas[site_sym_id] + delta
    uint32_t blob_off           = 0;       // scoped AOB fallback when site_sym_id == kNoId
    uint16_t len                = 0;
    uint8_t  delta              = 0;
    uint8_t  root_arg_reg       = 1;       // 1 = RCX, 2 = RDX, 8 = R8, 9 = R9
    uint8_t  expected_derefs    = 0;       // 0, 1, or 2
    uint8_t  offset_level       = 0xFFu;   // 0..2, or 0xFF = use result.deref_lvl
    uint8_t  expected_access_sz = 0;       // 0 = any, or 1/2/4/8
    uint8_t  require_write      = 2;       // 0 = read, 1 = write, 2 = either
    uint32_t min_offset         = 0;
    uint32_t max_offset         = 0x10000u;
    uint32_t required_align     = 1;
};

struct ImmFilterDesc {
    uint16_t sym_id          = kNoId;
    uint16_t fn_id           = kNoId;
    uint32_t imm32           = 0;
    uint32_t min_fn_size     = 0;
    uint32_t max_fn_size     = 0;
    uint32_t require_imm32_2 = 0;
    uint8_t  ord             = 0;
    uint8_t  exp_cnt         = 1;
    uint8_t  use_insn        = 0; // 0 = fn_begin, 1 = insn_rva
    uint8_t  dedup_fn        = 1; // 1 = keep first hit per fn_begin
};

struct SigTableView {
    uint32_t sym_count     = 0;
    uint32_t off_count     = 0;
    uint32_t fn_node_count = 0;

    const uint8_t* pat_blob  = nullptr;
    const uint8_t* mask_blob = nullptr;

    const IatDesc*     iat_descs       = nullptr; size_t iat_count       = 0;
    const StrDesc*     str_descs       = nullptr; size_t str_count       = 0;
    const RipXrefDesc* rip_xref_descs  = nullptr; size_t rip_xref_count  = 0;

    bool                   enable_ctfi        = false;
    ctfi::TokenDiscoveryConfig ctfi_cfg{};
    uint16_t               fn_create_effect   = kNoId;
    uint16_t               fn_create_trigger  = kNoId;
    uint8_t                effect_tok_reg     = ctfi::kRegR8;
    uint8_t                trigger_tok_reg    = ctfi::kRegRdx;
    const CtfiKwDesc*      ctfi_kws           = nullptr; size_t ctfi_kw_count   = 0;
    const CtfiSymDesc*     ctfi_syms          = nullptr; size_t ctfi_sym_count  = 0;

    const AobDesc*         root_entry_aobs    = nullptr; size_t root_entry_count = 0;
    const AobDesc*         root_body_aobs     = nullptr; size_t root_body_count  = 0;
    const FallbackDesc*    fallback_aobs      = nullptr; size_t fallback_count   = 0;

    const CallGraphDesc*   call_graph_descs   = nullptr; size_t call_graph_count = 0;
    const RipRelDesc*      rip_rel_descs      = nullptr; size_t rip_rel_count    = 0;
    const TableExpandSpec* table_expands      = nullptr; size_t table_expand_cnt = 0;
    const FnSymBind*       fn_to_sym_binds    = nullptr; size_t fn_to_sym_count  = 0;
    const VtblDerefDesc*   vtbl_deref_descs   = nullptr; size_t vtbl_deref_count = 0;
    const MidSiteDesc*     mid_site_descs     = nullptr; size_t mid_site_count   = 0;
    const MultiRevSlotSpec* multi_rev_rdata   = nullptr; size_t multi_rev_count  = 0;
    const RevPtrDesc*      rev_rdata_descs    = nullptr; size_t rev_rdata_count  = 0;
    const RevPtrDesc*      rev_rdata_fn_descs = nullptr; size_t rev_rdata_fn_cnt = 0;
    const RevPtrDesc*      vtbl_from_slot     = nullptr; size_t vtbl_from_cnt    = 0;
    const RevPtrDesc*      rev_data_descs     = nullptr; size_t rev_data_count   = 0;
    const StructOffDesc*   struct_off_descs   = nullptr; size_t struct_off_count = 0;

    // Appended /GR- extensions (kept at end for aggregate-init ABI compatibility):
    const SuffixStrDesc*   suffix_str_descs   = nullptr; size_t suffix_str_count = 0;
    const RipXrefDesc*     late_rip_xref_descs = nullptr; size_t late_rip_xref_count = 0;

    // Appended self-healing extensions (kept after late_rip_xref_count for aggregate-init ABI):
    const IatThunkDesc*      iat_thunk_descs  = nullptr; size_t iat_thunk_count  = 0;
    const VtableSiblingDesc* vtable_sib_descs = nullptr; size_t vtable_sib_count = 0;
    const AffineOffsetDesc*  affine_off_descs = nullptr; size_t affine_off_count = 0;
    const ImmFilterDesc*     imm_filter_descs = nullptr; size_t imm_filter_count = 0;
    const char* const*       sym_names        = nullptr;
    const char* const*       off_names        = nullptr;
};

struct SolveStats {
    uint32_t tier0_count        = 0;
    uint32_t tier1_count        = 0;
    uint32_t tier2_count        = 0;
    uint32_t tier3_count        = 0;
    uint32_t lazy_fallback_used = 0;
    double   t0_ms              = 0.0;
    double   t1_ctfi_ms         = 0.0;
    double   t2_aob_ms          = 0.0;
    double   t3_graph_ms        = 0.0;
};

struct SolveWithCacheOptions {
    sig_engine::DiskCacheConfig cache_cfg{};
    uint64_t                    base_table_hash     = 0;
    const wchar_t*              overrides_json_path = nullptr;
    const wchar_t*              pe_file_path        = nullptr;
    bool                        compute_file_sha256 = false;
    bool                        enable_cache        = true;
    bool                        save_cache_on_miss  = true;
    const uint16_t*             anchor_sym_ids      = nullptr;
    size_t                      anchor_sym_count    = 0;
    uint32_t                    max_auto_anchors    = 3u;
    uint8_t*                    extra_blob          = nullptr;
    uint32_t                    extra_bytes         = 0;
};

void SolveTable(const sig_engine::PeView& pe,
                const SigTableView& view,
                std::vector<uint32_t>& out_sym_rvas,
                std::vector<uint32_t>& out_off_vals,
                SolveStats& out_stats);

void SolveTable(const sig_engine::PeView& pe,
                const SigTableView& view,
                const sig_engine::OverrideTable* overrides,
                std::vector<uint32_t>& out_sym_rvas,
                std::vector<uint32_t>& out_off_vals,
                SolveStats& out_stats);

bool SolveTableWithCacheAndOverrides(const sig_engine::PeView& pe,
                                     const SigTableView& view,
                                     const SolveWithCacheOptions& opts,
                                     std::vector<uint32_t>& out_sym_rvas,
                                     std::vector<uint32_t>& out_off_vals,
                                     SolveStats& out_stats,
                                     sig_engine::PeFingerprint* out_fp = nullptr,
                                     sig_engine::OverrideTable* out_overrides = nullptr,
                                     bool* out_from_cache = nullptr);

}
