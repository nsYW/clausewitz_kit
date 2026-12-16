#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include "sig_solver.h"
#include "x64_len_dec.h"
#include <algorithm>
#include <cstring>
#include <unordered_map>
#include <unordered_set>

namespace ckit::sig {

namespace {

inline double QpcMs(LARGE_INTEGER t0, LARGE_INTEGER t1, LARGE_INTEGER freq) noexcept {
    return (freq.QuadPart > 0)
        ? (static_cast<double>(t1.QuadPart - t0.QuadPart) * 1000.0) / static_cast<double>(freq.QuadPart)
        : 0.0;
}

bool FunctionContainsPause(const sig_engine::PeView& pe, uint32_t fn_rva) {
    if (fn_rva == 0u) return false;
    std::vector<sig_engine::FnChunk> chunks;
    if (!sig_engine::EnumerateAllChunks(pe, fn_rva, chunks) || chunks.empty()) {
        uint32_t fb = 0u, fe = 0u;
        if (!pe.LookupFunction(fn_rva, fb, fe) || fe <= fb) return false;
        chunks.push_back(sig_engine::FnChunk{fb, fe, true});
    }
    for (const auto& ch : chunks) {
        if (ch.end_rva <= ch.begin_rva) continue;
        const size_t sz = static_cast<size_t>(ch.end_rva - ch.begin_rva);
        const uint8_t* ptr = pe.RvaToPtr(ch.begin_rva, sz);
        if (!ptr) continue;
        for (size_t off = 0; off < sz; ) {
            const sig_x64::InsnInfo ins = sig_x64::DecodeInsn(ptr + off, sz - off);
            if (ins.len == 2u && ptr[off] == 0xF3u && ptr[off + 1u] == 0x90u) {
                return true;
            }
            off += ins.len ? ins.len : 1u;
        }
    }
    return false;
}

bool FunctionContainsImm32(const sig_engine::PeView& pe, uint32_t fn_rva, uint32_t target_imm) {
    if (fn_rva == 0u) return false;
    std::vector<sig_engine::FnChunk> chunks;
    if (!sig_engine::EnumerateAllChunks(pe, fn_rva, chunks) || chunks.empty()) {
        uint32_t fb = 0u, fe = 0u;
        if (!pe.LookupFunction(fn_rva, fb, fe) || fe <= fb) return false;
        chunks.push_back(sig_engine::FnChunk{fb, fe, true});
    }
    for (const auto& ch : chunks) {
        if (ch.end_rva <= ch.begin_rva) continue;
        const size_t sz = static_cast<size_t>(ch.end_rva - ch.begin_rva);
        const uint8_t* ptr = pe.RvaToPtr(ch.begin_rva, sz);
        if (!ptr) continue;
        for (size_t off = 0; off < sz; ) {
            const sig_x64::InsnInfo ins = sig_x64::DecodeInsn(ptr + off, sz - off);
            if (!ins.is_branch_or_call && ins.imm_size == 4u && off + ins.imm_off + 4u <= sz) {
                uint32_t val = 0;
                std::memcpy(&val, ptr + off + ins.imm_off, sizeof(val));
                if (val == target_imm) return true;
            }
            off += ins.len ? ins.len : 1u;
        }
    }
    return false;
}

uint32_t ComputeFunctionTotalSize(const sig_engine::PeView& pe, uint32_t fn_rva) {
    if (fn_rva == 0u) return 0u;
    std::vector<sig_engine::FnChunk> chunks;
    if (sig_engine::EnumerateAllChunks(pe, fn_rva, chunks) && !chunks.empty()) {
        uint64_t total = 0u;
        for (const auto& ch : chunks) {
            if (ch.end_rva > ch.begin_rva) {
                total += static_cast<uint64_t>(ch.end_rva - ch.begin_rva);
            }
        }
        return (total > 0xFFFFFFFFULL) ? 0xFFFFFFFFu : static_cast<uint32_t>(total);
    }
    uint32_t fb = 0u, fe = 0u;
    if (!pe.LookupFunction(fn_rva, fb, fe) || fe <= fb) return 0u;
    return fe - fb;
}

size_t ScanFunctionAllChunksAob(const sig_engine::PeView& pe,
                                uint32_t fn_rva,
                                const uint8_t* pat,
                                const uint8_t* mask,
                                size_t pat_len,
                                uint32_t* out_hits,
                                size_t max_hits) {
    if (fn_rva == 0u || !out_hits || max_hits == 0u) return 0u;
    std::vector<sig_engine::FnChunk> chunks;
    if (!sig_engine::EnumerateAllChunks(pe, fn_rva, chunks) || chunks.empty()) {
        uint32_t fb = 0u, fe = 0u;
        if (!pe.LookupFunction(fn_rva, fb, fe)) return 0u;
        return sig_engine::ScanScopedAob(pe, fb, fe, pat, mask, pat_len, out_hits, max_hits);
    }
    size_t total = 0u;
    for (const auto& ch : chunks) {
        if (total >= max_hits) break;
        total += sig_engine::ScanScopedAob(
            pe, ch.begin_rva, ch.end_rva, pat, mask, pat_len,
            out_hits + total, max_hits - total);
    }
    return total;
}

inline size_t AvailCodeBytes(const sig_engine::PeView& pe, uint32_t rva) noexcept {
    if (pe.text.ContainsRva(rva, 1u)) {
        return static_cast<size_t>((pe.text.va + pe.text.SpanSize()) - rva);
    }
    for (const auto& s : pe.all_sections) {
        if (s.ContainsRva(rva, 1u)) {
            return static_cast<size_t>((s.va + s.SpanSize()) - rva);
        }
    }
    return 0u;
}

uint32_t ResolvePrimaryFnRva(const sig_engine::PeView& pe, uint32_t rva, uint32_t fallback_fn) noexcept {
    uint32_t prim = 0u, cb = 0u, ce = 0u;
    if (pe.LookupPrimaryFunction(rva, prim, cb, ce)) return prim;
    if (fallback_fn != 0u && pe.LookupPrimaryFunction(fallback_fn, prim, cb, ce)) return prim;
    return fallback_fn;
}

}

void SolveTable(const sig_engine::PeView& pe,
                const SigTableView& v,
                std::vector<uint32_t>& sym_rvas,
                std::vector<uint32_t>& off_vals,
                SolveStats& st) {
    SolveTable(pe, v, nullptr, sym_rvas, off_vals, st);
}

void SolveTable(const sig_engine::PeView& pe_in,
                const SigTableView& v,
                const sig_engine::OverrideTable* overrides,
                std::vector<uint32_t>& sym_rvas,
                std::vector<uint32_t>& off_vals,
                SolveStats& st) {
    st = SolveStats{};
    sym_rvas.assign(v.sym_count, 0u);
    off_vals.assign(v.off_count, 0u);
    if (!pe_in.valid) return;
    std::vector<uint32_t> fn_rvas(v.fn_node_count, 0u);
    std::vector<uint8_t>  off_overridden;

    auto is_off_overridden = [&](uint16_t oid) -> bool {
        return oid < off_overridden.size() && off_overridden[oid] != 0u;
    };

    LARGE_INTEGER freq{};
    QueryPerformanceFrequency(&freq);

    LARGE_INTEGER t0a{}, t0b{};
    QueryPerformanceCounter(&t0a);

    // Strictly preserve pe_in.allow_parallel: live DLL injection runs inside DllMain under the
    // Windows OS Loader Lock where spawning std::thread workers causes a 100% deterministic deadlock.
    // Single-pass unified code indexing still collapses cold solves while staying strictly single-threaded
    // whenever pe_in.allow_parallel is false.
    const bool needs_code_index =
        (v.rip_xref_count > 0u && v.rip_xref_descs != nullptr) ||
        (v.iat_thunk_count > 0u && v.iat_thunk_descs != nullptr) ||
        (v.imm_filter_count > 0u && v.imm_filter_descs != nullptr) ||
        (v.late_rip_xref_count > 0u && v.late_rip_xref_descs != nullptr) ||
        (v.vtable_sib_count > 0u && v.vtable_sib_descs != nullptr) ||
        (v.enable_ctfi && v.ctfi_kw_count > 0u && v.ctfi_kws != nullptr && v.ctfi_syms != nullptr);

    sig_engine::PeView pe_local;
    const bool use_local_pe = pe_in.valid && needs_code_index && !pe_in.code_index;
    if (use_local_pe) {
        pe_local = pe_in;
        sig_engine::BuildUnifiedCodeIndex(pe_local, pe_local.allow_parallel);
    }
    const sig_engine::PeView& pe = use_local_pe ? pe_local : pe_in;

    if (overrides != nullptr && overrides->matched_pe) {
        if (v.sym_names) {
            for (uint32_t sid = 0; sid < v.sym_count; ++sid) {
                const char* name = v.sym_names[sid];
                uint32_t ov_rva = 0;
                if (name && overrides->LookupSym(name, ov_rva) &&
                    ov_rva != 0 && ov_rva < pe.size_of_image) {
                    sym_rvas[sid] = ov_rva;
                    ++st.tier0_count;
                }
            }
        }
        if (v.off_names) {
            off_overridden.assign(v.off_count, 0u);
            for (uint32_t oid = 0; oid < v.off_count; ++oid) {
                const char* name = v.off_names[oid];
                uint32_t ov_val = 0;
                if (name && overrides->LookupOff(name, ov_val)) {
                    off_vals[oid] = ov_val;
                    off_overridden[oid] = 1u;
                }
            }
        }
        auto propagate_sym_to_fn = [&](uint16_t sid, uint16_t fid) {
            if (sid != kNoId && sid < v.sym_count && fid != kNoId && fid < fn_rvas.size() &&
                sym_rvas[sid] != 0u && fn_rvas[fid] == 0u && pe.IsExecRva(sym_rvas[sid])) {
                fn_rvas[fid] = sym_rvas[sid];
            }
        };
        if (v.fn_to_sym_binds) {
            for (size_t i = 0; i < v.fn_to_sym_count; ++i) {
                propagate_sym_to_fn(v.fn_to_sym_binds[i].sym_id, v.fn_to_sym_binds[i].fn_id);
            }
        }
        if (v.rip_xref_descs) {
            for (size_t i = 0; i < v.rip_xref_count; ++i) {
                propagate_sym_to_fn(v.rip_xref_descs[i].sym_id, v.rip_xref_descs[i].fn_id);
            }
        }
        if (v.late_rip_xref_descs) {
            for (size_t i = 0; i < v.late_rip_xref_count; ++i) {
                propagate_sym_to_fn(v.late_rip_xref_descs[i].sym_id, v.late_rip_xref_descs[i].fn_id);
            }
        }
        if (v.iat_thunk_descs) {
            for (size_t i = 0; i < v.iat_thunk_count; ++i) {
                propagate_sym_to_fn(v.iat_thunk_descs[i].sym_id, v.iat_thunk_descs[i].fn_id);
            }
        }
        if (v.imm_filter_descs) {
            for (size_t i = 0; i < v.imm_filter_count; ++i) {
                propagate_sym_to_fn(v.imm_filter_descs[i].sym_id, v.imm_filter_descs[i].fn_id);
            }
        }
        if (v.ctfi_syms) {
            for (size_t i = 0; i < v.ctfi_sym_count; ++i) {
                if (v.ctfi_syms[i].deref_fn) {
                    propagate_sym_to_fn(v.ctfi_syms[i].sym_id, v.ctfi_syms[i].bind_fn);
                }
            }
        }
        if (v.vtbl_deref_descs) {
            for (size_t i = 0; i < v.vtbl_deref_count; ++i) {
                propagate_sym_to_fn(v.vtbl_deref_descs[i].sym_id, v.vtbl_deref_descs[i].bind_fn);
            }
        }
        if (v.vtable_sib_descs) {
            for (size_t i = 0; i < v.vtable_sib_count; ++i) {
                propagate_sym_to_fn(v.vtable_sib_descs[i].sym_id, v.vtable_sib_descs[i].bind_fn);
            }
        }
        if (v.table_expands) {
            for (size_t ti = 0; ti < v.table_expand_cnt; ++ti) {
                const auto& spec = v.table_expands[ti];
                if (!spec.binds) continue;
                for (size_t i = 0; i < spec.bind_count; ++i) {
                    propagate_sym_to_fn(spec.binds[i].sym_id, spec.binds[i].fn_id);
                }
            }
        }
    }

    if (v.iat_descs) {
        for (size_t i = 0; i < v.iat_count; ++i) {
            const auto& d = v.iat_descs[i];
            if (d.sym_id >= v.sym_count || sym_rvas[d.sym_id] != 0) continue;
            const uint32_t rva = pe.ResolveIatSlot(d.dll, d.fn);
            if (rva != 0) {
                sym_rvas[d.sym_id] = rva;
                ++st.tier0_count;
            }
        }
    }
    if (v.str_descs) {
        for (size_t i = 0; i < v.str_count; ++i) {
            const auto& d = v.str_descs[i];
            if (d.sym_id >= v.sym_count || sym_rvas[d.sym_id] != 0) continue;
            const uint32_t rva = pe.FindUniqueStringRdata(d.str, d.len_with_nul);
            if (rva != 0) {
                sym_rvas[d.sym_id] = rva;
                ++st.tier0_count;
            }
        }
    }
    for (size_t i = 0; i < v.suffix_str_count && v.suffix_str_descs; ++i) {
        const auto& d = v.suffix_str_descs[i];
        if (d.sym_id >= v.sym_count || sym_rvas[d.sym_id] != 0) continue;
        const uint32_t rva = pe.FindUniqueStringSuffixRdata(d.suffix, d.suffix_len);
        if (rva != 0) {
            sym_rvas[d.sym_id] = rva;
            ++st.tier0_count;
        }
    }

    {
        std::vector<uint32_t> batch_targets;
        std::unordered_map<uint32_t, size_t> batch_target_idx;
        batch_target_idx.reserve(v.rip_xref_count + v.iat_thunk_count);
        auto add_unique_target = [&](uint32_t rva) -> size_t {
            auto [it, inserted] = batch_target_idx.emplace(rva, batch_targets.size());
            if (inserted) {
                batch_targets.push_back(rva);
            }
            return it->second;
        };

        struct RipReq {
            size_t desc_idx   = 0;
            size_t target_idx = 0;
        };
        struct IatThunkReq {
            size_t   desc_idx     = 0;
            size_t   target_idx   = 0;
            uint32_t iat_slot_rva = 0;
        };

        std::vector<RipReq>      rip_reqs;
        std::vector<IatThunkReq> iat_reqs;

        if (v.rip_xref_count > 0 && v.rip_xref_descs) {
            rip_reqs.reserve(v.rip_xref_count);
            for (size_t i = 0; i < v.rip_xref_count; ++i) {
                const auto& d = v.rip_xref_descs[i];
                const bool need_sym = (d.sym_id != kNoId && d.sym_id < v.sym_count && sym_rvas[d.sym_id] == 0);
                const bool need_fn  = (d.fn_id != kNoId && d.fn_id < fn_rvas.size() && fn_rvas[d.fn_id] == 0);
                if (!need_sym && !need_fn) continue;
                if (d.ref_sym_id < v.sym_count && sym_rvas[d.ref_sym_id] != 0) {
                    rip_reqs.push_back(RipReq{i, add_unique_target(sym_rvas[d.ref_sym_id])});
                }
            }
        }

        if (v.iat_thunk_count > 0 && v.iat_thunk_descs) {
            iat_reqs.reserve(v.iat_thunk_count);
            for (size_t i = 0; i < v.iat_thunk_count; ++i) {
                const auto& d = v.iat_thunk_descs[i];
                if (!d.dll || !d.fn) continue;
                const bool need_sym = (d.sym_id != kNoId && d.sym_id < v.sym_count && sym_rvas[d.sym_id] == 0);
                const bool need_fn  = (d.fn_id != kNoId && d.fn_id < fn_rvas.size() && fn_rvas[d.fn_id] == 0);
                if (!need_sym && !need_fn) continue;
                const uint32_t iat_slot_rva = pe.ResolveIatSlot(d.dll, d.fn);
                if (iat_slot_rva == 0u) continue;
                iat_reqs.push_back(IatThunkReq{i, add_unique_target(iat_slot_rva), iat_slot_rva});
            }
        }

        if (!batch_targets.empty()) {
            std::vector<std::vector<sig_engine::RipXrefHit>> xhits;
            sig_engine::BatchFindRipXrefs(pe, batch_targets.data(), batch_targets.size(), xhits);

            for (const auto& req : rip_reqs) {
                if (req.target_idx >= xhits.size()) continue;
                const auto& d = v.rip_xref_descs[req.desc_idx];
                const auto& hits = xhits[req.target_idx];
                const bool cnt_ok = (d.exp_cnt == 0) ? (d.ord < hits.size())
                                                     : (hits.size() == d.exp_cnt && d.ord < hits.size());
                if (!cnt_ok) continue;
                const uint32_t resolved = d.use_insn ? hits[d.ord].insn_rva : hits[d.ord].fn_begin;
                if (resolved == 0 || resolved >= pe.size_of_image) continue;
                if (d.fn_id != kNoId && d.fn_id < fn_rvas.size() && fn_rvas[d.fn_id] == 0) {
                    fn_rvas[d.fn_id] = resolved;
                }
                if (d.sym_id != kNoId && d.sym_id < v.sym_count && sym_rvas[d.sym_id] == 0) {
                    sym_rvas[d.sym_id] = resolved;
                    ++st.tier0_count;
                }
            }

            if (!iat_reqs.empty()) {
                std::vector<std::vector<sig_engine::IatCallerHit>> per_req_raw(iat_reqs.size());
                std::vector<uint32_t> all_thunk_rvas;
                std::unordered_map<uint32_t, size_t> thunk_idx_map;
                std::vector<std::vector<size_t>> req_thunk_indices(iat_reqs.size());

                auto add_unique_thunk = [&](uint32_t trva) -> size_t {
                    auto [it, inserted] = thunk_idx_map.emplace(trva, all_thunk_rvas.size());
                    if (inserted) {
                        all_thunk_rvas.push_back(trva);
                    }
                    return it->second;
                };

                for (size_t r = 0; r < iat_reqs.size(); ++r) {
                    const auto& req = iat_reqs[r];
                    if (req.target_idx >= xhits.size()) continue;
                    const auto& slot_hits = xhits[req.target_idx];
                    for (const auto& h : slot_hits) {
                        const uint8_t* p = pe.RvaToPtr(h.insn_rva, 6u);
                        if (!p) continue;
                        const bool is_ff15 = (p[0] == 0xFFu && p[1] == 0x15u);
                        const bool is_48ff15 = (p[0] == 0x48u && p[1] == 0xFFu && p[2] == 0x15u &&
                                                pe.RvaToPtr(h.insn_rva, 7u) != nullptr);
                        const bool is_ff25 = (p[0] == 0xFFu && p[1] == 0x25u);
                        const bool is_48ff25 = (p[0] == 0x48u && p[1] == 0xFFu && p[2] == 0x25u &&
                                                pe.RvaToPtr(h.insn_rva, 7u) != nullptr);

                        if (is_ff15 || is_48ff15) {
                            uint32_t call_rva = h.insn_rva;
                            if (is_ff15 && h.fn_begin == 0u && call_rva > 0u && pe.IsExecRva(call_rva - 1u, 1u)) {
                                const uint8_t* prev = pe.RvaToPtr(call_rva - 1u, 1u);
                                if (prev && *prev == 0x48u) call_rva -= 1u;
                            }
                            const uint32_t prim = ResolvePrimaryFnRva(pe, call_rva, h.fn_begin);
                            per_req_raw[r].push_back(sig_engine::IatCallerHit{call_rva, prim, 0u, req.iat_slot_rva});
                        } else if (is_ff25 || is_48ff25) {
                            uint32_t jmp_rva = h.insn_rva;
                            if (is_ff25 && jmp_rva > 0u && pe.IsExecRva(jmp_rva - 1u, 1u)) {
                                const uint8_t* prev = pe.RvaToPtr(jmp_rva - 1u, 1u);
                                if (prev && *prev == 0x48u && (h.fn_begin == 0u || jmp_rva - 1u >= h.fn_begin)) {
                                    const bool prev_is_6b =
                                        (jmp_rva >= 6u && pe.IsExecRva(jmp_rva - 6u, 2u) &&
                                         pe.RvaToPtr(jmp_rva - 6u, 2u) != nullptr &&
                                         pe.RvaToPtr(jmp_rva - 6u, 2u)[0] == 0xFFu &&
                                         (pe.RvaToPtr(jmp_rva - 6u, 2u)[1] == 0x25u ||
                                          pe.RvaToPtr(jmp_rva - 6u, 2u)[1] == 0x15u));
                                    if (!prev_is_6b) jmp_rva -= 1u;
                                }
                            }
                            bool has_leading_endbr = false;
                            if (jmp_rva >= 4u && pe.IsExecRva(jmp_rva - 4u, 4u)) {
                                const uint8_t* pre4 = pe.RvaToPtr(jmp_rva - 4u, 4u);
                                if (pre4 && sig_x64::ResolveCetSafePatchOffset(pre4, 4u) == 4u) {
                                    has_leading_endbr = true;
                                }
                            }
                            uint32_t cb = 0u, ce = 0u;
                            const bool in_pdata = pe.LookupFunction(jmp_rva, cb, ce);
                            const bool is_cet_or_plain_thunk =
                                (!in_pdata) ||
                                ((ce - cb) <= 16u &&
                                 (jmp_rva == cb || (has_leading_endbr && jmp_rva - 4u == cb)));
                            if (is_cet_or_plain_thunk) {
                                const uint32_t entry_rva = in_pdata
                                                               ? cb
                                                               : (has_leading_endbr ? (jmp_rva - 4u) : jmp_rva);
                                const size_t tidx0 = add_unique_thunk(entry_rva);
                                req_thunk_indices[r].push_back(tidx0);
                                if (entry_rva != jmp_rva) {
                                    const size_t tidx1 = add_unique_thunk(jmp_rva);
                                    req_thunk_indices[r].push_back(tidx1);
                                }
                            } else {
                                const uint32_t prim = ResolvePrimaryFnRva(pe, jmp_rva, h.fn_begin);
                                per_req_raw[r].push_back(sig_engine::IatCallerHit{jmp_rva, prim, 0u, req.iat_slot_rva});
                            }
                        }
                    }
                }

                if (!all_thunk_rvas.empty()) {
                    std::vector<std::vector<sig_engine::RipXrefHit>> thunk_hits;
                    sig_engine::BatchFindRipXrefs(pe, all_thunk_rvas.data(), all_thunk_rvas.size(), thunk_hits);
                    for (size_t r = 0; r < iat_reqs.size(); ++r) {
                        auto& t_list = req_thunk_indices[r];
                        std::sort(t_list.begin(), t_list.end());
                        t_list.erase(std::unique(t_list.begin(), t_list.end()), t_list.end());
                        for (size_t tidx : t_list) {
                            if (tidx >= thunk_hits.size()) continue;
                            const uint32_t trva = all_thunk_rvas[tidx];
                            for (const auto& ch : thunk_hits[tidx]) {
                                if (ch.opcode != 0xE8u && ch.opcode != 0xE9u) continue;
                                const uint32_t prim = ResolvePrimaryFnRva(pe, ch.insn_rva, ch.fn_begin);
                                per_req_raw[r].push_back(sig_engine::IatCallerHit{ch.insn_rva, prim, trva, iat_reqs[r].iat_slot_rva});
                            }
                        }
                    }
                }

                for (size_t r = 0; r < iat_reqs.size(); ++r) {
                    const auto& d = v.iat_thunk_descs[iat_reqs[r].desc_idx];
                    const bool need_sym = (d.sym_id != kNoId && d.sym_id < v.sym_count && sym_rvas[d.sym_id] == 0);
                    const bool need_fn  = (d.fn_id != kNoId && d.fn_id < fn_rvas.size() && fn_rvas[d.fn_id] == 0);
                    if (!need_sym && !need_fn) continue;

                    auto& raw_callers = per_req_raw[r];
                    if (raw_callers.empty()) continue;

                    std::sort(raw_callers.begin(), raw_callers.end(),
                              [](const sig_engine::IatCallerHit& a, const sig_engine::IatCallerHit& b) {
                                  if (a.fn_begin != b.fn_begin) return a.fn_begin < b.fn_begin;
                                  return a.insn_rva < b.insn_rva;
                              });

                    const bool dedup_by_fn = (d.use_insn != 1u);
                    std::vector<sig_engine::IatCallerHit> raw_hits;
                    raw_hits.reserve(raw_callers.size());
                    for (const auto& c : raw_callers) {
                        if (!raw_hits.empty()) {
                            const auto& last = raw_hits.back();
                            if (dedup_by_fn) {
                                if (c.fn_begin != 0u && last.fn_begin == c.fn_begin) continue;
                                if (c.fn_begin == 0u && last.fn_begin == 0u && last.insn_rva == c.insn_rva) continue;
                            } else {
                                if (last.fn_begin == c.fn_begin && last.insn_rva == c.insn_rva) continue;
                            }
                        }
                        raw_hits.push_back(c);
                    }

                    std::vector<sig_engine::IatCallerHit> filtered;
                    filtered.reserve(raw_hits.size());
                    const bool has_fn_filter = (d.max_fn_size > 0u || d.require_pause != 0u || d.require_imm32 != 0u);
                    for (const auto& h : raw_hits) {
                        if (has_fn_filter) {
                            if (h.fn_begin == 0u) continue;
                            const uint32_t total_sz = ComputeFunctionTotalSize(pe, h.fn_begin);
                            if (total_sz == 0u) continue;
                            if (d.max_fn_size > 0u && total_sz > d.max_fn_size) continue;
                            if (d.require_pause != 0u && !FunctionContainsPause(pe, h.fn_begin)) continue;
                            if (d.require_imm32 != 0u && !FunctionContainsImm32(pe, h.fn_begin, d.require_imm32)) continue;
                        }
                        filtered.push_back(h);
                    }

                    const bool cnt_ok = (d.exp_cnt == 0u) ? (d.ord < filtered.size())
                                                          : (filtered.size() == d.exp_cnt && d.ord < filtered.size());
                    if (!cnt_ok) continue;

                    const auto& chosen = filtered[d.ord];
                    uint32_t resolved = chosen.fn_begin;
                    if (d.use_insn == 1u) resolved = chosen.insn_rva;
                    else if (d.use_insn == 2u) resolved = chosen.thunk_rva;
                    if (resolved == 0 || resolved >= pe.size_of_image) continue;

                    if (need_fn) fn_rvas[d.fn_id] = resolved;
                    if (need_sym) {
                        sym_rvas[d.sym_id] = resolved;
                        ++st.tier0_count;
                    }
                }
            }
        }
    }

    if (v.imm_filter_count > 0 && v.imm_filter_descs) {
        std::vector<uint32_t> imms;
        std::vector<size_t>   desc_indices;
        imms.reserve(v.imm_filter_count);
        desc_indices.reserve(v.imm_filter_count);
        for (size_t i = 0; i < v.imm_filter_count; ++i) {
            const auto& d = v.imm_filter_descs[i];
            const bool need_sym = (d.sym_id != kNoId && d.sym_id < v.sym_count && sym_rvas[d.sym_id] == 0);
            const bool need_fn  = (d.fn_id != kNoId && d.fn_id < fn_rvas.size() && fn_rvas[d.fn_id] == 0);
            if (!need_sym && !need_fn) continue;
            imms.push_back(d.imm32);
            desc_indices.push_back(i);
        }
        if (!imms.empty()) {
            std::vector<std::vector<sig_engine::Imm32Hit>> imm_hits;
            sig_engine::BatchFindImm32InText(pe, imms.data(), imms.size(), imm_hits, 256u);
            for (size_t k = 0; k < desc_indices.size() && k < imm_hits.size(); ++k) {
                const auto& d = v.imm_filter_descs[desc_indices[k]];
                const auto& raw = imm_hits[k];
                std::vector<sig_engine::Imm32Hit> filtered;
                filtered.reserve(raw.size());
                std::unordered_set<uint32_t> seen_fns;
                if (d.dedup_fn != 0u) seen_fns.reserve(raw.size());
                const bool has_fn_filter = (d.min_fn_size > 0u || d.max_fn_size > 0u || d.require_imm32_2 != 0u);
                for (const auto& h : raw) {
                    if (d.dedup_fn != 0u) {
                        if (h.fn_begin == 0) continue;
                        if (!seen_fns.insert(h.fn_begin).second) continue;
                    }
                    if (has_fn_filter) {
                        if (h.fn_begin == 0u) continue;
                        const uint32_t fsz = ComputeFunctionTotalSize(pe, h.fn_begin);
                        if (fsz == 0u) continue;
                        if (d.min_fn_size > 0u && fsz < d.min_fn_size) continue;
                        if (d.max_fn_size > 0u && fsz > d.max_fn_size) continue;
                        if (d.require_imm32_2 != 0u && !FunctionContainsImm32(pe, h.fn_begin, d.require_imm32_2)) continue;
                    }
                    filtered.push_back(h);
                }
                const bool cnt_ok = (d.exp_cnt == 0u) ? (d.ord < filtered.size())
                                                      : (filtered.size() == d.exp_cnt && d.ord < filtered.size());
                if (!cnt_ok) continue;
                const uint32_t resolved = d.use_insn ? filtered[d.ord].insn_rva : filtered[d.ord].fn_begin;
                if (resolved == 0 || resolved >= pe.size_of_image) continue;
                if (d.fn_id != kNoId && d.fn_id < fn_rvas.size() && fn_rvas[d.fn_id] == 0) {
                    fn_rvas[d.fn_id] = resolved;
                }
                if (d.sym_id != kNoId && d.sym_id < v.sym_count && sym_rvas[d.sym_id] == 0) {
                    sym_rvas[d.sym_id] = resolved;
                    ++st.tier0_count;
                }
            }
        }
    }

    QueryPerformanceCounter(&t0b);
    st.t0_ms = QpcMs(t0a, t0b, freq);

    LARGE_INTEGER t2a{}, t2b{};
    QueryPerformanceCounter(&t2a);

    if (v.root_entry_count > 0 && v.root_entry_aobs && v.pat_blob && v.mask_blob) {
        sig_engine::MultiAobScanner scanner;
        scanner.Reserve(v.root_entry_count);
        std::vector<size_t> desc_idx;
        desc_idx.reserve(v.root_entry_count);
        for (size_t i = 0; i < v.root_entry_count; ++i) {
            const auto& d = v.root_entry_aobs[i];
            if (d.fn_id >= fn_rvas.size() || fn_rvas[d.fn_id] != 0u) continue;
            const size_t before = scanner.PatternCount();
            scanner.AddPattern(d.fn_id, v.pat_blob + d.blob_off, v.mask_blob + d.blob_off, d.len);
            if (scanner.PatternCount() > before) desc_idx.push_back(i);
        }
        if (!desc_idx.empty()) {
            std::vector<sig_engine::AobHitList> hits;
            scanner.ScanEntryPatterns(pe, hits);
            std::vector<sig_engine::AutoWildcardBatchItem> aw_items;
            std::vector<uint32_t> aw_fn_ids;
            for (size_t k = 0; k < hits.size() && k < desc_idx.size(); ++k) {
                const auto& h = hits[k];
                const auto& d = v.root_entry_aobs[desc_idx[k]];
                if (h.hit_count == 1u) {
                    if (h.id < fn_rvas.size() && fn_rvas[h.id] == 0u) fn_rvas[h.id] = h.first_rva;
                } else if (h.hit_count == 0u && h.id < fn_rvas.size() && fn_rvas[h.id] == 0u) {
                    sig_engine::AutoWildcardBatchItem it{};
                    it.pat = v.pat_blob + d.blob_off;
                    it.existing_mask = v.mask_blob + d.blob_off;
                    it.len = d.len;
                    aw_items.push_back(it);
                    aw_fn_ids.push_back(d.fn_id);
                }
            }
            if (!aw_items.empty()) {
                sig_engine::BatchResolveAutoWildcardMisses(
                    pe, aw_items.data(), aw_items.size(),
                    sig_engine::AutoWildcardScanMode::EntryFirstThenText);
                for (size_t k = 0; k < aw_items.size(); ++k) {
                    if (aw_items[k].hit_count == 1u && aw_items[k].hit_rva != 0u) {
                        const uint32_t fid = aw_fn_ids[k];
                        if (fid < fn_rvas.size() && fn_rvas[fid] == 0u) fn_rvas[fid] = aw_items[k].hit_rva;
                    }
                }
            }
        }
    }

    if (v.root_body_count > 0 && v.root_body_aobs && v.pat_blob && v.mask_blob) {
        sig_engine::MultiAobScanner bscan;
        bscan.Reserve(v.root_body_count);
        std::vector<size_t> desc_idx;
        desc_idx.reserve(v.root_body_count);
        for (size_t i = 0; i < v.root_body_count; ++i) {
            const auto& d = v.root_body_aobs[i];
            if (d.fn_id >= fn_rvas.size() || fn_rvas[d.fn_id] != 0u) continue;
            const size_t before = bscan.PatternCount();
            bscan.AddPattern(d.fn_id, v.pat_blob + d.blob_off, v.mask_blob + d.blob_off, d.len);
            if (bscan.PatternCount() > before) desc_idx.push_back(i);
        }
        if (!desc_idx.empty()) {
            std::vector<sig_engine::AobHitList> bhits;
            bscan.ScanBodyPatterns(pe, bhits);
            std::vector<sig_engine::AutoWildcardBatchItem> aw_items;
            std::vector<uint32_t> aw_fn_ids;
            for (size_t k = 0; k < bhits.size() && k < desc_idx.size(); ++k) {
                const auto& h = bhits[k];
                const auto& d = v.root_body_aobs[desc_idx[k]];
                if (h.hit_count == 1u) {
                    if (h.id < fn_rvas.size() && fn_rvas[h.id] == 0u) fn_rvas[h.id] = h.first_rva;
                } else if (h.hit_count == 0u && h.id < fn_rvas.size() && fn_rvas[h.id] == 0u) {
                    sig_engine::AutoWildcardBatchItem it{};
                    it.pat = v.pat_blob + d.blob_off;
                    it.existing_mask = v.mask_blob + d.blob_off;
                    it.len = d.len;
                    aw_items.push_back(it);
                    aw_fn_ids.push_back(d.fn_id);
                }
            }
            if (!aw_items.empty()) {
                sig_engine::BatchResolveAutoWildcardMisses(
                    pe, aw_items.data(), aw_items.size(),
                    sig_engine::AutoWildcardScanMode::PrimaryFnRva);
                for (size_t k = 0; k < aw_items.size(); ++k) {
                    if (aw_items[k].hit_count == 1u && aw_items[k].hit_rva != 0u) {
                        const uint32_t fid = aw_fn_ids[k];
                        if (fid < fn_rvas.size() && fn_rvas[fid] == 0u) fn_rvas[fid] = aw_items[k].hit_rva;
                    }
                }
            }
        }
    }

    QueryPerformanceCounter(&t2b);
    st.t2_aob_ms = QpcMs(t2a, t2b, freq);

    LARGE_INTEGER t1a{}, t1b{};
    QueryPerformanceCounter(&t1a);

    if (v.enable_ctfi && v.ctfi_kw_count > 0 && v.ctfi_kws && v.ctfi_syms) {
        const uint32_t ce_rva = (v.fn_create_effect < fn_rvas.size()) ? fn_rvas[v.fn_create_effect] : 0u;
        const uint32_t ct_rva = (v.fn_create_trigger < fn_rvas.size()) ? fn_rvas[v.fn_create_trigger] : 0u;
        ctfi::StaticTokenTable tokens{};
        if ((ce_rva != 0u || ct_rva != 0u) && ctfi::DiscoverStaticTokenTable(pe, tokens, v.ctfi_cfg)) {
            std::vector<uint32_t> kw_vtbls(v.ctfi_kw_count, 0u);

            for (size_t i = 0; i < v.ctfi_kw_count; ++i) {
                const auto& kw = v.ctfi_kws[i];
                uint32_t tid = 0;
                if (!tokens.Lookup(kw.keyword, kw.occ, tid)) continue;
                const uint32_t factory = kw.is_trig ? ct_rva : ce_rva;
                const uint8_t reg_idx  = kw.is_trig ? v.trigger_tok_reg : v.effect_tok_reg;
                if (factory != 0) {
                    kw_vtbls[i] = ctfi::EvalFactoryForToken(pe, factory, reg_idx, tid);
                }
            }

            for (size_t i = 0; i < v.ctfi_sym_count; ++i) {
                const auto& d = v.ctfi_syms[i];
                if (d.kw_idx >= kw_vtbls.size() || d.sym_id >= v.sym_count) continue;
                const uint32_t vtbl = kw_vtbls[d.kw_idx];
                if (vtbl == 0) continue;
                if (d.deref_fn) {
                    uint32_t fn_rva = 0;
                    if (pe.ReadPtrRva(vtbl + d.vtbl_off, fn_rva) && pe.IsTextRva(fn_rva)) {
                        if (sym_rvas[d.sym_id] == 0) {
                            sym_rvas[d.sym_id] = fn_rva;
                            ++st.tier1_count;
                        }
                        if (d.bind_fn != kNoId && d.bind_fn < fn_rvas.size() && fn_rvas[d.bind_fn] == 0) {
                            fn_rvas[d.bind_fn] = fn_rva;
                        }
                    }
                } else if (sym_rvas[d.sym_id] == 0) {
                    sym_rvas[d.sym_id] = vtbl + d.vtbl_off;
                    ++st.tier1_count;
                }
            }
        }
    }

    QueryPerformanceCounter(&t1b);
    st.t1_ctfi_ms = QpcMs(t1a, t1b, freq);

    LARGE_INTEGER t3a{}, t3b{};
    QueryPerformanceCounter(&t3a);

    auto try_extract_rip_sym = [&](const RipRelDesc& d) -> bool {
        if (!v.pat_blob || !v.mask_blob) return false;
        if (d.sym_id >= v.sym_count || sym_rvas[d.sym_id] != 0) return false;
        if (d.parent_fn >= fn_rvas.size()) return false;
        const uint32_t parent_rva = fn_rvas[d.parent_fn];
        if (parent_rva == 0) return false;
        uint32_t hit[2] = {};
        const size_t n = ScanFunctionAllChunksAob(
            pe, parent_rva, v.pat_blob + d.blob_off, v.mask_blob + d.blob_off, d.len, hit, 2);
        if (n != 1) return false;
        const uint32_t ir = hit[0] + d.delta;
        const uint8_t* ip = pe.RvaToPtr(ir, 1);
        if (!ip || ir >= pe.size_of_image) return false;
        uint32_t target_rva = 0;
        const size_t avail = AvailCodeBytes(pe, ir);
        if (avail > 0u && sig_x64::ExtractRipRelTarget(ip, avail < 15u ? avail : 15u, ir, target_rva) &&
            target_rva < pe.size_of_image) {
            sym_rvas[d.sym_id] = target_rva;
            ++st.tier3_count;
            return true;
        }
        return false;
    };

    const size_t table_expand_cnt = v.table_expands ? v.table_expand_cnt : 0u;
    std::vector<uint8_t> tbl_expanded(table_expand_cnt, 0u);
    auto is_priority_table_sym = [&](uint16_t sid) -> bool {
        for (size_t i = 0; i < table_expand_cnt; ++i) {
            if (v.table_expands[i].table_sym_id == sid) return true;
        }
        return false;
    };

    auto expand_tables = [&]() -> bool {
        bool any_prog = false;
        for (size_t ti = 0; ti < table_expand_cnt; ++ti) {
            const auto& spec = v.table_expands[ti];
            if (tbl_expanded[ti] || spec.table_sym_id >= v.sym_count || sym_rvas[spec.table_sym_id] == 0) continue;
            const uint32_t tbl = sym_rvas[spec.table_sym_id];
            if (spec.binds) {
                for (size_t i = 0; i < spec.bind_count; ++i) {
                    const auto& b = spec.binds[i];
                    uint32_t fn = 0;
                    if (pe.ReadPtrRva(tbl + static_cast<uint32_t>(b.slot_idx) * 8u, fn) && pe.IsTextRva(fn)) {
                        if (b.fn_id != kNoId && b.fn_id < fn_rvas.size() && fn_rvas[b.fn_id] == 0) {
                            fn_rvas[b.fn_id] = fn;
                            any_prog = true;
                        }
                        if (b.sym_id != kNoId && b.sym_id < v.sym_count && sym_rvas[b.sym_id] == 0) {
                            sym_rvas[b.sym_id] = fn;
                            ++st.tier3_count;
                        }
                    }
                }
            }
            tbl_expanded[ti] = 1u;
        }
        return any_prog;
    };

    auto run_graph_rounds = [&](int max_rounds) {
        for (int round = 0; round < max_rounds; ++round) {
            bool prog = false;
            if (table_expand_cnt > 0u) {
                if (v.rip_rel_descs) {
                    for (size_t i = 0; i < v.rip_rel_count; ++i) {
                        const auto& d = v.rip_rel_descs[i];
                        if (is_priority_table_sym(d.sym_id) && try_extract_rip_sym(d)) {
                            prog = true;
                        }
                    }
                }
                if (expand_tables()) prog = true;
            }

            if (v.call_graph_descs && v.pat_blob && v.mask_blob) {
                for (size_t i = 0; i < v.call_graph_count; ++i) {
                    const auto& d = v.call_graph_descs[i];
                    if (d.child_fn >= fn_rvas.size() || d.parent_fn >= fn_rvas.size()) continue;
                    if (fn_rvas[d.child_fn] != 0) continue;
                    const uint32_t pr = fn_rvas[d.parent_fn];
                    if (pr == 0) continue;
                    uint32_t hits[8] = {};
                    const size_t n = ScanFunctionAllChunksAob(
                        pe, pr, v.pat_blob + d.blob_off, v.mask_blob + d.blob_off, d.len, hits, 8);
                    if (n <= 8u && n == d.exp_cnt && d.ord < n) {
                        const uint32_t cir = hits[d.ord] + d.delta;
                        const uint8_t* cp = pe.RvaToPtr(cir, 5);
                        uint32_t callee = 0;
                        const size_t avail = AvailCodeBytes(pe, cir);
                        if (cp && avail >= 5u && sig_x64::ExtractCallRel32Target(cp, avail < 15u ? avail : 15u, cir, callee) && pe.IsTextRva(callee)) {
                            fn_rvas[d.child_fn] = callee;
                            prog = true;
                        }
                    }
                }
            }
            if (!prog) break;
        }
    };

    auto run_fn_to_sym_binds = [&](bool late_pass) {
        if (!v.fn_to_sym_binds) return;
        for (size_t i = 0; i < v.fn_to_sym_count; ++i) {
            const auto& b = v.fn_to_sym_binds[i];
            if (b.sym_id < v.sym_count && b.fn_id < fn_rvas.size() &&
                sym_rvas[b.sym_id] == 0 && fn_rvas[b.fn_id] != 0) {
                sym_rvas[b.sym_id] = fn_rvas[b.fn_id];
                if (late_pass) ++st.tier3_count;
                else ++st.tier2_count;
            }
        }
    };

    auto run_rip_rels = [&]() {
        if (!v.rip_rel_descs) return;
        for (size_t i = 0; i < v.rip_rel_count; ++i) {
            try_extract_rip_sym(v.rip_rel_descs[i]);
        }
    };

    auto run_mid_sites = [&]() {
        if (!v.mid_site_descs || !v.pat_blob || !v.mask_blob) return;
        for (size_t i = 0; i < v.mid_site_count; ++i) {
            const auto& d = v.mid_site_descs[i];
            if (d.sym_id >= v.sym_count || sym_rvas[d.sym_id] != 0 || d.parent_fn >= fn_rvas.size()) continue;
            const uint32_t pr = fn_rvas[d.parent_fn];
            if (pr == 0) continue;
            uint32_t hit[2] = {};
            const size_t n = ScanFunctionAllChunksAob(
                pe, pr, v.pat_blob + d.blob_off, v.mask_blob + d.blob_off, d.len, hit, 2);
            if (n == 1) {
                sym_rvas[d.sym_id] = hit[0];
                ++st.tier3_count;
            }
        }
    };

    auto run_struct_offs = [&]() {
        if (!v.struct_off_descs || !v.pat_blob || !v.mask_blob) return;
        for (size_t i = 0; i < v.struct_off_count; ++i) {
            const auto& d = v.struct_off_descs[i];
            if (d.off_id >= v.off_count || off_vals[d.off_id] != 0 || is_off_overridden(d.off_id) ||
                d.parent_fn >= fn_rvas.size()) continue;
            const uint32_t pr = fn_rvas[d.parent_fn];
            if (pr == 0) continue;
            uint32_t hit[2] = {};
            const size_t n = ScanFunctionAllChunksAob(
                pe, pr, v.pat_blob + d.blob_off, v.mask_blob + d.blob_off, d.len, hit, 2);
            if (n == 1) {
                const uint32_t ir = hit[0] + d.delta;
                const uint8_t* ip = pe.RvaToPtr(ir, 1);
                uint32_t disp = 0;
                const size_t avail = AvailCodeBytes(pe, ir);
                if (ip && avail > 0u && sig_x64::ExtractMemDisp(ip, avail < 15u ? avail : 15u, disp) && disp < 0x10000u) {
                    off_vals[d.off_id] = disp;
                }
            }
        }
    };

    auto run_affine_offs = [&]() {
        if (!v.affine_off_descs || v.affine_off_count == 0) return;
        for (size_t i = 0; i < v.affine_off_count; ++i) {
            const auto& d = v.affine_off_descs[i];
            if (d.off_id >= v.off_count || off_vals[d.off_id] != 0 || is_off_overridden(d.off_id)) continue;

            uint32_t pb = 0, pe_end = 0;
            uint32_t target_insn_rva = 0;
            if (d.site_sym_id != kNoId) {
                if (d.site_sym_id >= v.sym_count || sym_rvas[d.site_sym_id] == 0) continue;
                target_insn_rva = sym_rvas[d.site_sym_id] + d.delta;
                if (d.parent_fn != kNoId && d.parent_fn < fn_rvas.size() && fn_rvas[d.parent_fn] != 0) {
                    if (!pe.LookupFunction(fn_rvas[d.parent_fn], pb, pe_end) ||
                        target_insn_rva < pb || target_insn_rva >= pe_end) {
                        if (!pe.LookupFunction(target_insn_rva, pb, pe_end)) continue;
                    }
                } else {
                    if (!pe.LookupFunction(target_insn_rva, pb, pe_end)) continue;
                }
            } else {
                if (!v.pat_blob || !v.mask_blob || d.len == 0 || d.parent_fn >= fn_rvas.size()) continue;
                const uint32_t pr = fn_rvas[d.parent_fn];
                if (pr == 0) continue;
                uint32_t hit[2] = {};
                const size_t n = ScanFunctionAllChunksAob(
                    pe, pr, v.pat_blob + d.blob_off, v.mask_blob + d.blob_off, d.len, hit, 2);
                if (n != 1) continue;
                target_insn_rva = hit[0] + d.delta;
                if (!pe.LookupFunction(target_insn_rva, pb, pe_end)) {
                    if (!pe.LookupFunction(pr, pb, pe_end)) continue;
                }
            }
            if (target_insn_rva == 0 || target_insn_rva >= pe.size_of_image) continue;

            sig_engine::AffineSliceQuery q{};
            q.fn_begin           = pb;
            q.target_insn_rva    = target_insn_rva;
            q.root_arg_reg       = d.root_arg_reg;
            q.expected_derefs    = d.expected_derefs;
            q.expected_access_sz = d.expected_access_sz;
            q.min_offset         = d.min_offset;
            q.max_offset         = d.max_offset;
            q.required_align     = d.required_align;
            q.require_write      = d.require_write;

            const sig_engine::AffineSliceResult res = sig_engine::BoundedAffineSlicer::SliceAt(pe, q);
            if (!res.valid) continue;
            const uint8_t lvl = (d.offset_level <= 2u) ? d.offset_level : res.deref_lvl;
            if (lvl <= 2u && res.offsets[lvl] >= 0) {
                off_vals[d.off_id] = static_cast<uint32_t>(res.offsets[lvl]);
            }
        }
    };

    run_graph_rounds(6);

    if (v.fallback_count > 0 && v.fallback_aobs && v.pat_blob && v.mask_blob) {
        sig_engine::MultiAobScanner lazy_entry;
        sig_engine::MultiAobScanner lazy_body;
        std::vector<size_t> entry_desc_idx;
        std::vector<size_t> body_desc_idx;
        for (size_t i = 0; i < v.fallback_count; ++i) {
            const auto& d = v.fallback_aobs[i];
            if (d.fn_id >= fn_rvas.size() || fn_rvas[d.fn_id] != 0) continue;
            if (d.is_body) {
                const size_t before = lazy_body.PatternCount();
                lazy_body.AddPattern(d.fn_id, v.pat_blob + d.blob_off, v.mask_blob + d.blob_off, d.len);
                if (lazy_body.PatternCount() > before) body_desc_idx.push_back(i);
            } else {
                const size_t before = lazy_entry.PatternCount();
                lazy_entry.AddPattern(d.fn_id, v.pat_blob + d.blob_off, v.mask_blob + d.blob_off, d.len);
                if (lazy_entry.PatternCount() > before) entry_desc_idx.push_back(i);
            }
        }
        const size_t n_lazy = lazy_entry.PatternCount() + lazy_body.PatternCount();
        if (n_lazy > 0) {
            st.lazy_fallback_used = static_cast<uint32_t>(n_lazy);
            if (!entry_desc_idx.empty()) {
                std::vector<sig_engine::AobHitList> lhits;
                lazy_entry.ScanEntryPatterns(pe, lhits);
                std::vector<sig_engine::AutoWildcardBatchItem> aw_items;
                std::vector<uint32_t> aw_fn_ids;
                for (size_t k = 0; k < lhits.size() && k < entry_desc_idx.size(); ++k) {
                    const auto& h = lhits[k];
                    const auto& d = v.fallback_aobs[entry_desc_idx[k]];
                    if (h.hit_count == 1u) {
                        if (h.id < fn_rvas.size() && fn_rvas[h.id] == 0u) fn_rvas[h.id] = h.first_rva;
                    } else if (h.hit_count == 0u && h.id < fn_rvas.size() && fn_rvas[h.id] == 0u) {
                        sig_engine::AutoWildcardBatchItem it{};
                        it.pat = v.pat_blob + d.blob_off;
                        it.existing_mask = v.mask_blob + d.blob_off;
                        it.len = d.len;
                        aw_items.push_back(it);
                        aw_fn_ids.push_back(d.fn_id);
                    }
                }
                if (!aw_items.empty()) {
                    sig_engine::BatchResolveAutoWildcardMisses(
                        pe, aw_items.data(), aw_items.size(),
                        sig_engine::AutoWildcardScanMode::EntryFirstThenText);
                    for (size_t k = 0; k < aw_items.size(); ++k) {
                        if (aw_items[k].hit_count == 1u && aw_items[k].hit_rva != 0u) {
                            const uint32_t fid = aw_fn_ids[k];
                            if (fid < fn_rvas.size() && fn_rvas[fid] == 0u) fn_rvas[fid] = aw_items[k].hit_rva;
                        }
                    }
                }
            }
            if (!body_desc_idx.empty()) {
                std::vector<sig_engine::AobHitList> lbhits;
                lazy_body.ScanBodyPatterns(pe, lbhits);
                std::vector<sig_engine::AutoWildcardBatchItem> aw_items;
                std::vector<uint32_t> aw_fn_ids;
                for (size_t k = 0; k < lbhits.size() && k < body_desc_idx.size(); ++k) {
                    const auto& h = lbhits[k];
                    const auto& d = v.fallback_aobs[body_desc_idx[k]];
                    if (h.hit_count == 1u) {
                        if (h.id < fn_rvas.size() && fn_rvas[h.id] == 0u) fn_rvas[h.id] = h.first_rva;
                    } else if (h.hit_count == 0u && h.id < fn_rvas.size() && fn_rvas[h.id] == 0u) {
                        sig_engine::AutoWildcardBatchItem it{};
                        it.pat = v.pat_blob + d.blob_off;
                        it.existing_mask = v.mask_blob + d.blob_off;
                        it.len = d.len;
                        aw_items.push_back(it);
                        aw_fn_ids.push_back(d.fn_id);
                    }
                }
                if (!aw_items.empty()) {
                    sig_engine::BatchResolveAutoWildcardMisses(
                        pe, aw_items.data(), aw_items.size(),
                        sig_engine::AutoWildcardScanMode::PrimaryFnRva);
                    for (size_t k = 0; k < aw_items.size(); ++k) {
                        if (aw_items[k].hit_count == 1u && aw_items[k].hit_rva != 0u) {
                            const uint32_t fid = aw_fn_ids[k];
                            if (fid < fn_rvas.size() && fn_rvas[fid] == 0u) fn_rvas[fid] = aw_items[k].hit_rva;
                        }
                    }
                }
            }
            run_graph_rounds(3);
        }
    }

    run_fn_to_sym_binds(false);
    run_rip_rels();
    expand_tables();

    bool late_new_fn = false;
    if (v.vtbl_deref_descs) {
        for (size_t i = 0; i < v.vtbl_deref_count; ++i) {
            const auto& d = v.vtbl_deref_descs[i];
            if (d.sym_id < v.sym_count && d.vtbl_sym < v.sym_count &&
                sym_rvas[d.sym_id] == 0 && sym_rvas[d.vtbl_sym] != 0) {
                uint32_t fn = 0;
                if (pe.ReadPtrRva(sym_rvas[d.vtbl_sym] + d.off, fn) && pe.IsTextRva(fn)) {
                    sym_rvas[d.sym_id] = fn;
                    if (d.bind_fn != kNoId && d.bind_fn < fn_rvas.size() && fn_rvas[d.bind_fn] == 0) {
                        fn_rvas[d.bind_fn] = fn;
                        late_new_fn = true;
                    }
                    ++st.tier3_count;
                }
            }
        }
    }

    run_mid_sites();

    const size_t n_multi  = v.multi_rev_rdata    ? v.multi_rev_count  : 0u;
    const size_t n_rev_rd = v.rev_rdata_descs    ? v.rev_rdata_count  : 0u;
    const size_t n_rev_fn = v.rev_rdata_fn_descs ? v.rev_rdata_fn_cnt : 0u;
    if (n_multi > 0u || n_rev_rd > 0u || n_rev_fn > 0u) {
        std::vector<uint64_t> needles;
        needles.reserve(n_multi + n_rev_rd + n_rev_fn);
        for (size_t i = 0; i < n_multi; ++i) {
            const uint16_t sid = v.multi_rev_rdata[i].ref_sym_id;
            const uint32_t fn = (sid < v.sym_count) ? sym_rvas[sid] : 0u;
            needles.push_back(fn ? (pe.ptr_base + fn) : 0ULL);
        }
        for (size_t i = 0; i < n_rev_rd; ++i) {
            const uint16_t sid = v.rev_rdata_descs[i].ref_id;
            const uint32_t fn = (sid < v.sym_count) ? sym_rvas[sid] : 0u;
            needles.push_back(fn ? (pe.ptr_base + fn) : 0ULL);
        }
        for (size_t i = 0; i < n_rev_fn; ++i) {
            const uint16_t fid = v.rev_rdata_fn_descs[i].ref_id;
            const uint32_t fn = (fid < fn_rvas.size()) ? fn_rvas[fid] : 0u;
            needles.push_back(fn ? (pe.ptr_base + fn) : 0ULL);
        }

        std::vector<std::vector<uint32_t>> rdata_hits;
        sig_engine::ReversePtrScanner::BatchFindQwords(
            pe, pe.rdata, needles.data(), needles.size(), rdata_hits);

        size_t cursor = 0;
        for (size_t i = 0; i < n_multi && cursor < rdata_hits.size(); ++i) {
            const auto& ms = v.multi_rev_rdata[i];
            if (ms.dst_syms && rdata_hits[cursor].size() == ms.expected_n) {
                for (size_t k = 0; k < ms.expected_n; ++k) {
                    if (ms.dst_syms[k] < v.sym_count && sym_rvas[ms.dst_syms[k]] == 0) {
                        sym_rvas[ms.dst_syms[k]] = rdata_hits[cursor][k];
                        ++st.tier3_count;
                    }
                }
            }
            ++cursor;
        }
        auto apply_rev_hits = [&](const RevPtrDesc* descs, size_t cnt) {
            for (size_t i = 0; i < cnt && cursor < rdata_hits.size(); ++i) {
                const auto& d = descs[i];
                if (d.sym_id < v.sym_count && sym_rvas[d.sym_id] == 0 && rdata_hits[cursor].size() == 1) {
                    const int64_t resolved = static_cast<int64_t>(rdata_hits[cursor][0]) + static_cast<int64_t>(d.delta);
                    if (resolved > 0 && resolved < static_cast<int64_t>(pe.size_of_image)) {
                        sym_rvas[d.sym_id] = static_cast<uint32_t>(resolved);
                        ++st.tier3_count;
                    }
                }
                ++cursor;
            }
        };
        apply_rev_hits(v.rev_rdata_descs, n_rev_rd);
        apply_rev_hits(v.rev_rdata_fn_descs, n_rev_fn);
    }

    if (v.vtbl_from_slot) {
        for (size_t i = 0; i < v.vtbl_from_cnt; ++i) {
            const auto& d = v.vtbl_from_slot[i];
            if (d.sym_id < v.sym_count && d.ref_id < v.sym_count &&
                sym_rvas[d.sym_id] == 0 && sym_rvas[d.ref_id] != 0) {
                const int64_t resolved = static_cast<int64_t>(sym_rvas[d.ref_id]) + static_cast<int64_t>(d.delta);
                if (resolved > 0 && resolved < static_cast<int64_t>(pe.size_of_image)) {
                    sym_rvas[d.sym_id] = static_cast<uint32_t>(resolved);
                    ++st.tier3_count;
                }
            }
        }
    }

    if (v.rev_data_count > 0 && v.rev_data_descs) {
        std::vector<uint64_t> dneedles(v.rev_data_count, 0ULL);
        for (size_t i = 0; i < v.rev_data_count; ++i) {
            const uint16_t sid = v.rev_data_descs[i].ref_id;
            const uint32_t fn = (sid < v.sym_count) ? sym_rvas[sid] : 0u;
            dneedles[i] = fn ? (pe.ptr_base + fn) : 0ULL;
        }
        std::vector<std::vector<uint32_t>> dhits;
        sig_engine::ReversePtrScanner::BatchFindQwords(
            pe, pe.data, dneedles.data(), dneedles.size(), dhits);
        for (size_t i = 0; i < v.rev_data_count && i < dhits.size(); ++i) {
            const auto& d = v.rev_data_descs[i];
            if (d.sym_id < v.sym_count && sym_rvas[d.sym_id] == 0 && dhits[i].size() == 1) {
                const int64_t resolved = static_cast<int64_t>(dhits[i][0]) + static_cast<int64_t>(d.delta);
                if (resolved > 0 && resolved < static_cast<int64_t>(pe.size_of_image)) {
                    sym_rvas[d.sym_id] = static_cast<uint32_t>(resolved);
                    ++st.tier3_count;
                }
            }
        }
    }

    run_struct_offs();
    run_affine_offs();

    if (v.late_rip_xref_count > 0 && v.late_rip_xref_descs) {
        std::vector<uint32_t> targets;
        std::vector<size_t>   desc_indices;
        targets.reserve(v.late_rip_xref_count);
        desc_indices.reserve(v.late_rip_xref_count);
        for (size_t i = 0; i < v.late_rip_xref_count; ++i) {
            const auto& d = v.late_rip_xref_descs[i];
            const bool need_sym = (d.sym_id != kNoId && d.sym_id < v.sym_count && sym_rvas[d.sym_id] == 0);
            const bool need_fn  = (d.fn_id != kNoId && d.fn_id < fn_rvas.size() && fn_rvas[d.fn_id] == 0);
            if (!need_sym && !need_fn) continue;
            if (d.ref_sym_id < v.sym_count && sym_rvas[d.ref_sym_id] != 0) {
                targets.push_back(sym_rvas[d.ref_sym_id]);
                desc_indices.push_back(i);
            }
        }
        if (!targets.empty()) {
            std::vector<std::vector<sig_engine::RipXrefHit>> xhits;
            sig_engine::BatchFindRipXrefs(pe, targets.data(), targets.size(), xhits);
            for (size_t k = 0; k < desc_indices.size() && k < xhits.size(); ++k) {
                const auto& d = v.late_rip_xref_descs[desc_indices[k]];
                const auto& hits = xhits[k];
                const bool cnt_ok = (d.exp_cnt == 0) ? (d.ord < hits.size())
                                                     : (hits.size() == d.exp_cnt && d.ord < hits.size());
                if (!cnt_ok) continue;
                const uint32_t resolved = d.use_insn ? hits[d.ord].insn_rva : hits[d.ord].fn_begin;
                if (resolved == 0 || resolved >= pe.size_of_image) continue;
                if (d.fn_id != kNoId && d.fn_id < fn_rvas.size() && fn_rvas[d.fn_id] == 0) {
                    fn_rvas[d.fn_id] = resolved;
                    late_new_fn = true;
                }
                if (d.sym_id != kNoId && d.sym_id < v.sym_count && sym_rvas[d.sym_id] == 0) {
                    sym_rvas[d.sym_id] = resolved;
                    ++st.tier3_count;
                }
            }
        }
    }

    if (v.vtable_sib_count > 0 && v.vtable_sib_descs) {
        std::vector<sig_engine::VtableSiblingQuery> queries;
        std::vector<size_t>                         q_desc_indices;
        queries.reserve(v.vtable_sib_count);
        q_desc_indices.reserve(v.vtable_sib_count);
        for (size_t i = 0; i < v.vtable_sib_count; ++i) {
            const auto& d = v.vtable_sib_descs[i];
            const bool need_sym  = (d.sym_id != kNoId && d.sym_id < v.sym_count && sym_rvas[d.sym_id] == 0);
            const bool need_fn   = (d.bind_fn != kNoId && d.bind_fn < fn_rvas.size() && fn_rvas[d.bind_fn] == 0);
            const bool need_slot = (d.slot_sym_id != kNoId && d.slot_sym_id < v.sym_count && sym_rvas[d.slot_sym_id] == 0);
            if (!need_sym && !need_fn && !need_slot) continue;

            uint32_t anchor_rva = 0;
            if (d.anchor_sym_id != kNoId && d.anchor_sym_id < v.sym_count) {
                anchor_rva = sym_rvas[d.anchor_sym_id];
            }
            if (anchor_rva == 0 && d.anchor_fn_id != kNoId && d.anchor_fn_id < fn_rvas.size()) {
                anchor_rva = fn_rvas[d.anchor_fn_id];
            }
            if (anchor_rva == 0) continue;

            uint32_t ref_wrapper_rva = 0;
            if (d.ref_wrapper_sym_id != kNoId && d.ref_wrapper_sym_id < v.sym_count) {
                ref_wrapper_rva = sym_rvas[d.ref_wrapper_sym_id];
            }
            if (ref_wrapper_rva == 0 && d.ref_wrapper_fn_id != kNoId && d.ref_wrapper_fn_id < fn_rvas.size()) {
                ref_wrapper_rva = fn_rvas[d.ref_wrapper_fn_id];
            }

            sig_engine::VtableSiblingQuery q{};
            q.anchor_fn_rva      = anchor_rva;
            q.ref_wrapper_fn_rva = ref_wrapper_rva;
            q.rel_slot           = d.rel_slot;
            queries.push_back(q);
            q_desc_indices.push_back(i);
        }

        if (!queries.empty()) {
            std::vector<sig_engine::VtableSiblingResult> results;
            sig_engine::BatchResolveVtableSiblings(pe, queries.data(), queries.size(), results);
            for (size_t k = 0; k < q_desc_indices.size() && k < results.size(); ++k) {
                const auto& res = results[k];
                if (!res.found || res.target_rva == 0u || res.target_rva >= pe.size_of_image) continue;
                const auto& d = v.vtable_sib_descs[q_desc_indices[k]];
                if (d.sym_id != kNoId && d.sym_id < v.sym_count && sym_rvas[d.sym_id] == 0u) {
                    sym_rvas[d.sym_id] = res.target_rva;
                    ++st.tier3_count;
                }
                if (d.slot_sym_id != kNoId && d.slot_sym_id < v.sym_count && sym_rvas[d.slot_sym_id] == 0u &&
                    res.vtbl_slot_rva != 0u && res.vtbl_slot_rva < pe.size_of_image) {
                    sym_rvas[d.slot_sym_id] = res.vtbl_slot_rva;
                    ++st.tier3_count;
                }
                if (d.bind_fn != kNoId && d.bind_fn < fn_rvas.size() && fn_rvas[d.bind_fn] == 0u) {
                    fn_rvas[d.bind_fn] = res.target_rva;
                    late_new_fn = true;
                }
            }
        }
    }

    if (late_new_fn) {
        run_graph_rounds(2);
        run_fn_to_sym_binds(true);
        run_rip_rels();
        expand_tables();
        run_mid_sites();
        run_struct_offs();
        run_affine_offs();
    }

    QueryPerformanceCounter(&t3b);
    st.t3_graph_ms = QpcMs(t3a, t3b, freq);
}

bool SolveTableWithCacheAndOverrides(const sig_engine::PeView& pe,
                                     const SigTableView& view,
                                     const SolveWithCacheOptions& opts,
                                     std::vector<uint32_t>& out_sym_rvas,
                                     std::vector<uint32_t>& out_off_vals,
                                     SolveStats& out_stats,
                                     sig_engine::PeFingerprint* out_fp,
                                     sig_engine::OverrideTable* out_overrides,
                                     bool* out_from_cache) {
    out_stats = SolveStats{};
    if (out_from_cache) *out_from_cache = false;
    if (!pe.valid) {
        out_sym_rvas.assign(view.sym_count, 0u);
        out_off_vals.assign(view.off_count, 0u);
        return false;
    }

    sig_engine::PeFingerprint fp{};
    sig_engine::ComputePeFingerprint(pe, fp, opts.compute_file_sha256, opts.pe_file_path);
    if (out_fp) *out_fp = fp;

    sig_engine::OverrideTable ov{};
    if (opts.overrides_json_path && opts.overrides_json_path[0] != L'\0') {
        ov.LoadFromFile(opts.overrides_json_path, fp, &pe);
    }
    if (out_overrides) *out_overrides = ov;

    uint64_t effective_hash = opts.base_table_hash;
    if (ov.matched_pe && ov.override_hash != 0u) {
        effective_hash = sig_engine::Fnv1a64(
            &ov.override_hash, sizeof(ov.override_hash), effective_hash ^ 0x9E3779B97F4A7C15ULL);
    }

    sig_engine::DiskCacheConfig cache_cfg = opts.cache_cfg;
    if (cache_cfg.format_version < sig_engine::RvaDiskCache::kFormatVersionV4) {
        cache_cfg.format_version = sig_engine::RvaDiskCache::kFormatVersionV4;
    }

    const bool has_cache_dir = (opts.enable_cache && cache_cfg.cache_dir != nullptr && cache_cfg.cache_dir[0] != L'\0');
    if (has_cache_dir &&
        sig_engine::RvaDiskCache::LoadWithAnchors(
            cache_cfg, fp, pe, effective_hash,
            view.sym_count, view.off_count, opts.extra_bytes,
            out_sym_rvas, out_off_vals, opts.extra_blob)) {
        if (out_from_cache) *out_from_cache = true;
        return true;
    }

    SolveTable(pe, view, (ov.matched_pe ? &ov : nullptr), out_sym_rvas, out_off_vals, out_stats);

    if (has_cache_dir && opts.save_cache_on_miss) {
        std::vector<sig_engine::CacheAnchorCheck> anchors;
        auto has_anchor_rva = [&](uint32_t rva) -> bool {
            for (const auto& existing : anchors) {
                if (existing.rva == rva) return true;
            }
            return false;
        };
        auto try_add_anchor = [&](uint32_t rva) {
            if (rva == 0u || !pe.IsTextRva(rva, 16u)) return;
            if (has_anchor_rva(rva)) return;
            const uint8_t* p = pe.RvaToPtr(rva, 16u);
            if (!p) return;
            const size_t cet_off = sig_x64::ResolveCetSafePatchOffset(p, 16u);
            if (p[0] == 0xE9u || (p[0] == 0xFFu && p[1] == 0x25u) ||
                (cet_off > 0u && cet_off + 2u <= 16u &&
                 (p[cet_off] == 0xE9u || (p[cet_off] == 0xFFu && p[cet_off + 1u] == 0x25u)))) {
                return;
            }
            sig_engine::CacheAnchorCheck chk{};
            chk.rva = rva;
            chk.len = 16u;
            std::memcpy(chk.bytes, p, 16u);
            anchors.push_back(chk);
        };

        if (ov.matched_pe && !ov.anchor_probes.empty()) {
            for (const auto& probe : ov.anchor_probes) {
                if (probe.rva == 0u || probe.len == 0u || probe.len > 16u) continue;
                if (has_anchor_rva(probe.rva)) continue;
                if (pe.RvaToPtr(probe.rva, probe.len) == nullptr) continue;
                sig_engine::CacheAnchorCheck chk{};
                chk.rva = probe.rva;
                chk.len = probe.len;
                std::memcpy(chk.bytes, probe.bytes, probe.len);
                anchors.push_back(chk);
            }
        }

        if (opts.anchor_sym_ids && opts.anchor_sym_count > 0u) {
            anchors.reserve(anchors.size() + opts.anchor_sym_count);
            for (size_t i = 0; i < opts.anchor_sym_count; ++i) {
                const uint16_t sid = opts.anchor_sym_ids[i];
                if (sid < out_sym_rvas.size()) try_add_anchor(out_sym_rvas[sid]);
            }
        }
        if (anchors.empty() && opts.max_auto_anchors > 0u) {
            anchors.reserve(opts.max_auto_anchors);
            for (uint32_t rva : out_sym_rvas) {
                if (anchors.size() >= opts.max_auto_anchors) break;
                try_add_anchor(rva);
            }
        }

        if (!anchors.empty()) {
            sig_engine::RvaDiskCache::SaveWithAnchors(
                cache_cfg, fp, effective_hash,
                out_sym_rvas, out_off_vals,
                opts.extra_blob, opts.extra_bytes, anchors);
        }
    }

    return true;
}

}
