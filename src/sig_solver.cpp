#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include "sig_solver.h"
#include "x64_len_dec.h"
#include <cstring>

namespace ckit::sig {

namespace {

inline double QpcMs(LARGE_INTEGER t0, LARGE_INTEGER t1, LARGE_INTEGER freq) noexcept {
    return (freq.QuadPart > 0)
        ? (static_cast<double>(t1.QuadPart - t0.QuadPart) * 1000.0) / static_cast<double>(freq.QuadPart)
        : 0.0;
}

}

void SolveTable(const sig_engine::PeView& pe,
                const SigTableView& v,
                std::vector<uint32_t>& sym_rvas,
                std::vector<uint32_t>& off_vals,
                SolveStats& st) {
    st = SolveStats{};
    sym_rvas.assign(v.sym_count, 0u);
    off_vals.assign(v.off_count, 0u);
    std::vector<uint32_t> fn_rvas(v.fn_node_count, 0u);

    LARGE_INTEGER freq{};
    QueryPerformanceFrequency(&freq);

    LARGE_INTEGER t0a{}, t0b{};
    QueryPerformanceCounter(&t0a);

    for (size_t i = 0; i < v.iat_count; ++i) {
        const auto& d = v.iat_descs[i];
        const uint32_t rva = pe.ResolveIatSlot(d.dll, d.fn);
        if (rva != 0 && d.sym_id < v.sym_count) {
            sym_rvas[d.sym_id] = rva;
            ++st.tier0_count;
        }
    }
    for (size_t i = 0; i < v.str_count; ++i) {
        const auto& d = v.str_descs[i];
        const uint32_t rva = pe.FindUniqueStringRdata(d.str, d.len_with_nul);
        if (rva != 0 && d.sym_id < v.sym_count) {
            sym_rvas[d.sym_id] = rva;
            ++st.tier0_count;
        }
    }

    if (v.rip_xref_count > 0 && v.rip_xref_descs) {
        std::vector<uint32_t> targets;
        std::vector<size_t>   desc_indices;
        targets.reserve(v.rip_xref_count);
        desc_indices.reserve(v.rip_xref_count);
        for (size_t i = 0; i < v.rip_xref_count; ++i) {
            const auto& d = v.rip_xref_descs[i];
            if (d.ref_sym_id < v.sym_count && sym_rvas[d.ref_sym_id] != 0) {
                targets.push_back(sym_rvas[d.ref_sym_id]);
                desc_indices.push_back(i);
            }
        }
        if (!targets.empty()) {
            std::vector<std::vector<sig_engine::RipXrefHit>> xhits;
            sig_engine::BatchFindRipXrefs(pe, targets.data(), targets.size(), xhits);
            for (size_t k = 0; k < desc_indices.size() && k < xhits.size(); ++k) {
                const auto& d = v.rip_xref_descs[desc_indices[k]];
                const auto& hits = xhits[k];
                const bool cnt_ok = (d.exp_cnt == 0) ? (d.ord < hits.size())
                                                     : (hits.size() == d.exp_cnt && d.ord < hits.size());
                if (!cnt_ok) continue;
                const uint32_t resolved = d.use_insn ? hits[d.ord].insn_rva : hits[d.ord].fn_begin;
                if (resolved == 0) continue;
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

    ctfi::StaticTokenTable tokens{};
    const bool have_tokens = v.enable_ctfi && ctfi::DiscoverStaticTokenTable(pe, tokens, v.ctfi_cfg);

    QueryPerformanceCounter(&t0b);
    st.t0_ms = QpcMs(t0a, t0b, freq);

    LARGE_INTEGER t2a{}, t2b{};
    QueryPerformanceCounter(&t2a);

    if (v.root_entry_count > 0 && v.root_entry_aobs) {
        sig_engine::MultiAobScanner scanner;
        scanner.Reserve(v.root_entry_count);
        for (size_t i = 0; i < v.root_entry_count; ++i) {
            const auto& d = v.root_entry_aobs[i];
            scanner.AddPattern(d.fn_id, v.pat_blob + d.blob_off, v.mask_blob + d.blob_off, d.len);
        }
        std::vector<sig_engine::AobHitList> hits;
        scanner.ScanEntryPatterns(pe, hits);
        for (const auto& h : hits) {
            if (h.hit_count == 1 && h.id < fn_rvas.size()) fn_rvas[h.id] = h.first_rva;
        }
    }

    if (v.root_body_count > 0 && v.root_body_aobs) {
        sig_engine::MultiAobScanner bscan;
        bscan.Reserve(v.root_body_count);
        for (size_t i = 0; i < v.root_body_count; ++i) {
            const auto& d = v.root_body_aobs[i];
            bscan.AddPattern(d.fn_id, v.pat_blob + d.blob_off, v.mask_blob + d.blob_off, d.len);
        }
        std::vector<sig_engine::AobHitList> bhits;
        bscan.ScanBodyPatterns(pe, bhits);
        for (const auto& h : bhits) {
            if (h.hit_count == 1 && h.id < fn_rvas.size()) fn_rvas[h.id] = h.first_rva;
        }
    }

    QueryPerformanceCounter(&t2b);
    st.t2_aob_ms = QpcMs(t2a, t2b, freq);

    LARGE_INTEGER t1a{}, t1b{};
    QueryPerformanceCounter(&t1a);

    if (have_tokens && v.ctfi_kw_count > 0 && v.ctfi_kws && v.ctfi_syms) {
        const uint32_t ce_rva = (v.fn_create_effect < fn_rvas.size()) ? fn_rvas[v.fn_create_effect] : 0u;
        const uint32_t ct_rva = (v.fn_create_trigger < fn_rvas.size()) ? fn_rvas[v.fn_create_trigger] : 0u;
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
                    sym_rvas[d.sym_id] = fn_rva;
                    if (d.bind_fn != kNoId && d.bind_fn < fn_rvas.size()) fn_rvas[d.bind_fn] = fn_rva;
                    ++st.tier1_count;
                }
            } else {
                sym_rvas[d.sym_id] = vtbl + d.vtbl_off;
                ++st.tier1_count;
            }
        }
    }

    QueryPerformanceCounter(&t1b);
    st.t1_ctfi_ms = QpcMs(t1a, t1b, freq);

    LARGE_INTEGER t3a{}, t3b{};
    QueryPerformanceCounter(&t3a);

    auto try_extract_rip_sym = [&](const RipRelDesc& d) -> bool {
        if (d.sym_id >= v.sym_count || sym_rvas[d.sym_id] != 0) return false;
        if (d.parent_fn >= fn_rvas.size()) return false;
        const uint32_t parent_rva = fn_rvas[d.parent_fn];
        if (parent_rva == 0) return false;
        uint32_t pb = 0, pe_end = 0;
        if (!pe.LookupFunction(parent_rva, pb, pe_end)) return false;
        uint32_t hit[2] = {};
        const size_t n = sig_engine::ScanScopedAob(
            pe, pb, pe_end, v.pat_blob + d.blob_off, v.mask_blob + d.blob_off, d.len, hit, 2);
        if (n != 1) return false;
        const uint32_t ir = hit[0] + d.delta;
        const uint8_t* ip = pe.RvaToPtr(ir, 1);
        if (!ip) return false;
        uint32_t target_rva = 0;
        const size_t avail = static_cast<size_t>(pe.size_of_image - ir);
        if (sig_x64::ExtractRipRelTarget(ip, avail < 15 ? avail : 15, ir, target_rva) &&
            target_rva < pe.size_of_image) {
            sym_rvas[d.sym_id] = target_rva;
            ++st.tier3_count;
            return true;
        }
        return false;
    };

    std::vector<uint8_t> tbl_expanded(v.table_expand_cnt, 0u);
    auto is_priority_table_sym = [&](uint16_t sid) -> bool {
        for (size_t i = 0; i < v.table_expand_cnt; ++i) {
            if (v.table_expands[i].table_sym_id == sid) return true;
        }
        return false;
    };

    auto expand_tables = [&]() -> bool {
        bool any_prog = false;
        for (size_t ti = 0; ti < v.table_expand_cnt; ++ti) {
            const auto& spec = v.table_expands[ti];
            if (tbl_expanded[ti] || spec.table_sym_id >= v.sym_count || sym_rvas[spec.table_sym_id] == 0) continue;
            const uint32_t tbl = sym_rvas[spec.table_sym_id];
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
            tbl_expanded[ti] = 1u;
        }
        return any_prog;
    };

    auto run_graph_rounds = [&](int max_rounds) {
        for (int round = 0; round < max_rounds; ++round) {
            bool prog = false;
            if (v.table_expand_cnt > 0) {
                for (size_t i = 0; i < v.rip_rel_count; ++i) {
                    const auto& d = v.rip_rel_descs[i];
                    if (is_priority_table_sym(d.sym_id) && try_extract_rip_sym(d)) {
                        prog = true;
                    }
                }
                if (expand_tables()) prog = true;
            }

            for (size_t i = 0; i < v.call_graph_count; ++i) {
                const auto& d = v.call_graph_descs[i];
                if (d.child_fn >= fn_rvas.size() || d.parent_fn >= fn_rvas.size()) continue;
                if (fn_rvas[d.child_fn] != 0) continue;
                const uint32_t pr = fn_rvas[d.parent_fn];
                if (pr == 0) continue;
                uint32_t pb = 0, pe_end = 0;
                if (!pe.LookupFunction(pr, pb, pe_end)) continue;
                uint32_t hits[8] = {};
                const size_t n = sig_engine::ScanScopedAob(
                    pe, pb, pe_end, v.pat_blob + d.blob_off, v.mask_blob + d.blob_off, d.len, hits, 8);
                if (n <= 8u && n == d.exp_cnt && d.ord < n) {
                    const uint32_t cir = hits[d.ord] + d.delta;
                    const uint8_t* cp = pe.RvaToPtr(cir, 5);
                    uint32_t callee = 0;
                    const size_t avail = (cir < pe.size_of_image) ? static_cast<size_t>(pe.size_of_image - cir) : 0u;
                    if (cp && sig_x64::ExtractCallRel32Target(cp, avail < 15u ? avail : 15u, cir, callee) && pe.IsTextRva(callee)) {
                        fn_rvas[d.child_fn] = callee;
                        prog = true;
                    }
                }
            }
            if (!prog) break;
        }
    };

    run_graph_rounds(6);

    if (v.fallback_count > 0 && v.fallback_aobs) {
        sig_engine::MultiAobScanner lazy_entry;
        sig_engine::MultiAobScanner lazy_body;
        for (size_t i = 0; i < v.fallback_count; ++i) {
            const auto& d = v.fallback_aobs[i];
            if (d.fn_id >= fn_rvas.size() || fn_rvas[d.fn_id] != 0) continue;
            if (d.is_body) lazy_body.AddPattern(d.fn_id, v.pat_blob + d.blob_off, v.mask_blob + d.blob_off, d.len);
            else lazy_entry.AddPattern(d.fn_id, v.pat_blob + d.blob_off, v.mask_blob + d.blob_off, d.len);
        }
        const size_t n_lazy = lazy_entry.PatternCount() + lazy_body.PatternCount();
        if (n_lazy > 0) {
            st.lazy_fallback_used = static_cast<uint32_t>(n_lazy);
            if (lazy_entry.PatternCount() > 0) {
                std::vector<sig_engine::AobHitList> lhits;
                lazy_entry.ScanEntryPatterns(pe, lhits);
                for (const auto& h : lhits) {
                    if (h.hit_count == 1 && h.id < fn_rvas.size()) fn_rvas[h.id] = h.first_rva;
                }
            }
            if (lazy_body.PatternCount() > 0) {
                std::vector<sig_engine::AobHitList> lbhits;
                lazy_body.ScanBodyPatterns(pe, lbhits);
                for (const auto& h : lbhits) {
                    if (h.hit_count == 1 && h.id < fn_rvas.size()) fn_rvas[h.id] = h.first_rva;
                }
            }
            run_graph_rounds(3);
        }
    }

    for (size_t i = 0; i < v.fn_to_sym_count; ++i) {
        const auto& b = v.fn_to_sym_binds[i];
        if (b.sym_id < v.sym_count && b.fn_id < fn_rvas.size() &&
            sym_rvas[b.sym_id] == 0 && fn_rvas[b.fn_id] != 0) {
            sym_rvas[b.sym_id] = fn_rvas[b.fn_id];
            ++st.tier2_count;
        }
    }

    for (size_t i = 0; i < v.rip_rel_count; ++i) {
        try_extract_rip_sym(v.rip_rel_descs[i]);
    }
    expand_tables();

    for (size_t i = 0; i < v.vtbl_deref_count; ++i) {
        const auto& d = v.vtbl_deref_descs[i];
        if (d.sym_id < v.sym_count && d.vtbl_sym < v.sym_count &&
            sym_rvas[d.sym_id] == 0 && sym_rvas[d.vtbl_sym] != 0) {
            uint32_t fn = 0;
            if (pe.ReadPtrRva(sym_rvas[d.vtbl_sym] + d.off, fn) && pe.IsTextRva(fn)) {
                sym_rvas[d.sym_id] = fn;
                if (d.bind_fn != kNoId && d.bind_fn < fn_rvas.size() && fn_rvas[d.bind_fn] == 0) {
                    fn_rvas[d.bind_fn] = fn;
                }
                ++st.tier3_count;
            }
        }
    }

    for (size_t i = 0; i < v.mid_site_count; ++i) {
        const auto& d = v.mid_site_descs[i];
        if (d.sym_id >= v.sym_count || sym_rvas[d.sym_id] != 0 || d.parent_fn >= fn_rvas.size()) continue;
        const uint32_t pr = fn_rvas[d.parent_fn];
        if (pr == 0) continue;
        uint32_t pb = 0, pe_end = 0;
        if (!pe.LookupFunction(pr, pb, pe_end)) continue;
        uint32_t hit[2] = {};
        const size_t n = sig_engine::ScanScopedAob(
            pe, pb, pe_end, v.pat_blob + d.blob_off, v.mask_blob + d.blob_off, d.len, hit, 2);
        if (n == 1) {
            sym_rvas[d.sym_id] = hit[0];
            ++st.tier3_count;
        }
    }

    if (v.multi_rev_count > 0 || v.rev_rdata_count > 0 || v.rev_rdata_fn_cnt > 0) {
        std::vector<uint64_t> needles;
        needles.reserve(v.multi_rev_count + v.rev_rdata_count + v.rev_rdata_fn_cnt);
        for (size_t i = 0; i < v.multi_rev_count; ++i) {
            const uint16_t sid = v.multi_rev_rdata[i].ref_sym_id;
            const uint32_t fn = (sid < v.sym_count) ? sym_rvas[sid] : 0u;
            needles.push_back(fn ? (pe.ptr_base + fn) : 0ULL);
        }
        for (size_t i = 0; i < v.rev_rdata_count; ++i) {
            const uint16_t sid = v.rev_rdata_descs[i].ref_id;
            const uint32_t fn = (sid < v.sym_count) ? sym_rvas[sid] : 0u;
            needles.push_back(fn ? (pe.ptr_base + fn) : 0ULL);
        }
        for (size_t i = 0; i < v.rev_rdata_fn_cnt; ++i) {
            const uint16_t fid = v.rev_rdata_fn_descs[i].ref_id;
            const uint32_t fn = (fid < fn_rvas.size()) ? fn_rvas[fid] : 0u;
            needles.push_back(fn ? (pe.ptr_base + fn) : 0ULL);
        }

        std::vector<std::vector<uint32_t>> rdata_hits;
        sig_engine::ReversePtrScanner::BatchFindQwords(
            pe, pe.rdata, needles.data(), needles.size(), rdata_hits);

        size_t cursor = 0;
        for (size_t i = 0; i < v.multi_rev_count; ++i) {
            const auto& ms = v.multi_rev_rdata[i];
            if (rdata_hits[cursor].size() == ms.expected_n) {
                for (size_t k = 0; k < ms.expected_n; ++k) {
                    if (ms.dst_syms[k] < v.sym_count) {
                        sym_rvas[ms.dst_syms[k]] = rdata_hits[cursor][k];
                        ++st.tier3_count;
                    }
                }
            }
            ++cursor;
        }
        auto apply_rev_hits = [&](const RevPtrDesc* descs, size_t cnt) {
            for (size_t i = 0; i < cnt; ++i) {
                const auto& d = descs[i];
                if (d.sym_id < v.sym_count && sym_rvas[d.sym_id] == 0 && rdata_hits[cursor].size() == 1) {
                    sym_rvas[d.sym_id] = static_cast<uint32_t>(
                        static_cast<int64_t>(rdata_hits[cursor][0]) + d.delta);
                    ++st.tier3_count;
                }
                ++cursor;
            }
        };
        apply_rev_hits(v.rev_rdata_descs, v.rev_rdata_count);
        apply_rev_hits(v.rev_rdata_fn_descs, v.rev_rdata_fn_cnt);
    }

    for (size_t i = 0; i < v.vtbl_from_cnt; ++i) {
        const auto& d = v.vtbl_from_slot[i];
        if (d.sym_id < v.sym_count && d.ref_id < v.sym_count &&
            sym_rvas[d.sym_id] == 0 && sym_rvas[d.ref_id] != 0) {
            sym_rvas[d.sym_id] = static_cast<uint32_t>(
                static_cast<int64_t>(sym_rvas[d.ref_id]) + d.delta);
            ++st.tier3_count;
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
        for (size_t i = 0; i < v.rev_data_count; ++i) {
            const auto& d = v.rev_data_descs[i];
            if (d.sym_id < v.sym_count && sym_rvas[d.sym_id] == 0 && dhits[i].size() == 1) {
                const int64_t resolved = static_cast<int64_t>(dhits[i][0]) + static_cast<int64_t>(d.delta);
                if (resolved > 0 && resolved <= 0xFFFFFFFFLL) {
                    sym_rvas[d.sym_id] = static_cast<uint32_t>(resolved);
                    ++st.tier3_count;
                }
            }
        }
    }

    for (size_t i = 0; i < v.struct_off_count; ++i) {
        const auto& d = v.struct_off_descs[i];
        if (d.off_id >= v.off_count || d.parent_fn >= fn_rvas.size()) continue;
        const uint32_t pr = fn_rvas[d.parent_fn];
        if (pr == 0) continue;
        uint32_t pb = 0, pe_end = 0;
        if (!pe.LookupFunction(pr, pb, pe_end)) continue;
        uint32_t hit[2] = {};
        const size_t n = sig_engine::ScanScopedAob(
            pe, pb, pe_end, v.pat_blob + d.blob_off, v.mask_blob + d.blob_off, d.len, hit, 2);
        if (n == 1) {
            const uint32_t ir = hit[0] + d.delta;
            const uint8_t* ip = pe.RvaToPtr(ir, 1);
            uint32_t disp = 0;
            const size_t avail = static_cast<size_t>(pe.size_of_image - ir);
            if (ip && sig_x64::ExtractMemDisp(ip, avail < 15 ? avail : 15, disp) && disp < 0x10000u) {
                off_vals[d.off_id] = disp;
            }
        }
    }

    QueryPerformanceCounter(&t3b);
    st.t3_graph_ms = QpcMs(t3a, t3b, freq);
}

}
