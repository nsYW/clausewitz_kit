#include "ctfi.h"
#include "x64_len_dec.h"
#include <algorithm>
#include <cstring>

namespace ckit::ctfi {

namespace {

inline bool IsValidTokenEntry(const uint8_t* ptr, size_t max_name_len, uint32_t max_token_id,
                              uint32_t& out_id, size_t& out_nlen) {
    uint32_t id = 0;
    std::memcpy(&id, ptr, 4);
    if (id == 0 || id >= max_token_id) return false;
    size_t n = 0;
    while (n < max_name_len && ptr[4 + n] != 0) {
        const uint8_t c = ptr[4 + n];
        if (c < 32 || c >= 127) return false;
        ++n;
    }
    if (n == 0 || n == max_name_len) return false;
    out_id = id;
    out_nlen = n;
    return true;
}

inline uint32_t ReadU32Raw(const uint8_t* p) {
    uint32_t v = 0;
    std::memcpy(&v, p, 4);
    return v;
}

inline uint8_t ParseOpcodePrefix(const uint8_t* p, uint8_t opcode_off, uint8_t& out_rex) {
    out_rex = 0;
    size_t pos = 0;
    while (pos < opcode_off) {
        const uint8_t b = p[pos];
        if (b == 0x66 || b == 0x67 || b == 0xF0 || b == 0xF2 || b == 0xF3 ||
            b == 0x26 || b == 0x2E || b == 0x36 || b == 0x3E || b == 0x64 || b == 0x65) {
            ++pos;
        } else {
            break;
        }
    }
    if (pos < opcode_off && (p[pos] & 0xF0) == 0x40) {
        out_rex = p[pos++];
    }
    if (pos == opcode_off) return 0;
    if (out_rex == 0 && (p[pos] == 0xC4 || p[pos] == 0xC5 || p[pos] == 0x62)) return 2;
    if (p[pos] == 0x0F) return (pos + 1u == opcode_off) ? 1 : 2;
    return 2;
}

inline bool IsVtableCandidate(const sig_engine::PeView& pe, uint32_t rva) {
    if (!pe.IsRdataRva(rva, 8)) return false;
    uint32_t fn0 = 0;
    return pe.ReadPtrRva(rva, fn0) && pe.IsTextRva(fn0, 1);
}

inline size_t AvailTextBytes(const sig_engine::PeView& pe, uint32_t rva) noexcept {
    if (pe.text.ContainsRva(rva, 1u)) {
        return static_cast<size_t>((pe.text.va + pe.text.SpanSize()) - rva);
    }
    return 0u;
}

uint32_t ExtractVtblFromBlock(const sig_engine::PeView& pe, uint32_t start_rva, int depth) {
    if (depth > 2 || !pe.IsTextRva(start_rva, 1)) return 0;

    uint32_t calls[16] = {};
    size_t call_cnt = 0;
    uint32_t pc = start_rva;
    const uint32_t limit = start_rva + 220u;

    for (int step = 0; step < 45 && pc < limit; ++step) {
        const uint8_t* p = pe.RvaToPtr(pc, 1);
        if (!p) break;
        const size_t avail = std::min<size_t>(15u, AvailTextBytes(pe, pc));
        if (avail == 0u) break;
        const sig_x64::InsnInfo ins = sig_x64::DecodeInsn(p, avail);
        if (ins.len == 0) break;

        uint8_t dummy_rex = 0;
        const uint8_t map = ParseOpcodePrefix(p, ins.opcode_off, dummy_rex);
        const uint8_t op = p[ins.opcode_off];

        if (map == 0) {
            if (op == 0xC3 || op == 0xC2 || op == 0xCC || op == 0xE9 || op == 0xEB) break;
            if (op == 0xFF && ins.modrm_off != 0) {
                const uint8_t reg = (p[ins.modrm_off] >> 3) & 7;
                if (reg == 4 || reg == 5) break;
            }
            if (op == 0x8D) {
                uint32_t tgt = 0;
                if (sig_x64::ExtractRipRelTarget(p, avail, pc, tgt) &&
                    tgt < pe.size_of_image && IsVtableCandidate(pe, tgt)) {
                    return tgt;
                }
            } else if (ins.is_direct_call_rel32) {
                uint32_t ct = 0;
                if (sig_x64::ExtractCallRel32Target(p, avail, pc, ct) &&
                    ct < pe.size_of_image && pe.IsTextRva(ct) && call_cnt < 16) {
                    calls[call_cnt++] = ct;
                }
            }
        }
        pc += ins.len;
    }

    for (size_t i = 0; i < call_cnt; ++i) {
        const uint32_t v = ExtractVtblFromBlock(pe, calls[i], depth + 1);
        if (v != 0) return v;
    }
    return 0;
}

struct ExecState {
    uint64_t regs[16] = {};
    bool zf = false;
    bool sf = false;
    bool of = false;
    bool cf = false;

    uint64_t GetReg(uint8_t idx, bool is64) const {
        return is64 ? regs[idx & 15] : (regs[idx & 15] & 0xFFFFFFFFULL);
    }
    void SetReg(uint8_t idx, uint64_t val, bool is64) {
        regs[idx & 15] = is64 ? val : (val & 0xFFFFFFFFULL);
    }

    uint64_t DoSub(uint64_t a, uint64_t b, bool is64, bool update_cf = true) {
        if (is64) {
            const uint64_t res = a - b;
            zf = (res == 0);
            sf = (res >> 63) != 0;
            if (update_cf) cf = (a < b);
            of = (((a ^ b) & (a ^ res)) >> 63) != 0;
            return res;
        } else {
            const uint32_t a32 = static_cast<uint32_t>(a);
            const uint32_t b32 = static_cast<uint32_t>(b);
            const uint32_t res = a32 - b32;
            zf = (res == 0);
            sf = (res >> 31) != 0;
            if (update_cf) cf = (a32 < b32);
            of = (((a32 ^ b32) & (a32 ^ res)) >> 31) != 0;
            return res;
        }
    }

    uint64_t DoAdd(uint64_t a, uint64_t b, bool is64) {
        if (is64) {
            const uint64_t res = a + b;
            zf = (res == 0);
            sf = (res >> 63) != 0;
            cf = (res < a);
            of = ((~(a ^ b) & (a ^ res)) >> 63) != 0;
            return res;
        } else {
            const uint32_t a32 = static_cast<uint32_t>(a);
            const uint32_t b32 = static_cast<uint32_t>(b);
            const uint32_t res = a32 + b32;
            zf = (res == 0);
            sf = (res >> 31) != 0;
            cf = (res < a32);
            of = ((~(a32 ^ b32) & (a32 ^ res)) >> 31) != 0;
            return res;
        }
    }

    bool EvalCond(uint8_t cc) const {
        switch (cc & 0x0F) {
            case 0x0: return of;
            case 0x1: return !of;
            case 0x2: return cf;
            case 0x3: return !cf;
            case 0x4: return zf;
            case 0x5: return !zf;
            case 0x6: return cf || zf;
            case 0x7: return !cf && !zf;
            case 0x8: return sf;
            case 0x9: return !sf;
            case 0xC: return sf != of;
            case 0xD: return sf == of;
            case 0xE: return zf || (sf != of);
            case 0xF: return !zf && (sf == of);
            default:  return false;
        }
    }
};

bool ComputeMemEa(const ExecState& st,
                  const uint8_t* insn,
                  const sig_x64::InsnInfo& info,
                  uint8_t rex,
                  uint64_t& out_ea) {
    if (info.modrm_off == 0) return false;
    const uint8_t modrm = insn[info.modrm_off];
    const uint8_t mod = (modrm >> 6) & 3;
    const uint8_t rm  = modrm & 7;
    if (mod == 3 || info.has_rip_rel) return false;

    const bool rex_b = (rex & 0x01) != 0;
    const bool rex_x = (rex & 0x02) != 0;

    int64_t ea = (info.disp_size > 0) ? static_cast<int64_t>(info.disp32) : 0;
    if (rm == 4) {
        const uint8_t sib = insn[info.modrm_off + 1];
        const uint8_t scale = static_cast<uint8_t>(1u << ((sib >> 6) & 3));
        const uint8_t idx_raw = (sib >> 3) & 7;
        const uint8_t base_raw = sib & 7;
        if (!(mod == 0 && base_raw == 5)) {
            ea += static_cast<int64_t>(st.regs[base_raw | (rex_b ? 8 : 0)]);
        }
        const uint8_t idx_reg = static_cast<uint8_t>(idx_raw | (rex_x ? 8 : 0));
        if (idx_reg != 4) {
            ea += static_cast<int64_t>(st.regs[idx_reg]) * scale;
        }
    } else {
        ea += static_cast<int64_t>(st.regs[rm | (rex_b ? 8 : 0)]);
    }
    out_ea = static_cast<uint64_t>(ea);
    return true;
}

bool ReadCodeOrRdata(const sig_engine::PeView& pe, uint64_t va, size_t width, uint64_t& out_val) {
    if (va < pe.ptr_base) return false;
    const uint64_t rel = va - pe.ptr_base;
    if (rel > pe.size_of_image || width > pe.size_of_image - rel) return false;
    const uint32_t rva = static_cast<uint32_t>(rel);
    if (!pe.IsTextRva(rva, width) && !pe.IsRdataRva(rva, width)) return false;
    const uint8_t* p = pe.RvaToPtr(rva, width);
    if (!p) return false;
    if (width == 1) out_val = p[0];
    else if (width == 2) { uint16_t v = 0; std::memcpy(&v, p, 2); out_val = v; }
    else if (width == 4) { uint32_t v = 0; std::memcpy(&v, p, 4); out_val = v; }
    else if (width == 8) { uint64_t v = 0; std::memcpy(&v, p, 8); out_val = v; }
    else return false;
    return true;
}

}

bool StaticTokenTable::Lookup(const char* keyword, uint8_t occurrence, uint32_t& out_token_id) const {
    if (!keyword) return false;
    auto it = name_to_ids.find(keyword);
    if (it == name_to_ids.end() || occurrence >= it->second.size()) return false;
    out_token_id = it->second[occurrence];
    return true;
}

namespace {

bool DiscoverStaticTokenTableInSection(const sig_engine::PeSection& sec,
                                       StaticTokenTable& out,
                                       const TokenDiscoveryConfig& cfg) {
    if (!sec.ptr || !cfg.anchor_keyword || !cfg.anchor_keyword[0]) return false;

    const uint8_t* d_ptr = sec.ptr;
    const uint32_t d_len = sec.SpanSize();
    const char* anchor = cfg.anchor_keyword;
    const size_t anchor_len = std::strlen(anchor) + 1u;

    if (anchor_len > d_len || d_len - anchor_len < 16u) return false;

    uint32_t anchor_off = 0;
    uint32_t stride = 0;
    const uint8_t* cur = d_ptr + 4;
    const uint8_t* end = d_ptr + (d_len - anchor_len);
    while (cur < end) {
        const auto* hit = static_cast<const uint8_t*>(
            std::memchr(cur, static_cast<unsigned char>(anchor[0]), static_cast<size_t>(end - cur)));
        if (!hit) break;
        if (std::memcmp(hit, anchor, anchor_len) == 0) {
            uint32_t anchor_id = 0;
            std::memcpy(&anchor_id, hit - 4, 4);
            if (anchor_id > 0 && anchor_id < cfg.max_token_id) {
                const uint32_t cand_off = static_cast<uint32_t>((hit - 4) - d_ptr);
                const uint32_t next_id = anchor_id + 1u;
                const uint32_t max_off = d_len - 4u;
                const uint32_t search_lim = (cand_off <= max_off && cfg.max_stride < max_off - cand_off)
                    ? (cand_off + cfg.max_stride)
                    : max_off;
                uint32_t cand_stride = 0;
                for (uint32_t pos = cand_off + 8u; pos <= search_lim; pos += 4u) {
                    uint32_t v = 0;
                    std::memcpy(&v, d_ptr + pos, 4);
                    if (v == next_id) {
                        uint32_t dummy_id = 0;
                        size_t dummy_len = 0;
                        const size_t max_nlen = std::min<size_t>(64u, static_cast<size_t>(max_off - pos));
                        if (IsValidTokenEntry(d_ptr + pos, max_nlen, cfg.max_token_id, dummy_id, dummy_len)) {
                            cand_stride = pos - cand_off;
                            break;
                        }
                    }
                    if (pos > search_lim - 4u) break;
                }
                if (cand_stride >= cfg.min_stride && cand_stride <= cfg.max_stride) {
                    anchor_off = cand_off;
                    stride = cand_stride;
                    break;
                }
            }
        }
        cur = hit + 1;
    }
    if (stride < cfg.min_stride || stride > cfg.max_stride) return false;

    uint32_t start_off = anchor_off;
    while (start_off >= stride) {
        uint32_t pid = 0;
        size_t plen = 0;
        if (IsValidTokenEntry(d_ptr + start_off - stride, stride - 4u, cfg.max_token_id, pid, plen)) {
            start_off -= stride;
        } else {
            break;
        }
    }

    uint32_t end_off = anchor_off;
    while (end_off <= d_len && stride <= d_len - end_off) {
        uint32_t cid = 0;
        size_t clen = 0;
        if (IsValidTokenEntry(d_ptr + end_off, stride - 4u, cfg.max_token_id, cid, clen)) {
            end_off += stride;
        } else {
            break;
        }
    }

    const size_t entry_count = (end_off - start_off) / stride;
    if (entry_count < cfg.min_entries) return false;

    out = StaticTokenTable{};
    out.table_rva = sec.va + start_off;
    out.stride = stride;
    out.entry_count = entry_count;
    out.name_to_ids.reserve(out.entry_count);

    for (uint32_t off = start_off; off < end_off; off += stride) {
        uint32_t tv = 0;
        size_t nlen = 0;
        if (IsValidTokenEntry(d_ptr + off, stride - 4u, cfg.max_token_id, tv, nlen)) {
            std::string nm(reinterpret_cast<const char*>(d_ptr + off + 4), nlen);
            out.name_to_ids[std::move(nm)].push_back(tv);
        }
    }
    return out.entry_count >= cfg.min_entries;
}

} // namespace

bool DiscoverStaticTokenTable(const sig_engine::PeView& pe,
                              StaticTokenTable& out,
                              const TokenDiscoveryConfig& cfg) {
    out = StaticTokenTable{};
    if (!pe.valid || !cfg.anchor_keyword || !cfg.anchor_keyword[0]) return false;

    if (pe.data.ptr && DiscoverStaticTokenTableInSection(pe.data, out, cfg)) {
        return true;
    }
    if (cfg.scan_rdata && pe.rdata.ptr && DiscoverStaticTokenTableInSection(pe.rdata, out, cfg)) {
        return true;
    }
    return false;
}

uint32_t EvalFactoryForToken(const sig_engine::PeView& pe,
                             uint32_t factory_fn_rva,
                             uint8_t token_reg_idx,
                             uint32_t token_id) {
    if (!pe.valid || !pe.IsTextRva(factory_fn_rva, 1)) return 0;

    ExecState st{};
    st.SetReg(token_reg_idx, token_id, false);

    uint32_t pc = factory_fn_rva;
    for (int step = 0; step < 120; ++step) {
        if (!pe.IsTextRva(pc, 1)) return 0;
        const uint8_t* p = pe.RvaToPtr(pc, 1);
        if (!p) return 0;
        const size_t avail = AvailTextBytes(pe, pc);
        if (avail == 0u) return 0;
        const sig_x64::InsnInfo info = sig_x64::DecodeInsn(p, avail < 15u ? avail : 15u);
        if (info.len == 0) return 0;

        const uint32_t npc = pc + info.len;
        if (info.is_endbr64) {
            pc = npc;
            continue;
        }

        uint8_t rex = 0;
        const uint8_t map = ParseOpcodePrefix(p, info.opcode_off, rex);
        const bool rex_w = (rex & 0x08) != 0;
        const bool rex_r = (rex & 0x04) != 0;
        const bool rex_b = (rex & 0x01) != 0;
        const uint8_t op = p[info.opcode_off];

        if (map >= 2) {
            return ExtractVtblFromBlock(pe, pc, 0);
        }

        if (map == 1) {
            if (op == 0x1F) { pc = npc; continue; }
            if (op == 0x1E && info.len == 4u && p[0] == 0xF3u && p[1] == 0x0Fu &&
                (p[3] == 0xFAu || p[3] == 0xFBu)) {
                pc = npc;
                continue;
            }
            if (op >= 0x40 && op <= 0x4F) {
                const uint8_t modrm = p[info.modrm_off];
                const uint8_t mod = (modrm >> 6) & 3;
                const uint8_t reg = static_cast<uint8_t>(((modrm >> 3) & 7) | (rex_r ? 8 : 0));
                const uint8_t rm  = static_cast<uint8_t>((modrm & 7) | (rex_b ? 8 : 0));
                if (st.EvalCond(op)) {
                    if (mod == 3) {
                        st.SetReg(reg, st.GetReg(rm, rex_w), rex_w);
                    } else {
                        uint64_t ea = 0, val = 0;
                        if (ComputeMemEa(st, p, info, rex, ea) &&
                            ReadCodeOrRdata(pe, ea, rex_w ? 8u : 4u, val)) {
                            st.SetReg(reg, val, rex_w);
                        }
                    }
                } else if (!rex_w) {
                    st.SetReg(reg, st.GetReg(reg, false), false);
                }
                pc = npc;
                continue;
            }
            if (op >= 0x80 && op <= 0x8F) {
                pc = st.EvalCond(op) ? static_cast<uint32_t>(static_cast<int64_t>(npc) + info.rel32) : npc;
                continue;
            }
            if (op == 0xB6 || op == 0xB7) {
                const uint8_t modrm = p[info.modrm_off];
                const uint8_t mod = (modrm >> 6) & 3;
                const uint8_t reg = static_cast<uint8_t>(((modrm >> 3) & 7) | (rex_r ? 8 : 0));
                const uint8_t rm  = static_cast<uint8_t>((modrm & 7) | (rex_b ? 8 : 0));
                const size_t w = (op == 0xB6) ? 1u : 2u;
                if (mod == 3) {
                    const uint64_t mask = (w == 1u) ? 0xFFULL : 0xFFFFULL;
                    st.SetReg(reg, st.regs[rm] & mask, rex_w);
                } else {
                    uint64_t ea = 0, val = 0;
                    if (ComputeMemEa(st, p, info, rex, ea) && ReadCodeOrRdata(pe, ea, w, val)) {
                        st.SetReg(reg, val, rex_w);
                    }
                }
                pc = npc;
                continue;
            }
            if (op == 0xBE || op == 0xBF) {
                const uint8_t modrm = p[info.modrm_off];
                const uint8_t mod = (modrm >> 6) & 3;
                const uint8_t reg = static_cast<uint8_t>(((modrm >> 3) & 7) | (rex_r ? 8 : 0));
                const uint8_t rm  = static_cast<uint8_t>((modrm & 7) | (rex_b ? 8 : 0));
                const size_t w = (op == 0xBE) ? 1u : 2u;
                uint64_t raw = 0;
                bool ok = false;
                if (mod == 3) {
                    raw = st.regs[rm];
                    ok = true;
                } else {
                    uint64_t ea = 0;
                    if (ComputeMemEa(st, p, info, rex, ea) && ReadCodeOrRdata(pe, ea, w, raw)) {
                        ok = true;
                    }
                }
                if (ok) {
                    const int64_t sext = (w == 1u)
                        ? static_cast<int64_t>(static_cast<int8_t>(raw & 0xFFu))
                        : static_cast<int64_t>(static_cast<int16_t>(raw & 0xFFFFu));
                    st.SetReg(reg, static_cast<uint64_t>(sext), rex_w);
                }
                pc = npc;
                continue;
            }
            return ExtractVtblFromBlock(pe, pc, 0);
        }

        if ((op >= 0x50 && op <= 0x5F) || op == 0x90) {
            pc = npc;
            continue;
        }
        if (op == 0xC3 || op == 0xC2 || op == 0xCC) {
            return 0;
        }
        if (op == 0xE8) {
            return ExtractVtblFromBlock(pe, pc, 0);
        }
        if (op == 0xEB) {
            const int8_t rel8 = static_cast<int8_t>(p[info.imm_off]);
            pc = static_cast<uint32_t>(static_cast<int64_t>(npc) + rel8);
            continue;
        }
        if (op == 0xE9) {
            pc = static_cast<uint32_t>(static_cast<int64_t>(npc) + info.rel32);
            continue;
        }
        if (op >= 0x70 && op <= 0x7F) {
            const int8_t rel8 = static_cast<int8_t>(p[info.imm_off]);
            pc = st.EvalCond(op) ? static_cast<uint32_t>(static_cast<int64_t>(npc) + rel8) : npc;
            continue;
        }
        if (op == 0x98 && rex_w) {
            const int32_t eax = static_cast<int32_t>(st.regs[0] & 0xFFFFFFFFULL);
            st.regs[0] = static_cast<uint64_t>(static_cast<int64_t>(eax));
            pc = npc;
            continue;
        }
        if (op == 0x8D) {
            const uint8_t modrm = p[info.modrm_off];
            const uint8_t dst = static_cast<uint8_t>(((modrm >> 3) & 7) | (rex_r ? 8 : 0));
            if (info.has_rip_rel && info.disp_size == 4) {
                const int64_t tgt_rva = static_cast<int64_t>(npc) + info.disp32;
                if (tgt_rva >= 0 && tgt_rva < pe.size_of_image) {
                    const uint32_t rva32 = static_cast<uint32_t>(tgt_rva);
                    if (IsVtableCandidate(pe, rva32)) return rva32;
                    st.SetReg(dst, pe.ptr_base + rva32, rex_w);
                }
            } else if (info.base_reg == 4 || (info.base_reg == 5 && st.regs[5] == 0)) {
                if (dst == 1 && info.base_reg == 5) return ExtractVtblFromBlock(pe, pc, 0);
            } else {
                uint64_t ea = 0;
                if (ComputeMemEa(st, p, info, rex, ea)) {
                    st.SetReg(dst, ea, rex_w);
                }
            }
            pc = npc;
            continue;
        }
        if (op == 0x89) {
            const uint8_t modrm = p[info.modrm_off];
            if ((modrm >> 6) == 3) {
                const uint8_t src = static_cast<uint8_t>(((modrm >> 3) & 7) | (rex_r ? 8 : 0));
                const uint8_t dst = static_cast<uint8_t>((modrm & 7) | (rex_b ? 8 : 0));
                st.SetReg(dst, st.GetReg(src, rex_w), rex_w);
            }
            pc = npc;
            continue;
        }
        if (op == 0x8B) {
            const uint8_t modrm = p[info.modrm_off];
            const uint8_t mod = (modrm >> 6) & 3;
            const uint8_t dst = static_cast<uint8_t>(((modrm >> 3) & 7) | (rex_r ? 8 : 0));
            const uint8_t rm  = static_cast<uint8_t>((modrm & 7) | (rex_b ? 8 : 0));
            if (mod == 3) {
                st.SetReg(dst, st.GetReg(rm, rex_w), rex_w);
            } else if (!info.has_rip_rel) {
                uint64_t ea = 0, val = 0;
                if (ComputeMemEa(st, p, info, rex, ea) &&
                    ReadCodeOrRdata(pe, ea, rex_w ? 8u : 4u, val)) {
                    st.SetReg(dst, val, rex_w);
                }
            }
            pc = npc;
            continue;
        }
        if (op >= 0xB8 && op <= 0xBF) {
            const uint8_t dst = static_cast<uint8_t>((op - 0xB8) | (rex_b ? 8 : 0));
            uint64_t imm = 0;
            if (info.imm_size == 4) imm = ReadU32Raw(p + info.imm_off);
            else if (info.imm_size == 8) std::memcpy(&imm, p + info.imm_off, 8);
            else if (info.imm_size == 2) { uint16_t v = 0; std::memcpy(&v, p + info.imm_off, 2); imm = v; }
            if (!rex_w && dst == 1 && imm > 0) return ExtractVtblFromBlock(pe, pc, 0);
            st.SetReg(dst, imm, rex_w);
            pc = npc;
            continue;
        }
        if (op == 0xC7) {
            const uint8_t modrm = p[info.modrm_off];
            if ((modrm >> 6) == 3 && ((modrm >> 3) & 7) == 0 && info.imm_size == 4) {
                const uint8_t dst = static_cast<uint8_t>((modrm & 7) | (rex_b ? 8 : 0));
                const int32_t imm = sig_x64::ReadS32(p + info.imm_off);
                if (!rex_w && dst == 1 && imm > 0) return ExtractVtblFromBlock(pe, pc, 0);
                st.SetReg(dst, rex_w ? static_cast<uint64_t>(static_cast<int64_t>(imm))
                                     : static_cast<uint32_t>(imm), rex_w);
            }
            pc = npc;
            continue;
        }
        if (op == 0x63) {
            const uint8_t modrm = p[info.modrm_off];
            const uint8_t mod = (modrm >> 6) & 3;
            const uint8_t dst = static_cast<uint8_t>(((modrm >> 3) & 7) | (rex_r ? 8 : 0));
            const uint8_t rm  = static_cast<uint8_t>((modrm & 7) | (rex_b ? 8 : 0));
            if (mod == 3) {
                const int32_t v = static_cast<int32_t>(st.regs[rm] & 0xFFFFFFFFULL);
                st.regs[dst] = static_cast<uint64_t>(static_cast<int64_t>(v));
            } else {
                uint64_t ea = 0, val = 0;
                if (ComputeMemEa(st, p, info, rex, ea) && ReadCodeOrRdata(pe, ea, 4u, val)) {
                    const int32_t v = static_cast<int32_t>(val & 0xFFFFFFFFULL);
                    st.regs[dst] = static_cast<uint64_t>(static_cast<int64_t>(v));
                }
            }
            pc = npc;
            continue;
        }
        if (op == 0x31 || op == 0x33) {
            const uint8_t modrm = p[info.modrm_off];
            if ((modrm >> 6) == 3) {
                const uint8_t r1 = static_cast<uint8_t>(((modrm >> 3) & 7) | (rex_r ? 8 : 0));
                const uint8_t r2 = static_cast<uint8_t>((modrm & 7) | (rex_b ? 8 : 0));
                if (r1 == r2) {
                    st.SetReg(r1, 0, rex_w);
                    st.zf = true; st.sf = false; st.cf = false; st.of = false;
                }
            }
            pc = npc;
            continue;
        }
        if (op == 0x85) {
            const uint8_t modrm = p[info.modrm_off];
            if ((modrm >> 6) == 3) {
                const uint8_t r1 = static_cast<uint8_t>(((modrm >> 3) & 7) | (rex_r ? 8 : 0));
                const uint8_t r2 = static_cast<uint8_t>((modrm & 7) | (rex_b ? 8 : 0));
                const uint64_t res = st.GetReg(r1, rex_w) & st.GetReg(r2, rex_w);
                st.zf = (res == 0);
                st.sf = rex_w ? ((res >> 63) != 0) : ((res >> 31) != 0);
                st.cf = false;
                st.of = false;
            }
            pc = npc;
            continue;
        }
        if ((op == 0x05 || op == 0x25 || op == 0x2D || op == 0x3D) && info.imm_size == 4) {
            const int64_t imm = static_cast<int64_t>(sig_x64::ReadS32(p + info.imm_off));
            const uint64_t lhs = st.GetReg(0, rex_w);
            if (op == 0x05) st.SetReg(0, st.DoAdd(lhs, static_cast<uint64_t>(imm), rex_w), rex_w);
            else if (op == 0x25) {
                const uint64_t res = rex_w ? (lhs & static_cast<uint64_t>(imm))
                                           : ((lhs & static_cast<uint64_t>(imm)) & 0xFFFFFFFFULL);
                st.SetReg(0, res, rex_w);
                st.zf = (res == 0ULL);
                st.sf = rex_w ? ((res >> 63) != 0) : ((res >> 31) != 0);
                st.cf = false;
                st.of = false;
            }
            else if (op == 0x2D) st.SetReg(0, st.DoSub(lhs, static_cast<uint64_t>(imm), rex_w), rex_w);
            else st.DoSub(lhs, static_cast<uint64_t>(imm), rex_w);
            pc = npc;
            continue;
        }
        if (op == 0xC1 && info.imm_size == 1) {
            const uint8_t modrm = p[info.modrm_off];
            if ((modrm >> 6) == 3) {
                const uint8_t subop = (modrm >> 3) & 7;
                const uint8_t dst = static_cast<uint8_t>((modrm & 7) | (rex_b ? 8 : 0));
                const uint8_t cnt = static_cast<uint8_t>(p[info.imm_off] & (rex_w ? 63u : 31u));
                if (cnt > 0u) {
                    const uint64_t v = st.GetReg(dst, rex_w);
                    uint64_t res = v;
                    bool handled = true;
                    if (subop == 4u) {
                        res = rex_w ? (v << cnt) : (static_cast<uint32_t>(v) << cnt);
                        st.cf = rex_w ? (((v >> (64u - cnt)) & 1u) != 0u)
                                      : (((static_cast<uint32_t>(v) >> (32u - cnt)) & 1u) != 0u);
                    } else if (subop == 5u) {
                        res = rex_w ? (v >> cnt) : (static_cast<uint32_t>(v) >> cnt);
                        st.cf = ((v >> (cnt - 1u)) & 1u) != 0u;
                    } else if (subop == 7u) {
                        res = rex_w
                            ? static_cast<uint64_t>(static_cast<int64_t>(v) >> cnt)
                            : static_cast<uint32_t>(static_cast<int32_t>(static_cast<uint32_t>(v)) >> cnt);
                        st.cf = ((v >> (cnt - 1u)) & 1u) != 0u;
                    } else {
                        handled = false;
                    }
                    if (handled) {
                        st.SetReg(dst, res, rex_w);
                        st.zf = (rex_w ? res : (res & 0xFFFFFFFFULL)) == 0ULL;
                        st.sf = rex_w ? ((res >> 63) != 0) : (((res >> 31) & 1u) != 0);
                        st.of = false;
                    }
                }
            }
            pc = npc;
            continue;
        }
        if (op == 0x01 || op == 0x03) {
            const uint8_t modrm = p[info.modrm_off];
            if ((modrm >> 6) == 3) {
                const uint8_t reg = static_cast<uint8_t>(((modrm >> 3) & 7) | (rex_r ? 8 : 0));
                const uint8_t rm  = static_cast<uint8_t>((modrm & 7) | (rex_b ? 8 : 0));
                const uint8_t dst = (op == 0x01) ? rm : reg;
                const uint8_t src = (op == 0x01) ? reg : rm;
                if (dst != 4) {
                    const uint64_t r = st.DoAdd(st.GetReg(dst, rex_w), st.GetReg(src, rex_w), rex_w);
                    st.SetReg(dst, r, rex_w);
                }
            }
            pc = npc;
            continue;
        }
        if (op == 0x29 || op == 0x2B || op == 0x39 || op == 0x3B) {
            const uint8_t modrm = p[info.modrm_off];
            if ((modrm >> 6) == 3) {
                const uint8_t reg = static_cast<uint8_t>(((modrm >> 3) & 7) | (rex_r ? 8 : 0));
                const uint8_t rm  = static_cast<uint8_t>((modrm & 7) | (rex_b ? 8 : 0));
                const uint8_t lhs_r = (op == 0x29 || op == 0x39) ? rm : reg;
                const uint8_t rhs_r = (op == 0x29 || op == 0x39) ? reg : rm;
                const uint64_t r = st.DoSub(st.GetReg(lhs_r, rex_w), st.GetReg(rhs_r, rex_w), rex_w);
                if ((op == 0x29 || op == 0x2B) && lhs_r != 4) st.SetReg(lhs_r, r, rex_w);
            }
            pc = npc;
            continue;
        }
        if ((op == 0x81 && info.imm_size == 4) || (op == 0x83 && info.imm_size == 1)) {
            const uint8_t modrm = p[info.modrm_off];
            if ((modrm >> 6) == 3) {
                const uint8_t subop = (modrm >> 3) & 7;
                const uint8_t dst = static_cast<uint8_t>((modrm & 7) | (rex_b ? 8 : 0));
                const int64_t imm = (op == 0x83)
                                        ? static_cast<int64_t>(static_cast<int8_t>(p[info.imm_off]))
                                        : static_cast<int64_t>(sig_x64::ReadS32(p + info.imm_off));
                if (subop == 0 && dst != 4) {
                    st.SetReg(dst, st.DoAdd(st.GetReg(dst, rex_w), static_cast<uint64_t>(imm), rex_w), rex_w);
                } else if (subop == 4 && dst != 4) {
                    const uint64_t res = rex_w
                        ? (st.GetReg(dst, true) & static_cast<uint64_t>(imm))
                        : ((st.GetReg(dst, false) & static_cast<uint64_t>(imm)) & 0xFFFFFFFFULL);
                    st.SetReg(dst, res, rex_w);
                    st.zf = (res == 0ULL);
                    st.sf = rex_w ? ((res >> 63) != 0) : ((res >> 31) != 0);
                    st.cf = false;
                    st.of = false;
                } else if (subop == 5 && dst != 4) {
                    st.SetReg(dst, st.DoSub(st.GetReg(dst, rex_w), static_cast<uint64_t>(imm), rex_w), rex_w);
                } else if (subop == 7) {
                    st.DoSub(st.GetReg(dst, rex_w), static_cast<uint64_t>(imm), rex_w);
                }
            }
            pc = npc;
            continue;
        }
        if (op == 0xFF) {
            const uint8_t modrm = p[info.modrm_off];
            const uint8_t mod = (modrm >> 6) & 3;
            const uint8_t subop = (modrm >> 3) & 7;
            const uint8_t rm = static_cast<uint8_t>((modrm & 7) | (rex_b ? 8 : 0));
            if (subop == 6) { pc = npc; continue; }
            if (subop == 1 && mod == 3) {
                st.SetReg(rm, st.DoSub(st.GetReg(rm, rex_w), 1, rex_w, false), rex_w);
                pc = npc;
                continue;
            }
            if (subop == 4) {
                uint64_t tgt_va = 0;
                if (mod == 3) {
                    tgt_va = st.regs[rm];
                } else if (info.has_rip_rel && info.disp_size == 4) {
                    const int64_t slot_rva = static_cast<int64_t>(npc) + info.disp32;
                    if (slot_rva < 0 || static_cast<uint64_t>(slot_rva) + 8u > pe.size_of_image) return 0;
                    if (!ReadCodeOrRdata(pe, pe.ptr_base + static_cast<uint64_t>(slot_rva), 8u, tgt_va)) return 0;
                } else {
                    uint64_t ea = 0;
                    if (!ComputeMemEa(st, p, info, rex, ea) || !ReadCodeOrRdata(pe, ea, 8u, tgt_va)) return 0;
                }
                if (tgt_va < pe.ptr_base || tgt_va - pe.ptr_base >= pe.size_of_image) return 0;
                pc = static_cast<uint32_t>(tgt_va - pe.ptr_base);
                continue;
            }
            if (subop == 2) return ExtractVtblFromBlock(pe, pc, 0);
            return 0;
        }

        return ExtractVtblFromBlock(pe, pc, 0);
    }
    return 0;
}

}
