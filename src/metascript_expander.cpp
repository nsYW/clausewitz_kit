#include "metascript_expander.h"
#include "umbra_map.h"
#include <cstring>
#include <string_view>

namespace ckit::meta {

namespace {

struct PrehashedMetaArg {
    uint64_t    hash;
    const char* name_ptr;
    size_t      name_len;
    const char* val_ptr;
    size_t      val_cstr_len;
};

}

bool ExpandMetaConditionals(const MetaCondEntry* entries,
                            int32_t count,
                            const eng::abi::MsvcString* src_str,
                            const MetaArgPair* args,
                            int32_t arg_cnt,
                            std::string& out_buf) {
    if (!entries || count <= 0 || !src_str || arg_cnt < 0) return false;
    if (arg_cnt > 0 && !args) return false;

    const char* src = src_str->c_str();
    const size_t src_len = src_str->size;
    if (std::memchr(src, 0, src_len) != nullptr) return false;

    int32_t prev_end = 0;
    size_t est_len = src_len;
    for (int32_t i = 0; i < count; ++i) {
        const int32_t s = entries[i].start;
        const int32_t e = entries[i].end;
        if (s < prev_end || e < s || static_cast<size_t>(e) > src_len) return false;
        prev_end = e;
        est_len += entries[i].replacement.size;
    }

    PrehashedMetaArg pargs[64];
    const bool use_prehash = (arg_cnt > 0 && arg_cnt <= 64);
    if (use_prehash) {
        for (int32_t j = 0; j < arg_cnt; ++j) {
            const char* np = args[j].name.c_str();
            const size_t nl = args[j].name.size;
            pargs[j].name_ptr = np;
            pargs[j].name_len = nl;
            pargs[j].hash     = eng::algo::HashStringView64(std::string_view(np, nl));
        }
    }

    out_buf.clear();
    if (out_buf.capacity() < est_len) out_buf.reserve(est_len);

    size_t pos = 0;
    for (int32_t i = 0; i < count; ++i) {
        const auto& en = entries[i];
        const size_t s = static_cast<size_t>(en.start);
        const size_t e = static_cast<size_t>(en.end);
        if (s > pos) out_buf.append(src + pos, s - pos);

        bool found = false;
        const char* kptr = en.key.c_str();
        const size_t klen = en.key.size;
        if (use_prehash) {
            const uint64_t kh = eng::algo::HashStringView64(std::string_view(kptr, klen));
            for (int32_t j = 0; j < arg_cnt; ++j) {
                if (pargs[j].hash == kh && pargs[j].name_len == klen &&
                    std::memcmp(pargs[j].name_ptr, kptr, klen) == 0) {
                    found = true;
                    break;
                }
            }
        } else {
            for (int32_t j = 0; j < arg_cnt; ++j) {
                if (args[j].name.size == klen && std::memcmp(args[j].name.c_str(), kptr, klen) == 0) {
                    found = true;
                    break;
                }
            }
        }
        if (en.invert_flag != (found ? 1u : 0u)) {
            const char* rptr = en.replacement.c_str();
            const size_t rlen = en.replacement.size;
            if (rlen > 0) {
                if (std::memchr(rptr, 0, rlen) != nullptr) return false;
                out_buf.append(rptr, rlen);
            }
        }
        pos = e;
    }
    if (src_len > pos) out_buf.append(src + pos, src_len - pos);
    return true;
}

bool ExpandMetaParams(const MetaParamEntry* entries,
                      int32_t count,
                      const eng::abi::MsvcString* src_str,
                      const MetaArgPair* args,
                      int32_t arg_cnt,
                      std::string& out_buf) {
    if (!entries || count <= 0 || !src_str || arg_cnt < 0) return false;
    if (arg_cnt > 0 && !args) return false;

    const char* src = src_str->c_str();
    const size_t src_len = src_str->size;
    if (std::memchr(src, 0, src_len) != nullptr) return false;

    int32_t prev_end = 0;
    for (int32_t i = 0; i < count; ++i) {
        const int32_t s = entries[i].start;
        const int32_t e = entries[i].end;
        if (s < prev_end || e < s || static_cast<size_t>(e) > src_len) return false;
        prev_end = e;
    }

    PrehashedMetaArg pargs[64];
    const bool use_prehash = (arg_cnt > 0 && arg_cnt <= 64);
    if (use_prehash) {
        for (int32_t j = 0; j < arg_cnt; ++j) {
            const char* np = args[j].name.c_str();
            const size_t nl = args[j].name.size;
            const char* vp = args[j].value.c_str();
            pargs[j].name_ptr     = np;
            pargs[j].name_len     = nl;
            pargs[j].hash         = eng::algo::HashStringView64(std::string_view(np, nl));
            pargs[j].val_ptr      = vp;
            pargs[j].val_cstr_len = std::strlen(vp);
        }
    }

    out_buf.clear();
    if (out_buf.capacity() < src_len + 256u) out_buf.reserve(src_len + 256u);

    size_t pos = 0;
    for (int32_t i = 0; i < count; ++i) {
        const auto& en = entries[i];
        const size_t s = static_cast<size_t>(en.start);
        const size_t e = static_cast<size_t>(en.end);
        if (s > pos) out_buf.append(src + pos, s - pos);

        const char* kptr = en.name.c_str();
        const size_t klen = en.name.size;
        if (use_prehash) {
            const uint64_t kh = eng::algo::HashStringView64(std::string_view(kptr, klen));
            for (int32_t j = 0; j < arg_cnt; ++j) {
                if (pargs[j].hash == kh && pargs[j].name_len == klen &&
                    std::memcmp(pargs[j].name_ptr, kptr, klen) == 0) {
                    if (pargs[j].val_cstr_len > 0) out_buf.append(pargs[j].val_ptr, pargs[j].val_cstr_len);
                    break;
                }
            }
        } else {
            for (int32_t j = 0; j < arg_cnt; ++j) {
                if (args[j].name.size == klen && std::memcmp(args[j].name.c_str(), kptr, klen) == 0) {
                    const char* vptr = args[j].value.c_str();
                    const size_t vlen = std::strlen(vptr);
                    if (vlen > 0) out_buf.append(vptr, vlen);
                    break;
                }
            }
        }
        pos = e;
    }
    if (src_len > pos) out_buf.append(src + pos, src_len - pos);
    return true;
}

}
