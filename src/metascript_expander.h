#pragma once
#include "msvc_layout.h"
#include <cstdint>
#include <string>

namespace ckit::meta {

struct MetaCondEntry {
    eng::abi::MsvcString key;
    eng::abi::MsvcString replacement;
    int32_t              start;
    int32_t              end;
    uint8_t              invert_flag;
    uint8_t              pad_[7];
};
static_assert(sizeof(MetaCondEntry) == 0x50, "MetaCondEntry must be 80 bytes");

struct MetaParamEntry {
    eng::abi::MsvcString name;
    int32_t              start;
    int32_t              end;
};
static_assert(sizeof(MetaParamEntry) == 0x28, "MetaParamEntry must be 40 bytes");

struct MetaArgPair {
    eng::abi::MsvcString name;
    eng::abi::MsvcString value;
};
static_assert(sizeof(MetaArgPair) == 0x40, "MetaArgPair must be 64 bytes");

bool ExpandMetaConditionals(const MetaCondEntry* entries,
                            int32_t count,
                            const eng::abi::MsvcString* src_str,
                            const MetaArgPair* args,
                            int32_t arg_cnt,
                            std::string& out_buf);

bool ExpandMetaParams(const MetaParamEntry* entries,
                      int32_t count,
                      const eng::abi::MsvcString* src_str,
                      const MetaArgPair* args,
                      int32_t arg_cnt,
                      std::string& out_buf);

}
