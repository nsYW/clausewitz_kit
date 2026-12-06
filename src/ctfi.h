#pragma once
#include <cstddef>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>
#include "sig_engine.h"

namespace eu4_ctfi {

struct StaticTokenTable {
    std::unordered_map<std::string, std::vector<uint32_t>> name_to_ids;
    uint32_t table_rva   = 0;
    uint32_t stride      = 0;
    size_t   entry_count = 0;

    bool Lookup(const char* keyword, uint8_t occurrence, uint32_t& out_token_id) const;
};

struct TokenDiscoveryConfig {
    const char* anchor_keyword = "set_variable";
    uint32_t    min_stride     = 16u;
    uint32_t    max_stride     = 1024u;
    uint32_t    max_token_id   = 0x20000u;
    size_t      min_entries    = 100u;
    bool        scan_rdata     = false;
};

constexpr uint8_t kRegRdx = 2;
constexpr uint8_t kRegR8  = 8;

bool DiscoverStaticTokenTable(const sig_engine::PeView& pe,
                              StaticTokenTable& out,
                              const TokenDiscoveryConfig& cfg);

inline bool DiscoverStaticTokenTable(const sig_engine::PeView& pe, StaticTokenTable& out) {
    return DiscoverStaticTokenTable(pe, out, TokenDiscoveryConfig{});
}

uint32_t EvalFactoryForToken(const sig_engine::PeView& pe,
                             uint32_t factory_fn_rva,
                             uint8_t token_reg_idx,
                             uint32_t token_id);

}

namespace ckit::ctfi {
using eu4_ctfi::StaticTokenTable;
using eu4_ctfi::TokenDiscoveryConfig;
using eu4_ctfi::kRegRdx;
using eu4_ctfi::kRegR8;
using eu4_ctfi::DiscoverStaticTokenTable;
using eu4_ctfi::EvalFactoryForToken;
}
