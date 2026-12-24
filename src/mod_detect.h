#pragma once
#include <cstdint>
#include <string>
#include <vector>

namespace ckit::mod {

struct ModProfileConfig {
    const wchar_t* docs_rel_dir        = nullptr;
    const char*    script_subdir_posix = "common/scripted_effects/";
    const wchar_t* script_subdir_win   = L"common\\scripted_effects";
    const char*    replace_path_needle = "common/scripted_effects";
    uint32_t       min_large_files     = 10u;
    uint64_t       large_file_bytes    = 64ULL * 1024ULL;
    uint64_t       min_total_bytes     = 12ULL * 1024ULL * 1024ULL;
    uint64_t       fallback_zip_bytes  = 50ULL * 1024ULL * 1024ULL;
};

struct ModDetectResult {
    bool     is_heavy_script = false;
    uint32_t enabled_mod_count = 0;
    uint32_t matched_se_files = 0;
    uint32_t matched_sys_files = 0;
    uint64_t max_se_bytes = 0;
    char     matched_mod_name[128] = {};
    char     reason[192] = {};
};

std::wstring ResolveGameUserDir(const char* game_exe_dir, const wchar_t* docs_rel_dir);

ModDetectResult DetectActiveModProfile(const char* game_exe_dir, const ModProfileConfig& cfg);

ModDetectResult InspectSingleModDescriptor(const wchar_t* mod_file_path,
                                           const wchar_t* game_user_dir,
                                           const ModProfileConfig& cfg);

void ParseDlcLoadJson(const std::string& json, std::vector<std::string>& out_mods);
void ParseContentLoadJson(const std::string& json, std::vector<std::string>& out_mods);

bool InspectZipArchive(const wchar_t* zip_path,
                       const ModProfileConfig& cfg,
                       uint32_t& out_se_files,
                       uint32_t& out_sys_files,
                       uint64_t& out_se_bytes);

}
