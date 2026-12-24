#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include "mod_detect.h"
#include <algorithm>
#include <cctype>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace ckit::mod {

namespace {

std::wstring Utf8ToWide(const std::string& s) {
    if (s.empty()) return {};
    int n = MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, s.c_str(), static_cast<int>(s.size()), nullptr, 0);
    if (n <= 0) {
        n = MultiByteToWideChar(CP_ACP, 0, s.c_str(), static_cast<int>(s.size()), nullptr, 0);
        if (n <= 0) return {};
        std::wstring out(static_cast<size_t>(n), L'\0');
        MultiByteToWideChar(CP_ACP, 0, s.c_str(), static_cast<int>(s.size()), &out[0], n);
        return out;
    }
    std::wstring out(static_cast<size_t>(n), L'\0');
    MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, s.c_str(), static_cast<int>(s.size()), &out[0], n);
    return out;
}

std::string ReadSmallFileUtf8(const wchar_t* path, size_t max_bytes = 512 * 1024) {
    HANDLE h = CreateFileW(path, GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE,
                           nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (h == INVALID_HANDLE_VALUE) return {};
    LARGE_INTEGER sz{};
    if (!GetFileSizeEx(h, &sz) || sz.QuadPart <= 0) {
        CloseHandle(h);
        return {};
    }
    size_t to_read = static_cast<size_t>((static_cast<uint64_t>(sz.QuadPart) > max_bytes) ? max_bytes : sz.QuadPart);
    std::string buf(to_read, '\0');
    DWORD rd = 0;
    ReadFile(h, &buf[0], static_cast<DWORD>(to_read), &rd, nullptr);
    CloseHandle(h);
    buf.resize(rd);
    return buf;
}

std::wstring NormalizeSlashes(std::wstring p) {
    for (auto& ch : p) {
        if (ch == L'/') ch = L'\\';
    }
    while (!p.empty() && (p.back() == L'\\' || p.back() == L' ' || p.back() == L'\t' || p.back() == L'\r' || p.back() == L'\n')) {
        p.pop_back();
    }
    return p;
}

bool ContainsAsciiICase(const std::string& hay, const char* needle) {
    if (!needle) return false;
    size_t nlen = strlen(needle);
    if (nlen == 0 || hay.size() < nlen) return false;
    for (size_t i = 0; i + nlen <= hay.size(); ++i) {
        bool ok = true;
        for (size_t j = 0; j < nlen; ++j) {
            if (std::tolower(static_cast<unsigned char>(hay[i + j])) !=
                std::tolower(static_cast<unsigned char>(needle[j]))) {
                ok = false;
                break;
            }
        }
        if (ok) return true;
    }
    return false;
}

bool EndsWithICaseAscii(const char* s, size_t slen, const char* suffix) {
    size_t suflen = strlen(suffix);
    if (slen < suflen) return false;
    const char* p = s + (slen - suflen);
    for (size_t i = 0; i < suflen; ++i) {
        if (std::tolower(static_cast<unsigned char>(p[i])) !=
            std::tolower(static_cast<unsigned char>(suffix[i]))) {
            return false;
        }
    }
    return true;
}

bool IsAbsolutePathW(const std::wstring& p) {
    return (p.size() >= 2 && p[1] == L':') || (p.size() >= 2 && p[0] == L'\\' && p[1] == L'\\');
}

void ParseCommandLineMods(std::vector<std::string>& out_mods) {
    const wchar_t* cmd = GetCommandLineW();
    if (!cmd) return;
    std::wstring wcmd(cmd);
    size_t pos = 0;
    while ((pos = wcmd.find(L"-mod=", pos)) != std::wstring::npos) {
        pos += 5;
        bool quoted = (pos < wcmd.size() && wcmd[pos] == L'"');
        if (quoted) ++pos;
        size_t end = pos;
        while (end < wcmd.size()) {
            if (quoted ? (wcmd[end] == L'"') : (wcmd[end] == L' ' || wcmd[end] == L'\t')) break;
            ++end;
        }
        if (end > pos) {
            std::wstring wval = wcmd.substr(pos, end - pos);
            int n = WideCharToMultiByte(CP_UTF8, 0, wval.c_str(), static_cast<int>(wval.size()),
                                        nullptr, 0, nullptr, nullptr);
            if (n > 0) {
                std::string s(static_cast<size_t>(n), '\0');
                WideCharToMultiByte(CP_UTF8, 0, wval.c_str(), static_cast<int>(wval.size()),
                                    &s[0], n, nullptr, nullptr);
                out_mods.push_back(s);
            }
        }
        pos = end;
    }
}

struct ModDescriptorInfo {
    std::string name;
    std::string path;
    std::string archive;
    bool replaces_script_dir = false;
};

ModDescriptorInfo ParseModDescriptor(const std::string& content, const char* replace_needle) {
    ModDescriptorInfo info{};
    size_t pos = 0;
    while (pos < content.size()) {
        size_t nl = content.find('\n', pos);
        if (nl == std::string::npos) nl = content.size();
        std::string line = content.substr(pos, nl - pos);
        pos = (nl < content.size()) ? (nl + 1) : nl;

        if (line.size() >= 3 && static_cast<unsigned char>(line[0]) == 0xEF &&
            static_cast<unsigned char>(line[1]) == 0xBB && static_cast<unsigned char>(line[2]) == 0xBF) {
            line.erase(0, 3);
        }
        size_t s = 0;
        while (s < line.size() && (line[s] == ' ' || line[s] == '\t')) ++s;
        if (s >= line.size() || line[s] == '#') continue;

        auto extract_quoted = [&](size_t eq_pos) -> std::string {
            size_t q1 = line.find('"', eq_pos);
            if (q1 == std::string::npos) return {};
            size_t q2 = line.find('"', q1 + 1);
            if (q2 == std::string::npos) return {};
            return line.substr(q1 + 1, q2 - q1 - 1);
        };

        if (line.compare(s, 5, "name=") == 0 || line.compare(s, 6, "name =") == 0) {
            size_t eq = line.find('=', s);
            if (eq != std::string::npos && info.name.empty()) info.name = extract_quoted(eq);
        } else if (line.compare(s, 5, "path=") == 0 || line.compare(s, 6, "path =") == 0) {
            size_t eq = line.find('=', s);
            if (eq != std::string::npos && info.path.empty()) info.path = extract_quoted(eq);
        } else if (line.compare(s, 8, "archive=") == 0 || line.compare(s, 9, "archive =") == 0) {
            size_t eq = line.find('=', s);
            if (eq != std::string::npos && info.archive.empty()) info.archive = extract_quoted(eq);
        } else if (line.compare(s, 13, "replace_path=") == 0 || line.compare(s, 14, "replace_path =") == 0) {
            size_t eq = line.find('=', s);
            if (eq != std::string::npos) {
                std::string rp = extract_quoted(eq);
                if (ContainsAsciiICase(rp, replace_needle)) {
                    info.replaces_script_dir = true;
                }
            }
        }
    }
    return info;
}

uint16_t ReadLe16(const uint8_t* p) {
    return static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8);
}

uint32_t ReadLe32(const uint8_t* p) {
    return static_cast<uint32_t>(p[0]) |
           (static_cast<uint32_t>(p[1]) << 8) |
           (static_cast<uint32_t>(p[2]) << 16) |
           (static_cast<uint32_t>(p[3]) << 24);
}

uint64_t ReadLe64(const uint8_t* p) {
    return static_cast<uint64_t>(ReadLe32(p)) |
           (static_cast<uint64_t>(ReadLe32(p + 4)) << 32);
}

bool ParseHex4(const std::string& s, size_t off, unsigned& out_val) noexcept {
    if (off + 4u > s.size()) return false;
    unsigned v = 0;
    for (int h = 0; h < 4; ++h) {
        const char c = s[off + static_cast<size_t>(h)];
        v <<= 4;
        if (c >= '0' && c <= '9') v |= static_cast<unsigned>(c - '0');
        else if (c >= 'a' && c <= 'f') v |= static_cast<unsigned>(c - 'a' + 10);
        else if (c >= 'A' && c <= 'F') v |= static_cast<unsigned>(c - 'A' + 10);
        else return false;
    }
    out_val = v;
    return true;
}

void AppendUtf8CodePoint(std::string& out, uint32_t cp) {
    if (cp < 0x80u) {
        out.push_back(static_cast<char>(cp));
    } else if (cp < 0x800u) {
        out.push_back(static_cast<char>(0xC0u | (cp >> 6)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    } else if (cp < 0x10000u) {
        out.push_back(static_cast<char>(0xE0u | (cp >> 12)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    } else if (cp <= 0x10FFFFu) {
        out.push_back(static_cast<char>(0xF0u | (cp >> 18)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 12) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    }
}

void InspectSingleModImpl(const wchar_t* mod_file_path,
                          const wchar_t* game_user_dir,
                          const ModProfileConfig& cfg,
                          ModDetectResult& out) {
    std::string raw = ReadSmallFileUtf8(mod_file_path, 256 * 1024);
    if (raw.empty()) return;

    ModDescriptorInfo desc = ParseModDescriptor(raw, cfg.replace_path_needle);

    if (!desc.path.empty() && cfg.script_subdir_win && cfg.script_subdir_win[0]) {
        std::wstring mod_dir = NormalizeSlashes(Utf8ToWide(desc.path));
        if (!IsAbsolutePathW(mod_dir) && game_user_dir && game_user_dir[0]) {
            mod_dir = std::wstring(game_user_dir) + L"\\" + mod_dir;
        }

        std::wstring pattern = mod_dir + L"\\" + cfg.script_subdir_win + L"\\*.txt";
        WIN32_FIND_DATAW fd{};
        HANDLE hFind = FindFirstFileW(pattern.c_str(), &fd);
        uint32_t se_files = 0;
        uint32_t large_se_files = 0;
        uint64_t se_bytes = 0;
        if (hFind != INVALID_HANDLE_VALUE) {
            do {
                if ((fd.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) != 0) continue;
                ++se_files;
                uint64_t fsz = (static_cast<uint64_t>(fd.nFileSizeHigh) << 32) | fd.nFileSizeLow;
                se_bytes += fsz;
                if (fsz >= cfg.large_file_bytes) {
                    ++large_se_files;
                }
            } while (FindNextFileW(hFind, &fd));
            FindClose(hFind);
        }

        if (se_bytes > out.max_se_bytes) out.max_se_bytes = se_bytes;
        if (large_se_files > out.matched_sys_files) out.matched_sys_files = large_se_files;

        if (!out.is_heavy_script && (large_se_files >= cfg.min_large_files || se_bytes >= cfg.min_total_bytes)) {
            out.is_heavy_script = true;
            out.matched_se_files = se_files;
            out.matched_sys_files = large_se_files;
            strncpy_s(out.matched_mod_name, desc.name.empty() ? "(unnamed mod)" : desc.name.c_str(), _TRUNCATE);
            sprintf_s(out.reason, "scripted_effects=%u files (%.1f MB), large_files=%u",
                      se_files, static_cast<double>(se_bytes) / (1024.0 * 1024.0), large_se_files);
            return;
        }
    }

    if (!desc.archive.empty()) {
        std::wstring zip_path = NormalizeSlashes(Utf8ToWide(desc.archive));
        if (!IsAbsolutePathW(zip_path) && game_user_dir && game_user_dir[0]) {
            zip_path = std::wstring(game_user_dir) + L"\\" + zip_path;
        }
        uint32_t z_se_files = 0, z_large_files = 0;
        uint64_t z_se_bytes = 0;
        if (InspectZipArchive(zip_path.c_str(), cfg, z_se_files, z_large_files, z_se_bytes)) {
            if (z_se_bytes > out.max_se_bytes) out.max_se_bytes = z_se_bytes;
            if (z_large_files > out.matched_sys_files) out.matched_sys_files = z_large_files;
            if (!out.is_heavy_script && (z_large_files >= cfg.min_large_files || z_se_bytes >= cfg.min_total_bytes)) {
                out.is_heavy_script = true;
                out.matched_se_files = z_se_files;
                out.matched_sys_files = z_large_files;
                strncpy_s(out.matched_mod_name, desc.name.empty() ? "(unnamed zip mod)" : desc.name.c_str(), _TRUNCATE);
                sprintf_s(out.reason, "zip scripted_effects=%u files (%.1f MB), large_files=%u",
                          z_se_files, static_cast<double>(z_se_bytes) / (1024.0 * 1024.0), z_large_files);
                return;
            }
        } else if (!out.is_heavy_script && desc.replaces_script_dir) {
            WIN32_FILE_ATTRIBUTE_DATA fad{};
            if (GetFileAttributesExW(zip_path.c_str(), GetFileExInfoStandard, &fad)) {
                uint64_t zsz = (static_cast<uint64_t>(fad.nFileSizeHigh) << 32) | fad.nFileSizeLow;
                if (zsz >= cfg.fallback_zip_bytes) {
                    out.is_heavy_script = true;
                    strncpy_s(out.matched_mod_name, desc.name.empty() ? "(unnamed zip mod)" : desc.name.c_str(), _TRUNCATE);
                    strncpy_s(out.reason, "large zip archive with scripted_effects overhaul", _TRUNCATE);
                }
            }
        }
    }
}

}

void ParseDlcLoadJson(const std::string& json, std::vector<std::string>& out_mods) {
    size_t key = json.find("\"enabled_mods\"");
    if (key == std::string::npos) return;
    size_t lb = json.find('[', key + 14);
    if (lb == std::string::npos) return;

    size_t i = lb + 1;
    const size_t n = json.size();
    while (i < n) {
        while (i < n && (json[i] == ' ' || json[i] == '\t' || json[i] == '\r' || json[i] == '\n' || json[i] == ',')) {
            ++i;
        }
        if (i >= n || json[i] == ']') break;
        if (json[i] != '"') {
            ++i;
            continue;
        }
        ++i;
        std::string item;
        while (i < n && json[i] != '"') {
            if (json[i] == '\\' && i + 1 < n) {
                ++i;
                char esc = json[i++];
                switch (esc) {
                    case '"':  item.push_back('"');  break;
                    case '\\': item.push_back('\\'); break;
                    case '/':  item.push_back('/');  break;
                    case 'b':  item.push_back('\b'); break;
                    case 'f':  item.push_back('\f'); break;
                    case 'n':  item.push_back('\n'); break;
                    case 'r':  item.push_back('\r'); break;
                    case 't':  item.push_back('\t'); break;
                    case 'u': {
                        unsigned cp = 0;
                        if (ParseHex4(json, i, cp)) {
                            i += 4;
                            if (cp >= 0xD800u && cp <= 0xDBFFu) {
                                unsigned lo = 0;
                                if (i + 6u <= n && json[i] == '\\' && json[i + 1u] == 'u' &&
                                    ParseHex4(json, i + 2u, lo) && lo >= 0xDC00u && lo <= 0xDFFFu) {
                                    i += 6u;
                                    const uint32_t full_cp =
                                        0x10000u + (((cp - 0xD800u) << 10) | (lo - 0xDC00u));
                                    AppendUtf8CodePoint(item, full_cp);
                                } else {
                                    AppendUtf8CodePoint(item, 0xFFFDu);
                                }
                            } else if (cp >= 0xDC00u && cp <= 0xDFFFu) {
                                AppendUtf8CodePoint(item, 0xFFFDu);
                            } else {
                                AppendUtf8CodePoint(item, cp);
                            }
                            break;
                        }
                        item.push_back('u');
                        break;
                    }
                    default:   item.push_back(esc);  break;
                }
            } else {
                item.push_back(json[i++]);
            }
        }
        if (i < n && json[i] == '"') ++i;
        if (!item.empty()) out_mods.push_back(std::move(item));
    }
}

void ParseContentLoadJson(const std::string& json, std::vector<std::string>& out_mods) {
    // Paradox Launcher v2 / Jomini content_load.json:
    //   "enabledMods": [ { "path": "mod/foo.mod" }, ... ]  OR  "enabledMods": [ "mod/foo.mod", ... ]
    size_t key = json.find("\"enabledMods\"");
    if (key == std::string::npos) {
        key = json.find("\"enabled_mods\"");
        if (key == std::string::npos) return;
    }
    size_t lb = json.find('[', key);
    if (lb == std::string::npos) return;

    auto read_json_string = [&](size_t& idx, std::string& out_str) -> bool {
        const size_t n = json.size();
        if (idx >= n || json[idx] != '"') return false;
        ++idx;
        out_str.clear();
        while (idx < n && json[idx] != '"') {
            if (json[idx] == '\\' && idx + 1 < n) {
                ++idx;
                char esc = json[idx++];
                switch (esc) {
                    case '"':  out_str.push_back('"');  break;
                    case '\\': out_str.push_back('\\'); break;
                    case '/':  out_str.push_back('/');  break;
                    case 'b':  out_str.push_back('\b'); break;
                    case 'f':  out_str.push_back('\f'); break;
                    case 'n':  out_str.push_back('\n'); break;
                    case 'r':  out_str.push_back('\r'); break;
                    case 't':  out_str.push_back('\t'); break;
                    case 'u': {
                        unsigned cp = 0;
                        if (ParseHex4(json, idx, cp)) {
                            idx += 4;
                            if (cp >= 0xD800u && cp <= 0xDBFFu) {
                                unsigned lo = 0;
                                if (idx + 6u <= n && json[idx] == '\\' && json[idx + 1u] == 'u' &&
                                    ParseHex4(json, idx + 2u, lo) && lo >= 0xDC00u && lo <= 0xDFFFu) {
                                    idx += 6u;
                                    const uint32_t full_cp =
                                        0x10000u + (((cp - 0xD800u) << 10) | (lo - 0xDC00u));
                                    AppendUtf8CodePoint(out_str, full_cp);
                                } else {
                                    AppendUtf8CodePoint(out_str, 0xFFFDu);
                                }
                            } else if (cp >= 0xDC00u && cp <= 0xDFFFu) {
                                AppendUtf8CodePoint(out_str, 0xFFFDu);
                            } else {
                                AppendUtf8CodePoint(out_str, cp);
                            }
                            break;
                        }
                        out_str.push_back('u');
                        break;
                    }
                    default: out_str.push_back(esc); break;
                }
            } else {
                out_str.push_back(json[idx++]);
            }
        }
        if (idx < n && json[idx] == '"') ++idx;
        return true;
    };

    const size_t n = json.size();
    size_t i = lb + 1;
    int depth = 1;
    while (i < n && depth > 0) {
        const char c = json[i];
        if (c == ' ' || c == '\t' || c == '\r' || c == '\n' || c == ',') {
            ++i;
            continue;
        }
        if (c == ']') {
            --depth;
            ++i;
            break;
        }
        if (c == '"') {
            std::string item;
            if (read_json_string(i, item) && !item.empty()) {
                out_mods.push_back(std::move(item));
            }
            continue;
        }
        if (c == '{') {
            // Object entry: extract "path": "..." while respecting nested braces/strings.
            int obj_depth = 1;
            ++i;
            std::string last_key;
            bool expect_val = false;
            while (i < n && obj_depth > 0) {
                const char oc = json[i];
                if (oc == ' ' || oc == '\t' || oc == '\r' || oc == '\n') {
                    ++i;
                } else if (oc == '{') {
                    ++obj_depth;
                    ++i;
                } else if (oc == '}') {
                    --obj_depth;
                    ++i;
                } else if (oc == ':') {
                    expect_val = true;
                    ++i;
                } else if (oc == ',') {
                    expect_val = false;
                    last_key.clear();
                    ++i;
                } else if (oc == '"') {
                    std::string s;
                    (void)read_json_string(i, s);
                    if (obj_depth == 1) {
                        if (!expect_val) {
                            last_key = std::move(s);
                        } else {
                            if (last_key == "path" && !s.empty()) {
                                out_mods.push_back(std::move(s));
                            }
                            expect_val = false;
                            last_key.clear();
                        }
                    }
                } else {
                    ++i;
                }
            }
            continue;
        }
        ++i;
    }
}

bool InspectZipArchive(const wchar_t* zip_path,
                       const ModProfileConfig& cfg,
                       uint32_t& out_se_files,
                       uint32_t& out_sys_files,
                       uint64_t& out_se_bytes) {
    out_se_files = 0;
    out_sys_files = 0;
    out_se_bytes = 0;
    if (!cfg.script_subdir_posix || !cfg.script_subdir_posix[0]) return false;

    HANDLE h = CreateFileW(zip_path, GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE,
                           nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (h == INVALID_HANDLE_VALUE) return false;

    LARGE_INTEGER fsz{};
    if (!GetFileSizeEx(h, &fsz) || fsz.QuadPart < 22) {
        CloseHandle(h);
        return false;
    }

    const uint64_t file_size = static_cast<uint64_t>(fsz.QuadPart);
    const uint32_t tail_len  = static_cast<uint32_t>((file_size > 65557ULL) ? 65557ULL : file_size);
    LARGE_INTEGER seek_pos{};
    seek_pos.QuadPart = static_cast<LONGLONG>(file_size - tail_len);
    if (!SetFilePointerEx(h, seek_pos, nullptr, FILE_BEGIN)) {
        CloseHandle(h);
        return false;
    }

    std::vector<uint8_t> tail(tail_len);
    DWORD rd = 0;
    if (!ReadFile(h, tail.data(), tail_len, &rd, nullptr) || rd < 22) {
        CloseHandle(h);
        return false;
    }

    int64_t eocd_off = -1;
    for (int64_t i = static_cast<int64_t>(rd) - 22; i >= 0; --i) {
        if (tail[i] == 0x50 && tail[i + 1] == 0x4B && tail[i + 2] == 0x05 && tail[i + 3] == 0x06) {
            uint16_t comment_len = ReadLe16(tail.data() + i + 20);
            if (static_cast<uint32_t>(i) + 22u + comment_len <= rd) {
                eocd_off = i;
                break;
            }
        }
    }
    if (eocd_off < 0) {
        CloseHandle(h);
        return false;
    }

    const uint16_t cd_entries16 = ReadLe16(tail.data() + eocd_off + 10);
    uint64_t cd_size   = ReadLe32(tail.data() + eocd_off + 12);
    uint64_t cd_offset = ReadLe32(tail.data() + eocd_off + 16);

    const bool maybe_zip64 = (cd_size == 0xFFFFFFFFULL || cd_offset == 0xFFFFFFFFULL || cd_entries16 == 0xFFFFu);
    const uint64_t eocd_abs_off = (file_size - tail_len) + static_cast<uint64_t>(eocd_off);
    if (maybe_zip64 && eocd_abs_off >= 20ULL) {
        uint8_t loc[20]{};
        bool have_loc = false;
        if (eocd_off >= 20) {
            std::memcpy(loc, tail.data() + (eocd_off - 20), 20u);
            have_loc = true;
        } else {
            LARGE_INTEGER loc_pos{};
            loc_pos.QuadPart = static_cast<LONGLONG>(eocd_abs_off - 20ULL);
            DWORD loc_rd = 0;
            if (SetFilePointerEx(h, loc_pos, nullptr, FILE_BEGIN) &&
                ReadFile(h, loc, 20u, &loc_rd, nullptr) && loc_rd == 20u) {
                have_loc = true;
            }
        }
        if (have_loc && ReadLe32(loc) == 0x07064B50u) {
            const uint64_t z64_eocd_off = ReadLe64(loc + 8);
            if (z64_eocd_off <= file_size && file_size - z64_eocd_off >= 56ULL) {
                uint8_t z64[56]{};
                LARGE_INTEGER z64_pos{};
                z64_pos.QuadPart = static_cast<LONGLONG>(z64_eocd_off);
                DWORD z64_rd = 0;
                if (SetFilePointerEx(h, z64_pos, nullptr, FILE_BEGIN) &&
                    ReadFile(h, z64, 56u, &z64_rd, nullptr) && z64_rd == 56u &&
                    ReadLe32(z64) == 0x06064B50u) {
                    const uint64_t z64_cd_size   = ReadLe64(z64 + 40);
                    const uint64_t z64_cd_offset = ReadLe64(z64 + 48);
                    if (cd_size == 0xFFFFFFFFULL)   cd_size   = z64_cd_size;
                    if (cd_offset == 0xFFFFFFFFULL) cd_offset = z64_cd_offset;
                }
            }
        }
    }

    if (cd_size == 0ULL || cd_size > 64ULL * 1024ULL * 1024ULL ||
        cd_offset > file_size || cd_size > file_size - cd_offset) {
        CloseHandle(h);
        return false;
    }

    seek_pos.QuadPart = static_cast<LONGLONG>(cd_offset);
    if (!SetFilePointerEx(h, seek_pos, nullptr, FILE_BEGIN)) {
        CloseHandle(h);
        return false;
    }

    std::vector<uint8_t> cd(static_cast<size_t>(cd_size));
    DWORD cd_rd = 0;
    if (!ReadFile(h, cd.data(), static_cast<DWORD>(cd_size), &cd_rd, nullptr) || cd_rd < static_cast<DWORD>(cd_size)) {
        CloseHandle(h);
        return false;
    }
    CloseHandle(h);

    const char* prefix = cfg.script_subdir_posix;
    const size_t prefix_len = strlen(prefix);
    size_t pos = 0;
    while (pos + 46 <= cd.size()) {
        if (ReadLe32(cd.data() + pos) != 0x02014B50u) break;
        uint64_t uncomp_sz = ReadLe32(cd.data() + pos + 24);
        uint16_t name_len  = ReadLe16(cd.data() + pos + 28);
        uint16_t extra_len = ReadLe16(cd.data() + pos + 30);
        uint16_t comm_len  = ReadLe16(cd.data() + pos + 32);
        size_t next_pos = pos + 46u + name_len + extra_len + comm_len;
        if (next_pos > cd.size()) break;

        if (uncomp_sz == 0xFFFFFFFFULL && extra_len >= 4u) {
            const uint8_t* ep = cd.data() + pos + 46u + name_len;
            size_t eoff = 0u;
            while (eoff + 4u <= extra_len) {
                const uint16_t hid = ReadLe16(ep + eoff);
                const uint16_t hsz = ReadLe16(ep + eoff + 2u);
                if (eoff + 4u + hsz > extra_len) break;
                if (hid == 0x0001u && hsz >= 8u) {
                    uncomp_sz = ReadLe64(ep + eoff + 4u);
                    break;
                }
                eoff += 4u + hsz;
            }
        }

        const char* ename = reinterpret_cast<const char*>(cd.data() + pos + 46);
        if (name_len > prefix_len + 4 && EndsWithICaseAscii(ename, name_len, ".txt")) {
            bool match_dir = true;
            for (size_t k = 0; k < prefix_len; ++k) {
                char c = ename[k];
                if (c == '\\') c = '/';
                if (std::tolower(static_cast<unsigned char>(c)) !=
                    std::tolower(static_cast<unsigned char>(prefix[k]))) {
                    match_dir = false;
                    break;
                }
            }
            if (match_dir) {
                const char* fname = ename + prefix_len;
                size_t flen = name_len - prefix_len;
                bool has_slash = false;
                for (size_t k = 0; k < flen; ++k) {
                    if (fname[k] == '/' || fname[k] == '\\') { has_slash = true; break; }
                }
                if (!has_slash) {
                    ++out_se_files;
                    out_se_bytes += uncomp_sz;
                    if (uncomp_sz >= cfg.large_file_bytes) {
                        ++out_sys_files;
                    }
                }
            }
        }
        pos = next_pos;
    }
    return true;
}

std::wstring ResolveGameUserDir(const char* game_exe_dir, const wchar_t* docs_rel_dir) {
    if (game_exe_dir && game_exe_dir[0]) {
        std::wstring exe_w = NormalizeSlashes(Utf8ToWide(game_exe_dir));
        std::wstring ud_file = exe_w + L"\\userdir.txt";
        std::string txt = ReadSmallFileUtf8(ud_file.c_str(), 4096);
        if (txt.size() >= 3 && static_cast<unsigned char>(txt[0]) == 0xEF &&
            static_cast<unsigned char>(txt[1]) == 0xBB && static_cast<unsigned char>(txt[2]) == 0xBF) {
            txt.erase(0, 3);
        }
        size_t nl = txt.find_first_of("\r\n");
        if (nl != std::string::npos) txt.resize(nl);
        while (!txt.empty() && (txt.front() == ' ' || txt.front() == '\t' || txt.front() == '"')) txt.erase(0, 1);
        while (!txt.empty() && (txt.back() == ' ' || txt.back() == '\t' || txt.back() == '"')) txt.pop_back();
        if (!txt.empty()) {
            std::wstring p = NormalizeSlashes(Utf8ToWide(txt));
            if (!IsAbsolutePathW(p)) {
                p = exe_w + L"\\" + p;
            }
            return p;
        }
    }

    if (!docs_rel_dir || !docs_rel_dir[0]) return {};

    // Loader-lock-safe Documents lookup via Registry User Shell Folders (avoids SHGetKnownFolderPath).
    HKEY hKey = nullptr;
    if (RegOpenKeyExW(HKEY_CURRENT_USER,
                      L"Software\\Microsoft\\Windows\\CurrentVersion\\Explorer\\User Shell Folders",
                      0, KEY_QUERY_VALUE, &hKey) == ERROR_SUCCESS) {
        wchar_t raw[1024] = {};
        DWORD sz = sizeof(raw);
        DWORD type = 0;
        if (RegQueryValueExW(hKey, L"Personal", nullptr, &type, reinterpret_cast<LPBYTE>(raw), &sz) == ERROR_SUCCESS &&
            (type == REG_SZ || type == REG_EXPAND_SZ) && raw[0]) {
            raw[1023] = L'\0';
            wchar_t expanded[1024] = {};
            DWORD en = ExpandEnvironmentStringsW(raw, expanded, 1024);
            RegCloseKey(hKey);
            if (en > 0 && en < 1024 && expanded[0]) {
                std::wstring res = NormalizeSlashes(expanded);
                res += L"\\";
                res += docs_rel_dir;
                return res;
            }
        } else {
            RegCloseKey(hKey);
        }
    }

    wchar_t profile[1024] = {};
    DWORD pn = GetEnvironmentVariableW(L"USERPROFILE", profile, 1024);
    if (pn > 0 && pn < 1024) {
        std::wstring res = NormalizeSlashes(profile);
        res += L"\\Documents\\";
        res += docs_rel_dir;
        return res;
    }
    return {};
}

ModDetectResult DetectActiveModProfile(const char* game_exe_dir, const ModProfileConfig& cfg) {
    ModDetectResult res{};
    std::wstring user_dir  = ResolveGameUserDir(game_exe_dir, cfg.docs_rel_dir);
    std::wstring exe_dir_w = game_exe_dir ? NormalizeSlashes(Utf8ToWide(game_exe_dir)) : std::wstring();

    std::vector<std::string> mod_entries;
    ParseCommandLineMods(mod_entries);

    if (!user_dir.empty()) {
        std::wstring dlc_json_path = user_dir + L"\\dlc_load.json";
        std::string json = ReadSmallFileUtf8(dlc_json_path.c_str(), 256 * 1024);
        if (!json.empty()) {
            ParseDlcLoadJson(json, mod_entries);
        }
        std::wstring content_json_path = user_dir + L"\\content_load.json";
        std::string cjson = ReadSmallFileUtf8(content_json_path.c_str(), 512 * 1024);
        if (!cjson.empty()) {
            ParseContentLoadJson(cjson, mod_entries);
        }
    }

    std::sort(mod_entries.begin(), mod_entries.end());
    mod_entries.erase(std::unique(mod_entries.begin(), mod_entries.end()), mod_entries.end());
    res.enabled_mod_count = static_cast<uint32_t>(mod_entries.size());

    for (const auto& entry : mod_entries) {
        if (res.is_heavy_script) break;
        std::wstring rel = NormalizeSlashes(Utf8ToWide(entry));
        std::wstring full = rel;
        if (!IsAbsolutePathW(rel)) {
            if (!user_dir.empty()) {
                std::wstring cand = user_dir + L"\\" + rel;
                if (GetFileAttributesW(cand.c_str()) != INVALID_FILE_ATTRIBUTES) {
                    full = cand;
                } else if (!exe_dir_w.empty()) {
                    full = exe_dir_w + L"\\" + rel;
                }
            } else if (!exe_dir_w.empty()) {
                full = exe_dir_w + L"\\" + rel;
            }
        }
        InspectSingleModImpl(full.c_str(), user_dir.c_str(), cfg, res);
    }

    if (!res.is_heavy_script) {
        sprintf_s(res.reason, "enabled_mods=%u, max_scripted_effects=%.1f MB, large_files=%u",
                  res.enabled_mod_count, static_cast<double>(res.max_se_bytes) / (1024.0 * 1024.0),
                  res.matched_sys_files);
    }
    return res;
}

ModDetectResult InspectSingleModDescriptor(const wchar_t* mod_file_path,
                                           const wchar_t* game_user_dir,
                                           const ModProfileConfig& cfg) {
    ModDetectResult res{};
    res.enabled_mod_count = 1;
    InspectSingleModImpl(mod_file_path, game_user_dir, cfg, res);
    return res;
}

}
