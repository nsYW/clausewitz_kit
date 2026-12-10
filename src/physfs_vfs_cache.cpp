#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <intrin.h>
#include "physfs_vfs_cache.h"
#include "compat_shield.h"
#include "hook_util.h"
#include "umbra_map.h"
#include <cstring>
#include <memory>
#include <unordered_map>

namespace ckit::vfs {

namespace {

struct TransparentSvHash {
    using is_transparent = void;
    size_t operator()(std::string_view sv) const noexcept {
        return static_cast<size_t>(eng::algo::HashStringView64(sv));
    }
};

struct TransparentSvEq {
    using is_transparent = void;
    bool operator()(std::string_view a, std::string_view b) const noexcept {
        return a == b;
    }
};

struct CachedFileEntry {
    DWORD    attrs;
    int64_t  filesize;
    FILETIME ft_create;
    FILETIME ft_access;
    FILETIME ft_write;
};

struct CachedDir {
    bool  exists = false;
    bool  has_case_collision = false;
    DWORD dir_err = ERROR_PATH_NOT_FOUND;
    std::unordered_map<std::string, CachedFileEntry, TransparentSvHash, TransparentSvEq> entries;
};

using FnGetFileAttributesExW = BOOL(WINAPI*)(LPCWSTR, GET_FILEEX_INFO_LEVELS, LPVOID);

std::atomic<FnGetFileAttributesExW> g_orig_get_file_attr_ex_w{nullptr};
std::atomic<PhysfsVfsCache*>        g_iat_vfs_cache{nullptr};
std::atomic<bool>                   g_iat_startup_done{true};
std::atomic<ULONGLONG>              g_iat_install_tick_ms{0};
std::atomic<uint32_t>               g_iat_active_calls{0};
SRWLOCK                             g_iat_install_lock = SRWLOCK_INIT;
constexpr ULONGLONG                 kStartupAutoReclaimMs = 180000ULL;

using FnCreateFileW = HANDLE(WINAPI*)(LPCWSTR, DWORD, DWORD, LPSECURITY_ATTRIBUTES, DWORD, DWORD, HANDLE);
std::atomic<PhysfsVfsCache*>        g_seq_cache{nullptr};
std::atomic<bool>                   g_seq_startup_done{true};
std::atomic<FnCreateFileW>          g_orig_create_file_w{nullptr};
std::atomic<StartupReadObserverFn>  g_startup_read_observer{nullptr};
std::atomic<uint32_t>               g_seq_active_calls{0};
SRWLOCK                             g_seq_install_lock = SRWLOCK_INIT;

using FnFindFirstFileW = HANDLE(WINAPI*)(LPCWSTR, LPWIN32_FIND_DATAW);
std::atomic<PhysfsVfsCache*>        g_ff_cache{nullptr};
std::atomic<bool>                   g_ff_startup_done{true};
std::atomic<FnFindFirstFileW>       g_orig_find_first_file_w{nullptr};
std::atomic<uint32_t>               g_ff_active_calls{0};
SRWLOCK                             g_ff_install_lock = SRWLOCK_INIT;

std::atomic<SaveGamesBarrierFn>     g_save_games_barrier{nullptr};

void DrainActiveCount(std::atomic<uint32_t>& counter) noexcept {
    FlushProcessWriteBuffers();
    for (uint32_t spin = 0; spin < 1024u; ++spin) {
        if (counter.load(std::memory_order_acquire) == 0u) return;
        _mm_pause();
    }
    for (uint32_t wait = 0; wait < 250u; ++wait) {
        if (counter.load(std::memory_order_acquire) == 0u) return;
        if (wait < 16u) {
            SwitchToThread();
        } else {
            Sleep(1);
        }
    }
}

void DrainActiveIatCalls() noexcept {
    DrainActiveCount(g_iat_active_calls);
}

void DrainActiveSeqCalls() noexcept {
    DrainActiveCount(g_seq_active_calls);
}

void DrainActiveFfCalls() noexcept {
    DrainActiveCount(g_ff_active_calls);
}

bool IsTrustedSystemFileApiModule(const char* mod_name) noexcept {
    if (!mod_name || !mod_name[0]) return false;
    auto eq_ci = [](const char* a, const char* b) noexcept {
        while (*a && *b) {
            char ca = (*a >= 'A' && *a <= 'Z') ? static_cast<char>(*a + 32) : *a;
            char cb = (*b >= 'A' && *b <= 'Z') ? static_cast<char>(*b + 32) : *b;
            if (ca != cb) return false;
            ++a;
            ++b;
        }
        return *a == '\0' && *b == '\0';
    };
    auto starts_ci = [](const char* a, const char* prefix) noexcept {
        while (*prefix) {
            if (!*a) return false;
            char ca = (*a >= 'A' && *a <= 'Z') ? static_cast<char>(*a + 32) : *a;
            char cb = (*prefix >= 'A' && *prefix <= 'Z') ? static_cast<char>(*prefix + 32) : *prefix;
            if (ca != cb) return false;
            ++a;
            ++prefix;
        }
        return true;
    };
    return eq_ci(mod_name, "kernel32.dll") ||
           eq_ci(mod_name, "kernelbase.dll") ||
           eq_ci(mod_name, "ntdll.dll") ||
           starts_ci(mod_name, "api-ms-win-") ||
           starts_ci(mod_name, "ext-ms-win-");
}

std::string NormalizePathLower(std::string_view src) {
    std::string out;
    out.reserve(src.size() + 1u);
    bool prev_sep = false;
    for (char raw : src) {
        char ch = (raw == '/') ? '\\' : raw;
        if (ch == '\\') {
            if (prev_sep) continue;
            prev_sep = true;
        } else {
            prev_sep = false;
            if (ch >= 'A' && ch <= 'Z') ch = static_cast<char>(ch + 32);
        }
        out.push_back(ch);
    }
    return out;
}

std::string NormalizeDirPrefixLower(std::string_view src) {
    std::string out = NormalizePathLower(src);
    if (!out.empty() && out.back() != '\\') {
        out.push_back('\\');
    }
    return out;
}

bool ContainsSaveGamesPathW(LPCWSTR path) noexcept {
    if (!path) return false;
    static constexpr char kNeedle[] = "save games";
    constexpr size_t kNeedleLen = sizeof(kNeedle) - 1u;
    for (const wchar_t* p = path; *p; ++p) {
        if (*p == L'\\' || *p == L'/') {
            const wchar_t* q = p + 1;
            size_t k = 0;
            for (; k < kNeedleLen && q[k]; ++k) {
                wchar_t wc = q[k];
                if (wc >= L'A' && wc <= L'Z') wc = static_cast<wchar_t>(wc + 32);
                if (wc != static_cast<wchar_t>(kNeedle[k])) break;
            }
            if (k == kNeedleLen && (q[k] == L'\\' || q[k] == L'/' || q[k] == L'\0')) {
                return true;
            }
        }
    }
    return false;
}

bool HasPathSeg(const char* norm, size_t nlen, const char* seg) {
    size_t slen = std::strlen(seg);
    const char* p = norm;
    while ((p = std::strchr(p, '\\')) != nullptr) {
        size_t rem = nlen - static_cast<size_t>((p + 1) - norm);
        if (rem >= slen && std::memcmp(p + 1, seg, slen) == 0) {
            if (rem == slen || p[1 + slen] == '\\') return true;
        }
        ++p;
    }
    return false;
}

inline bool IsDeniedSegmentFast(const char* seg, size_t len) noexcept {
    if (len == 0u) return false;
    switch (seg[0]) {
        case '.':
            return (len == 1u) || (len >= 2u && seg[1] == '.');
        case 'c':
            return (len == 5u && std::memcmp(seg, "cache", 5u) == 0) ||
                   (len == 7u && std::memcmp(seg, "crashes", 7u) == 0);
        case 'd':
            return (len == 5u && std::memcmp(seg, "dumps", 5u) == 0);
        case 'f':
            return (len == 5u && std::memcmp(seg, "fonts", 5u) == 0);
        case 'l':
            return (len == 4u && std::memcmp(seg, "logs", 4u) == 0);
        case 'p':
            return (len == 7u  && std::memcmp(seg, "plugins", 7u) == 0) ||
                   (len == 8u  && std::memcmp(seg, "playsets", 8u) == 0) ||
                   (len == 16u && std::memcmp(seg, "pops_filestorage", 16u) == 0) ||
                   (len == 17u && std::memcmp(seg, "pdx_online_assets", 17u) == 0);
        case 's':
            return (len == 10u && std::memcmp(seg, "save games", 10u) == 0) ||
                   (len == 11u && (std::memcmp(seg, "shadercache", 11u) == 0 ||
                                   std::memcmp(seg, "screenshots", 11u) == 0)) ||
                   (len == 12u && std::memcmp(seg, "shader_cache", 12u) == 0);
        default:
            return false;
    }
}

inline bool ContainsDeniedKeywordSinglePass(const char* s, size_t len) noexcept {
    // Single-pass scan for non-extension denied substrings:
    // "flagfiles"(9), "settings.txt"(12), "dlc_load.json"(13), "continue_game.json"(18),
    // "pdx_settings"(12), "dlc_signature"(13), "shader_cache"(12), "playsets"(8).
    if (len < 8u) return false;
    for (size_t i = 0u; i + 8u <= len; ++i) {
        const size_t rem = len - i;
        switch (s[i]) {
            case 'p':
                if (std::memcmp(s + i, "playsets", 8u) == 0) return true;
                if (rem >= 12u && std::memcmp(s + i, "pdx_settings", 12u) == 0) return true;
                break;
            case 'f':
                if (rem >= 9u && std::memcmp(s + i, "flagfiles", 9u) == 0) return true;
                break;
            case 's':
                if (rem >= 12u && (std::memcmp(s + i, "settings.txt", 12u) == 0 ||
                                   std::memcmp(s + i, "shader_cache", 12u) == 0)) return true;
                break;
            case 'd':
                if (rem >= 13u && (std::memcmp(s + i, "dlc_load.json", 13u) == 0 ||
                                   std::memcmp(s + i, "dlc_signature", 13u) == 0)) return true;
                break;
            case 'c':
                if (rem >= 18u && std::memcmp(s + i, "continue_game.json", 18u) == 0) return true;
                break;
            default:
                break;
        }
    }
    return false;
}

inline bool IsDeniedExtensionFast(const char* ext, size_t elen, bool allow_readonly_dds) noexcept {
    switch (elen) {
        case 2u:
            return ext[0] == 'v' && ext[1] == '3';
        case 3u:
            switch (ext[0]) {
                case 'c': return (ext[1] == 's' && ext[2] == 'o') || (ext[1] == 'k' && ext[2] == '3');
                case 'd': return !allow_readonly_dds && ext[1] == 'd' && ext[2] == 's';
                case 'e': return ext[1] == 'u' && (ext[2] == '4' || ext[2] == '5');
                case 'f': return (ext[1] == 'n' && ext[2] == 't') || (ext[1] == 'x' && ext[2] == 'c');
                case 'l': return ext[1] == 'o' && ext[2] == 'g';
                case 'o': return ext[1] == 't' && ext[2] == 'f';
                case 's': return (ext[1] == 'p' && ext[2] == 'v') || (ext[1] == 'a' && ext[2] == 'v');
                case 't': return (ext[1] == 't' && ext[2] == 'f') || (ext[1] == 'm' && ext[2] == 'p');
                default:  return false;
            }
        case 4u:
            switch (ext[0]) {
                case 'd': return std::memcmp(ext, "dxbc", 4u) == 0;
                case 'h': return std::memcmp(ext, "hoi4", 4u) == 0;
                case 'j': return std::memcmp(ext, "json", 4u) == 0;
                case 'r': return std::memcmp(ext, "rome", 4u) == 0;
                default:  return false;
            }
        case 5u:
            return ext[0] == 'c' && std::memcmp(ext, "cache", 5u) == 0;
        case 6u:
            return ext[0] == 's' && std::memcmp(ext, "sqlite", 6u) == 0;
        default:
            return false;
    }
}

bool IsAllowedUserSubdir(const char* sub) noexcept {
    switch (sub[0]) {
        case 'c':
            return std::strncmp(sub, "common\\", 7u) == 0 ||
                   std::strncmp(sub, "customizable_localization\\", 26u) == 0;
        case 'd':
            return std::strncmp(sub, "decisions\\", 10u) == 0 ||
                   std::strncmp(sub, "dlc\\", 4u) == 0;
        case 'e':
            return std::strncmp(sub, "events\\", 7u) == 0;
        case 'h':
            return std::strncmp(sub, "history\\", 8u) == 0 ||
                   std::strncmp(sub, "hints\\", 6u) == 0;
        case 'i':
            return std::strncmp(sub, "interface\\", 10u) == 0;
        case 'l':
            return std::strncmp(sub, "localisation\\", 13u) == 0 ||
                   std::strncmp(sub, "loadingscreens\\", 15u) == 0;
        case 'm':
            return std::strncmp(sub, "mod\\", 4u) == 0 ||
                   std::strncmp(sub, "missions\\", 9u) == 0 ||
                   std::strncmp(sub, "music\\", 6u) == 0;
        case 's':
            return std::strncmp(sub, "sound\\", 6u) == 0 ||
                   std::strncmp(sub, "scripted_effects\\", 17u) == 0 ||
                   std::strncmp(sub, "scripted_triggers\\", 18u) == 0;
        case 't':
            return std::strncmp(sub, "tutorial\\", 9u) == 0;
        default:
            return false;
    }
}

inline int64_t FastFileTimeToUnix(const FILETIME& ft, FallbackFileTimeFn fallback_fn) {
    uint64_t ticks = (static_cast<uint64_t>(ft.dwHighDateTime) << 32) | ft.dwLowDateTime;
    constexpr uint64_t kUnixEpochTicks = 116444736000000000ULL;
    if (ticks >= kUnixEpochTicks) {
        return static_cast<int64_t>((ticks - kUnixEpochTicks) / 10000000ULL);
    }
    return fallback_fn ? fallback_fn(&ft) : -1;
}

CachedDir* ScanDirectoryOneShot(std::string_view parent_orig, bool& out_can_cache) {
    out_can_cache = false;
    wchar_t wpat[1040];
    if (parent_orig.size() + 3 >= 1030) return nullptr;
    for (size_t i = 0; i < parent_orig.size(); ++i) {
        wpat[i] = static_cast<wchar_t>(static_cast<uint8_t>(parent_orig[i]));
    }
    size_t wn = parent_orig.size();
    wpat[wn++] = L'\\';
    wpat[wn++] = L'*';
    wpat[wn]   = L'\0';

    WIN32_FIND_DATAW ffd{};
    HANDLE h = FindFirstFileExW(wpat, FindExInfoBasic, &ffd, FindExSearchNameMatch,
                                nullptr, FIND_FIRST_EX_LARGE_FETCH);
    if (h == INVALID_HANDLE_VALUE) {
        DWORD err = GetLastError();
        if (err == ERROR_FILE_NOT_FOUND || err == ERROR_PATH_NOT_FOUND) {
            auto* d = new CachedDir();
            d->exists = false;
            d->dir_err = err;
            out_can_cache = true;
            return d;
        }
        return nullptr;
    }

    auto* d = new CachedDir();
    d->exists = true;
    d->entries.reserve(64);
    do {
        const wchar_t* nm = ffd.cFileName;
        if (nm[0] == L'.' && (nm[1] == L'\0' || (nm[1] == L'.' && nm[2] == L'\0'))) continue;
        char ascii_lower[260];
        size_t alen = 0;
        bool pure_ascii = true;
        bool too_long_ascii = false;
        for (const wchar_t* wp = nm; *wp; ++wp) {
            wchar_t wc = *wp;
            if (wc >= 0x80u) { pure_ascii = false; break; }
            if (alen >= 259u) { too_long_ascii = true; break; }
            uint8_t c = static_cast<uint8_t>(wc);
            if (c >= 'A' && c <= 'Z') c = static_cast<uint8_t>(c + 32);
            ascii_lower[alen++] = static_cast<char>(c);
        }
        if (too_long_ascii) {
            d->has_case_collision = true;
            continue;
        }
        if (!pure_ascii || alen == 0u) continue;
        ascii_lower[alen] = '\0';

        CachedFileEntry fe{};
        fe.attrs     = ffd.dwFileAttributes;
        fe.filesize  = (static_cast<int64_t>(ffd.nFileSizeHigh) << 32) | static_cast<int64_t>(ffd.nFileSizeLow);
        fe.ft_create = ffd.ftCreationTime;
        fe.ft_access = ffd.ftLastAccessTime;
        fe.ft_write  = ffd.ftLastWriteTime;
        auto ins = d->entries.emplace(std::string(ascii_lower, alen), fe);
        if (!ins.second) {
            d->has_case_collision = true;
        }
    } while (FindNextFileW(h, &ffd));
    FindClose(h);

    out_can_cache = true;
    return d;
}

}

struct PhysfsVfsCache::Impl {
    static constexpr size_t kShardCount = 64u;

    struct alignas(64) DirShard {
        SRWLOCK  lock = SRWLOCK_INIT;
        uint64_t inv_epoch = 0;
        std::unordered_map<std::string, CachedDir*, TransparentSvHash, TransparentSvEq> dir_cache;
    };

    SRWLOCK                                  config_lock = SRWLOCK_INIT;
    std::atomic<const VfsPathPolicy*>        active_policy{nullptr};
    std::vector<std::unique_ptr<VfsPathPolicy>> owned_policies;
    DirShard                                 shards[kShardCount];

    Impl() {
        auto init_pol = std::make_unique<VfsPathPolicy>();
        active_policy.store(init_pol.get(), std::memory_order_release);
        owned_policies.push_back(std::move(init_pol));
    }

    inline DirShard& ShardFor(std::string_view dir_lower) noexcept {
        const uint64_t h = eng::algo::HashStringView64(dir_lower);
        return shards[(h ^ (h >> 16)) & (kShardCount - 1u)];
    }

    void ClearAllShards(std::atomic<uint32_t>& dirs_cached) noexcept {
        for (size_t i = 0; i < kShardCount; ++i) {
            AcquireSRWLockExclusive(&shards[i].lock);
            ++shards[i].inv_epoch;
            for (auto& kv : shards[i].dir_cache) {
                delete kv.second;
            }
            shards[i].dir_cache.clear();
            ReleaseSRWLockExclusive(&shards[i].lock);
        }
        dirs_cached.store(0u, std::memory_order_relaxed);
    }

    static bool NormalizeAndCheck(const VfsPathPolicy& policy,
                                  const char* fname,
                                  char (&norm)[1024], char (&orig)[1024],
                                  std::string_view& out_parent_lower,
                                  std::string_view& out_parent_orig,
                                  std::string_view& out_base_lower) {
        if (!fname) return false;
        size_t nlen = 0u;
        size_t last_sep_pos = 0u;
        size_t last_dot_pos = 0u;
        bool prev_sep = false;
        for (const char* p = fname; *p; ++p) {
            uint8_t c = static_cast<uint8_t>(*p);
            if (c >= 0x80u || c < 0x20u) return false;
            if (c == '*' || c == '?' || c == '~') return false;
            if (c == ':' && nlen != 1u) return false;
            uint8_t lc = c;
            if (c == '/' || c == '\\') {
                if (prev_sep) continue;
                c = '\\';
                lc = '\\';
                prev_sep = true;
                last_sep_pos = nlen;
            } else {
                prev_sep = false;
                if (lc >= 'A' && lc <= 'Z') lc = static_cast<uint8_t>(lc + 32);
                else if (lc == '.') last_dot_pos = nlen;
            }
            if (nlen >= 1000u) return false;
            orig[nlen] = static_cast<char>(c);
            norm[nlen] = static_cast<char>(lc);
            ++nlen;
        }
        while (nlen > 3u && norm[nlen - 1] == '\\') --nlen;
        if (nlen < 4u) return false;
        if (!(norm[0] >= 'a' && norm[0] <= 'z' && norm[1] == ':' && norm[2] == '\\')) return false;
        norm[nlen] = '\0';
        orig[nlen] = '\0';

        // Recompute last_sep_pos if trailing slashes were trimmed.
        if (last_sep_pos >= nlen) {
            const char* ls = std::strrchr(norm, '\\');
            if (!ls || ls <= norm + 2) return false;
            last_sep_pos = static_cast<size_t>(ls - norm);
        }
        if (last_sep_pos <= 2u) return false;

        const size_t plen = last_sep_pos;
        const char*  bptr = norm + last_sep_pos + 1u;
        const size_t blen = nlen - plen - 1u;
        if (blen == 0u || bptr[blen - 1u] == '.' || bptr[blen - 1u] == ' ') return false;

        // O(1) suffix-extension switch via last_dot_pos on basename.
        if (last_dot_pos > last_sep_pos && last_dot_pos + 1u < nlen) {
            const char*  ext  = norm + last_dot_pos + 1u;
            const size_t elen = nlen - (last_dot_pos + 1u);
            if (IsDeniedExtensionFast(ext, elen, policy.allow_readonly_dds)) {
                return false;
            }
        }

        // Single-pass segment scan using first-char prefix table (replaces ~40 HasPathSeg/strstr calls).
        size_t seg_start = 3u;
        while (seg_start < nlen) {
            size_t seg_end = seg_start;
            while (seg_end < nlen && norm[seg_end] != '\\') ++seg_end;
            const size_t slen = seg_end - seg_start;
            if (IsDeniedSegmentFast(norm + seg_start, slen)) return false;
            seg_start = seg_end + 1u;
        }
        if (ContainsDeniedKeywordSinglePass(norm + 3u, nlen - 3u)) return false;

        for (const auto& seg : policy.extra_deny_segments) {
            if (!seg.empty() && HasPathSeg(norm, nlen, seg.c_str())) return false;
        }
        for (const auto& sub : policy.extra_deny_substrings) {
            if (!sub.empty() && std::strstr(norm, sub.c_str())) return false;
        }

        bool allowed = false;
        if (!policy.user_dir_lower.empty()) {
            size_t ulen = policy.user_dir_lower.size();
            if (nlen + 1 == ulen && std::memcmp(norm, policy.user_dir_lower.data(), nlen) == 0) {
                return false;
            }
            if (nlen >= ulen && std::memcmp(norm, policy.user_dir_lower.data(), ulen) == 0) {
                if (!IsAllowedUserSubdir(norm + ulen)) return false;
                allowed = true;
            }
        }
        if (!allowed) {
            if (!policy.game_dir_lower.empty() && nlen >= policy.game_dir_lower.size() &&
                std::memcmp(norm, policy.game_dir_lower.data(), policy.game_dir_lower.size()) == 0) {
                allowed = true;
            } else if ((!policy.workshop_marker.empty() && std::strstr(norm, policy.workshop_marker.c_str())) ||
                       (!policy.user_mod_marker.empty() && std::strstr(norm, policy.user_mod_marker.c_str()))) {
                allowed = true;
            } else if (!policy.user_root_marker.empty()) {
                if (const char* uroot = std::strstr(norm, policy.user_root_marker.c_str())) {
                    allowed = IsAllowedUserSubdir(uroot + policy.user_root_marker.size());
                }
            }
        }
        if (!allowed) return false;

        out_parent_lower = std::string_view(norm, plen);
        out_parent_orig  = std::string_view(orig, plen);
        out_base_lower   = std::string_view(bptr, blen);
        return true;
    }

    enum class LookupResult : uint8_t {
        Miss   = 0,
        Found  = 1,
        NegHit = 2
    };

    LookupResult LookupEntry(const char* fname,
                             const std::atomic<bool>& startup_done,
                             std::atomic<uint32_t>& dirs_cached,
                             std::atomic<uint32_t>& peak_dirs_cached,
                             CachedFileEntry& out_entry,
                             FallbackFileTimeFn* out_fb,
                             uint32_t& out_win_err) {
        out_win_err = ERROR_FILE_NOT_FOUND;
        if (!fname || startup_done.load(std::memory_order_acquire)) return LookupResult::Miss;

        const VfsPathPolicy* pol = active_policy.load(std::memory_order_acquire);
        if (!pol) return LookupResult::Miss;

        char norm[1024], orig[1024];
        std::string_view parent_lower, parent_orig, base;
        if (!NormalizeAndCheck(*pol, fname, norm, orig, parent_lower, parent_orig, base)) {
            return LookupResult::Miss;
        }

        DirShard& sh = ShardFor(parent_lower);
        uint64_t scan_ep = 0u;
        {
            AcquireSRWLockShared(&sh.lock);
            if (startup_done.load(std::memory_order_acquire)) {
                ReleaseSRWLockShared(&sh.lock);
                return LookupResult::Miss;
            }
            auto it = sh.dir_cache.find(parent_lower);
            if (it != sh.dir_cache.end()) {
                const CachedDir* dir = it->second;
                if (!dir || dir->has_case_collision) {
                    ReleaseSRWLockShared(&sh.lock);
                    return LookupResult::Miss;
                }
                if (!dir->exists) {
                    out_win_err = dir->dir_err;
                    ReleaseSRWLockShared(&sh.lock);
                    return LookupResult::NegHit;
                }
                auto fit = dir->entries.find(base);
                if (fit == dir->entries.end()) {
                    out_win_err = ERROR_FILE_NOT_FOUND;
                    ReleaseSRWLockShared(&sh.lock);
                    return LookupResult::NegHit;
                }
                out_entry = fit->second;
                if (out_fb) *out_fb = pol->fallback_ft_to_unix;
                ReleaseSRWLockShared(&sh.lock);
                if (out_entry.attrs & FILE_ATTRIBUTE_REPARSE_POINT) {
                    return LookupResult::Miss;
                }
                out_win_err = ERROR_SUCCESS;
                return LookupResult::Found;
            }
            scan_ep = sh.inv_epoch;
            ReleaseSRWLockShared(&sh.lock);
        }

        // Ancestor negative-pruning (acquires at most one shard lock at a time -> deadlock-free):
        // if any cached ancestor directory does not exist, or exists without the next child
        // segment (and no case collision), the probed subtree is absent with zero Win32 syscalls.
        size_t cut = parent_lower.size();
        while (cut > 3u) {
            size_t slash = parent_lower.rfind('\\', cut - 1u);
            if (slash == std::string_view::npos || slash <= 2u) break;
            const std::string_view anc_dir   = parent_lower.substr(0u, slash);
            const std::string_view child_seg = parent_lower.substr(slash + 1u, cut - slash - 1u);
            DirShard& ash = ShardFor(anc_dir);
            AcquireSRWLockShared(&ash.lock);
            if (startup_done.load(std::memory_order_acquire)) {
                ReleaseSRWLockShared(&ash.lock);
                return LookupResult::Miss;
            }
            auto ait = ash.dir_cache.find(anc_dir);
            if (ait != ash.dir_cache.end()) {
                const CachedDir* ad = ait->second;
                if (ad && !ad->has_case_collision) {
                    if (!ad->exists) {
                        ReleaseSRWLockShared(&ash.lock);
                        out_win_err = ERROR_PATH_NOT_FOUND;
                        return LookupResult::NegHit;
                    }
                    if (!child_seg.empty() && ad->entries.find(child_seg) == ad->entries.end()) {
                        ReleaseSRWLockShared(&ash.lock);
                        out_win_err = ERROR_PATH_NOT_FOUND;
                        return LookupResult::NegHit;
                    }
                }
                ReleaseSRWLockShared(&ash.lock);
                break;
            }
            ReleaseSRWLockShared(&ash.lock);
            cut = slash;
        }

        bool can_cache = false;
        CachedDir* scanned = ScanDirectoryOneShot(parent_orig, can_cache);
        if (!can_cache || !scanned) return LookupResult::Miss;

        AcquireSRWLockExclusive(&sh.lock);
        if (startup_done.load(std::memory_order_acquire) || sh.inv_epoch != scan_ep) {
            ReleaseSRWLockExclusive(&sh.lock);
            delete scanned;
            return LookupResult::Miss;
        }
        CachedDir* dir = nullptr;
        auto ins = sh.dir_cache.emplace(std::string(parent_lower), scanned);
        if (ins.second) {
            dir = scanned;
            const uint32_t cur = dirs_cached.fetch_add(1u, std::memory_order_relaxed) + 1u;
            uint32_t pk = peak_dirs_cached.load(std::memory_order_relaxed);
            while (cur > pk && !peak_dirs_cached.compare_exchange_weak(pk, cur, std::memory_order_relaxed)) {}
        } else {
            dir = ins.first->second;
            delete scanned;
        }
        LookupResult res = LookupResult::Miss;
        if (!dir->has_case_collision) {
            if (!dir->exists) {
                out_win_err = dir->dir_err;
                res = LookupResult::NegHit;
            } else {
                auto fit = dir->entries.find(base);
                if (fit == dir->entries.end()) {
                    out_win_err = ERROR_FILE_NOT_FOUND;
                    res = LookupResult::NegHit;
                } else if ((fit->second.attrs & FILE_ATTRIBUTE_REPARSE_POINT) == 0) {
                    out_entry = fit->second;
                    if (out_fb) *out_fb = pol->fallback_ft_to_unix;
                    out_win_err = ERROR_SUCCESS;
                    res = LookupResult::Found;
                }
            }
        }
        ReleaseSRWLockExclusive(&sh.lock);
        return res;
    }

    ~Impl() {
        for (size_t i = 0; i < kShardCount; ++i) {
            for (auto& kv : shards[i].dir_cache) {
                delete kv.second;
            }
            shards[i].dir_cache.clear();
        }
    }
};

PhysfsVfsCache::PhysfsVfsCache() : impl_(new Impl()) {}

PhysfsVfsCache::~PhysfsVfsCache() {
    PhysfsVfsCache* expected = this;
    const bool was_attached = g_iat_vfs_cache.compare_exchange_strong(
        expected, nullptr, std::memory_order_seq_cst, std::memory_order_acquire);
    if (was_attached) {
        g_iat_startup_done.store(true, std::memory_order_release);
        g_iat_install_tick_ms.store(0u, std::memory_order_release);
    }
    PhysfsVfsCache* expected_seq = this;
    const bool was_seq_attached = g_seq_cache.compare_exchange_strong(
        expected_seq, nullptr, std::memory_order_seq_cst, std::memory_order_acquire);
    if (was_seq_attached) {
        g_seq_startup_done.store(true, std::memory_order_release);
    }
    PhysfsVfsCache* expected_ff = this;
    const bool was_ff_attached = g_ff_cache.compare_exchange_strong(
        expected_ff, nullptr, std::memory_order_seq_cst, std::memory_order_acquire);
    if (was_ff_attached) {
        g_ff_startup_done.store(true, std::memory_order_release);
    }
    if (was_attached || g_orig_get_file_attr_ex_w.load(std::memory_order_acquire) != nullptr) {
        DrainActiveIatCalls();
    }
    if (was_seq_attached || g_orig_create_file_w.load(std::memory_order_acquire) != nullptr) {
        DrainActiveSeqCalls();
    }
    if (was_ff_attached || g_orig_find_first_file_w.load(std::memory_order_acquire) != nullptr) {
        DrainActiveFfCalls();
    }
    delete impl_;
    impl_ = nullptr;
}

void PhysfsVfsCache::Configure(const VfsPathPolicy& policy) {
    auto next_pol = std::make_unique<VfsPathPolicy>(policy);
    next_pol->game_dir_lower   = NormalizeDirPrefixLower(next_pol->game_dir_lower);
    next_pol->user_dir_lower   = NormalizeDirPrefixLower(next_pol->user_dir_lower);
    next_pol->workshop_marker  = NormalizePathLower(next_pol->workshop_marker);
    next_pol->user_mod_marker  = NormalizePathLower(next_pol->user_mod_marker);
    next_pol->user_root_marker = NormalizeDirPrefixLower(next_pol->user_root_marker);
    for (auto& seg : next_pol->extra_deny_segments) {
        seg = NormalizePathLower(seg);
    }
    for (auto& sub : next_pol->extra_deny_substrings) {
        sub = NormalizePathLower(sub);
    }

    AcquireSRWLockExclusive(&impl_->config_lock);
    impl_->ClearAllShards(dirs_cached_);
    peak_dirs_cached_.store(0u, std::memory_order_relaxed);
    const VfsPathPolicy* raw = next_pol.get();
    impl_->owned_policies.push_back(std::move(next_pol));
    impl_->active_policy.store(raw, std::memory_order_release);
    startup_done_.store(false, std::memory_order_release);
    if (g_iat_vfs_cache.load(std::memory_order_acquire) == this) {
        g_iat_startup_done.store(false, std::memory_order_release);
    }
    if (g_seq_cache.load(std::memory_order_acquire) == this) {
        g_seq_startup_done.store(false, std::memory_order_release);
    }
    if (g_ff_cache.load(std::memory_order_acquire) == this) {
        g_ff_startup_done.store(false, std::memory_order_release);
    }
    ReleaseSRWLockExclusive(&impl_->config_lock);
}

bool PhysfsVfsCache::TryStat(const char* fname,
                             PhysfsStat* st,
                             int& out_ret,
                             bool& out_is_neg,
                             uint32_t& out_win_err) {
    out_is_neg = false;
    out_win_err = ERROR_FILE_NOT_FOUND;
    if (!st) return false;

    CachedFileEntry fe{};
    FallbackFileTimeFn fb_ft = nullptr;
    uint32_t win_err = ERROR_FILE_NOT_FOUND;
    const auto res = impl_->LookupEntry(
        fname, startup_done_, dirs_cached_, peak_dirs_cached_, fe, &fb_ft, win_err);
    if (res == Impl::LookupResult::Miss) return false;
    if (res == Impl::LookupResult::NegHit) {
        out_ret = 0;
        out_is_neg = true;
        out_win_err = win_err;
        return true;
    }

    st->modtime    = FastFileTimeToUnix(fe.ft_write, fb_ft);
    st->createtime = FastFileTimeToUnix(fe.ft_create, fb_ft);
    st->accesstime = FastFileTimeToUnix(fe.ft_access, fb_ft);
    st->readonly   = (fe.attrs & FILE_ATTRIBUTE_READONLY) ? 1 : 0;
    if (fe.attrs & FILE_ATTRIBUTE_DIRECTORY) {
        st->filesize = 0;
        st->filetype = 1;
    } else if (fe.attrs & 0x1040u) {
        st->filesize = fe.filesize;
        st->filetype = 3;
    } else {
        st->filesize = fe.filesize;
        st->filetype = 0;
    }
    out_ret = 1;
    return true;
}

bool PhysfsVfsCache::TryGetFileAttributesEx(const char* fname,
                                            void* out_win32_attr_data,
                                            uint32_t& out_win_err) {
    out_win_err = ERROR_FILE_NOT_FOUND;
    if (!out_win32_attr_data) return false;

    CachedFileEntry fe{};
    uint32_t win_err = ERROR_FILE_NOT_FOUND;
    const auto res = impl_->LookupEntry(
        fname, startup_done_, dirs_cached_, peak_dirs_cached_, fe, nullptr, win_err);
    if (res == Impl::LookupResult::Miss) return false;
    getattr_hits_.fetch_add(1u, std::memory_order_relaxed);
    if (res == Impl::LookupResult::NegHit) {
        out_win_err = win_err;
        return true;
    }

    auto* out = static_cast<WIN32_FILE_ATTRIBUTE_DATA*>(out_win32_attr_data);
    out->dwFileAttributes = fe.attrs;
    out->ftCreationTime   = fe.ft_create;
    out->ftLastAccessTime = fe.ft_access;
    out->ftLastWriteTime  = fe.ft_write;
    const uint64_t fsz = (fe.attrs & FILE_ATTRIBUTE_DIRECTORY)
                             ? 0ULL
                             : ((fe.filesize > 0) ? static_cast<uint64_t>(fe.filesize) : 0ULL);
    out->nFileSizeHigh = static_cast<DWORD>(fsz >> 32);
    out->nFileSizeLow  = static_cast<DWORD>(fsz & 0xFFFFFFFFULL);
    out_win_err = ERROR_SUCCESS;
    return true;
}

bool PhysfsVfsCache::TryNegativeOpenW(const wchar_t* wfname, uint32_t& out_win_err) {
    out_win_err = ERROR_FILE_NOT_FOUND;
    if (!wfname || startup_done_.load(std::memory_order_acquire)) return false;

    char ascii[1024];
    size_t n = 0u;
    for (const wchar_t* p = wfname; *p; ++p) {
        const wchar_t wc = *p;
        if (wc >= 0x80u || wc < 0x20u || n >= 1000u) return false;
        ascii[n++] = static_cast<char>(wc);
    }
    if (n < 4u) return false;
    ascii[n] = '\0';

    CachedFileEntry fe{};
    uint32_t win_err = ERROR_FILE_NOT_FOUND;
    const auto res = impl_->LookupEntry(
        ascii, startup_done_, dirs_cached_, peak_dirs_cached_, fe, nullptr, win_err);
    if (res != Impl::LookupResult::NegHit) return false;

    out_win_err = win_err;
    createfile_neg_hits_.fetch_add(1u, std::memory_order_relaxed);
    return true;
}

bool PhysfsVfsCache::TryNegativeDirEnumW(const wchar_t* wpattern, uint32_t& out_win_err) {
    out_win_err = ERROR_PATH_NOT_FOUND;
    if (!wpattern || startup_done_.load(std::memory_order_acquire)) return false;

    char ascii[1024];
    size_t n = 0u;
    for (const wchar_t* p = wpattern; *p; ++p) {
        const wchar_t wc = *p;
        if (wc >= 0x80u || wc < 0x20u || n >= 1000u) return false;
        ascii[n++] = static_cast<char>(wc);
    }
    // Only handle directory wildcard enumerations ending with "\*" or "/*"
    if (n < 6u || ascii[n - 1u] != '*' || (ascii[n - 2u] != '\\' && ascii[n - 2u] != '/')) {
        return false;
    }
    n -= 2u;
    while (n > 3u && (ascii[n - 1u] == '\\' || ascii[n - 1u] == '/')) {
        --n;
    }
    if (n < 4u) return false;
    ascii[n] = '\0';

    CachedFileEntry fe{};
    uint32_t win_err = ERROR_PATH_NOT_FOUND;
    const auto res = impl_->LookupEntry(
        ascii, startup_done_, dirs_cached_, peak_dirs_cached_, fe, nullptr, win_err);
    if (res != Impl::LookupResult::NegHit) return false;

    out_win_err = ERROR_PATH_NOT_FOUND;
    findfirst_neg_hits_.fetch_add(1u, std::memory_order_relaxed);
    return true;
}

void PhysfsVfsCache::InvalidatePath(const char* fname) {
    if (!fname || startup_done_.load(std::memory_order_acquire)) return;
    const VfsPathPolicy* pol = impl_->active_policy.load(std::memory_order_acquire);
    if (!pol) return;

    char norm[1024], orig[1024];
    std::string_view parent_lower, parent_orig, base;
    if (!Impl::NormalizeAndCheck(*pol, fname, norm, orig, parent_lower, parent_orig, base)) {
        return;
    }

    auto erase_one = [&](std::string_view key) {
        Impl::DirShard& sh = impl_->ShardFor(key);
        AcquireSRWLockExclusive(&sh.lock);
        if (!startup_done_.load(std::memory_order_acquire)) {
            ++sh.inv_epoch;
            auto it = sh.dir_cache.find(key);
            if (it != sh.dir_cache.end()) {
                delete it->second;
                sh.dir_cache.erase(it);
                dirs_cached_.fetch_sub(1u, std::memory_order_relaxed);
            }
        }
        ReleaseSRWLockExclusive(&sh.lock);
    };

    erase_one(std::string_view(norm));
    erase_one(parent_lower);
    size_t cut = parent_lower.size();
    while (cut > 3u) {
        size_t slash = parent_lower.rfind('\\', cut - 1u);
        if (slash == std::string_view::npos || slash <= 2u) break;
        erase_one(parent_lower.substr(0u, slash));
        cut = slash;
    }
}

void PhysfsVfsCache::InvalidatePathW(const wchar_t* wfname) {
    if (!wfname || startup_done_.load(std::memory_order_acquire)) return;
    char ascii[1024];
    size_t n = 0u;
    for (const wchar_t* p = wfname; *p; ++p) {
        const wchar_t wc = *p;
        if (wc >= 0x80u || wc < 0x20u || n >= 1000u) return;
        ascii[n++] = static_cast<char>(wc);
    }
    if (n < 4u) return;
    ascii[n] = '\0';
    InvalidatePath(ascii);
}

void PhysfsVfsCache::InvalidateAll() {
    impl_->ClearAllShards(dirs_cached_);
}

void PhysfsVfsCache::ReclaimAfterStartup() {
    if (g_iat_vfs_cache.load(std::memory_order_acquire) == this) {
        g_iat_startup_done.store(true, std::memory_order_release);
    }
    if (g_seq_cache.load(std::memory_order_acquire) == this) {
        g_seq_startup_done.store(true, std::memory_order_release);
    }
    if (g_ff_cache.load(std::memory_order_acquire) == this) {
        g_ff_startup_done.store(true, std::memory_order_release);
    }
    if (startup_done_.exchange(true, std::memory_order_acq_rel)) return;
    impl_->ClearAllShards(dirs_cached_);
}

void PhysfsVfsCache::ReclaimNow() {
    if (g_iat_vfs_cache.load(std::memory_order_acquire) == this) {
        g_iat_startup_done.store(true, std::memory_order_release);
    }
    if (g_seq_cache.load(std::memory_order_acquire) == this) {
        g_seq_startup_done.store(true, std::memory_order_release);
    }
    if (g_ff_cache.load(std::memory_order_acquire) == this) {
        g_ff_startup_done.store(true, std::memory_order_release);
    }
    startup_done_.store(true, std::memory_order_release);
    impl_->ClearAllShards(dirs_cached_);
}

namespace {

struct ActiveIatCallGuard {
    ActiveIatCallGuard() noexcept {
        g_iat_active_calls.fetch_add(1u, std::memory_order_acq_rel);
    }
    ~ActiveIatCallGuard() noexcept {
        g_iat_active_calls.fetch_sub(1u, std::memory_order_release);
    }
    ActiveIatCallGuard(const ActiveIatCallGuard&) = delete;
    ActiveIatCallGuard& operator=(const ActiveIatCallGuard&) = delete;
};

BOOL WINAPI DetourGetFileAttributesExW(LPCWSTR lpFileName,
                                       GET_FILEEX_INFO_LEVELS fInfoLevelId,
                                       LPVOID lpFileInformation) {
    if (lpFileName) {
        if (const SaveGamesBarrierFn bar = g_save_games_barrier.load(std::memory_order_acquire)) {
            if (ContainsSaveGamesPathW(lpFileName)) {
                bar();
            }
        }
    }
    // Zero-RMW steady-state bypass BEFORE ActiveIatCallGuard atomic fetch_add/sub.
    if (g_iat_startup_done.load(std::memory_order_acquire) ||
        g_iat_vfs_cache.load(std::memory_order_acquire) == nullptr) {
        const FnGetFileAttributesExW orig_fn = g_orig_get_file_attr_ex_w.load(std::memory_order_acquire);
        return orig_fn
                   ? orig_fn(lpFileName, fInfoLevelId, lpFileInformation)
                   : FALSE;
    }
    {
        ActiveIatCallGuard guard;
        PhysfsVfsCache* cache = g_iat_vfs_cache.load(std::memory_order_acquire);
        if (cache && !cache->IsStartupDone()) {
            const ULONGLONG t0 = g_iat_install_tick_ms.load(std::memory_order_acquire);
            if (t0 != 0u && (GetTickCount64() - t0) >= kStartupAutoReclaimMs) {
                cache->ReclaimAfterStartup();
            } else if (ContainsSaveGamesPathW(lpFileName)) {
                cache->ReclaimAfterStartup();
            } else if (lpFileName && lpFileInformation && fInfoLevelId == GetFileExInfoStandard) {
                char utf8[1024]{};
                const int n = WideCharToMultiByte(CP_UTF8, 0, lpFileName, -1, utf8, static_cast<int>(sizeof(utf8)), nullptr, nullptr);
                if (n > 1) {
                    uint32_t win_err = ERROR_FILE_NOT_FOUND;
                    if (cache->TryGetFileAttributesEx(utf8, lpFileInformation, win_err)) {
                        if (win_err != ERROR_SUCCESS) {
                            SetLastError(win_err);
                            return FALSE;
                        }
                        return TRUE;
                    }
                }
            }
        } else if (cache && cache->IsStartupDone()) {
            g_iat_startup_done.store(true, std::memory_order_release);
        }
    }
    const FnGetFileAttributesExW orig_fn = g_orig_get_file_attr_ex_w.load(std::memory_order_acquire);
    return orig_fn
               ? orig_fn(lpFileName, fInfoLevelId, lpFileInformation)
               : FALSE;
}

struct PhysfsExportSpecEx {
    const char* plain;
    const char* mangled_prefix;
    size_t      mangled_len;
    bool        is_base;
    bool        is_freeze;
};

static void** GetSpecSlot(PhysfsExportsEx& ex, size_t idx) noexcept {
    switch (idx) {
        case 0: return &ex.base.set_buffer;
        case 1: return &ex.base.open_read;
        case 2: return &ex.base.read_bytes;
        case 3: return &ex.base.close_file;
        case 4: return &ex.base.file_length;
        case 5: return &ex.base.get_allocator;
        case 6: return &ex.base.freeze_config;
        case 7: return &ex.stat;
        case 8: return &ex.exists;
        case 9: return &ex.mount;
        default: return nullptr;
    }
}

static bool MatchPhysfsExportNameEx(const char* sym_name, const PhysfsExportSpecEx& spec) noexcept {
    if (!sym_name) return false;
    if (sym_name[0] == '?') {
        return std::strncmp(sym_name, spec.mangled_prefix, spec.mangled_len) == 0;
    }
    return std::strcmp(sym_name, spec.plain) == 0;
}

static PhysfsFreezeSig ParseFreezeConfigSig(const char* sym_name) noexcept {
    if (!sym_name || sym_name[0] != '?') return PhysfsFreezeSig::Unknown;
    const char* suffix = std::strstr(sym_name, "@@");
    if (!suffix) return PhysfsFreezeSig::Unknown;
    if (std::strcmp(suffix, "@@YA_N_N@Z") == 0) return PhysfsFreezeSig::BoolBool;
    if (std::strcmp(suffix, "@@YAX_N@Z") == 0)  return PhysfsFreezeSig::VoidBool;
    if (std::strcmp(suffix, "@@YA_NXZ") == 0)   return PhysfsFreezeSig::BoolVoid;
    if (std::strcmp(suffix, "@@YAXXZ") == 0)    return PhysfsFreezeSig::VoidVoid;
    return PhysfsFreezeSig::Unknown;
}

static bool ResolvePhysfsExportsExSeh(HMODULE hMod, PhysfsExportsEx& out, bool count_ex_fields) noexcept {
    static constexpr PhysfsExportSpecEx kSpecs[] = {
        { "PHYSFS_setBuffer",    "?PHYSFS_setBuffer@@",    sizeof("?PHYSFS_setBuffer@@") - 1u,    true,  false },
        { "PHYSFS_openRead",     "?PHYSFS_openRead@@",     sizeof("?PHYSFS_openRead@@") - 1u,     true,  false },
        { "PHYSFS_readBytes",    "?PHYSFS_readBytes@@",    sizeof("?PHYSFS_readBytes@@") - 1u,    true,  false },
        { "PHYSFS_close",        "?PHYSFS_close@@",        sizeof("?PHYSFS_close@@") - 1u,        true,  false },
        { "PHYSFS_fileLength",   "?PHYSFS_fileLength@@",   sizeof("?PHYSFS_fileLength@@") - 1u,   true,  false },
        { "PHYSFS_getAllocator", "?PHYSFS_getAllocator@@", sizeof("?PHYSFS_getAllocator@@") - 1u, true,  false },
        { "PHYSFS_freezeConfig", "?PHYSFS_freezeConfig@@", sizeof("?PHYSFS_freezeConfig@@") - 1u, true,  true  },
        { "PHYSFS_stat",         "?PHYSFS_stat@@",         sizeof("?PHYSFS_stat@@") - 1u,         false, false },
        { "PHYSFS_exists",       "?PHYSFS_exists@@",       sizeof("?PHYSFS_exists@@") - 1u,       false, false },
        { "PHYSFS_mount",        "?PHYSFS_mount@@",        sizeof("?PHYSFS_mount@@") - 1u,        false, false },
    };
    constexpr size_t kSpecCount = sizeof(kSpecs) / sizeof(kSpecs[0]);

    __try {
        const auto base = reinterpret_cast<uintptr_t>(hMod);
        const auto* dos = reinterpret_cast<const IMAGE_DOS_HEADER*>(base);
        if (!dos || dos->e_magic != IMAGE_DOS_SIGNATURE) return false;
        if (dos->e_lfanew < static_cast<LONG>(sizeof(IMAGE_DOS_HEADER)) ||
            dos->e_lfanew > 0x01000000L) {
            return false;
        }

        const auto* nt = reinterpret_cast<const IMAGE_NT_HEADERS64*>(base + static_cast<uintptr_t>(dos->e_lfanew));
        if (nt->Signature != IMAGE_NT_SIGNATURE ||
            nt->OptionalHeader.Magic != IMAGE_NT_OPTIONAL_HDR64_MAGIC ||
            nt->OptionalHeader.NumberOfRvaAndSizes <= IMAGE_DIRECTORY_ENTRY_EXPORT) {
            return false;
        }

        const uint32_t img_sz = nt->OptionalHeader.SizeOfImage;
        const IMAGE_DATA_DIRECTORY& exp_dd = nt->OptionalHeader.DataDirectory[IMAGE_DIRECTORY_ENTRY_EXPORT];
        if (exp_dd.VirtualAddress == 0u || exp_dd.Size < sizeof(IMAGE_EXPORT_DIRECTORY) ||
            exp_dd.VirtualAddress > img_sz ||
            sizeof(IMAGE_EXPORT_DIRECTORY) > img_sz - exp_dd.VirtualAddress) {
            return false;
        }

        const auto* exp = reinterpret_cast<const IMAGE_EXPORT_DIRECTORY*>(base + exp_dd.VirtualAddress);
        const uint32_t num_names = exp->NumberOfNames;
        const uint32_t num_funcs = exp->NumberOfFunctions;
        if (num_names == 0u || num_funcs == 0u ||
            exp->AddressOfNames == 0u || exp->AddressOfNameOrdinals == 0u || exp->AddressOfFunctions == 0u) {
            return false;
        }
        if (exp->AddressOfNames > img_sz ||
            static_cast<uint64_t>(num_names) * sizeof(uint32_t) > img_sz - exp->AddressOfNames ||
            exp->AddressOfNameOrdinals > img_sz ||
            static_cast<uint64_t>(num_names) * sizeof(uint16_t) > img_sz - exp->AddressOfNameOrdinals ||
            exp->AddressOfFunctions > img_sz ||
            static_cast<uint64_t>(num_funcs) * sizeof(uint32_t) > img_sz - exp->AddressOfFunctions) {
            return false;
        }

        const auto* names = reinterpret_cast<const uint32_t*>(base + exp->AddressOfNames);
        const auto* ords  = reinterpret_cast<const uint16_t*>(base + exp->AddressOfNameOrdinals);
        const auto* funcs = reinterpret_cast<const uint32_t*>(base + exp->AddressOfFunctions);
        const uint32_t exp_start = exp_dd.VirtualAddress;
        const uint32_t exp_end   = (exp_dd.Size <= img_sz - exp_start) ? (exp_start + exp_dd.Size) : img_sz;

        uint32_t match_counts[kSpecCount]{};
        void*    match_ptrs[kSpecCount]{};
        PhysfsFreezeSig freeze_sig = PhysfsFreezeSig::Unknown;

        for (uint32_t i = 0u; i < num_names; ++i) {
            const uint32_t name_rva = names[i];
            if (name_rva == 0u || name_rva + 2u >= img_sz) continue;
            const char* sym_name = reinterpret_cast<const char*>(base + name_rva);
            if (sym_name[0] != 'P' && !(sym_name[0] == '?' && sym_name[1] == 'P')) continue;

            const uint32_t rem_bytes = img_sz - name_rva;
            const size_t scan_cap = (rem_bytes > 512u) ? 512u : static_cast<size_t>(rem_bytes);
            if (std::memchr(sym_name, '\0', scan_cap) == nullptr) continue;

            for (size_t s = 0u; s < kSpecCount; ++s) {
                if (!MatchPhysfsExportNameEx(sym_name, kSpecs[s])) continue;

                const uint32_t cnt = ++match_counts[s];
                if (cnt > 1u) {
                    // Fail closed on overloaded/ambiguous ?fn@@ matches.
                    match_ptrs[s] = nullptr;
                    if (kSpecs[s].is_freeze) {
                        freeze_sig = PhysfsFreezeSig::Unknown;
                    }
                    break;
                }

                const uint16_t ord = ords[i];
                if (ord >= num_funcs) break;
                const uint32_t fn_rva = funcs[ord];
                if (fn_rva == 0u || fn_rva >= img_sz) break;
                void* resolved = nullptr;
                if (fn_rva >= exp_start && fn_rva < exp_end) {
                    resolved = reinterpret_cast<void*>(GetProcAddress(hMod, sym_name));
                } else {
                    resolved = reinterpret_cast<void*>(base + fn_rva);
                }
                match_ptrs[s] = resolved;
                if (kSpecs[s].is_freeze && resolved != nullptr) {
                    freeze_sig = ParseFreezeConfigSig(sym_name);
                }
                break;
            }
        }

        size_t resolved_cnt = 0u;
        for (size_t s = 0u; s < kSpecCount; ++s) {
            if (match_counts[s] == 1u && match_ptrs[s] != nullptr) {
                if (void** slot = GetSpecSlot(out, s)) {
                    *slot = match_ptrs[s];
                    if (count_ex_fields || kSpecs[s].is_base) {
                        ++resolved_cnt;
                    }
                }
            }
        }
        out.freeze_sig = (out.base.freeze_config != nullptr) ? freeze_sig : PhysfsFreezeSig::Unknown;
        return resolved_cnt > 0u;
    } __except (EXCEPTION_EXECUTE_HANDLER) {
        out = PhysfsExportsEx{};
        return false;
    }
}

} // namespace

bool ResolvePhysfsExports(uintptr_t host_base, PhysfsExports& out) noexcept {
    out = PhysfsExports{};
    HMODULE hMod = host_base ? reinterpret_cast<HMODULE>(host_base) : GetModuleHandleA(nullptr);
    if (!hMod) return false;
    PhysfsExportsEx ex{};
    if (!ResolvePhysfsExportsExSeh(hMod, ex, false)) return false;
    out = ex.base;
    return true;
}

bool ResolvePhysfsExportsEx(uintptr_t host_base, PhysfsExportsEx& out) noexcept {
    out = PhysfsExportsEx{};
    HMODULE hMod = host_base ? reinterpret_cast<HMODULE>(host_base) : GetModuleHandleA(nullptr);
    if (!hMod) return false;
    return ResolvePhysfsExportsExSeh(hMod, out, true);
}

bool CallPhysfsFreezeConfig(const PhysfsExportsEx& ex, bool freeze, bool* out_prev) noexcept {
    if (!ex.base.freeze_config) return false;
    switch (ex.freeze_sig) {
        case PhysfsFreezeSig::BoolBool: {
            using Fn = bool(__cdecl*)(bool);
            const bool prev = reinterpret_cast<Fn>(ex.base.freeze_config)(freeze);
            if (out_prev) *out_prev = prev;
            return true;
        }
        case PhysfsFreezeSig::VoidBool: {
            using Fn = void(__cdecl*)(bool);
            reinterpret_cast<Fn>(ex.base.freeze_config)(freeze);
            return true;
        }
        case PhysfsFreezeSig::BoolVoid: {
            if (!freeze) return false;
            using Fn = bool(__cdecl*)();
            const bool prev = reinterpret_cast<Fn>(ex.base.freeze_config)();
            if (out_prev) *out_prev = prev;
            return true;
        }
        case PhysfsFreezeSig::VoidVoid: {
            if (!freeze) return false;
            using Fn = void(__cdecl*)();
            reinterpret_cast<Fn>(ex.base.freeze_config)();
            return true;
        }
        case PhysfsFreezeSig::Unknown:
        default:
            return false;
    }
}

bool InstallStartupFileAttrCacheIat(uintptr_t host_base,
                                    PhysfsVfsCache* cache,
                                    bool pinned_permanent) {
    if (!cache) return false;
    if (!host_base) {
        host_base = reinterpret_cast<uintptr_t>(GetModuleHandleA(nullptr));
    }
    if (!host_base) return false;

    AcquireSRWLockExclusive(&g_iat_install_lock);
    PhysfsVfsCache* const prev_cache = g_iat_vfs_cache.exchange(cache, std::memory_order_acq_rel);
    const bool prev_done = g_iat_startup_done.exchange(cache->IsStartupDone(), std::memory_order_acq_rel);
    const ULONGLONG prev_tick = g_iat_install_tick_ms.exchange(GetTickCount64(), std::memory_order_acq_rel);

    if (g_orig_get_file_attr_ex_w.load(std::memory_order_acquire) != nullptr) {
        ReleaseSRWLockExclusive(&g_iat_install_lock);
        return true;
    }

    const uintptr_t slot = perf_hook::ResolveIatSlotSafe(host_base, "kernel32.dll", "GetFileAttributesExW");
    void* pre_orig = nullptr;
    if (!slot || !perf_hook::SafeReadBytes(slot, &pre_orig, sizeof(pre_orig)) || !pre_orig ||
        pre_orig == reinterpret_cast<void*>(&DetourGetFileAttributesExW)) {
        g_iat_vfs_cache.store(prev_cache, std::memory_order_release);
        g_iat_startup_done.store(prev_done, std::memory_order_release);
        g_iat_install_tick_ms.store(prev_tick, std::memory_order_release);
        ReleaseSRWLockExclusive(&g_iat_install_lock);
        return false;
    }

    const auto ti = eng::compat::InspectTargetOwnership(reinterpret_cast<uintptr_t>(pre_orig), host_base);
    const bool unsafe_target =
        (ti.kind == eng::compat::OwnerKind::Unreadable) ||
        (ti.kind == eng::compat::OwnerKind::SelfHook) ||
        (ti.kind == eng::compat::OwnerKind::ForeignAnonymous) ||
        (ti.kind == eng::compat::OwnerKind::ForeignModule && !IsTrustedSystemFileApiModule(ti.owner_mod));
    if (unsafe_target) {
        g_iat_vfs_cache.store(prev_cache, std::memory_order_release);
        g_iat_startup_done.store(prev_done, std::memory_order_release);
        g_iat_install_tick_ms.store(prev_tick, std::memory_order_release);
        ReleaseSRWLockExclusive(&g_iat_install_lock);
        return false;
    }

    // Pre-populate original function pointer BEFORE patching the IAT slot so concurrent
    // callers entering DetourGetFileAttributesExW never observe a nullptr window.
    g_orig_get_file_attr_ex_w.store(reinterpret_cast<FnGetFileAttributesExW>(pre_orig), std::memory_order_release);

    void* orig = pre_orig;
    if (!perf_hook::InstallIatHook("IAT!GetFileAttributesExW",
                                   host_base, "kernel32.dll", "GetFileAttributesExW",
                                   reinterpret_cast<void*>(&DetourGetFileAttributesExW),
                                   &orig, pinned_permanent)) {
        g_orig_get_file_attr_ex_w.store(nullptr, std::memory_order_release);
        g_iat_vfs_cache.store(prev_cache, std::memory_order_release);
        g_iat_startup_done.store(prev_done, std::memory_order_release);
        g_iat_install_tick_ms.store(prev_tick, std::memory_order_release);
        ReleaseSRWLockExclusive(&g_iat_install_lock);
        return false;
    }

    if (orig && orig != reinterpret_cast<void*>(&DetourGetFileAttributesExW)) {
        g_orig_get_file_attr_ex_w.store(reinterpret_cast<FnGetFileAttributesExW>(orig), std::memory_order_release);
    }
    ReleaseSRWLockExclusive(&g_iat_install_lock);
    return true;
}

void DetachStartupFileAttrCacheIat() noexcept {
    g_iat_startup_done.store(true, std::memory_order_release);
    g_iat_vfs_cache.store(nullptr, std::memory_order_seq_cst);
    g_iat_install_tick_ms.store(0u, std::memory_order_release);
    DrainActiveIatCalls();
}

namespace {

struct ActiveSeqCallGuard {
    ActiveSeqCallGuard() noexcept {
        g_seq_active_calls.fetch_add(1u, std::memory_order_acq_rel);
    }
    ~ActiveSeqCallGuard() noexcept {
        g_seq_active_calls.fetch_sub(1u, std::memory_order_release);
    }
    ActiveSeqCallGuard(const ActiveSeqCallGuard&) = delete;
    ActiveSeqCallGuard& operator=(const ActiveSeqCallGuard&) = delete;
};

HANDLE WINAPI DetourCreateFileWSeqHint(LPCWSTR lpFileName,
                                       DWORD dwDesiredAccess,
                                       DWORD dwShareMode,
                                       LPSECURITY_ATTRIBUTES lpSecurityAttributes,
                                       DWORD dwCreationDisposition,
                                       DWORD dwFlagsAndAttributes,
                                       HANDLE hTemplateFile) {
    if (lpFileName) {
        if (const SaveGamesBarrierFn bar = g_save_games_barrier.load(std::memory_order_acquire)) {
            if (ContainsSaveGamesPathW(lpFileName)) {
                bar();
            }
        }
    }
    // Zero-RMW steady-state bypass BEFORE ActiveSeqCallGuard atomic fetch_add/sub.
    if (g_seq_startup_done.load(std::memory_order_acquire) ||
        g_seq_cache.load(std::memory_order_acquire) == nullptr) {
        const FnCreateFileW orig = g_orig_create_file_w.load(std::memory_order_acquire);
        return orig ? orig(lpFileName, dwDesiredAccess, dwShareMode, lpSecurityAttributes,
                           dwCreationDisposition, dwFlagsAndAttributes, hTemplateFile)
                    : INVALID_HANDLE_VALUE;
    }
    bool notify_observer = false;
    {
        ActiveSeqCallGuard guard;
        PhysfsVfsCache* cache = g_seq_cache.load(std::memory_order_acquire);
        if (cache && !cache->IsStartupDone()) {
            const bool is_ro_open_existing =
                (dwDesiredAccess == GENERIC_READ) &&
                (dwCreationDisposition == OPEN_EXISTING) &&
                (hTemplateFile == nullptr) &&
                ((dwFlagsAndAttributes & (FILE_FLAG_BACKUP_SEMANTICS | FILE_FLAG_DELETE_ON_CLOSE |
                                          FILE_FLAG_OPEN_REPARSE_POINT)) == 0u);
            if (is_ro_open_existing) {
                if (lpFileName) {
                    uint32_t win_err = ERROR_FILE_NOT_FOUND;
                    if (cache->TryNegativeOpenW(lpFileName, win_err)) {
                        SetLastError(win_err);
                        return INVALID_HANDLE_VALUE;
                    }
                    notify_observer = true;
                }
                if ((dwFlagsAndAttributes & (FILE_FLAG_RANDOM_ACCESS | FILE_FLAG_OVERLAPPED |
                                             FILE_FLAG_NO_BUFFERING)) == 0u) {
                    dwFlagsAndAttributes |= FILE_FLAG_SEQUENTIAL_SCAN;
                }
            } else if (lpFileName) {
                const bool may_mutate =
                    (dwCreationDisposition != OPEN_EXISTING) ||
                    ((dwDesiredAccess & (GENERIC_WRITE | GENERIC_ALL | DELETE |
                                         FILE_WRITE_DATA | FILE_APPEND_DATA)) != 0u);
                if (may_mutate) {
                    cache->InvalidatePathW(lpFileName);
                }
            }
        } else if (cache && cache->IsStartupDone()) {
            g_seq_startup_done.store(true, std::memory_order_release);
        }
    }

    const FnCreateFileW orig = g_orig_create_file_w.load(std::memory_order_acquire);
    const HANDLE h = orig ? orig(lpFileName, dwDesiredAccess, dwShareMode, lpSecurityAttributes,
                                 dwCreationDisposition, dwFlagsAndAttributes, hTemplateFile)
                          : INVALID_HANDLE_VALUE;
    if (notify_observer && h != INVALID_HANDLE_VALUE && lpFileName) {
        if (const StartupReadObserverFn obs = g_startup_read_observer.load(std::memory_order_acquire)) {
            obs(lpFileName);
        }
    }
    return h;
}

} // namespace

bool InstallStartupSeqReadHintIat(uintptr_t host_base,
                                  PhysfsVfsCache* cache,
                                  bool pinned_permanent) {
    if (!cache) return false;
    if (!host_base) {
        host_base = reinterpret_cast<uintptr_t>(GetModuleHandleA(nullptr));
    }
    if (!host_base) return false;

    AcquireSRWLockExclusive(&g_seq_install_lock);
    PhysfsVfsCache* prev_cache = g_seq_cache.exchange(cache, std::memory_order_acq_rel);
    const bool prev_done = g_seq_startup_done.exchange(cache->IsStartupDone(), std::memory_order_acq_rel);
    if (g_orig_create_file_w.load(std::memory_order_acquire) != nullptr) {
        ReleaseSRWLockExclusive(&g_seq_install_lock);
        return true;
    }

    const uintptr_t slot = perf_hook::ResolveIatSlotSafe(host_base, "kernel32.dll", "CreateFileW");
    void* pre_orig = nullptr;
    if (!slot || !perf_hook::SafeReadBytes(slot, &pre_orig, sizeof(pre_orig)) || !pre_orig ||
        pre_orig == reinterpret_cast<void*>(&DetourCreateFileWSeqHint)) {
        g_seq_cache.store(prev_cache, std::memory_order_release);
        g_seq_startup_done.store(prev_done, std::memory_order_release);
        ReleaseSRWLockExclusive(&g_seq_install_lock);
        return false;
    }

    g_orig_create_file_w.store(reinterpret_cast<FnCreateFileW>(pre_orig), std::memory_order_release);
    void* orig = pre_orig;
    if (!perf_hook::InstallIatHook("IAT!CreateFileW(SeqHint)",
                                   host_base, "kernel32.dll", "CreateFileW",
                                   reinterpret_cast<void*>(&DetourCreateFileWSeqHint),
                                   &orig, pinned_permanent)) {
        g_orig_create_file_w.store(nullptr, std::memory_order_release);
        g_seq_cache.store(prev_cache, std::memory_order_release);
        g_seq_startup_done.store(prev_done, std::memory_order_release);
        ReleaseSRWLockExclusive(&g_seq_install_lock);
        return false;
    }
    if (orig && orig != reinterpret_cast<void*>(&DetourCreateFileWSeqHint)) {
        g_orig_create_file_w.store(reinterpret_cast<FnCreateFileW>(orig), std::memory_order_release);
    }
    ReleaseSRWLockExclusive(&g_seq_install_lock);
    return true;
}

void SetStartupReadObserver(StartupReadObserverFn cb) noexcept {
    g_startup_read_observer.store(cb, std::memory_order_release);
}

void DetachStartupSeqReadHintIat() noexcept {
    g_startup_read_observer.store(nullptr, std::memory_order_release);
    g_seq_startup_done.store(true, std::memory_order_release);
    g_seq_cache.store(nullptr, std::memory_order_seq_cst);
    DrainActiveSeqCalls();
}

namespace {

struct ActiveFfCallGuard {
    ActiveFfCallGuard() noexcept {
        g_ff_active_calls.fetch_add(1u, std::memory_order_acq_rel);
    }
    ~ActiveFfCallGuard() noexcept {
        g_ff_active_calls.fetch_sub(1u, std::memory_order_release);
    }
    ActiveFfCallGuard(const ActiveFfCallGuard&) = delete;
    ActiveFfCallGuard& operator=(const ActiveFfCallGuard&) = delete;
};

HANDLE WINAPI DetourFindFirstFileW(LPCWSTR lpFileName, LPWIN32_FIND_DATAW lpFindFileData) {
    if (lpFileName) {
        if (const SaveGamesBarrierFn bar = g_save_games_barrier.load(std::memory_order_acquire)) {
            if (ContainsSaveGamesPathW(lpFileName)) {
                bar();
            }
        }
    }
    // Zero-RMW steady-state bypass BEFORE ActiveFfCallGuard atomic fetch_add/sub.
    if (g_ff_startup_done.load(std::memory_order_acquire) ||
        g_ff_cache.load(std::memory_order_acquire) == nullptr) {
        const FnFindFirstFileW orig = g_orig_find_first_file_w.load(std::memory_order_acquire);
        return orig ? orig(lpFileName, lpFindFileData) : INVALID_HANDLE_VALUE;
    }
    bool upgrade_ex = false;
    {
        ActiveFfCallGuard guard;
        PhysfsVfsCache* cache = g_ff_cache.load(std::memory_order_acquire);
        if (cache && !cache->IsStartupDone() && lpFileName && lpFindFileData) {
            uint32_t win_err = ERROR_PATH_NOT_FOUND;
            if (cache->TryNegativeDirEnumW(lpFileName, win_err)) {
                SetLastError(win_err);
                return INVALID_HANDLE_VALUE;
            }
            cache->RecordFindFirstUpgraded();
            upgrade_ex = true;
        } else if (cache && cache->IsStartupDone()) {
            g_ff_startup_done.store(true, std::memory_order_release);
        }
    }
    if (upgrade_ex) {
        return FindFirstFileExW(lpFileName,
                                FindExInfoBasic,
                                lpFindFileData,
                                FindExSearchNameMatch,
                                nullptr,
                                FIND_FIRST_EX_LARGE_FETCH);
    }
    const FnFindFirstFileW orig = g_orig_find_first_file_w.load(std::memory_order_acquire);
    return orig ? orig(lpFileName, lpFindFileData) : INVALID_HANDLE_VALUE;
}

} // namespace

bool InstallStartupFindFirstAccelIat(uintptr_t host_base,
                                     PhysfsVfsCache* cache,
                                     bool pinned_permanent) {
    if (!cache) return false;
    if (!host_base) {
        host_base = reinterpret_cast<uintptr_t>(GetModuleHandleA(nullptr));
    }
    if (!host_base) return false;

    AcquireSRWLockExclusive(&g_ff_install_lock);
    PhysfsVfsCache* prev_cache = g_ff_cache.exchange(cache, std::memory_order_acq_rel);
    const bool prev_done = g_ff_startup_done.exchange(cache->IsStartupDone(), std::memory_order_acq_rel);
    if (g_orig_find_first_file_w.load(std::memory_order_acquire) != nullptr) {
        ReleaseSRWLockExclusive(&g_ff_install_lock);
        return true;
    }

    const uintptr_t slot = perf_hook::ResolveIatSlotSafe(host_base, "kernel32.dll", "FindFirstFileW");
    void* pre_orig = nullptr;
    if (!slot || !perf_hook::SafeReadBytes(slot, &pre_orig, sizeof(pre_orig)) || !pre_orig ||
        pre_orig == reinterpret_cast<void*>(&DetourFindFirstFileW)) {
        g_ff_cache.store(prev_cache, std::memory_order_release);
        g_ff_startup_done.store(prev_done, std::memory_order_release);
        ReleaseSRWLockExclusive(&g_ff_install_lock);
        return false;
    }

    g_orig_find_first_file_w.store(reinterpret_cast<FnFindFirstFileW>(pre_orig), std::memory_order_release);
    void* orig = pre_orig;
    if (!perf_hook::InstallIatHook("IAT!FindFirstFileW(VfsAccel)",
                                   host_base, "kernel32.dll", "FindFirstFileW",
                                   reinterpret_cast<void*>(&DetourFindFirstFileW),
                                   &orig, pinned_permanent)) {
        g_orig_find_first_file_w.store(nullptr, std::memory_order_release);
        g_ff_cache.store(prev_cache, std::memory_order_release);
        g_ff_startup_done.store(prev_done, std::memory_order_release);
        ReleaseSRWLockExclusive(&g_ff_install_lock);
        return false;
    }
    if (orig && orig != reinterpret_cast<void*>(&DetourFindFirstFileW)) {
        g_orig_find_first_file_w.store(reinterpret_cast<FnFindFirstFileW>(orig), std::memory_order_release);
    }
    ReleaseSRWLockExclusive(&g_ff_install_lock);
    return true;
}

void DetachStartupFindFirstAccelIat() noexcept {
    g_ff_startup_done.store(true, std::memory_order_release);
    g_ff_cache.store(nullptr, std::memory_order_seq_cst);
    DrainActiveFfCalls();
}

void SetSaveGamesBarrierCallback(SaveGamesBarrierFn cb) noexcept {
    g_save_games_barrier.store(cb, std::memory_order_release);
}

}
