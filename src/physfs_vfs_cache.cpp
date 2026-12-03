#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include "physfs_vfs_cache.h"
#include "umbra_map.h"
#include <cstring>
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
    bool exists = false;
    bool has_case_collision = false;
    std::unordered_map<std::string, CachedFileEntry, TransparentSvHash, TransparentSvEq> entries;
};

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

bool IsAllowedUserSubdir(const char* sub) {
    static constexpr const char* kRoSubdirs[] = {
        "mod\\", "common\\", "interface\\", "history\\", "events\\",
        "decisions\\", "missions\\", "localisation\\",
        "music\\", "sound\\", "dlc\\", "tutorial\\",
        "customizable_localization\\", "scripted_effects\\", "scripted_triggers\\",
        "fonts\\", "hints\\", "loadingscreens\\"
    };
    for (const char* prefix : kRoSubdirs) {
        size_t plen_k = std::strlen(prefix);
        if (std::strncmp(sub, prefix, plen_k) == 0) return true;
    }
    return false;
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
    SRWLOCK       lock = SRWLOCK_INIT;
    VfsPathPolicy policy{};
    uint64_t      inv_epoch = 0;
    std::unordered_map<std::string, CachedDir*, TransparentSvHash, TransparentSvEq> dir_cache;

    bool NormalizeAndCheck(const char* fname,
                           char (&norm)[1024], char (&orig)[1024],
                           std::string_view& out_parent_lower,
                           std::string_view& out_parent_orig,
                           std::string_view& out_base_lower) const {
        if (!fname) return false;
        size_t nlen = 0;
        bool prev_sep = false;
        for (const char* p = fname; *p; ++p) {
            uint8_t c = static_cast<uint8_t>(*p);
            if (c >= 0x80u || c < 0x20u) return false;
            if (c == '*' || c == '?') return false;
            if (c == ':' && nlen != 1u) return false;
            uint8_t lc = c;
            if (c == '/' || c == '\\') {
                if (prev_sep) continue;
                c = '\\';
                lc = '\\';
                prev_sep = true;
            } else {
                prev_sep = false;
                if (lc >= 'A' && lc <= 'Z') lc = static_cast<uint8_t>(lc + 32);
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

        if (std::strstr(norm, "\\..") || std::strstr(norm, "\\.\\") || std::strchr(norm, '~')) return false;

        static constexpr const char* kDenySegs[] = {
            "logs", "save games", "shadercache", "dumps", "screenshots",
            "map\\cache", "cache", "gfx\\fonts", "plugins",
            "pdx_online_assets", "crashes", "pops_filestorage"
        };
        for (const char* seg : kDenySegs) {
            if (HasPathSeg(norm, nlen, seg)) return false;
        }
        for (const auto& seg : policy.extra_deny_segments) {
            if (!seg.empty() && HasPathSeg(norm, nlen, seg.c_str())) return false;
        }
        if (std::strstr(norm, "flagfiles") || std::strstr(norm, "settings.txt") ||
            std::strstr(norm, "dlc_load.json") || std::strstr(norm, "pdx_settings") ||
            std::strstr(norm, "dlc_signature") || std::strstr(norm, ".fnt") ||
            std::strstr(norm, ".log") || std::strstr(norm, ".json") ||
            std::strstr(norm, ".sqlite")) {
            return false;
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

        const char* last_sep = std::strrchr(norm, '\\');
        if (!last_sep || last_sep <= norm + 2) return false;
        size_t plen = static_cast<size_t>(last_sep - norm);
        const char* bptr = last_sep + 1;
        size_t blen = nlen - plen - 1;
        if (blen == 0u || bptr[blen - 1] == '.' || bptr[blen - 1] == ' ') return false;

        out_parent_lower = std::string_view(norm, plen);
        out_parent_orig  = std::string_view(orig, plen);
        out_base_lower   = std::string_view(bptr, blen);
        return true;
    }

    ~Impl() {
        for (auto& kv : dir_cache) {
            delete kv.second;
        }
        dir_cache.clear();
    }
};

PhysfsVfsCache::PhysfsVfsCache() : impl_(new Impl()) {}

PhysfsVfsCache::~PhysfsVfsCache() {
    delete impl_;
    impl_ = nullptr;
}

void PhysfsVfsCache::Configure(const VfsPathPolicy& policy) {
    AcquireSRWLockExclusive(&impl_->lock);
    impl_->policy = policy;
    ReleaseSRWLockExclusive(&impl_->lock);
    startup_done_.store(false, std::memory_order_release);
}

bool PhysfsVfsCache::TryStat(const char* fname,
                             PhysfsStat* st,
                             int& out_ret,
                             bool& out_is_neg,
                             uint32_t& out_win_err) {
    out_is_neg = false;
    out_win_err = ERROR_FILE_NOT_FOUND;
    if (!st || startup_done_.load(std::memory_order_relaxed)) return false;

    char norm[1024], orig[1024];
    std::string_view parent_lower, parent_orig, base;
    if (!impl_->NormalizeAndCheck(fname, norm, orig, parent_lower, parent_orig, base)) return false;

    AcquireSRWLockShared(&impl_->lock);
    if (startup_done_.load(std::memory_order_acquire)) {
        ReleaseSRWLockShared(&impl_->lock);
        return false;
    }
    CachedDir* dir = nullptr;
    auto it = impl_->dir_cache.find(parent_lower);
    if (it != impl_->dir_cache.end()) dir = it->second;

    if (!dir) {
        const uint64_t scan_ep = impl_->inv_epoch;
        ReleaseSRWLockShared(&impl_->lock);
        bool can_cache = false;
        CachedDir* scanned = ScanDirectoryOneShot(parent_orig, can_cache);
        if (!can_cache || !scanned) return false;

        AcquireSRWLockExclusive(&impl_->lock);
        if (startup_done_.load(std::memory_order_acquire) || impl_->inv_epoch != scan_ep) {
            ReleaseSRWLockExclusive(&impl_->lock);
            delete scanned;
            return false;
        }
        auto ins = impl_->dir_cache.emplace(std::string(parent_lower), scanned);
        if (ins.second) {
            dir = scanned;
            dirs_cached_.fetch_add(1u, std::memory_order_relaxed);
        } else {
            dir = ins.first->second;
            delete scanned;
        }
        bool answered = false;
        if (!dir->has_case_collision) {
            if (!dir->exists) {
                out_ret = 0; out_is_neg = true; out_win_err = ERROR_PATH_NOT_FOUND; answered = true;
            } else {
                auto fit = dir->entries.find(base);
                if (fit == dir->entries.end()) {
                    out_ret = 0; out_is_neg = true; out_win_err = ERROR_FILE_NOT_FOUND; answered = true;
                } else if ((fit->second.attrs & FILE_ATTRIBUTE_REPARSE_POINT) == 0) {
                    const CachedFileEntry& fe = fit->second;
                    st->modtime    = FastFileTimeToUnix(fe.ft_write, impl_->policy.fallback_ft_to_unix);
                    st->createtime = FastFileTimeToUnix(fe.ft_create, impl_->policy.fallback_ft_to_unix);
                    st->accesstime = FastFileTimeToUnix(fe.ft_access, impl_->policy.fallback_ft_to_unix);
                    st->readonly   = (fe.attrs & FILE_ATTRIBUTE_READONLY) ? 1 : 0;
                    if (fe.attrs & FILE_ATTRIBUTE_DIRECTORY) { st->filesize = 0; st->filetype = 1; }
                    else if (fe.attrs & 0x1040u)             { st->filesize = fe.filesize; st->filetype = 3; }
                    else                                     { st->filesize = fe.filesize; st->filetype = 0; }
                    out_ret = 1;
                    answered = true;
                }
            }
        }
        ReleaseSRWLockExclusive(&impl_->lock);
        return answered;
    }

    if (dir->has_case_collision) {
        ReleaseSRWLockShared(&impl_->lock);
        return false;
    }
    if (!dir->exists) {
        ReleaseSRWLockShared(&impl_->lock);
        out_ret = 0;
        out_is_neg = true;
        out_win_err = ERROR_PATH_NOT_FOUND;
        return true;
    }
    auto fit = dir->entries.find(base);
    if (fit == dir->entries.end()) {
        ReleaseSRWLockShared(&impl_->lock);
        out_ret = 0;
        out_is_neg = true;
        out_win_err = ERROR_FILE_NOT_FOUND;
        return true;
    }

    const CachedFileEntry fe = fit->second;
    const FallbackFileTimeFn fb_ft = impl_->policy.fallback_ft_to_unix;
    ReleaseSRWLockShared(&impl_->lock);

    if (fe.attrs & FILE_ATTRIBUTE_REPARSE_POINT) {
        return false;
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

void PhysfsVfsCache::InvalidatePath(const char* fname) {
    if (!fname || startup_done_.load(std::memory_order_relaxed)) return;
    char norm[1024], orig[1024];
    std::string_view parent_lower, parent_orig, base;
    if (!impl_->NormalizeAndCheck(fname, norm, orig, parent_lower, parent_orig, base)) return;

    AcquireSRWLockExclusive(&impl_->lock);
    if (!startup_done_.load(std::memory_order_relaxed)) {
        ++impl_->inv_epoch;
        auto it = impl_->dir_cache.find(parent_lower);
        if (it != impl_->dir_cache.end()) {
            delete it->second;
            impl_->dir_cache.erase(it);
        }
        std::string_view self_lower(norm);
        auto it_self = impl_->dir_cache.find(self_lower);
        if (it_self != impl_->dir_cache.end()) {
            delete it_self->second;
            impl_->dir_cache.erase(it_self);
        }
    }
    ReleaseSRWLockExclusive(&impl_->lock);
}

void PhysfsVfsCache::ReclaimAfterStartup() {
    if (startup_done_.exchange(true, std::memory_order_acq_rel)) return;
    AcquireSRWLockExclusive(&impl_->lock);
    for (auto& kv : impl_->dir_cache) {
        delete kv.second;
    }
    impl_->dir_cache.clear();
    ReleaseSRWLockExclusive(&impl_->lock);
}

}
