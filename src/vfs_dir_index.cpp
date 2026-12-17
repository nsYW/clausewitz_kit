#define WIN32_LEAN_AND_MEAN
#include <windows.h>

#include "vfs_dir_index.h"

#include <algorithm>
#include <limits>
#include <utility>

namespace ckit::vfs {

namespace {

static_assert(sizeof(SRWLOCK) == sizeof(void*), "SRWLOCK must be pointer-sized");

constexpr uint64_t kFnvOffsetBasis = 0xCBF29CE484222325ULL;
constexpr uint64_t kFnvPrime       = 0x100000001B3ULL;
constexpr uint32_t kMaxWalkDepth   = 64u;

class ScopedSrwExclusive {
public:
    explicit ScopedSrwExclusive(SRWLOCK* lock) noexcept : lock_(lock), locked_(true) {
        AcquireSRWLockExclusive(lock_);
    }
    ~ScopedSrwExclusive() noexcept {
        if (locked_) {
            ReleaseSRWLockExclusive(lock_);
        }
    }

    ScopedSrwExclusive(const ScopedSrwExclusive&) = delete;
    ScopedSrwExclusive& operator=(const ScopedSrwExclusive&) = delete;

private:
    SRWLOCK* lock_;
    bool     locked_;
};

class ScopedSrwShared {
public:
    explicit ScopedSrwShared(SRWLOCK* lock) noexcept : lock_(lock), locked_(true) {
        AcquireSRWLockShared(lock_);
    }
    ~ScopedSrwShared() noexcept {
        if (locked_) {
            ReleaseSRWLockShared(lock_);
        }
    }

    ScopedSrwShared(const ScopedSrwShared&) = delete;
    ScopedSrwShared& operator=(const ScopedSrwShared&) = delete;

private:
    SRWLOCK* lock_;
    bool     locked_;
};

constexpr bool IsSlashByte(unsigned char c) noexcept {
    return c == '/' || c == '\\';
}

constexpr unsigned char LowerAsciiByte(unsigned char c) noexcept {
    if (c >= 'A' && c <= 'Z') {
        return static_cast<unsigned char>(c - 'A' + 'a');
    }
    return c;
}

// Checks whether a raw query path contains absolute-path markers, embedded NUL,
// or parent traversal segments ("..") that must bypass the relative VFS index.
bool HasUnsafeRelativePathSyntax(std::string_view sv) noexcept {
    if (sv.size() >= 2u && sv[0] == '\\' && sv[1] == '\\') {
        return true;
    }
    size_t i = 0u;
    const size_t n = sv.size();
    while (i < n) {
        while (i < n && IsSlashByte(static_cast<unsigned char>(sv[i]))) {
            ++i;
        }
        const size_t seg_start = i;
        while (i < n && !IsSlashByte(static_cast<unsigned char>(sv[i]))) {
            const unsigned char c = static_cast<unsigned char>(sv[i]);
            if (c == '\0' || c == ':') {
                return true;
            }
            ++i;
        }
        const size_t seg_len = i - seg_start;
        if (seg_len == 2u && sv[seg_start] == '.' && sv[seg_start + 1u] == '.') {
            return true;
        }
    }
    return false;
}

// Zero-allocation streaming segment-based normalizer for relative UTF-8 paths:
// - Maps '\' -> '/'
// - Collapses repeated slashes "//" -> "/"
// - Strips leading/internal/trailing "." segments and leading/trailing slashes
// - Lowercases ASCII 'A'-'Z' -> 'a'-'z'
class NormalizedVfsPathCursor {
public:
    explicit NormalizedVfsPathCursor(std::string_view sv) noexcept : sv_(sv) {
        advance_to_next_segment();
    }

    // Returns next normalized byte [0..255], or -1 at end of stream.
    [[nodiscard]] int next() noexcept {
        if (emit_slash_) {
            emit_slash_ = false;
            return static_cast<int>('/');
        }
        if (pos_ >= seg_end_) {
            return -1;
        }
        const unsigned char c = LowerAsciiByte(static_cast<unsigned char>(sv_[pos_++]));
        if (pos_ >= seg_end_) {
            const bool had_seg = true;
            advance_to_next_segment();
            if (had_seg && pos_ < seg_end_) {
                emit_slash_ = true;
            }
        }
        return static_cast<int>(c);
    }

private:
    void advance_to_next_segment() noexcept {
        const size_t n = sv_.size();
        while (scan_ < n) {
            while (scan_ < n && IsSlashByte(static_cast<unsigned char>(sv_[scan_]))) {
                ++scan_;
            }
            const size_t start = scan_;
            while (scan_ < n && !IsSlashByte(static_cast<unsigned char>(sv_[scan_]))) {
                ++scan_;
            }
            const size_t len = scan_ - start;
            if (len == 0u) {
                break;
            }
            if (len == 1u && sv_[start] == '.') {
                continue;
            }
            pos_     = start;
            seg_end_ = scan_;
            return;
        }
        pos_     = n;
        seg_end_ = n;
    }

    std::string_view sv_;
    size_t           scan_       = 0u;
    size_t           pos_        = 0u;
    size_t           seg_end_    = 0u;
    bool             emit_slash_ = false;
};

uint64_t HashNormalizedVfsUtf8(std::string_view sv) noexcept {
    uint64_t h = kFnvOffsetBasis;
    NormalizedVfsPathCursor cur(sv);
    for (int ch = cur.next(); ch >= 0; ch = cur.next()) {
        h ^= static_cast<uint64_t>(static_cast<uint8_t>(ch));
        h *= kFnvPrime;
    }
    return h;
}

bool EqualNormalizedVfsUtf8(std::string_view a, std::string_view b) noexcept {
    NormalizedVfsPathCursor ca(a);
    NormalizedVfsPathCursor cb(b);
    for (;;) {
        const int x = ca.next();
        const int y = cb.next();
        if (x != y) {
            return false;
        }
        if (x < 0) {
            return true;
        }
    }
}

std::string MaterializeNormalizedUtf8(std::string_view sv) {
    std::string out;
    out.reserve(sv.size());
    NormalizedVfsPathCursor cur(sv);
    for (int ch = cur.next(); ch >= 0; ch = cur.next()) {
        out.push_back(static_cast<char>(static_cast<uint8_t>(ch)));
    }
    return out;
}

void AppendCodepointUtf8(std::string& out, uint32_t cp) {
    if (cp <= 0x7Fu) {
        out.push_back(static_cast<char>(static_cast<uint8_t>(cp)));
    } else if (cp <= 0x7FFu) {
        out.push_back(static_cast<char>(static_cast<uint8_t>(0xC0u | (cp >> 6u))));
        out.push_back(static_cast<char>(static_cast<uint8_t>(0x80u | (cp & 0x3Fu))));
    } else if (cp <= 0xFFFFu) {
        out.push_back(static_cast<char>(static_cast<uint8_t>(0xE0u | (cp >> 12u))));
        out.push_back(static_cast<char>(static_cast<uint8_t>(0x80u | ((cp >> 6u) & 0x3Fu))));
        out.push_back(static_cast<char>(static_cast<uint8_t>(0x80u | (cp & 0x3Fu))));
    } else {
        out.push_back(static_cast<char>(static_cast<uint8_t>(0xF0u | (cp >> 18u))));
        out.push_back(static_cast<char>(static_cast<uint8_t>(0x80u | ((cp >> 12u) & 0x3Fu))));
        out.push_back(static_cast<char>(static_cast<uint8_t>(0x80u | ((cp >> 6u) & 0x3Fu))));
        out.push_back(static_cast<char>(static_cast<uint8_t>(0x80u | (cp & 0x3Fu))));
    }
}

// Deterministic UTF-16 -> UTF-8 conversion (handles surrogate pairs identically
// to the streaming wide path hasher).
std::string WideToUtf8(std::wstring_view ws) {
    std::string out;
    out.reserve(ws.size());
    size_t i = 0u;
    while (i < ws.size()) {
        uint32_t cp = static_cast<uint16_t>(ws[i++]);
        if (cp >= 0xD800u && cp <= 0xDBFFu) {
            if (i < ws.size()) {
                const uint32_t low = static_cast<uint16_t>(ws[i]);
                if (low >= 0xDC00u && low <= 0xDFFFu) {
                    ++i;
                    cp = 0x10000u + (((cp - 0xD800u) << 10u) | (low - 0xDC00u));
                } else {
                    cp = 0xFFFDu;
                }
            } else {
                cp = 0xFFFDu;
            }
        } else if (cp >= 0xDC00u && cp <= 0xDFFFu) {
            cp = 0xFFFDu;
        }
        AppendCodepointUtf8(out, cp);
    }
    return out;
}

bool MatchesPrefixNormalized(std::string_view raw_path, std::string_view norm_prefix) noexcept {
    if (norm_prefix.empty()) {
        return true;
    }
    NormalizedVfsPathCursor cur(raw_path);
    for (size_t i = 0u; i < norm_prefix.size(); ++i) {
        const int ch = cur.next();
        if (ch != static_cast<int>(static_cast<unsigned char>(norm_prefix[i]))) {
            return false;
        }
    }
    const int tail = cur.next();
    return tail < 0 || tail == static_cast<int>('/');
}

bool IsAbsoluteWindowsPath(const std::wstring& p) noexcept {
    if (p.size() >= 3u &&
        ((p[0] >= L'A' && p[0] <= L'Z') || (p[0] >= L'a' && p[0] <= L'z')) &&
        p[1] == L':' && p[2] == L'\\') {
        return true;
    }
    if (p.size() >= 2u && p[0] == L'\\' && p[1] == L'\\') {
        return true;
    }
    return false;
}

std::wstring PrepareWin32DirectoryPath(const std::wstring& raw) {
    if (raw.empty()) {
        return {};
    }
    std::wstring norm = raw;
    for (wchar_t& ch : norm) {
        if (ch == L'/') {
            ch = L'\\';
        }
    }
    while (norm.size() > 3u && norm.back() == L'\\') {
        norm.pop_back();
    }
    const bool has_ext =
        (norm.size() >= 4u && norm[0] == L'\\' && norm[1] == L'\\' &&
         (norm[2] == L'?' || norm[2] == L'.') && norm[3] == L'\\');
    if (has_ext) {
        return norm;
    }
    const bool is_abs = IsAbsoluteWindowsPath(norm);
    if (!is_abs || norm.size() >= 200u) {
        const DWORD need = GetFullPathNameW(norm.c_str(), 0u, nullptr, nullptr);
        if (need > 0u) {
            std::wstring full(static_cast<size_t>(need), L'\0');
            const DWORD got = GetFullPathNameW(norm.c_str(), need, full.data(), nullptr);
            if (got > 0u && got < need) {
                full.resize(static_cast<size_t>(got));
                while (full.size() > 3u && full.back() == L'\\') {
                    full.pop_back();
                }
                if (full.size() >= 4u && full[0] == L'\\' && full[1] == L'\\' &&
                    (full[2] == L'?' || full[2] == L'.') && full[3] == L'\\') {
                    return full;
                }
                if (full.size() >= 2u && full[0] == L'\\' && full[1] == L'\\') {
                    return L"\\\\?\\UNC\\" + full.substr(2u);
                }
                return L"\\\\?\\" + full;
            }
        }
        if (is_abs) {
            if (norm.size() >= 2u && norm[0] == L'\\' && norm[1] == L'\\') {
                return L"\\\\?\\UNC\\" + norm.substr(2u);
            }
            return L"\\\\?\\" + norm;
        }
    }
    return norm;
}

bool IsPathExcludedAgainstList(
    std::string_view norm_rel_path, const std::vector<std::string>& excluded_prefixes) noexcept {
    for (const std::string& ex : excluded_prefixes) {
        if (ex.empty()) {
            return true;
        }
        if (norm_rel_path.size() >= ex.size() &&
            norm_rel_path.compare(0u, ex.size(), ex) == 0 &&
            (norm_rel_path.size() == ex.size() || norm_rel_path[ex.size()] == '/')) {
            return true;
        }
    }
    return false;
}

} // namespace

uint64_t HashVfsPath(std::string_view rel_path) noexcept {
    return HashNormalizedVfsUtf8(rel_path);
}

uint64_t HashVfsPath(std::wstring_view rel_path) noexcept {
    auto is_wslash = [](wchar_t ch) noexcept -> bool {
        return ch == L'/' || ch == L'\\';
    };

    uint64_t h = kFnvOffsetBasis;
    auto feed_byte = [&](uint8_t b) noexcept {
        h ^= static_cast<uint64_t>(b);
        h *= kFnvPrime;
    };
    auto feed_codepoint = [&](uint32_t cp) noexcept {
        if (cp <= 0x7Fu) {
            feed_byte(static_cast<uint8_t>(cp));
        } else if (cp <= 0x7FFu) {
            feed_byte(static_cast<uint8_t>(0xC0u | (cp >> 6u)));
            feed_byte(static_cast<uint8_t>(0x80u | (cp & 0x3Fu)));
        } else if (cp <= 0xFFFFu) {
            feed_byte(static_cast<uint8_t>(0xE0u | (cp >> 12u)));
            feed_byte(static_cast<uint8_t>(0x80u | ((cp >> 6u) & 0x3Fu)));
            feed_byte(static_cast<uint8_t>(0x80u | (cp & 0x3Fu)));
        } else {
            feed_byte(static_cast<uint8_t>(0xF0u | (cp >> 18u)));
            feed_byte(static_cast<uint8_t>(0x80u | ((cp >> 12u) & 0x3Fu)));
            feed_byte(static_cast<uint8_t>(0x80u | ((cp >> 6u) & 0x3Fu)));
            feed_byte(static_cast<uint8_t>(0x80u | (cp & 0x3Fu)));
        }
    };

    size_t scan = 0u;
    const size_t n = rel_path.size();
    bool emitted_any_seg = false;

    while (scan < n) {
        while (scan < n && is_wslash(rel_path[scan])) {
            ++scan;
        }
        const size_t start = scan;
        while (scan < n && !is_wslash(rel_path[scan])) {
            ++scan;
        }
        const size_t len = scan - start;
        if (len == 0u) {
            break;
        }
        if (len == 1u && rel_path[start] == L'.') {
            continue;
        }
        if (emitted_any_seg) {
            feed_byte(static_cast<uint8_t>('/'));
        }
        emitted_any_seg = true;

        size_t i = start;
        while (i < scan) {
            uint32_t cp = static_cast<uint16_t>(rel_path[i++]);
            if (cp >= static_cast<uint32_t>(L'A') && cp <= static_cast<uint32_t>(L'Z')) {
                feed_byte(static_cast<uint8_t>(
                    cp - static_cast<uint32_t>(L'A') + static_cast<uint32_t>(L'a')));
                continue;
            }
            if (cp >= 0xD800u && cp <= 0xDBFFu) {
                if (i < scan) {
                    const uint32_t low = static_cast<uint16_t>(rel_path[i]);
                    if (low >= 0xDC00u && low <= 0xDFFFu) {
                        ++i;
                        cp = 0x10000u + (((cp - 0xD800u) << 10u) | (low - 0xDC00u));
                    } else {
                        cp = 0xFFFDu;
                    }
                } else {
                    cp = 0xFFFDu;
                }
            } else if (cp >= 0xDC00u && cp <= 0xDFFFu) {
                cp = 0xFFFDu;
            }
            feed_codepoint(cp);
        }
    }
    return h;
}

size_t VfsDirectoryIndex::TransparentPathHash::operator()(std::string_view sv) const noexcept {
    return static_cast<size_t>(HashNormalizedVfsUtf8(sv));
}

bool VfsDirectoryIndex::TransparentPathEq::operator()(
    std::string_view a, std::string_view b) const noexcept {
    return EqualNormalizedVfsUtf8(a, b);
}

VfsDirectoryIndex::VfsDirectoryIndex() noexcept {
    InitializeSRWLock(reinterpret_cast<SRWLOCK*>(&srw_storage_));
}

bool VfsDirectoryIndex::build_from_roots(
    const std::vector<std::wstring>& root_dirs,
    const std::vector<std::wstring>& excluded_subtrees) {
    std::vector<std::string> new_excluded;
    new_excluded.reserve(excluded_subtrees.size());
    for (const std::wstring& ex : excluded_subtrees) {
        std::string norm = MaterializeNormalizedUtf8(WideToUtf8(ex));
        if (!norm.empty()) {
            new_excluded.push_back(std::move(norm));
        }
    }

    EntryMap new_entries;
    uint32_t valid_roots = 0u;

    struct WalkFrame {
        std::wstring os_dir;
        std::string  rel_prefix;
        uint32_t     depth = 0u;
    };

    for (uint32_t root_idx = 0u; root_idx < static_cast<uint32_t>(root_dirs.size()); ++root_idx) {
        const std::wstring root_os = PrepareWin32DirectoryPath(root_dirs[root_idx]);
        if (root_os.empty()) {
            continue;
        }
        const DWORD root_attr = GetFileAttributesW(root_os.c_str());
        if (root_attr == INVALID_FILE_ATTRIBUTES || (root_attr & FILE_ATTRIBUTE_DIRECTORY) == 0u) {
            continue;
        }
        ++valid_roots;

        std::vector<WalkFrame> stack;
        stack.push_back(WalkFrame{root_os, std::string{}, 0u});

        while (!stack.empty()) {
            WalkFrame frame = std::move(stack.back());
            stack.pop_back();

            std::wstring pattern = frame.os_dir;
            if (!pattern.empty() && pattern.back() != L'\\') {
                pattern.push_back(L'\\');
            }
            pattern.push_back(L'*');

            WIN32_FIND_DATAW ffd{};
            HANDLE hFind = FindFirstFileExW(
                pattern.c_str(),
                FindExInfoBasic,
                &ffd,
                FindExSearchNameMatch,
                nullptr,
                FIND_FIRST_EX_LARGE_FETCH);
            if (hFind == INVALID_HANDLE_VALUE && GetLastError() == ERROR_INVALID_PARAMETER) {
                hFind = FindFirstFileExW(
                    pattern.c_str(),
                    FindExInfoBasic,
                    &ffd,
                    FindExSearchNameMatch,
                    nullptr,
                    0u);
            }
            if (hFind == INVALID_HANDLE_VALUE) {
                continue;
            }

            do {
                const wchar_t* name_w = ffd.cFileName;
                if (name_w[0] == L'.' &&
                    (name_w[1] == L'\0' || (name_w[1] == L'.' && name_w[2] == L'\0'))) {
                    continue;
                }

                const std::string name_utf8 = WideToUtf8(name_w);
                const std::string norm_seg  = MaterializeNormalizedUtf8(name_utf8);
                if (norm_seg.empty()) {
                    continue;
                }

                std::string rel_path;
                if (frame.rel_prefix.empty()) {
                    rel_path = norm_seg;
                } else {
                    rel_path.reserve(frame.rel_prefix.size() + 1u + norm_seg.size());
                    rel_path.append(frame.rel_prefix);
                    rel_path.push_back('/');
                    rel_path.append(norm_seg);
                }

                if (IsPathExcludedAgainstList(rel_path, new_excluded)) {
                    continue;
                }

                const bool is_dir = (ffd.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) != 0u;
                const uint64_t mtime =
                    (static_cast<uint64_t>(ffd.ftLastWriteTime.dwHighDateTime) << 32u) |
                    static_cast<uint64_t>(ffd.ftLastWriteTime.dwLowDateTime);
                const uint64_t fsize = is_dir
                    ? 0u
                    : ((static_cast<uint64_t>(ffd.nFileSizeHigh) << 32u) |
                       static_cast<uint64_t>(ffd.nFileSizeLow));

                VfsEntryMeta meta{};
                meta.file_size   = fsize;
                meta.mtime_100ns = mtime;
                meta.root_index  = root_idx;
                meta.is_dir      = is_dir;

                new_entries[rel_path] = IndexedRecord{name_utf8, meta};

                if (is_dir && frame.depth < kMaxWalkDepth) {
                    std::wstring child_os = frame.os_dir;
                    if (!child_os.empty() && child_os.back() != L'\\') {
                        child_os.push_back(L'\\');
                    }
                    child_os.append(name_w);
                    stack.push_back(WalkFrame{std::move(child_os), std::move(rel_path), frame.depth + 1u});
                }
            } while (FindNextFileW(hFind, &ffd));

            FindClose(hFind);
        }
    }

    DirListingMap new_dir_children;
    uint64_t file_count = 0u;
    uint64_t dir_count  = 0u;

    if (valid_roots > 0u || root_dirs.empty()) {
        new_dir_children.emplace(std::string{}, std::vector<VfsDirChild>{});
    }

    for (const auto& kv : new_entries) {
        const std::string& rel = kv.first;
        const IndexedRecord& rec = kv.second;
        if (rec.meta.is_dir) {
            ++dir_count;
            new_dir_children.try_emplace(rel);
        } else {
            ++file_count;
        }
        const size_t slash = rel.rfind('/');
        std::string parent = (slash == std::string::npos) ? std::string{} : rel.substr(0u, slash);
        new_dir_children[parent].push_back(VfsDirChild{rec.name, rel, rec.meta});
    }

    for (auto& kv : new_dir_children) {
        std::sort(kv.second.begin(), kv.second.end(),
                  [](const VfsDirChild& a, const VfsDirChild& b) noexcept {
                      return a.rel_path < b.rel_path;
                  });
    }

    auto* srw = reinterpret_cast<SRWLOCK*>(&srw_storage_);
    ScopedSrwExclusive lk(srw);
    frozen_.store(false, std::memory_order_seq_cst);
    drain_frozen_readers();

    entries_           = std::move(new_entries);
    dir_children_      = std::move(new_dir_children);
    excluded_prefixes_ = std::move(new_excluded);
    invalidated_paths_.clear();
    invalidated_dirs_.clear();
    indexed_files_     = file_count;
    indexed_dirs_      = dir_count;
    has_roots_         = (valid_roots > 0u || root_dirs.empty());
    dirty_.store(false, std::memory_order_release);
    has_invalidations_.store(false, std::memory_order_release);

    return root_dirs.empty() || valid_roots > 0u;
}

void VfsDirectoryIndex::freeze() noexcept {
    auto* srw = reinterpret_cast<SRWLOCK*>(&srw_storage_);
    ScopedSrwExclusive lk(srw);
    frozen_.store(true, std::memory_order_release);
}

bool VfsDirectoryIndex::is_excluded_path(std::string_view rel_path) const noexcept {
    for (const std::string& ex : excluded_prefixes_) {
        if (MatchesPrefixNormalized(rel_path, ex)) {
            return true;
        }
    }
    return false;
}

bool VfsDirectoryIndex::is_path_invalidated_locked(std::string_view rel_path) const noexcept {
    if (invalidated_paths_.empty()) {
        return false;
    }
    if (invalidated_paths_.find(rel_path) != invalidated_paths_.end()) {
        return true;
    }
    for (const std::string& inv : invalidated_paths_) {
        if (MatchesPrefixNormalized(rel_path, inv)) {
            return true;
        }
    }
    return false;
}

bool VfsDirectoryIndex::is_dir_invalidated_locked(std::string_view rel_dir) const noexcept {
    if (invalidated_dirs_.find(rel_dir) != invalidated_dirs_.end()) {
        return true;
    }
    return is_path_invalidated_locked(rel_dir);
}

VfsLookupResult VfsDirectoryIndex::query_unlocked(
    std::string_view rel_path, VfsEntryMeta& out, bool check_invalidations) const noexcept {
    if (!has_roots_ || HasUnsafeRelativePathSyntax(rel_path) || is_excluded_path(rel_path)) {
        dynamic_bypasses_.fetch_add(1u, std::memory_order_relaxed);
        return VfsLookupResult::BypassDynamic;
    }

    if (check_invalidations && is_path_invalidated_locked(rel_path)) {
        dynamic_bypasses_.fetch_add(1u, std::memory_order_relaxed);
        return VfsLookupResult::BypassDynamic;
    }

    // Empty normalized path represents the indexed root directory itself.
    NormalizedVfsPathCursor probe(rel_path);
    if (probe.next() < 0) {
        out = VfsEntryMeta{0u, 0u, 0u, true};
        hits_.fetch_add(1u, std::memory_order_relaxed);
        return VfsLookupResult::HitDir;
    }

    auto it = entries_.find(rel_path);
    if (it == entries_.end()) {
        definite_negatives_.fetch_add(1u, std::memory_order_relaxed);
        return VfsLookupResult::DefiniteNotFound;
    }

    out = it->second.meta;
    hits_.fetch_add(1u, std::memory_order_relaxed);
    return out.is_dir ? VfsLookupResult::HitDir : VfsLookupResult::HitFile;
}

void VfsDirectoryIndex::drain_frozen_readers() const noexcept {
    uint32_t spins = 0u;
    while (active_frozen_readers_.load(std::memory_order_acquire) != 0u) {
        if (++spins < 1024u) {
            YieldProcessor();
        } else if (spins < 1040u) {
            SwitchToThread();
        } else {
            Sleep(1u);
        }
    }
}

VfsLookupResult VfsDirectoryIndex::query(
    std::string_view rel_path, VfsEntryMeta& out) const noexcept {
    if (dirty_.load(std::memory_order_acquire)) {
        dynamic_bypasses_.fetch_add(1u, std::memory_order_relaxed);
        return VfsLookupResult::BypassDynamic;
    }

    if (frozen_.load(std::memory_order_acquire) &&
        !has_invalidations_.load(std::memory_order_acquire)) {
        active_frozen_readers_.fetch_add(1u, std::memory_order_seq_cst);
        if (frozen_.load(std::memory_order_acquire) &&
            !has_invalidations_.load(std::memory_order_acquire) &&
            !dirty_.load(std::memory_order_acquire)) {
            struct FrozenReaderGuard {
                std::atomic<uint32_t>& cnt;
                ~FrozenReaderGuard() noexcept {
                    cnt.fetch_sub(1u, std::memory_order_release);
                }
            } guard{active_frozen_readers_};
            return query_unlocked(rel_path, out, false);
        }
        active_frozen_readers_.fetch_sub(1u, std::memory_order_release);
    }

    auto* srw = reinterpret_cast<SRWLOCK*>(&srw_storage_);
    ScopedSrwShared lk(srw);
    if (dirty_.load(std::memory_order_acquire)) {
        dynamic_bypasses_.fetch_add(1u, std::memory_order_relaxed);
        return VfsLookupResult::BypassDynamic;
    }
    return query_unlocked(rel_path, out, has_invalidations_.load(std::memory_order_acquire));
}

VfsLookupResult VfsDirectoryIndex::query(std::wstring_view rel_path, VfsEntryMeta& out) const {
    const std::string utf8 = WideToUtf8(rel_path);
    return query(std::string_view(utf8), out);
}

VfsLookupResult VfsDirectoryIndex::list_directory_unlocked(
    std::string_view rel_dir, std::vector<VfsDirChild>& out, bool check_invalidations) const {
    out.clear();
    if (!has_roots_ || HasUnsafeRelativePathSyntax(rel_dir) || is_excluded_path(rel_dir)) {
        dynamic_bypasses_.fetch_add(1u, std::memory_order_relaxed);
        return VfsLookupResult::BypassDynamic;
    }

    if (check_invalidations && is_dir_invalidated_locked(rel_dir)) {
        dynamic_bypasses_.fetch_add(1u, std::memory_order_relaxed);
        return VfsLookupResult::BypassDynamic;
    }

    auto it = dir_children_.find(rel_dir);
    if (it == dir_children_.end()) {
        definite_negatives_.fetch_add(1u, std::memory_order_relaxed);
        return VfsLookupResult::DefiniteNotFound;
    }

    out = it->second;
    hits_.fetch_add(1u, std::memory_order_relaxed);
    return VfsLookupResult::HitDir;
}

VfsLookupResult VfsDirectoryIndex::list_directory(
    std::string_view rel_dir, std::vector<VfsDirChild>& out) const {
    if (dirty_.load(std::memory_order_acquire)) {
        out.clear();
        dynamic_bypasses_.fetch_add(1u, std::memory_order_relaxed);
        return VfsLookupResult::BypassDynamic;
    }

    if (frozen_.load(std::memory_order_acquire) &&
        !has_invalidations_.load(std::memory_order_acquire)) {
        active_frozen_readers_.fetch_add(1u, std::memory_order_seq_cst);
        if (frozen_.load(std::memory_order_acquire) &&
            !has_invalidations_.load(std::memory_order_acquire) &&
            !dirty_.load(std::memory_order_acquire)) {
            struct FrozenReaderGuard {
                std::atomic<uint32_t>& cnt;
                ~FrozenReaderGuard() noexcept {
                    cnt.fetch_sub(1u, std::memory_order_release);
                }
            } guard{active_frozen_readers_};
            return list_directory_unlocked(rel_dir, out, false);
        }
        active_frozen_readers_.fetch_sub(1u, std::memory_order_release);
    }

    auto* srw = reinterpret_cast<SRWLOCK*>(&srw_storage_);
    ScopedSrwShared lk(srw);
    if (dirty_.load(std::memory_order_acquire)) {
        out.clear();
        dynamic_bypasses_.fetch_add(1u, std::memory_order_relaxed);
        return VfsLookupResult::BypassDynamic;
    }
    return list_directory_unlocked(rel_dir, out, has_invalidations_.load(std::memory_order_acquire));
}

std::vector<VfsDirChild> VfsDirectoryIndex::list_directory(std::string_view rel_dir) const {
    std::vector<VfsDirChild> result;
    (void)list_directory(rel_dir, result);
    return result;
}

void VfsDirectoryIndex::invalidate_path(std::string_view rel_path) {
    if (HasUnsafeRelativePathSyntax(rel_path)) {
        mark_dirty();
        return;
    }
    const std::string norm = MaterializeNormalizedUtf8(rel_path);
    auto* srw = reinterpret_cast<SRWLOCK*>(&srw_storage_);
    ScopedSrwExclusive lk(srw);
    if (norm.empty()) {
        dirty_.store(true, std::memory_order_release);
        invalidations_.fetch_add(1u, std::memory_order_relaxed);
        return;
    }
    invalidated_paths_.insert(norm);
    invalidated_dirs_.insert(norm);
    const size_t slash = norm.rfind('/');
    const std::string parent = (slash == std::string::npos) ? std::string{} : norm.substr(0u, slash);
    invalidated_dirs_.insert(parent);
    has_invalidations_.store(true, std::memory_order_release);
    invalidations_.fetch_add(1u, std::memory_order_relaxed);
}

void VfsDirectoryIndex::invalidate_path(std::wstring_view rel_path) {
    invalidate_path(std::string_view(WideToUtf8(rel_path)));
}

void VfsDirectoryIndex::mark_dirty() noexcept {
    dirty_.store(true, std::memory_order_release);
    invalidations_.fetch_add(1u, std::memory_order_relaxed);
}

void VfsDirectoryIndex::clear() noexcept {
    auto* srw = reinterpret_cast<SRWLOCK*>(&srw_storage_);
    ScopedSrwExclusive lk(srw);
    frozen_.store(false, std::memory_order_seq_cst);
    drain_frozen_readers();
    entries_.clear();
    dir_children_.clear();
    excluded_prefixes_.clear();
    invalidated_paths_.clear();
    invalidated_dirs_.clear();
    has_roots_     = false;
    indexed_files_ = 0u;
    indexed_dirs_  = 0u;
    dirty_.store(false, std::memory_order_release);
    has_invalidations_.store(false, std::memory_order_release);
}

VfsDirectoryIndexStats VfsDirectoryIndex::stats() const noexcept {
    VfsDirectoryIndexStats s{};
    s.hits               = hits_.load(std::memory_order_relaxed);
    s.definite_negatives = definite_negatives_.load(std::memory_order_relaxed);
    s.dynamic_bypasses   = dynamic_bypasses_.load(std::memory_order_relaxed);
    s.invalidations      = invalidations_.load(std::memory_order_relaxed);
    s.frozen             = frozen_.load(std::memory_order_acquire);
    s.dirty              = dirty_.load(std::memory_order_acquire);

    auto* srw = reinterpret_cast<SRWLOCK*>(&srw_storage_);
    ScopedSrwShared lk(srw);
    s.indexed_files = indexed_files_;
    s.indexed_dirs  = indexed_dirs_;
    return s;
}

void VfsDirectoryIndex::reset_query_stats() noexcept {
    hits_.store(0u, std::memory_order_relaxed);
    definite_negatives_.store(0u, std::memory_order_relaxed);
    dynamic_bypasses_.store(0u, std::memory_order_relaxed);
    invalidations_.store(0u, std::memory_order_relaxed);
}

} // namespace ckit::vfs
