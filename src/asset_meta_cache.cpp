#define WIN32_LEAN_AND_MEAN
#include <windows.h>

#include "asset_meta_cache.h"

#include <algorithm>
#include <atomic>
#include <cstring>
#include <limits>

namespace ckit::asset {

namespace {

static_assert(sizeof(SRWLOCK) == sizeof(void*), "SRWLOCK must be pointer-sized");

constexpr uint64_t kFnvOffsetBasis = 0xCBF29CE484222325ULL;
constexpr uint64_t kFnvPrime       = 0x100000001B3ULL;
constexpr uint64_t kMaxCacheBytes  = 64ULL * 1024ULL * 1024ULL; // 64 MiB hard cap

std::atomic<uint64_t> g_tmp_seq{0u};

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

    void unlock() noexcept {
        if (locked_) {
            ReleaseSRWLockExclusive(lock_);
            locked_ = false;
        }
    }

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

    void unlock() noexcept {
        if (locked_) {
            ReleaseSRWLockShared(lock_);
            locked_ = false;
        }
    }

private:
    SRWLOCK* lock_;
    bool     locked_;
};

// Zero-allocation streaming Windows path normalizer for UTF-8 strings:
// - Strips repeated leading "./" or ".\" (and immediately following slashes)
// - Maps '\' -> '/'
// - Collapses repeated slashes "//" -> "/"
// - Lowercases ASCII 'A'-'Z' -> 'a'-'z'
class NormalizedPathCursor {
public:
    explicit NormalizedPathCursor(std::string_view sv) noexcept : sv_(sv), idx_(0u) {
        skip_leading_dot_slashes();
    }

    // Returns next normalized byte [0..255], or -1 at end of stream.
    [[nodiscard]] int next() noexcept {
        if (idx_ >= sv_.size()) {
            return -1;
        }
        unsigned char c = normalize_char(static_cast<unsigned char>(sv_[idx_++]));
        if (c == '/') {
            while (idx_ < sv_.size() && is_slash(static_cast<unsigned char>(sv_[idx_]))) {
                ++idx_;
            }
        }
        return static_cast<int>(c);
    }

private:
    static constexpr bool is_slash(unsigned char c) noexcept {
        return c == '/' || c == '\\';
    }

    static constexpr unsigned char normalize_char(unsigned char c) noexcept {
        if (c == '\\') return '/';
        if (c >= 'A' && c <= 'Z') return static_cast<unsigned char>(c - 'A' + 'a');
        return c;
    }

    void skip_leading_dot_slashes() noexcept {
        for (;;) {
            if (idx_ + 1u < sv_.size() && sv_[idx_] == '.' &&
                is_slash(static_cast<unsigned char>(sv_[idx_ + 1u]))) {
                idx_ += 2u;
                while (idx_ < sv_.size() && is_slash(static_cast<unsigned char>(sv_[idx_]))) {
                    ++idx_;
                }
                continue;
            }
            break;
        }
    }

    std::string_view sv_;
    size_t           idx_;
};

uint64_t HashNormalizedPathUtf8(std::string_view sv) noexcept {
    uint64_t h = kFnvOffsetBasis;
    NormalizedPathCursor cur(sv);
    for (int ch = cur.next(); ch >= 0; ch = cur.next()) {
        h ^= static_cast<uint64_t>(static_cast<uint8_t>(ch));
        h *= kFnvPrime;
    }
    return h;
}

bool EqualNormalizedPathUtf8(std::string_view a, std::string_view b) noexcept {
    NormalizedPathCursor ca(a);
    NormalizedPathCursor cb(b);
    for (;;) {
        const int x = ca.next();
        const int y = cb.next();
        if (x != y) return false;
        if (x < 0) return true;
    }
}

int CompareNormalizedPathUtf8(std::string_view a, std::string_view b) noexcept {
    NormalizedPathCursor ca(a);
    NormalizedPathCursor cb(b);
    for (;;) {
        const int x = ca.next();
        const int y = cb.next();
        if (x != y) return (x < y) ? -1 : 1;
        if (x < 0) return 0;
    }
}

uint64_t Fnv1aUpdate(uint64_t h, const void* data, size_t len) noexcept {
    const auto* p = static_cast<const uint8_t*>(data);
    for (size_t i = 0u; i < len; ++i) {
        h ^= static_cast<uint64_t>(p[i]);
        h *= kFnvPrime;
    }
    return h;
}

#pragma pack(push, 1)
struct DiskHeader {
    uint32_t magic;
    uint32_t version;
    uint32_t entry_count;
    uint32_t reserved;
    uint64_t checksum;
};

struct DiskEntry {
    uint64_t path_hash;
    uint64_t file_size;
    uint64_t mtime_100ns;
    uint8_t  kind;
    uint8_t  pad[3];
    uint32_t dim0;
    uint32_t dim1;
    uint32_t rate_or_fmt;
    uint32_t duration_ms;
    uint32_t flags;
};
#pragma pack(pop)

static_assert(sizeof(DiskHeader) == 24u, "DiskHeader must be 24 bytes");
static_assert(sizeof(DiskEntry) == 48u, "DiskEntry must be 48 bytes");

uint64_t ComputeDiskChecksum(const DiskHeader& hdr, const DiskEntry* entries, uint32_t count) noexcept {
    uint64_t h = kFnvOffsetBasis;
    h = Fnv1aUpdate(h, &hdr.magic, sizeof(hdr.magic));
    h = Fnv1aUpdate(h, &hdr.version, sizeof(hdr.version));
    h = Fnv1aUpdate(h, &hdr.entry_count, sizeof(hdr.entry_count));
    h = Fnv1aUpdate(h, &hdr.reserved, sizeof(hdr.reserved));
    if (count > 0u && entries != nullptr) {
        h = Fnv1aUpdate(h, entries, static_cast<size_t>(count) * sizeof(DiskEntry));
    }
    return h;
}

std::wstring Utf8ToWide(std::string_view s) {
    if (s.empty() || s.size() > static_cast<size_t>((std::numeric_limits<int>::max)())) {
        return {};
    }
    const int need = MultiByteToWideChar(
        CP_UTF8, 0, s.data(), static_cast<int>(s.size()), nullptr, 0);
    if (need <= 0) return {};
    std::wstring out(static_cast<size_t>(need), L'\0');
    const int wrote = MultiByteToWideChar(
        CP_UTF8, 0, s.data(), static_cast<int>(s.size()), out.data(), need);
    if (wrote <= 0) return {};
    out.resize(static_cast<size_t>(wrote));
    return out;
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

std::wstring NormalizeWindowsPath(const std::wstring& raw) {
    if (raw.empty()) return {};
    std::wstring norm = raw;
    for (wchar_t& ch : norm) {
        if (ch == L'/') ch = L'\\';
    }
    const bool has_ext =
        (norm.size() >= 4u && norm[0] == L'\\' && norm[1] == L'\\' &&
         (norm[2] == L'?' || norm[2] == L'.') && norm[3] == L'\\');
    if (has_ext) {
        return norm;
    }

    const bool is_abs = IsAbsoluteWindowsPath(norm);
    if (!is_abs || norm.size() >= 200u) {
        DWORD need = GetFullPathNameW(norm.c_str(), 0u, nullptr, nullptr);
        if (need > 0u) {
            std::wstring full(static_cast<size_t>(need), L'\0');
            DWORD got = GetFullPathNameW(norm.c_str(), need, full.data(), nullptr);
            if (got > 0u && got < need) {
                full.resize(static_cast<size_t>(got));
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

HANDLE CreateFileWithRetry(
    LPCWSTR lpFileName,
    DWORD   dwDesiredAccess,
    DWORD   dwShareMode,
    DWORD   dwCreationDisposition,
    DWORD   dwFlagsAndAttributes) noexcept
{
    static constexpr DWORD kBackoffMs[2] = {5u, 15u};
    constexpr int kMaxAttempts = 3;
    for (int attempt = 0; attempt < kMaxAttempts; ++attempt) {
        HANDLE h = CreateFileW(
            lpFileName,
            dwDesiredAccess,
            dwShareMode,
            nullptr,
            dwCreationDisposition,
            dwFlagsAndAttributes,
            nullptr);
        if (h != INVALID_HANDLE_VALUE) {
            return h;
        }
        const DWORD err = GetLastError();
        if (err != ERROR_SHARING_VIOLATION && err != ERROR_ACCESS_DENIED) {
            return INVALID_HANDLE_VALUE;
        }
        if (attempt + 1 < kMaxAttempts) {
            Sleep(kBackoffMs[attempt]);
        }
    }
    return INVALID_HANDLE_VALUE;
}

bool DeleteFileWithRetry(LPCWSTR lpFileName) noexcept {
    static constexpr DWORD kBackoffMs[2] = {5u, 15u};
    constexpr int kMaxAttempts = 3;
    for (int attempt = 0; attempt < kMaxAttempts; ++attempt) {
        if (DeleteFileW(lpFileName)) {
            return true;
        }
        const DWORD err = GetLastError();
        if (err == ERROR_FILE_NOT_FOUND || err == ERROR_PATH_NOT_FOUND) {
            return true;
        }
        if (err != ERROR_SHARING_VIOLATION && err != ERROR_ACCESS_DENIED) {
            return false;
        }
        if (attempt + 1 < kMaxAttempts) {
            Sleep(kBackoffMs[attempt]);
        }
    }
    return false;
}

bool AtomicMoveWithRetry(const std::wstring& tmp_path, const std::wstring& target_path) noexcept {
    static constexpr DWORD kBackoffMs[7] = {5u, 10u, 20u, 40u, 80u, 160u, 320u};
    constexpr int kMaxAttempts = 8;
    for (int attempt = 0; attempt < kMaxAttempts; ++attempt) {
        if (MoveFileExW(tmp_path.c_str(), target_path.c_str(),
                        MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH)) {
            return true;
        }
        const DWORD err = GetLastError();
        if (err != ERROR_SHARING_VIOLATION && err != ERROR_ACCESS_DENIED) {
            return false;
        }
        if (attempt + 1 < kMaxAttempts) {
            Sleep(kBackoffMs[attempt]);
        }
    }
    return false;
}

bool WriteAll(HANDLE hFile, const uint8_t* data, size_t len) noexcept {
    size_t off = 0u;
    while (off < len) {
        const size_t rem = len - off;
        const DWORD chunk = (rem > 32u * 1024u * 1024u)
            ? static_cast<DWORD>(32u * 1024u * 1024u)
            : static_cast<DWORD>(rem);
        DWORD written = 0u;
        if (!WriteFile(hFile, data + off, chunk, &written, nullptr) || written == 0u) {
            return false;
        }
        off += static_cast<size_t>(written);
    }
    return true;
}

bool ReadAll(HANDLE hFile, uint8_t* dst, size_t len) noexcept {
    size_t off = 0u;
    while (off < len) {
        const size_t rem = len - off;
        const DWORD chunk = (rem > 32u * 1024u * 1024u)
            ? static_cast<DWORD>(32u * 1024u * 1024u)
            : static_cast<DWORD>(rem);
        DWORD got = 0u;
        if (!ReadFile(hFile, dst + off, chunk, &got, nullptr) || got == 0u) {
            return false;
        }
        off += static_cast<size_t>(got);
    }
    return true;
}

} // namespace

uint64_t HashAssetPath(std::string_view path) noexcept {
    return HashNormalizedPathUtf8(path);
}

uint64_t HashAssetPath(std::wstring_view path) noexcept {
    auto is_wslash = [](wchar_t ch) noexcept -> bool {
        return ch == L'/' || ch == L'\\';
    };

    size_t i = 0u;
    while (i + 1u < path.size() && path[i] == L'.' && is_wslash(path[i + 1u])) {
        i += 2u;
        while (i < path.size() && is_wslash(path[i])) {
            ++i;
        }
    }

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

    while (i < path.size()) {
        uint32_t cp = static_cast<uint16_t>(path[i++]);
        if (cp == static_cast<uint32_t>(L'/') || cp == static_cast<uint32_t>(L'\\')) {
            feed_byte('/');
            while (i < path.size() && is_wslash(path[i])) {
                ++i;
            }
            continue;
        }
        if (cp >= static_cast<uint32_t>(L'A') && cp <= static_cast<uint32_t>(L'Z')) {
            feed_byte(static_cast<uint8_t>(cp - static_cast<uint32_t>(L'A') + static_cast<uint32_t>(L'a')));
            continue;
        }
        if (cp >= 0xD800u && cp <= 0xDBFFu) {
            if (i < path.size()) {
                const uint32_t low = static_cast<uint16_t>(path[i]);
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
    return h;
}

AssetMetaCache::AssetMetaCache() noexcept {
    InitializeSRWLock(reinterpret_cast<SRWLOCK*>(&srw_storage_));
}

bool AssetMetaCache::lookup(uint64_t path_hash,
                            uint64_t file_size,
                            uint64_t mtime_100ns,
                            AssetMetaRecord& out_record) noexcept {
    auto* srw = reinterpret_cast<SRWLOCK*>(&srw_storage_);
    bool needs_stale_evict = false;
    {
        ScopedSrwShared lk(srw);
        auto it = entries_.find(path_hash);
        if (it == entries_.end()) {
            misses_.fetch_add(1u, std::memory_order_relaxed);
            return false;
        }
        if (it->second.file_size == file_size && it->second.mtime_100ns == mtime_100ns) {
            out_record = it->second.record;
            hits_.fetch_add(1u, std::memory_order_relaxed);
            return true;
        }
        needs_stale_evict = true;
    }

    if (needs_stale_evict) {
        ScopedSrwExclusive lk(srw);
        auto it = entries_.find(path_hash);
        if (it == entries_.end()) {
            misses_.fetch_add(1u, std::memory_order_relaxed);
            return false;
        }
        if (it->second.file_size == file_size && it->second.mtime_100ns == mtime_100ns) {
            out_record = it->second.record;
            hits_.fetch_add(1u, std::memory_order_relaxed);
            return true;
        }
        entries_.erase(it);
        stale_evictions_.fetch_add(1u, std::memory_order_relaxed);
        misses_.fetch_add(1u, std::memory_order_relaxed);
        dirty_ = true;
        ++mutation_gen_;
    }
    return false;
}

void AssetMetaCache::put(uint64_t path_hash,
                         uint64_t file_size,
                         uint64_t mtime_100ns,
                         const AssetMetaRecord& record) {
    auto* srw = reinterpret_cast<SRWLOCK*>(&srw_storage_);
    ScopedSrwExclusive lk(srw);

    auto it = entries_.find(path_hash);
    if (it != entries_.end()) {
        if (it->second.file_size == file_size &&
            it->second.mtime_100ns == mtime_100ns &&
            it->second.record == record) {
            return;
        }
        it->second.file_size   = file_size;
        it->second.mtime_100ns = mtime_100ns;
        it->second.record      = record;
        dirty_ = true;
        ++mutation_gen_;
        return;
    }

    entries_.emplace(path_hash, CachedEntry{file_size, mtime_100ns, record});
    dirty_ = true;
    ++mutation_gen_;
}

bool AssetMetaCache::load_from_file(const std::wstring& path) {
    auto* srw = reinterpret_cast<SRWLOCK*>(&srw_storage_);
    auto discard_clean = [&]() noexcept {
        ScopedSrwExclusive lk(srw);
        entries_.clear();
        dirty_ = false;
        ++mutation_gen_;
    };

    if (path.empty()) {
        discard_clean();
        return false;
    }

    const std::wstring norm_path = NormalizeWindowsPath(path);
    HANDLE hFile = CreateFileWithRetry(
        norm_path.c_str(),
        GENERIC_READ,
        FILE_SHARE_READ,
        OPEN_EXISTING,
        FILE_ATTRIBUTE_NORMAL | FILE_FLAG_SEQUENTIAL_SCAN);
    if (hFile == INVALID_HANDLE_VALUE) {
        discard_clean();
        return false;
    }

    LARGE_INTEGER file_sz{};
    if (!GetFileSizeEx(hFile, &file_sz) ||
        file_sz.QuadPart < static_cast<LONGLONG>(sizeof(DiskHeader)) ||
        static_cast<uint64_t>(file_sz.QuadPart) > kMaxCacheBytes) {
        CloseHandle(hFile);
        discard_clean();
        return false;
    }

    const size_t total_bytes = static_cast<size_t>(file_sz.QuadPart);
    std::vector<uint8_t> raw;
    try {
        raw.resize(total_bytes);
    } catch (...) {
        CloseHandle(hFile);
        discard_clean();
        return false;
    }

    const bool read_ok = ReadAll(hFile, raw.data(), total_bytes);
    CloseHandle(hFile);
    if (!read_ok) {
        discard_clean();
        return false;
    }

    DiskHeader hdr{};
    std::memcpy(&hdr, raw.data(), sizeof(DiskHeader));
    if (hdr.magic != kFileMagic || hdr.version != kSchemaVersion || hdr.reserved != 0u) {
        discard_clean();
        return false;
    }

    const uint64_t expected_bytes =
        static_cast<uint64_t>(sizeof(DiskHeader)) +
        static_cast<uint64_t>(hdr.entry_count) * static_cast<uint64_t>(sizeof(DiskEntry));
    if (expected_bytes != static_cast<uint64_t>(total_bytes)) {
        discard_clean();
        return false;
    }

    const DiskEntry* disk_entries = (hdr.entry_count > 0u)
        ? reinterpret_cast<const DiskEntry*>(raw.data() + sizeof(DiskHeader))
        : nullptr;
    const uint64_t computed_crc = ComputeDiskChecksum(hdr, disk_entries, hdr.entry_count);
    if (computed_crc != hdr.checksum) {
        discard_clean();
        return false;
    }

    std::unordered_map<uint64_t, CachedEntry> loaded;
    try {
        loaded.reserve(hdr.entry_count);
        for (uint32_t i = 0u; i < hdr.entry_count; ++i) {
            DiskEntry de{};
            std::memcpy(&de, raw.data() + sizeof(DiskHeader) + static_cast<size_t>(i) * sizeof(DiskEntry), sizeof(DiskEntry));
            CachedEntry ce{};
            ce.file_size          = de.file_size;
            ce.mtime_100ns        = de.mtime_100ns;
            ce.record.kind        = de.kind;
            ce.record.dim0        = de.dim0;
            ce.record.dim1        = de.dim1;
            ce.record.rate_or_fmt = de.rate_or_fmt;
            ce.record.duration_ms = de.duration_ms;
            ce.record.flags       = de.flags;
            loaded[de.path_hash]  = ce;
        }
    } catch (...) {
        discard_clean();
        return false;
    }

    {
        ScopedSrwExclusive lk(srw);
        entries_ = std::move(loaded);
        dirty_ = false;
        ++mutation_gen_;
    }
    return true;
}

bool AssetMetaCache::load_from_file(std::string_view path) {
    return load_from_file(Utf8ToWide(path));
}

bool AssetMetaCache::save_to_file(const std::wstring& path) {
    if (path.empty()) return false;

    auto* srw = reinterpret_cast<SRWLOCK*>(&srw_storage_);
    std::vector<DiskEntry> sorted_entries;
    uint64_t snap_gen = 0u;
    try {
        ScopedSrwShared lk(srw);
        const uint64_t projected_bytes =
            static_cast<uint64_t>(sizeof(DiskHeader)) +
            static_cast<uint64_t>(entries_.size()) * static_cast<uint64_t>(sizeof(DiskEntry));
        if (projected_bytes > kMaxCacheBytes ||
            entries_.size() > static_cast<size_t>((std::numeric_limits<uint32_t>::max)())) {
            return false;
        }
        snap_gen = mutation_gen_;
        sorted_entries.reserve(entries_.size());
        for (const auto& kv : entries_) {
            DiskEntry de{};
            de.path_hash   = kv.first;
            de.file_size   = kv.second.file_size;
            de.mtime_100ns = kv.second.mtime_100ns;
            de.kind        = kv.second.record.kind;
            de.dim0        = kv.second.record.dim0;
            de.dim1        = kv.second.record.dim1;
            de.rate_or_fmt = kv.second.record.rate_or_fmt;
            de.duration_ms = kv.second.record.duration_ms;
            de.flags       = kv.second.record.flags;
            sorted_entries.push_back(de);
        }
    } catch (...) {
        return false;
    }

    const uint64_t total_bytes_u64 =
        static_cast<uint64_t>(sizeof(DiskHeader)) +
        static_cast<uint64_t>(sorted_entries.size()) * static_cast<uint64_t>(sizeof(DiskEntry));
    if (total_bytes_u64 > kMaxCacheBytes ||
        sorted_entries.size() > static_cast<size_t>((std::numeric_limits<uint32_t>::max)())) {
        return false;
    }

    std::sort(sorted_entries.begin(), sorted_entries.end(),
              [](const DiskEntry& a, const DiskEntry& b) noexcept {
                  return a.path_hash < b.path_hash;
              });

    DiskHeader hdr{};
    hdr.magic       = kFileMagic;
    hdr.version     = kSchemaVersion;
    hdr.entry_count = static_cast<uint32_t>(sorted_entries.size());
    hdr.reserved    = 0u;
    hdr.checksum    = ComputeDiskChecksum(
        hdr, sorted_entries.empty() ? nullptr : sorted_entries.data(), hdr.entry_count);

    std::vector<uint8_t> buf;
    try {
        buf.resize(static_cast<size_t>(total_bytes_u64));
    } catch (...) {
        return false;
    }
    std::memcpy(buf.data(), &hdr, sizeof(DiskHeader));
    if (!sorted_entries.empty()) {
        std::memcpy(buf.data() + sizeof(DiskHeader),
                    sorted_entries.data(),
                    sorted_entries.size() * sizeof(DiskEntry));
    }

    const std::wstring norm_target = NormalizeWindowsPath(path);
    const uint64_t seq = g_tmp_seq.fetch_add(1u, std::memory_order_relaxed) + 1u;
    const std::wstring tmp_path = NormalizeWindowsPath(
        norm_target + L".tmp." + std::to_wstring(GetCurrentProcessId()) + L"." + std::to_wstring(seq));

    HANDLE hFile = CreateFileWithRetry(
        tmp_path.c_str(),
        GENERIC_WRITE,
        0u,
        CREATE_ALWAYS,
        FILE_ATTRIBUTE_NORMAL | FILE_FLAG_SEQUENTIAL_SCAN);
    if (hFile == INVALID_HANDLE_VALUE) {
        return false;
    }

    bool ok = WriteAll(hFile, buf.data(), buf.size());
    if (ok && !FlushFileBuffers(hFile)) {
        ok = false;
    }
    if (!CloseHandle(hFile)) {
        ok = false;
    }

    if (!ok) {
        DeleteFileWithRetry(tmp_path.c_str());
        return false;
    }

    if (!AtomicMoveWithRetry(tmp_path, norm_target)) {
        DeleteFileWithRetry(tmp_path.c_str());
        return false;
    }

    {
        ScopedSrwExclusive lk(srw);
        if (mutation_gen_ == snap_gen) {
            dirty_ = false;
        }
    }
    return true;
}

bool AssetMetaCache::save_to_file(std::string_view path) {
    return save_to_file(Utf8ToWide(path));
}

AssetMetaCacheStats AssetMetaCache::stats() const noexcept {
    AssetMetaCacheStats copy{};
    copy.hits            = hits_.load(std::memory_order_relaxed);
    copy.misses          = misses_.load(std::memory_order_relaxed);
    copy.stale_evictions = stale_evictions_.load(std::memory_order_relaxed);
    auto* srw = reinterpret_cast<SRWLOCK*>(&srw_storage_);
    ScopedSrwShared lk(srw);
    copy.dirty = dirty_;
    return copy;
}

size_t AssetMetaCache::size() const noexcept {
    auto* srw = reinterpret_cast<SRWLOCK*>(&srw_storage_);
    ScopedSrwShared lk(srw);
    return entries_.size();
}

void AssetMetaCache::clear() noexcept {
    auto* srw = reinterpret_cast<SRWLOCK*>(&srw_storage_);
    ScopedSrwExclusive lk(srw);
    entries_.clear();
    dirty_ = false;
    ++mutation_gen_;
}

// -----------------------------------------------------------------------------
// LocDedupIndex
// -----------------------------------------------------------------------------

size_t LocDedupIndex::TransparentStrHash::operator()(std::string_view sv) const noexcept {
    return static_cast<size_t>(HashNormalizedPathUtf8(sv));
}

bool LocDedupIndex::TransparentStrEq::operator()(std::string_view a, std::string_view b) const noexcept {
    return EqualNormalizedPathUtf8(a, b);
}

void LocDedupIndex::register_candidate(std::string_view logical_key,
                                       std::string_view physical_path,
                                       uint32_t         load_order,
                                       uint64_t         file_size,
                                       uint64_t         mtime_100ns) {
    ++total_registered_;

    auto it = winners_.find(logical_key);
    if (it == winners_.end()) {
        LocCandidate cand{};
        cand.logical_key.assign(logical_key.data(), logical_key.size());
        cand.physical_path.assign(physical_path.data(), physical_path.size());
        cand.load_order  = load_order;
        cand.file_size   = file_size;
        cand.mtime_100ns = mtime_100ns;
        std::string key_copy = cand.logical_key;
        winners_.emplace(std::move(key_copy), std::move(cand));
        return;
    }

    ++duplicate_count_skipped_;
    LocCandidate& cur = it->second;
    const bool incoming_wins =
        (load_order > cur.load_order) ||
        (load_order == cur.load_order &&
         CompareNormalizedPathUtf8(physical_path, cur.physical_path) > 0);
    if (incoming_wins) {
        cur.physical_path.assign(physical_path.data(), physical_path.size());
        cur.load_order  = load_order;
        cur.file_size   = file_size;
        cur.mtime_100ns = mtime_100ns;
    }
}

LocWinningSet LocDedupIndex::finalize_winning_set() const {
    LocWinningSet res{};
    res.total_registered        = total_registered_;
    res.duplicate_count_skipped = duplicate_count_skipped_;
    res.files.reserve(winners_.size());
    for (const auto& kv : winners_) {
        res.files.push_back(kv.second);
    }
    std::sort(res.files.begin(), res.files.end(),
              [](const LocCandidate& a, const LocCandidate& b) noexcept {
                  const int cmp = CompareNormalizedPathUtf8(a.logical_key, b.logical_key);
                  if (cmp != 0) return cmp < 0;
                  return a.logical_key < b.logical_key;
              });
    return res;
}

bool LocDedupIndex::should_parse(std::string_view logical_key,
                                 std::string_view physical_path) const noexcept {
    auto it = winners_.find(logical_key);
    if (it == winners_.end()) {
        return true;
    }
    return EqualNormalizedPathUtf8(it->second.physical_path, physical_path);
}

void LocDedupIndex::clear() noexcept {
    winners_.clear();
    total_registered_        = 0u;
    duplicate_count_skipped_ = 0u;
}

} // namespace ckit::asset
