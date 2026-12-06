#pragma once
// -----------------------------------------------------------------------------
// clausewitz_kit: Unified O(1) RAM Directory Listing & Negative-Stat VFS Index
// Walks game/mod root directories once via Win32 FindFirstFileExW (large fetch),
// normalizes relative paths deterministically, and serves lock-free/shared-lock
// O(1) positive, negative, and directory-listing queries while bypassing mutable
// dynamic subtrees (save games, logs, dumps, crashes).
// 100% checksum-neutral, MP & Ironman safe, Win7-safe.
// -----------------------------------------------------------------------------

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace ckit::vfs {

struct VfsEntryMeta {
    uint64_t file_size   = 0u;
    uint64_t mtime_100ns = 0u;
    uint32_t root_index  = 0u;
    bool     is_dir      = false;
};

enum class VfsLookupResult : uint8_t {
    HitFile          = 0u,
    HitDir           = 1u,
    DefiniteNotFound = 2u,
    BypassDynamic    = 3u
};

struct VfsDirChild {
    std::string  name;
    std::string  rel_path;
    VfsEntryMeta meta{};
};

struct VfsDirectoryIndexStats {
    uint64_t indexed_files      = 0u;
    uint64_t indexed_dirs       = 0u;
    uint64_t hits               = 0u;
    uint64_t definite_negatives = 0u;
    uint64_t dynamic_bypasses   = 0u;
    uint64_t invalidations      = 0u;
    bool     frozen             = false;
    bool     dirty              = false;
};

// Deterministic FNV-1a 64-bit VFS path hash with identical UTF-8 / UTF-16
// normalization ('\' -> '/', strip './', collapse '//', ASCII lowercase).
[[nodiscard]] uint64_t HashVfsPath(std::string_view rel_path) noexcept;
[[nodiscard]] uint64_t HashVfsPath(std::wstring_view rel_path) noexcept;

// Unified cross-game O(1) RAM VFS index.
// Root precedence: later entries in `root_dirs` override earlier entries
// (matching Paradox base-game + mod load order).
class VfsDirectoryIndex {
public:
    VfsDirectoryIndex() noexcept;
    ~VfsDirectoryIndex() = default;

    VfsDirectoryIndex(const VfsDirectoryIndex&) = delete;
    VfsDirectoryIndex& operator=(const VfsDirectoryIndex&) = delete;

    // Walks each root directory tree using Win32 FindFirstFileExW
    // (FindExInfoBasic + FIND_FIRST_EX_LARGE_FETCH), skipping `excluded_subtrees`.
    // Returns true if indexing completed with at least one valid root (or empty root_dirs).
    bool build_from_roots(
        const std::vector<std::wstring>& root_dirs,
        const std::vector<std::wstring>& excluded_subtrees = {
            L"save games", L"logs", L"dumps", L"crashes"
        });

    // Marks the index immutable so `query()` and `list_directory()` execute
    // lock-free until `invalidate_path()`, `mark_dirty()`, or `clear()`.
    void freeze() noexcept;

    // O(1) zero-allocation stat/existence lookup.
    // Paths under excluded subtrees, unsafe traversal/absolute paths, or dirty/
    // invalidated entries always return `VfsLookupResult::BypassDynamic`.
    [[nodiscard]] VfsLookupResult query(std::string_view rel_path, VfsEntryMeta& out) const noexcept;
    [[nodiscard]] VfsLookupResult query(std::wstring_view rel_path, VfsEntryMeta& out) const;

    // O(1) RAM directory listing (sorted deterministically by normalized rel_path).
    // Returns HitDir on cached listing, DefiniteNotFound if absent, or
    // BypassDynamic if the directory is excluded, invalidated, or dirty.
    [[nodiscard]] VfsLookupResult list_directory(
        std::string_view rel_dir, std::vector<VfsDirChild>& out) const;

    // Convenience direct-return overload (returns empty vector if not HitDir).
    [[nodiscard]] std::vector<VfsDirChild> list_directory(std::string_view rel_dir) const;

    // Invalidates a specific relative path (and its parent directory listing)
    // when a runtime write/delete occurs outside excluded subtrees.
    void invalidate_path(std::string_view rel_path);
    void invalidate_path(std::wstring_view rel_path);

    // Globally marks the index dirty so all subsequent queries return BypassDynamic.
    void mark_dirty() noexcept;

    void clear() noexcept;

    [[nodiscard]] bool is_frozen() const noexcept {
        return frozen_.load(std::memory_order_acquire);
    }

    [[nodiscard]] bool is_dirty() const noexcept {
        return dirty_.load(std::memory_order_acquire);
    }

    [[nodiscard]] VfsDirectoryIndexStats stats() const noexcept;
    void reset_query_stats() noexcept;

private:
    struct TransparentPathHash {
        using is_transparent = void;
        [[nodiscard]] size_t operator()(std::string_view sv) const noexcept;
        [[nodiscard]] size_t operator()(const std::string& s) const noexcept {
            return (*this)(std::string_view(s));
        }
    };

    struct TransparentPathEq {
        using is_transparent = void;
        [[nodiscard]] bool operator()(std::string_view a, std::string_view b) const noexcept;
    };

    struct IndexedRecord {
        std::string  name;
        VfsEntryMeta meta{};
    };

    using EntryMap = std::unordered_map<
        std::string, IndexedRecord, TransparentPathHash, TransparentPathEq>;
    using DirListingMap = std::unordered_map<
        std::string, std::vector<VfsDirChild>, TransparentPathHash, TransparentPathEq>;
    using PathSet = std::unordered_set<
        std::string, TransparentPathHash, TransparentPathEq>;

    [[nodiscard]] bool is_excluded_path(std::string_view rel_path) const noexcept;
    [[nodiscard]] bool is_path_invalidated_locked(std::string_view rel_path) const noexcept;
    [[nodiscard]] bool is_dir_invalidated_locked(std::string_view rel_dir) const noexcept;
    [[nodiscard]] VfsLookupResult query_unlocked(
        std::string_view rel_path, VfsEntryMeta& out, bool check_invalidations) const noexcept;
    [[nodiscard]] VfsLookupResult list_directory_unlocked(
        std::string_view rel_dir, std::vector<VfsDirChild>& out, bool check_invalidations) const;

    mutable void*            srw_storage_ = nullptr;
    EntryMap                 entries_;
    DirListingMap            dir_children_;
    std::vector<std::string> excluded_prefixes_;
    PathSet                  invalidated_paths_;
    PathSet                  invalidated_dirs_;
    bool                     has_roots_ = false;
    uint64_t                 indexed_files_ = 0u;
    uint64_t                 indexed_dirs_  = 0u;

    std::atomic<bool>             frozen_{false};
    std::atomic<bool>             dirty_{false};
    std::atomic<bool>             has_invalidations_{false};
    mutable std::atomic<uint64_t> hits_{0u};
    mutable std::atomic<uint64_t> definite_negatives_{0u};
    mutable std::atomic<uint64_t> dynamic_bypasses_{0u};
    std::atomic<uint64_t>         invalidations_{0u};
};

} // namespace ckit::vfs

namespace ckit {
using vfs::VfsEntryMeta;
using vfs::VfsLookupResult;
using vfs::VfsDirChild;
using vfs::VfsDirectoryIndexStats;
using vfs::HashVfsPath;
using vfs::VfsDirectoryIndex;
} // namespace ckit
