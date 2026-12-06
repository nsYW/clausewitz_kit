#pragma once
// -----------------------------------------------------------------------------
// clausewitz_kit: Persistent Cold-Startup Asset Metadata Cache &
// Single-Pass Load-Order Localisation Override Deduplicator
// 100% checksum-neutral, MP & Ironman safe, Win7-safe, deterministic.
// -----------------------------------------------------------------------------

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace ckit::asset {

enum class AssetMetaKind : uint8_t {
    Unknown     = 0u,
    AudioMeta   = 1u,
    TextureMeta = 2u,
    FontMeta    = 3u
};

struct AssetMetaKey {
    uint64_t path_hash   = 0u;
    uint64_t file_size   = 0u;
    uint64_t mtime_100ns = 0u;
};

struct AssetMetaRecord {
    uint8_t  kind        = 0u;
    uint32_t dim0        = 0u;
    uint32_t dim1        = 0u;
    uint32_t rate_or_fmt = 0u;
    uint32_t duration_ms = 0u;
    uint32_t flags       = 0u;

    [[nodiscard]] bool operator==(const AssetMetaRecord& o) const noexcept {
        return kind == o.kind &&
               dim0 == o.dim0 &&
               dim1 == o.dim1 &&
               rate_or_fmt == o.rate_or_fmt &&
               duration_ms == o.duration_ms &&
               flags == o.flags;
    }
    [[nodiscard]] bool operator!=(const AssetMetaRecord& o) const noexcept {
        return !(*this == o);
    }
};

struct AssetMetaCacheStats {
    uint64_t hits            = 0u;
    uint64_t misses          = 0u;
    uint64_t stale_evictions = 0u;
    bool     dirty           = false;
};

// Deterministic FNV-1a 64-bit path hash helpers (normalizes '\' -> '/' and ASCII lowercase).
[[nodiscard]] uint64_t HashAssetPath(std::string_view path) noexcept;
[[nodiscard]] uint64_t HashAssetPath(std::wstring_view path) noexcept;

// Persistent disk-backed binary metadata cache for cold-startup acceleration.
// Keyed by (path_hash, file_size, mtime_100ns); stale size/mtime entries are
// automatically evicted on lookup. Protected by SRWLOCK for multi-thread startup.
class AssetMetaCache {
public:
    static constexpr uint32_t kFileMagic     = 0x43544D41u; // "AMTC"
    static constexpr uint32_t kSchemaVersion = 1u;

    AssetMetaCache() noexcept;
    ~AssetMetaCache() = default;

    AssetMetaCache(const AssetMetaCache&) = delete;
    AssetMetaCache& operator=(const AssetMetaCache&) = delete;

    [[nodiscard]] bool lookup(uint64_t path_hash,
                              uint64_t file_size,
                              uint64_t mtime_100ns,
                              AssetMetaRecord& out_record) noexcept;

    [[nodiscard]] bool lookup(const AssetMetaKey& key, AssetMetaRecord& out_record) noexcept {
        return lookup(key.path_hash, key.file_size, key.mtime_100ns, out_record);
    }

    void put(uint64_t path_hash,
             uint64_t file_size,
             uint64_t mtime_100ns,
             const AssetMetaRecord& record);

    void put(const AssetMetaKey& key, const AssetMetaRecord& record) {
        put(key.path_hash, key.file_size, key.mtime_100ns, record);
    }

    // Loads binary cache from disk. Missing, truncated, version-mismatched, or
    // checksum-corrupted files are discarded cleanly (cache cleared, returns false).
    bool load_from_file(const std::wstring& path);
    bool load_from_file(std::string_view path);

    // Atomically persists binary cache via sibling temp file + FlushFileBuffers +
    // MoveFileExW(MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH).
    bool save_to_file(const std::wstring& path);
    bool save_to_file(std::string_view path);

    [[nodiscard]] AssetMetaCacheStats stats() const noexcept;
    [[nodiscard]] size_t size() const noexcept;
    void clear() noexcept;

private:
    struct CachedEntry {
        uint64_t        file_size   = 0u;
        uint64_t        mtime_100ns = 0u;
        AssetMetaRecord record{};
    };

    mutable void*                             srw_storage_  = nullptr;
    std::unordered_map<uint64_t, CachedEntry> entries_;
    std::atomic<uint64_t>                     hits_{0u};
    std::atomic<uint64_t>                     misses_{0u};
    std::atomic<uint64_t>                     stale_evictions_{0u};
    bool                                      dirty_        = false;
    uint64_t                                  mutation_gen_ = 0u;
};

// -----------------------------------------------------------------------------
// LocDedupIndex: Single-pass load-order-aware localisation/YAML override
// deduplicator (100% checksum-neutral, MP & Ironman safe).
// Higher `load_order` wins; ties break deterministically by lexicographical
// `physical_path` (greater physical_path wins, matching alphabetical override order).
// -----------------------------------------------------------------------------
struct LocCandidate {
    std::string logical_key;
    std::string physical_path;
    uint32_t    load_order  = 0u;
    uint64_t    file_size   = 0u;
    uint64_t    mtime_100ns = 0u;
};

struct LocWinningSet {
    std::vector<LocCandidate> files;
    uint64_t                  total_registered        = 0u;
    uint64_t                  duplicate_count_skipped = 0u;
};

class LocDedupIndex {
public:
    LocDedupIndex() = default;

    void register_candidate(std::string_view logical_key,
                            std::string_view physical_path,
                            uint32_t         load_order,
                            uint64_t         file_size,
                            uint64_t         mtime_100ns);

    // Returns deduplicated winning files sorted deterministically by `logical_key`
    // ascending along with `duplicate_count_skipped`.
    [[nodiscard]] LocWinningSet finalize_winning_set() const;

    // O(1) zero-allocation check during engine's repeated scan passes.
    // Returns true if (logical_key, physical_path) is the winning file, OR if
    // `logical_key` was never registered (fail-open safety).
    [[nodiscard]] bool should_parse(std::string_view logical_key,
                                    std::string_view physical_path) const noexcept;

    [[nodiscard]] uint64_t total_registered() const noexcept { return total_registered_; }
    [[nodiscard]] uint64_t duplicate_count_skipped() const noexcept { return duplicate_count_skipped_; }
    [[nodiscard]] size_t   winner_count() const noexcept { return winners_.size(); }

    void clear() noexcept;

private:
    struct TransparentStrHash {
        using is_transparent = void;
        [[nodiscard]] size_t operator()(std::string_view sv) const noexcept;
        [[nodiscard]] size_t operator()(const std::string& s) const noexcept {
            return (*this)(std::string_view(s));
        }
    };

    struct TransparentStrEq {
        using is_transparent = void;
        [[nodiscard]] bool operator()(std::string_view a, std::string_view b) const noexcept;
    };

    std::unordered_map<std::string, LocCandidate, TransparentStrHash, TransparentStrEq> winners_;
    uint64_t total_registered_        = 0u;
    uint64_t duplicate_count_skipped_ = 0u;
};

} // namespace ckit::asset

namespace ckit {
using asset::AssetMetaKind;
using asset::AssetMetaKey;
using asset::AssetMetaRecord;
using asset::AssetMetaCacheStats;
using asset::AssetMetaCache;
using asset::HashAssetPath;
using asset::LocCandidate;
using asset::LocWinningSet;
using asset::LocDedupIndex;
} // namespace ckit
