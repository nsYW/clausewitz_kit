#pragma once
#include <atomic>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace ckit::vfs {

struct PhysfsStat {
    int64_t filesize;
    int64_t modtime;
    int64_t createtime;
    int64_t accesstime;
    int32_t filetype;
    int32_t readonly;
};
static_assert(sizeof(PhysfsStat) == 40, "PhysfsStat must be 40 bytes");

using FallbackFileTimeFn = int64_t(__fastcall*)(const void* filetime_ptr);

struct VfsPathPolicy {
    std::string              game_dir_lower;
    std::string              user_dir_lower;
    std::string              workshop_marker;
    std::string              user_mod_marker;
    std::string              user_root_marker;
    std::vector<std::string> extra_deny_segments;
    std::vector<std::string> extra_deny_substrings;
    FallbackFileTimeFn       fallback_ft_to_unix = nullptr;
    bool                     allow_readonly_dds  = false;
};

class PhysfsVfsCache {
public:
    PhysfsVfsCache();
    ~PhysfsVfsCache();

    PhysfsVfsCache(const PhysfsVfsCache&) = delete;
    PhysfsVfsCache& operator=(const PhysfsVfsCache&) = delete;

    void Configure(const VfsPathPolicy& policy);

    bool TryStat(const char* fname,
                 PhysfsStat* out_stat,
                 int& out_ret,
                 bool& out_is_neg,
                 uint32_t& out_win_err);

    // Populates WIN32_FILE_ATTRIBUTE_DATA from cache; returns false on miss/bypass.
    bool TryGetFileAttributesEx(const char* fname,
                                void* out_win32_attr_data,
                                uint32_t& out_win_err);

    // Negative open filter: true only when wfname is under an immutable root and absent.
    bool TryNegativeOpenW(const wchar_t* wfname, uint32_t& out_win_err);

    // Negative dir-enum filter for FindFirstFileW("dir\\*"): true only when definitively absent.
    bool TryNegativeDirEnumW(const wchar_t* wpattern, uint32_t& out_win_err);

    void InvalidatePath(const char* fname);
    void InvalidatePathW(const wchar_t* wfname);

    void InvalidateAll();

    void ReclaimAfterStartup();

    void ReclaimNow();

    bool IsStartupDone() const noexcept { return startup_done_.load(std::memory_order_relaxed); }
    uint32_t CachedDirCount() const noexcept { return dirs_cached_.load(std::memory_order_relaxed); }
    uint32_t PeakCachedDirCount() const noexcept { return peak_dirs_cached_.load(std::memory_order_relaxed); }
    uint64_t CreateFileNegHits() const noexcept { return createfile_neg_hits_.load(std::memory_order_relaxed); }
    uint64_t GetAttrCacheHits() const noexcept { return getattr_hits_.load(std::memory_order_relaxed); }
    uint64_t FindFirstNegHits() const noexcept { return findfirst_neg_hits_.load(std::memory_order_relaxed); }
    uint64_t FindFirstUpgraded() const noexcept { return findfirst_upgraded_.load(std::memory_order_relaxed); }

    void RecordFindFirstUpgraded() noexcept { findfirst_upgraded_.fetch_add(1u, std::memory_order_relaxed); }

private:
    struct Impl;
    Impl*                 impl_ = nullptr;
    std::atomic<bool>     startup_done_{false};
    std::atomic<uint32_t> dirs_cached_{0};
    std::atomic<uint32_t> peak_dirs_cached_{0};
    std::atomic<uint64_t> createfile_neg_hits_{0};
    std::atomic<uint64_t> getattr_hits_{0};
    std::atomic<uint64_t> findfirst_neg_hits_{0};
    std::atomic<uint64_t> findfirst_upgraded_{0};
};

// Resolved PhysFS PE exports (MSVC mangled and plain C names).
struct PhysfsExports {
    void* set_buffer    = nullptr;
    void* open_read     = nullptr;
    void* read_bytes    = nullptr;
    void* close_file    = nullptr;
    void* file_length   = nullptr;
    void* get_allocator = nullptr;
    void* freeze_config = nullptr;
};

enum class PhysfsFreezeSig : uint8_t {
    Unknown = 0,
    VoidVoid,
    BoolVoid,
    VoidBool,
    BoolBool
};

struct PhysfsExportsEx {
    PhysfsExports   base{};
    PhysfsFreezeSig freeze_sig = PhysfsFreezeSig::Unknown;
    void*           stat       = nullptr;
    void*           exists     = nullptr;
    void*           mount      = nullptr;
};

bool ResolvePhysfsExports(uintptr_t host_base, PhysfsExports& out) noexcept;
bool ResolvePhysfsExportsEx(uintptr_t host_base, PhysfsExportsEx& out) noexcept;
bool CallPhysfsFreezeConfig(const PhysfsExportsEx& ex, bool freeze, bool* out_prev = nullptr) noexcept;

// Startup stat cache via KERNEL32!GetFileAttributesExW IAT; passes through after ReclaimAfterStartup().
bool InstallStartupFileAttrCacheIat(uintptr_t host_base,
                                    PhysfsVfsCache* cache,
                                    bool pinned_permanent = true);

void DetachStartupFileAttrCacheIat() noexcept;

// Startup sequential-scan hint + negative open filter via KERNEL32!CreateFileW IAT.
bool InstallStartupSeqReadHintIat(uintptr_t host_base,
                                  PhysfsVfsCache* cache,
                                  bool pinned_permanent = true);

using StartupReadObserverFn = void(*)(const wchar_t* path) noexcept;
void SetStartupReadObserver(StartupReadObserverFn cb) noexcept;

void DetachStartupSeqReadHintIat() noexcept;

// Startup FindFirstFileW IAT hook: negative dir-enum filter + FindFirstFileExW(LARGE_FETCH).
bool InstallStartupFindFirstAccelIat(uintptr_t host_base,
                                     PhysfsVfsCache* cache,
                                     bool pinned_permanent = true);

void DetachStartupFindFirstAccelIat() noexcept;

// Barrier fired when IAT hooks touch "save games" to flush pending async save commits.
using SaveGamesBarrierFn = void(*)() noexcept;
void SetSaveGamesBarrierCallback(SaveGamesBarrierFn cb) noexcept;

}
