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

    // Lossless Win32 attribute lookup: populates WIN32_FILE_ATTRIBUTE_DATA directly with
    // raw CachedFileEntry DWORD attributes and 100ns FILETIME values.
    // Returns true if answered from cache (out_win_err == 0 on hit, non-zero Win32 error on negative hit).
    // Returns false on cache miss / bypass (caller should pass through to OS).
    bool TryGetFileAttributesEx(const char* fname,
                                void* out_win32_attr_data,
                                uint32_t& out_win_err);

    // Phase-0 read-only negative open filter: returns true ONLY when `wfname` is inside
    // an allowed immutable asset root and is definitively absent from the directory snapshot
    // (sets `out_win_err` to ERROR_FILE_NOT_FOUND or ERROR_PATH_NOT_FOUND).
    // Returns false for existing files, uncacheable/mutable/non-ASCII paths, or post-startup.
    bool TryNegativeOpenW(const wchar_t* wfname, uint32_t& out_win_err);

    // Phase-0 negative directory enumeration filter for FindFirstFileW("dir\\*"):
    // returns true ONLY when the target directory is inside an allowed immutable asset root
    // and is definitively absent (via direct cache or ancestor negative-pruning).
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

// Resolved PhysFS PE export pointers (handles both MSVC C++ mangled exports
// and plain C export names).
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

// Zero-signature Phase 0 startup stat cache via KERNEL32.dll!GetFileAttributesExW IAT hook.
// Automatically passes through once cache->ReclaimAfterStartup() is called.
bool InstallStartupFileAttrCacheIat(uintptr_t host_base,
                                    PhysfsVfsCache* cache,
                                    bool pinned_permanent = true);

// Detaches the active PhysfsVfsCache from the GetFileAttributesExW IAT detour so all
// subsequent calls pass straight through to the original Win32 API.
void DetachStartupFileAttrCacheIat() noexcept;

// Phase 0 read-only sequential-scan hint + O(1) negative open filter via KERNEL32.dll!CreateFileW IAT.
// Short-circuits definitive negative OPEN_EXISTING read-only probes in RAM without kernel traps,
// adds FILE_FLAG_SEQUENTIAL_SCAN on real opens, and notifies the optional StartupReadObserverFn
// only after CreateFileW succeeds. Becomes a 1-branch passthrough after ReclaimAfterStartup().
bool InstallStartupSeqReadHintIat(uintptr_t host_base,
                                  PhysfsVfsCache* cache,
                                  bool pinned_permanent = true);

using StartupReadObserverFn = void(*)(const wchar_t* path) noexcept;
void SetStartupReadObserver(StartupReadObserverFn cb) noexcept;

void DetachStartupSeqReadHintIat() noexcept;

// Phase 0 FindFirstFileW accelerator via KERNEL32.dll!FindFirstFileW IAT:
// short-circuits absent directories via PhysfsVfsCache and upgrades live scans to
// FindFirstFileExW(FindExInfoBasic, FIND_FIRST_EX_LARGE_FETCH) (Win7+ safe).
bool InstallStartupFindFirstAccelIat(uintptr_t host_base,
                                     PhysfsVfsCache* cache,
                                     bool pinned_permanent = true);

void DetachStartupFindFirstAccelIat() noexcept;

// Optional barrier callback fired whenever CreateFileW / GetFileAttributesExW / FindFirstFileW
// accesses a path containing "save games" (ensures pending async save commits are flushed first).
using SaveGamesBarrierFn = void(*)() noexcept;
void SetSaveGamesBarrierCallback(SaveGamesBarrierFn cb) noexcept;

}
