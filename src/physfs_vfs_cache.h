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

    void InvalidatePath(const char* fname);

    void ReclaimAfterStartup();

    bool IsStartupDone() const noexcept { return startup_done_.load(std::memory_order_relaxed); }
    uint32_t CachedDirCount() const noexcept { return dirs_cached_.load(std::memory_order_relaxed); }

private:
    struct Impl;
    Impl*                 impl_ = nullptr;
    std::atomic<bool>     startup_done_{false};
    std::atomic<uint32_t> dirs_cached_{0};
};

}
