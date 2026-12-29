#pragma once
#include "async_commit_spool.h"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <string>
#include <unordered_map>

#define CKIT_SAVE_COMMIT_RESULTS_VERSION 1

namespace ckit::save {

using ShouldSpoolPathFn       = bool(*)(const char* fname) noexcept;
using ShouldBarrierPathFn     = bool(*)(const char* fname) noexcept;
using ShouldBarrierWidePathFn = bool(*)(const wchar_t* wpath) noexcept;
using IsBypassActiveFn        = bool(*)() noexcept;

struct PhysfsAsyncSaveSpoolConfig {
    size_t                  max_queue_depth              = 8u;
    size_t                  max_spool_bytes              = 512u * 1024u * 1024u;
    size_t                  initial_reserve_bytes        = 4u * 1024u * 1024u;
    bool                    hook_win32_file_barriers     = true;
    bool                    install_exit_process_barrier = true;
    bool                    register_vfs_save_barrier    = true;
    bool                    flush_before_open_write      = false;
    bool                    skip_set_buffer_hook         = false;
    ShouldSpoolPathFn       should_spool_path            = nullptr;
    ShouldBarrierPathFn     should_barrier_path          = nullptr;
    ShouldBarrierWidePathFn should_barrier_wide_path     = nullptr;
    IsBypassActiveFn        is_bypass_active             = nullptr;
    uint32_t                log_channel                  = 0xFFFFFFFFu;
    bool                    confirm_all_writes          = false;
};

template<size_t MaxLength, bool ExcludeMp, size_t... N>
inline bool IsLocalSavePath(const char* name, const char (&...extensions)[N]) noexcept {
    const auto sep = [](char c) { return c == '/' || c == '\\'; };
    const auto lower = [](char c) { return (c >= 'A' && c <= 'Z') ? static_cast<char>(c + 32) : c; };
    if (!name || !*name) return false;
    if (sep(*name)) ++name;
    constexpr char root[] = "save games";
    for (size_t i = 0; i < sizeof(root) - 1; ++i)
        if (lower(name[i]) != root[i]) return false;
    if (!sep(name[sizeof(root) - 1])) return false;
    const char* segment = name + sizeof(root);
    const char* p = segment;
    for (; *p; ++p) {
        if constexpr (MaxLength != 0)
            if (static_cast<size_t>(p - name) >= MaxLength) return false;
        if (*p == ':' || *p == '*' || *p == '?') return false;
        if (sep(*p)) {
            if (p == segment || p[-1] == '.' || p[-1] == ' ') return false;
            segment = p + 1;
        }
        if constexpr (ExcludeMp)
            if (lower(p[0]) == 'm' && lower(p[1]) == 'p' && p[2] == '_') return false;
    }
    const auto ends_with = [&]<size_t K>(const char (&ext)[K]) {
        constexpr size_t len = K - 1;
        if (static_cast<size_t>(p - segment) <= len) return false;
        const char* tail = p - len;
        for (size_t i = 0; i < len; ++i)
            if (lower(tail[i]) != ext[i]) return false;
        return true;
    };
    return (ends_with(extensions) || ...);
}

struct LocalSaveOptions {
    bool   async_save_spool            = true;
    bool   skip_set_buffer_hook        = false;
    bool (*is_mp_active_fn)() noexcept = nullptr;
    uint32_t log_channel               = 0xFFFFFFFFu;
    bool confirm_all_writes            = false;
};

inline PhysfsAsyncSaveSpoolConfig LocalSpoolConfig(const LocalSaveOptions& cfg,
                                                   ShouldSpoolPathFn accept,
                                                   size_t limit, bool flush_before_write) noexcept {
    PhysfsAsyncSaveSpoolConfig spool{};
    spool.max_spool_bytes = limit;
    spool.flush_before_open_write = flush_before_write;
    spool.skip_set_buffer_hook = cfg.skip_set_buffer_hook;
    spool.should_spool_path = accept;
    spool.is_bypass_active = cfg.is_mp_active_fn;
    spool.log_channel = cfg.log_channel;
    spool.confirm_all_writes = cfg.confirm_all_writes;
    return spool;
}

struct PhysfsAsyncSaveSpoolStats {
    bool     active              = false;
    uint32_t hooks_installed     = 0u;
    uint32_t active_handles      = 0u;
    uint32_t pending_commits     = 0u;
    uint64_t spooled_saves       = 0u;
    uint64_t spooled_bytes       = 0u;
    uint64_t commits_submitted   = 0u;
    uint64_t commits_completed   = 0u;
    uint64_t commits_failed      = 0u;
    uint64_t barrier_flushes     = 0u;
    uint64_t sync_fallbacks      = 0u;
    uint64_t last_raw_bytes      = 0u;
    uint64_t last_handoff_us     = 0u;
    uint64_t last_disk_commit_us = 0u;
    uint64_t last_failure_id     = 0u;
    uint32_t last_error          = 0u;
    uint32_t unresolved_paths    = 0u;
};

enum class SaveBarrierResult { Committed, Failed, NotDrained };

struct SaveFailure {
    uint64_t sequence = 0u;
    uint32_t error = 0u;
    std::wstring target_path;
    std::wstring recovery_path;
};

class PhysfsAsyncSaveSpool {
public:
    explicit PhysfsAsyncSaveSpool(size_t max_queue_depth = 8u) noexcept;
    ~PhysfsAsyncSaveSpool();

    PhysfsAsyncSaveSpool(const PhysfsAsyncSaveSpool&) = delete;
    PhysfsAsyncSaveSpool& operator=(const PhysfsAsyncSaveSpool&) = delete;

    bool InstallHooks(uintptr_t host_base, const PhysfsAsyncSaveSpoolConfig& cfg);

    bool FlushBarrier() noexcept;
    bool FlushBarrierTimeout(uint32_t timeout_ms) noexcept;
    [[nodiscard]] SaveBarrierResult WaitForCommits(uint32_t timeout_ms) noexcept;
    [[nodiscard]] SaveFailure LastFailure() const;

    // Pass process_terminating=true ONLY inside DllMain(DLL_PROCESS_DETACH, lpvReserved != nullptr).
    void Shutdown(bool process_terminating = false) noexcept;

    [[nodiscard]] PhysfsAsyncSaveSpoolStats Stats() const noexcept;
    [[nodiscard]] bool IsActive() const noexcept { return active_.load(std::memory_order_acquire); }
    [[nodiscard]] bool HasPendingCommits() const noexcept {
        return pending_commits_.load(std::memory_order_acquire) != 0u;
    }

    void ConfigureLimits(size_t max_spool_bytes, size_t initial_reserve_bytes) noexcept;
    void* OpenSpoolHandle(const char* write_dir_utf8, const char* rel_fname_utf8);
    [[nodiscard]] bool IsSpoolHandle(const void* handle) const noexcept;
    [[nodiscard]] static bool IsActiveSpoolHandle(const void* handle) noexcept;
    int64_t WriteBytes(void* handle, const void* buf, uint64_t len);
    int64_t WriteObjects(void* handle, const void* buf, uint32_t obj_sz, uint32_t obj_cnt);
    int     FlushHandle(void* handle) noexcept;
    int     SetBufferHandle(void* handle, uint64_t bufsize) noexcept;
    int     EofHandle(void* handle) const noexcept;
    int64_t TellHandle(void* handle) const noexcept;
    int     SeekHandle(void* handle, uint64_t pos);
    int64_t FileLengthHandle(void* handle) const noexcept;
    int     CloseSpoolHandle(void* handle);

    bool TryWriteBytes(void* handle, const void* buf, uint64_t len, int64_t& out_ret);
    bool TryWriteObjects(void* handle, const void* buf, uint32_t obj_sz, uint32_t obj_cnt, int64_t& out_ret);
    bool TryFlushHandle(void* handle, int& out_ret) noexcept;
    bool TrySetBufferHandle(void* handle, uint64_t bufsize, int& out_ret) noexcept;
    bool TryEofHandle(void* handle, int& out_ret) const noexcept;
    bool TryTellHandle(void* handle, int64_t& out_ret) const noexcept;
    bool TrySeekHandle(void* handle, uint64_t pos, int& out_ret);
    bool TryFileLengthHandle(void* handle, int64_t& out_ret) const noexcept;
    bool TryCloseSpoolHandle(void* handle, int& out_ret);

    static bool NormalizeUtf8SavePathW(const char* write_dir_utf8,
                                       const char* rel_fname_utf8,
                                       std::wstring& out_path);
    static bool ContainsSaveGamesAscii(const char* s) noexcept;
    static bool ContainsSaveGamesWide(const wchar_t* s) noexcept;

    bool ShouldSpoolPath(const char* fname) const noexcept;
    bool ShouldBarrierPath(const char* fname) const noexcept;
    bool ShouldBarrierWidePath(const wchar_t* wpath) const noexcept;
    bool IsBypassActive() const noexcept;
    bool FlushBeforeOpenWrite() const noexcept { return flush_before_open_write_; }

private:
    struct SpoolWriteHandle {
        std::wstring         target_path;
        std::vector<uint8_t> buf;
        uint64_t             pos        = 0u;
        bool                 failed = false;
        bool                 closing = false;
        bool                 restart_allowed = false;
        bool                 needs_write = false;
    };

    int64_t WriteBytesLocked(SpoolWriteHandle* h, const void* buf, uint64_t len) noexcept;
    bool RequiresConfirmation(const std::wstring& path) const noexcept;
    void RecordResult(const eng::save::SaveCommitResult& result) noexcept;

    eng::save::AsyncCommitSpool                       spool_;
    mutable void*                                     handles_srw_storage_ = nullptr;
    std::unordered_map<const void*, SpoolWriteHandle*> handles_;

    size_t                  max_spool_bytes_         = 512u * 1024u * 1024u;
    size_t                  initial_reserve_bytes_   = 4u * 1024u * 1024u;
    bool                    flush_before_open_write_ = false;
    bool                    registered_vfs_barrier_  = false;
    ShouldSpoolPathFn       should_spool_path_       = nullptr;
    ShouldBarrierPathFn     should_barrier_path_     = nullptr;
    ShouldBarrierWidePathFn should_barrier_wide_path_ = nullptr;
    IsBypassActiveFn        is_bypass_active_        = nullptr;
    uint32_t                log_channel_             = 0xFFFFFFFFu;
    bool                    confirm_all_writes_      = false;

    mutable void*            results_srw_storage_ = nullptr;
    std::vector<std::wstring> failed_paths_;
    SaveFailure              last_failure_;
    std::atomic<uint32_t>    unresolved_paths_{0u};
    std::atomic<bool>        tracking_failed_{false};
    std::atomic<bool>        stopped_{false};

    std::atomic<bool>     active_{false};
    std::atomic<uint32_t> hooks_installed_{0u};
    std::atomic<uint32_t> active_handles_{0u};
    std::atomic<uint32_t> pending_commits_{0u};
    std::atomic<uint64_t> spooled_saves_{0u};
    std::atomic<uint64_t> spooled_bytes_{0u};
    std::atomic<uint64_t> barrier_flushes_{0u};
    std::atomic<uint64_t> sync_fallbacks_{0u};
};

}
