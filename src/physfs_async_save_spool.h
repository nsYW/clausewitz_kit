#pragma once
#include "async_commit_spool.h"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <string>
#include <unordered_map>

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
};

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
};

// Shared PhysFS asynchronous RAM-spool + atomic background disk commit engine.
// Backed by eng::save::AsyncCommitSpool + eng::save::InstallProcessExitFlushBarrier.
class PhysfsAsyncSaveSpool {
public:
    explicit PhysfsAsyncSaveSpool(size_t max_queue_depth = 8u) noexcept;
    ~PhysfsAsyncSaveSpool();

    PhysfsAsyncSaveSpool(const PhysfsAsyncSaveSpool&) = delete;
    PhysfsAsyncSaveSpool& operator=(const PhysfsAsyncSaveSpool&) = delete;

    // Installs PhysFS export hooks + optional Win32 MoveFileExW/DeleteFileW/ExitProcess IAT barriers.
    bool InstallHooks(uintptr_t host_base, const PhysfsAsyncSaveSpoolConfig& cfg);

    // Synchronous barrier draining all queued/in-flight async save commits.
    void FlushBarrier() noexcept;
    bool FlushBarrierTimeout(uint32_t timeout_ms) noexcept;

    // Pass process_terminating=true ONLY inside DllMain(DLL_PROCESS_DETACH, lpvReserved != nullptr).
    void Shutdown(bool process_terminating = false) noexcept;

    [[nodiscard]] PhysfsAsyncSaveSpoolStats Stats() const noexcept;
    [[nodiscard]] bool IsActive() const noexcept { return active_.load(std::memory_order_acquire); }
    [[nodiscard]] bool HasPendingCommits() const noexcept {
        return pending_commits_.load(std::memory_order_acquire) != 0u;
    }

    // Direct handle operations (also usable standalone for unit testing without hooking a live host).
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

    // Single-lock lookup + operation helpers (used by detours to avoid double-lookup and handle UAF).
    bool TryWriteBytes(void* handle, const void* buf, uint64_t len, int64_t& out_ret);
    bool TryWriteObjects(void* handle, const void* buf, uint32_t obj_sz, uint32_t obj_cnt, int64_t& out_ret);
    bool TryFlushHandle(void* handle, int& out_ret) noexcept;
    bool TrySetBufferHandle(void* handle, uint64_t bufsize, int& out_ret) noexcept;
    bool TryEofHandle(void* handle, int& out_ret) const noexcept;
    bool TryTellHandle(void* handle, int64_t& out_ret) const noexcept;
    bool TrySeekHandle(void* handle, uint64_t pos, int& out_ret);
    bool TryFileLengthHandle(void* handle, int64_t& out_ret) const noexcept;
    bool TryCloseSpoolHandle(void* handle, int& out_ret);

    // UTF-8 write_dir + relative path -> normalized Win32 UTF-16 target path (rejects traversal/wildcards).
    static bool NormalizeUtf8SavePathW(const char* write_dir_utf8,
                                       const char* rel_fname_utf8,
                                       std::wstring& out_path);
    static bool ContainsSaveGamesAscii(const char* s) noexcept;
    static bool ContainsSaveGamesWide(const wchar_t* s) noexcept;

    // Internal dispatch hooks (called from process-wide detours).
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
        bool                 overflowed = false;
    };

    int64_t WriteBytesLocked(SpoolWriteHandle* h, const void* buf, uint64_t len) noexcept;
    SpoolWriteHandle* TakeHandle(const void* handle) noexcept;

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

    std::atomic<bool>     active_{false};
    std::atomic<uint32_t> hooks_installed_{0u};
    std::atomic<uint32_t> active_handles_{0u};
    std::atomic<uint32_t> pending_commits_{0u};
    std::atomic<uint64_t> spooled_saves_{0u};
    std::atomic<uint64_t> spooled_bytes_{0u};
    std::atomic<uint64_t> barrier_flushes_{0u};
    std::atomic<uint64_t> sync_fallbacks_{0u};
};

} // namespace ckit::save
