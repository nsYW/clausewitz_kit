#define WIN32_LEAN_AND_MEAN
#include <windows.h>

#include "deferred_checksum.h"
#include "os_tune.h"
#include "par_pool.h"

#include <algorithm>
#include <cstring>
#include <limits>
#include <utility>

namespace ckit::checksum {

namespace {

static_assert(sizeof(SRWLOCK) == sizeof(void*), "SRWLOCK must be pointer-sized");
static_assert(sizeof(CONDITION_VARIABLE) == sizeof(void*), "CONDITION_VARIABLE must be pointer-sized");

constexpr uint64_t kMaxSingleFileBytes = 512ULL * 1024ULL * 1024ULL; // 512 MiB safety cap
constexpr DWORD    kReadChunkBytes     = 4u * 1024u * 1024u;         // 4 MiB read chunks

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

std::wstring Utf8ToWide(std::string_view s) {
    if (s.empty() || s.size() > static_cast<size_t>((std::numeric_limits<int>::max)())) {
        return {};
    }
    const int need = MultiByteToWideChar(
        CP_UTF8, 0, s.data(), static_cast<int>(s.size()), nullptr, 0);
    if (need <= 0) {
        return {};
    }
    std::wstring out(static_cast<size_t>(need), L'\0');
    const int wrote = MultiByteToWideChar(
        CP_UTF8, 0, s.data(), static_cast<int>(s.size()), out.data(), need);
    if (wrote <= 0) {
        return {};
    }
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

std::wstring NormalizeWin32FilePath(const std::wstring& raw) {
    if (raw.empty()) {
        return {};
    }
    std::wstring norm = raw;
    for (wchar_t& ch : norm) {
        if (ch == L'/') {
            ch = L'\\';
        }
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

bool ReadFileIntoBuffer(
    const std::wstring& path,
    std::vector<uint8_t>& out,
    const std::atomic<bool>& cancel_flag) noexcept {
    out.clear();
    if (path.empty() || cancel_flag.load(std::memory_order_acquire)) {
        return false;
    }

    std::wstring win_path;
    try {
        win_path = NormalizeWin32FilePath(path);
    } catch (...) {
        return false;
    }
    if (win_path.empty()) {
        return false;
    }

    HANDLE hFile = CreateFileW(
        win_path.c_str(),
        GENERIC_READ,
        FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
        nullptr,
        OPEN_EXISTING,
        FILE_ATTRIBUTE_NORMAL | FILE_FLAG_SEQUENTIAL_SCAN,
        nullptr);
    if (hFile == INVALID_HANDLE_VALUE) {
        return false;
    }

    LARGE_INTEGER file_sz{};
    if (!GetFileSizeEx(hFile, &file_sz) ||
        file_sz.QuadPart < 0 ||
        static_cast<uint64_t>(file_sz.QuadPart) > kMaxSingleFileBytes) {
        CloseHandle(hFile);
        return false;
    }

    const size_t total = static_cast<size_t>(file_sz.QuadPart);
    if (total == 0u) {
        CloseHandle(hFile);
        return true;
    }

    try {
        out.resize(total);
    } catch (...) {
        CloseHandle(hFile);
        return false;
    }

    size_t offset = 0u;
    while (offset < total) {
        if (cancel_flag.load(std::memory_order_acquire)) {
            CloseHandle(hFile);
            out.clear();
            return false;
        }
        const size_t rem = total - offset;
        const DWORD chunk = (rem > static_cast<size_t>(kReadChunkBytes))
            ? kReadChunkBytes
            : static_cast<DWORD>(rem);
        DWORD got = 0u;
        if (!ReadFile(hFile, out.data() + offset, chunk, &got, nullptr) || got == 0u) {
            CloseHandle(hFile);
            out.clear();
            return false;
        }
        offset += static_cast<size_t>(got);
    }

    CloseHandle(hFile);
    return true;
}

uint32_t ComputeDefaultWorkerCount() noexcept {
    SYSTEM_INFO si{};
    GetSystemInfo(&si);
    const uint32_t cores = (si.dwNumberOfProcessors > 0u)
        ? static_cast<uint32_t>(si.dwNumberOfProcessors)
        : 1u;
    return (std::min)(cores, 8u);
}

} // namespace

DeferredChecksumPipeline::DeferredChecksumPipeline() noexcept {
    InitializeSRWLock(reinterpret_cast<SRWLOCK*>(&srw_storage_));
    InitializeConditionVariable(reinterpret_cast<CONDITION_VARIABLE*>(&join_cv_storage_));
}

DeferredChecksumPipeline::~DeferredChecksumPipeline() noexcept {
    if (eng::os::IsDllShutdownInProgress()) {
        // Avoid WaitForMultipleObjects under OS Loader Lock during process exit.
        cancel_requested_.store(true, std::memory_order_release);
        for (void* h : worker_handles_) {
            if (h != nullptr) {
                CloseHandle(static_cast<HANDLE>(h));
            }
        }
        worker_handles_.clear();
        return;
    }
    cancel_and_join();
}

bool DeferredChecksumPipeline::enqueue_file(uint32_t seq_index, std::wstring file_path) {
    if (file_path.empty()) {
        return false;
    }
    auto* srw = reinterpret_cast<SRWLOCK*>(&srw_storage_);
    ScopedSrwExclusive lk(srw);
    if (state_ != PipelineState::Idle || joining_) {
        return false;
    }
    WorkItem item{};
    item.seq_index = seq_index;
    item.is_file   = true;
    item.file_path = std::move(file_path);
    items_.push_back(std::move(item));
    return true;
}

bool DeferredChecksumPipeline::enqueue_file(uint32_t seq_index, std::string_view file_path) {
    std::wstring wide = Utf8ToWide(file_path);
    if (wide.empty()) {
        return false;
    }
    return enqueue_file(seq_index, std::move(wide));
}

bool DeferredChecksumPipeline::enqueue_buffer(uint32_t seq_index, std::vector<uint8_t> bytes) {
    auto* srw = reinterpret_cast<SRWLOCK*>(&srw_storage_);
    ScopedSrwExclusive lk(srw);
    if (state_ != PipelineState::Idle || joining_) {
        return false;
    }
    WorkItem item{};
    item.seq_index = seq_index;
    item.is_file   = false;
    item.bytes     = std::move(bytes);
    items_.push_back(std::move(item));
    return true;
}

bool DeferredChecksumPipeline::start_async(
    HashChunkFn                  per_file_hash_fn,
    uint32_t                     max_threads,
    eng::par::DeterministicPool* pool) {
    if (!per_file_hash_fn) {
        return false;
    }

    auto* srw = reinterpret_cast<SRWLOCK*>(&srw_storage_);
    ScopedSrwExclusive lk(srw);
    if (state_ == PipelineState::Running || joining_ || !worker_handles_.empty()) {
        return false;
    }

    if (items_.size() > static_cast<size_t>((std::numeric_limits<int32_t>::max)())) {
        return false;
    }

    // Canonicalize into strict ascending seq_index order before launching workers.
    std::stable_sort(items_.begin(), items_.end(),
                     [](const WorkItem& a, const WorkItem& b) noexcept {
                         return a.seq_index < b.seq_index;
                     });

    slots_.assign(items_.size(), DigestSlot{});
    for (size_t i = 0u; i < items_.size(); ++i) {
        slots_[i].seq_index = items_[i].seq_index;
    }

    hash_fn_       = std::move(per_file_hash_fn);
    external_pool_ = pool;
    worker_handles_.clear();
    next_idx_.store(0u, std::memory_order_relaxed);
    cancel_requested_.store(false, std::memory_order_release);
    completed_items_.store(0u, std::memory_order_relaxed);
    failed_items_.store(0u, std::memory_order_relaxed);
    total_bytes_.store(0u, std::memory_order_relaxed);

    if (items_.empty()) {
        active_workers_ = 0u;
        state_          = PipelineState::Completed;
        return true;
    }

    state_ = PipelineState::Running;

    if (external_pool_ != nullptr) {
        active_workers_ = (std::max)(1u, external_pool_->MaxShardCount());
        HANDLE hCoord = CreateThread(nullptr, 0u, &PoolCoordinatorProc, this, 0u, nullptr);
        if (hCoord != nullptr) {
            worker_handles_.push_back(static_cast<void*>(hCoord));
            return true;
        }
        // Fallback inline execution if thread creation fails under resource exhaustion.
        pool_coordinator_loop();
        state_ = cancel_requested_.load(std::memory_order_acquire)
            ? PipelineState::Cancelled
            : PipelineState::Completed;
        return true;
    }

    const uint32_t requested = (max_threads == 0u)
        ? ComputeDefaultWorkerCount()
        : (std::min)(max_threads, kMaxWorkerCount);
    const uint32_t item_cap = static_cast<uint32_t>(
        (std::min)(items_.size(), static_cast<size_t>(kMaxWorkerCount)));
    const uint32_t spawn_count = (std::max)(1u, (std::min)(requested, item_cap));

    worker_handles_.reserve(spawn_count);
    for (uint32_t i = 0u; i < spawn_count; ++i) {
        HANDLE hThread = CreateThread(nullptr, 0u, &WorkerThreadProc, this, 0u, nullptr);
        if (hThread != nullptr) {
            worker_handles_.push_back(static_cast<void*>(hThread));
        }
    }

    if (worker_handles_.empty()) {
        active_workers_ = 1u;
        worker_loop();
        state_ = cancel_requested_.load(std::memory_order_acquire)
            ? PipelineState::Cancelled
            : PipelineState::Completed;
        return true;
    }

    active_workers_ = static_cast<uint32_t>(worker_handles_.size());
    return true;
}

bool DeferredChecksumPipeline::finalize_ordered(ReduceFn reduce_fn) {
    if (!reduce_fn) {
        cancel_and_join();
        return false;
    }

    auto* srw = reinterpret_cast<SRWLOCK*>(&srw_storage_);
    ScopedSrwExclusive lk(srw);
    if (state_ == PipelineState::Idle && !items_.empty()) {
        return false;
    }
    join_workers_locked(srw);

    const bool cancelled = cancel_requested_.load(std::memory_order_acquire);
    if (cancelled) {
        state_ = PipelineState::Cancelled;
        return false;
    }

    bool all_ok = true;
    for (const DigestSlot& slot : slots_) {
        if (!slot.ok || slot.digest_len == 0u || slot.digest_len > kMaxDigestBytes) {
            all_ok = false;
            break;
        }
    }

    state_ = PipelineState::Completed;
    if (!all_ok) {
        return false;
    }

    for (const DigestSlot& slot : slots_) {
        reduce_fn(slot.seq_index, slot.digest, slot.digest_len);
    }
    return true;
}

void DeferredChecksumPipeline::cancel_and_join() noexcept {
    cancel_requested_.store(true, std::memory_order_release);

    auto* srw = reinterpret_cast<SRWLOCK*>(&srw_storage_);
    ScopedSrwExclusive lk(srw);
    cancel_requested_.store(true, std::memory_order_release);
    join_workers_locked(srw);
    if (state_ == PipelineState::Running) {
        state_ = PipelineState::Cancelled;
    }
}

void DeferredChecksumPipeline::reset() noexcept {
    cancel_requested_.store(true, std::memory_order_release);

    auto* srw = reinterpret_cast<SRWLOCK*>(&srw_storage_);
    ScopedSrwExclusive lk(srw);
    cancel_requested_.store(true, std::memory_order_release);
    join_workers_locked(srw);
    state_ = PipelineState::Idle;
    items_.clear();
    slots_.clear();
    hash_fn_        = nullptr;
    external_pool_  = nullptr;
    active_workers_ = 0u;
    next_idx_.store(0u, std::memory_order_relaxed);
    cancel_requested_.store(false, std::memory_order_release);
    completed_items_.store(0u, std::memory_order_relaxed);
    failed_items_.store(0u, std::memory_order_relaxed);
    total_bytes_.store(0u, std::memory_order_relaxed);
}

bool DeferredChecksumPipeline::is_running() const noexcept {
    auto* srw = reinterpret_cast<SRWLOCK*>(&srw_storage_);
    ScopedSrwShared lk(srw);
    return state_ == PipelineState::Running;
}

size_t DeferredChecksumPipeline::pending_count() const noexcept {
    auto* srw = reinterpret_cast<SRWLOCK*>(&srw_storage_);
    ScopedSrwShared lk(srw);
    return items_.size();
}

DeferredChecksumStats DeferredChecksumPipeline::stats() const noexcept {
    DeferredChecksumStats s{};
    s.completed_items = completed_items_.load(std::memory_order_relaxed);
    s.failed_items    = failed_items_.load(std::memory_order_relaxed);
    s.total_bytes     = total_bytes_.load(std::memory_order_relaxed);
    s.cancelled       = cancel_requested_.load(std::memory_order_acquire);

    auto* srw = reinterpret_cast<SRWLOCK*>(&srw_storage_);
    ScopedSrwShared lk(srw);
    s.total_items    = static_cast<uint64_t>(items_.size());
    s.worker_threads = active_workers_;
    return s;
}

void DeferredChecksumPipeline::process_item(size_t item_idx) noexcept {
    if (cancel_requested_.load(std::memory_order_acquire)) {
        return;
    }

    const WorkItem& item = items_[item_idx];
    DigestSlot& slot = slots_[item_idx];
    slot.seq_index  = item.seq_index;
    slot.digest_len = 0u;
    slot.ok         = false;

    std::vector<uint8_t> file_buf;
    const uint8_t* data_ptr = nullptr;
    size_t         data_len = 0u;

    if (item.is_file) {
        if (!ReadFileIntoBuffer(item.file_path, file_buf, cancel_requested_)) {
            failed_items_.fetch_add(1u, std::memory_order_relaxed);
            return;
        }
        data_ptr = file_buf.empty() ? nullptr : file_buf.data();
        data_len = file_buf.size();
    } else {
        data_ptr = item.bytes.empty() ? nullptr : item.bytes.data();
        data_len = item.bytes.size();
    }

    if (cancel_requested_.load(std::memory_order_acquire)) {
        return;
    }

    uint32_t out_len = 0u;
    bool ok = false;
    try {
        ok = hash_fn_(item.seq_index, data_ptr, data_len, slot.digest, out_len);
    } catch (...) {
        ok = false;
    }

    if (ok && out_len > 0u && out_len <= kMaxDigestBytes) {
        slot.digest_len = out_len;
        slot.ok         = true;
        completed_items_.fetch_add(1u, std::memory_order_relaxed);
        total_bytes_.fetch_add(static_cast<uint64_t>(data_len), std::memory_order_relaxed);
    } else {
        slot.digest_len = 0u;
        slot.ok         = false;
        failed_items_.fetch_add(1u, std::memory_order_relaxed);
    }
}

void DeferredChecksumPipeline::worker_loop() noexcept {
    const size_t total = items_.size();
    for (;;) {
        if (cancel_requested_.load(std::memory_order_acquire)) {
            break;
        }
        const size_t idx = next_idx_.fetch_add(1u, std::memory_order_relaxed);
        if (idx >= total) {
            break;
        }
        process_item(idx);
    }
}

void DeferredChecksumPipeline::pool_coordinator_loop() noexcept {
    if (external_pool_ == nullptr || items_.empty()) {
        return;
    }
    const int32_t count = static_cast<int32_t>(items_.size());
    (void)external_pool_->DispatchOrInline(0, count, this, &PoolIndexedCallback);
}

void DeferredChecksumPipeline::join_handles(std::vector<void*>& handles) noexcept {
    if (handles.empty()) {
        return;
    }
    size_t offset = 0u;
    while (offset < handles.size()) {
        const size_t rem = handles.size() - offset;
        const DWORD batch = static_cast<DWORD>(
            (std::min)(rem, static_cast<size_t>(MAXIMUM_WAIT_OBJECTS)));
        HANDLE raw[MAXIMUM_WAIT_OBJECTS]{};
        for (DWORD i = 0u; i < batch; ++i) {
            raw[i] = static_cast<HANDLE>(handles[offset + i]);
        }
        (void)WaitForMultipleObjects(batch, raw, TRUE, INFINITE);
        for (DWORD i = 0u; i < batch; ++i) {
            CloseHandle(raw[i]);
        }
        offset += static_cast<size_t>(batch);
    }
    handles.clear();
}

void DeferredChecksumPipeline::join_workers_locked(void* srw_ptr) noexcept {
    auto* srw = static_cast<SRWLOCK*>(srw_ptr);
    auto* cv  = reinterpret_cast<CONDITION_VARIABLE*>(&join_cv_storage_);
    for (;;) {
        if (joining_) {
            SleepConditionVariableSRW(cv, srw, INFINITE, 0u);
            continue;
        }
        if (worker_handles_.empty()) {
            return;
        }
        std::vector<void*> handles_to_join;
        handles_to_join.swap(worker_handles_);
        joining_ = true;
        ReleaseSRWLockExclusive(srw);
        join_handles(handles_to_join);
        AcquireSRWLockExclusive(srw);
        joining_ = false;
        WakeAllConditionVariable(cv);
    }
}

unsigned long __stdcall DeferredChecksumPipeline::WorkerThreadProc(void* param) {
    auto* self = static_cast<DeferredChecksumPipeline*>(param);
    if (self != nullptr) {
        self->worker_loop();
    }
    return 0u;
}

unsigned long __stdcall DeferredChecksumPipeline::PoolCoordinatorProc(void* param) {
    auto* self = static_cast<DeferredChecksumPipeline*>(param);
    if (self != nullptr) {
        self->pool_coordinator_loop();
    }
    return 0u;
}

void DeferredChecksumPipeline::PoolIndexedCallback(
    void* ctx, int32_t index, std::atomic<int32_t>* cancel_flag) {
    auto* self = static_cast<DeferredChecksumPipeline*>(ctx);
    if (self == nullptr || index < 0) {
        return;
    }
    if (self->cancel_requested_.load(std::memory_order_acquire)) {
        if (cancel_flag != nullptr) {
            cancel_flag->store(1, std::memory_order_release);
        }
        return;
    }
    self->process_item(static_cast<size_t>(index));
}

} // namespace ckit::checksum
