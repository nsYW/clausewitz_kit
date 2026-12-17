#pragma once
// Parallel deferred file-checksum pipeline with strict ascending seq_index reduction.

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <string_view>
#include <vector>

namespace eng::par {
class DeterministicPool;
} // namespace eng::par

namespace ckit::checksum {

struct DeferredChecksumStats {
    uint64_t total_items     = 0u;
    uint64_t completed_items = 0u;
    uint64_t failed_items    = 0u;
    uint64_t total_bytes     = 0u;
    uint32_t worker_threads  = 0u;
    bool     cancelled       = false;
};

// Worker hash callback: writes <= 32 bytes to out_digest and sets out_digest_len in [1..32].
using HashChunkFn = std::function<bool(
    uint32_t       seq_index,
    const uint8_t* data,
    size_t         len,
    uint8_t        out_digest[32],
    uint32_t&      out_digest_len)>;

using ReduceFn = std::function<void(
    uint32_t       seq_index,
    const uint8_t* digest_bytes,
    uint32_t       digest_len)>;

class DeferredChecksumPipeline {
public:
    static constexpr uint32_t kMaxDigestBytes = 32u;
    static constexpr uint32_t kMaxWorkerCount = 32u;

    DeferredChecksumPipeline() noexcept;
    ~DeferredChecksumPipeline() noexcept;

    DeferredChecksumPipeline(const DeferredChecksumPipeline&) = delete;
    DeferredChecksumPipeline& operator=(const DeferredChecksumPipeline&) = delete;

    bool enqueue_file(uint32_t seq_index, std::wstring file_path);
    bool enqueue_file(uint32_t seq_index, std::string_view file_path);

    bool enqueue_buffer(uint32_t seq_index, std::vector<uint8_t> bytes);

    // Sorts items by ascending seq_index and launches parallel hashing; returns false if busy.
    bool start_async(
        HashChunkFn                  per_file_hash_fn,
        uint32_t                     max_threads = 0u,
        eng::par::DeterministicPool* pool        = nullptr);

    // Joins workers and invokes reduce_fn in ascending seq_index order; true iff all succeeded.
    bool finalize_ordered(ReduceFn reduce_fn);

    void cancel_and_join() noexcept;

    void reset() noexcept;

    [[nodiscard]] bool is_running() const noexcept;
    [[nodiscard]] size_t pending_count() const noexcept;
    [[nodiscard]] DeferredChecksumStats stats() const noexcept;

private:
    struct WorkItem {
        uint32_t             seq_index = 0u;
        bool                 is_file   = false;
        std::wstring         file_path;
        std::vector<uint8_t> bytes;
    };

    struct alignas(64) DigestSlot {
        uint32_t seq_index  = 0u;
        uint32_t digest_len = 0u;
        uint8_t  digest[kMaxDigestBytes]{};
        bool     ok         = false;
    };

    enum class PipelineState : uint8_t {
        Idle      = 0u,
        Running   = 1u,
        Completed = 2u,
        Cancelled = 3u
    };

    void process_item(size_t item_idx) noexcept;
    void worker_loop() noexcept;
    void pool_coordinator_loop() noexcept;
    void join_handles(std::vector<void*>& handles) noexcept;
    void join_workers_locked(void* srw_ptr) noexcept;

    static unsigned long __stdcall WorkerThreadProc(void* param);
    static unsigned long __stdcall PoolCoordinatorProc(void* param);
    static void PoolIndexedCallback(void* ctx, int32_t index, std::atomic<int32_t>* cancel_flag);

    mutable void*                srw_storage_     = nullptr;
    void*                        join_cv_storage_ = nullptr;
    PipelineState                state_           = PipelineState::Idle;
    bool                         joining_         = false;
    std::vector<WorkItem>        items_;
    std::vector<DigestSlot>      slots_;
    std::vector<void*>           worker_handles_;
    HashChunkFn                  hash_fn_;
    eng::par::DeterministicPool* external_pool_ = nullptr;
    uint32_t                     active_workers_ = 0u;

    std::atomic<size_t>   next_idx_{0u};
    std::atomic<bool>     cancel_requested_{false};
    std::atomic<uint64_t> completed_items_{0u};
    std::atomic<uint64_t> failed_items_{0u};
    std::atomic<uint64_t> total_bytes_{0u};
};

} // namespace ckit::checksum

namespace ckit {
using checksum::DeferredChecksumStats;
using checksum::HashChunkFn;
using checksum::ReduceFn;
using checksum::DeferredChecksumPipeline;
} // namespace ckit
