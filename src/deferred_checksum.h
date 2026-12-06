#pragma once
// -----------------------------------------------------------------------------
// clausewitz_kit: Parallel Deterministic Deferred File-Checksum Pipeline
// Reads and hashes startup script/database files concurrently across worker
// threads (or an external eng::par::DeterministicPool) while the main thread
// proceeds, then reduces per-file digests in strict ascending `seq_index` order
// to guarantee 100% bit-exact identical checksums (MP & Ironman safe).
// Win7-safe, RtlDllShutdownInProgress-safe destructor.
// -----------------------------------------------------------------------------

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

// Per-file/buffer hash callback invoked on worker threads.
// Must write at most 32 bytes into `out_digest`, set `out_digest_len` in [1..32],
// and return true on success.
using HashChunkFn = std::function<bool(
    uint32_t       seq_index,
    const uint8_t* data,
    size_t         len,
    uint8_t        out_digest[32],
    uint32_t&      out_digest_len)>;

// Sequential ordered reduction callback invoked on the calling thread in strict
// ascending `seq_index` order [0..N-1].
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

    // Enqueues a file path to be read and hashed asynchronously on workers.
    // Returns false if the pipeline is currently running.
    bool enqueue_file(uint32_t seq_index, std::wstring file_path);
    bool enqueue_file(uint32_t seq_index, std::string_view file_path);

    // Enqueues an in-memory buffer to be hashed asynchronously on workers.
    // Returns false if the pipeline is currently running.
    bool enqueue_buffer(uint32_t seq_index, std::vector<uint8_t> bytes);

    // Launches parallel hashing across worker threads (or an optional external
    // `eng::par::DeterministicPool`). Sorts items by ascending `seq_index`
    // prior to dispatch. Returns false if already running or callback is empty.
    bool start_async(
        HashChunkFn                  per_file_hash_fn,
        uint32_t                     max_threads = 0u,
        eng::par::DeterministicPool* pool        = nullptr);

    // Joins active workers and feeds every digest slot [0..N-1] in strict
    // ascending `seq_index` order into `reduce_fn`.
    // Returns true iff all enqueued items succeeded without cancellation.
    bool finalize_ordered(ReduceFn reduce_fn);

    // Requests cancellation and joins all active workers cleanly.
    void cancel_and_join() noexcept;

    // Cancels/joins any active run and clears all queued items and slots.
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

    static unsigned long __stdcall WorkerThreadProc(void* param);
    static unsigned long __stdcall PoolCoordinatorProc(void* param);
    static void PoolIndexedCallback(void* ctx, int32_t index, std::atomic<int32_t>* cancel_flag);

    mutable void*                srw_storage_ = nullptr;
    PipelineState                state_       = PipelineState::Idle;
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
