#pragma once
// -----------------------------------------------------------------------------
// clausewitz_kit: Unified Sharded-Parallel + Zip + Async/Sync Save Pipeline Bridge
// Combines eng::save::ParallelSaveArena + eng::save::AsyncCommitSpool +
// eng::zip::BuildSingleEntryZip into a single deterministic, MP-safe API:
//   - SinglePlayerLocal / MultiplayerLocal -> AsyncBackground atomic disk commit
//   - MultiplayerHotjoin                   -> SyncDirect deterministic commit /
//                                             in-memory buffer delivery
// -----------------------------------------------------------------------------

#include "async_commit_spool.h"
#include "parallel_save_arena.h"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <utility>
#include <vector>

namespace ckit::save {

enum class SaveContext : uint8_t {
    SinglePlayerLocal  = 0u,
    MultiplayerLocal   = 1u,
    MultiplayerHotjoin = 2u
};

[[nodiscard]] constexpr eng::save::SaveCommitMode select_commit_mode(SaveContext ctx) noexcept {
    switch (ctx) {
        case SaveContext::SinglePlayerLocal:
        case SaveContext::MultiplayerLocal:
            return eng::save::SaveCommitMode::AsyncBackground;
        case SaveContext::MultiplayerHotjoin:
        default:
            return eng::save::SaveCommitMode::SyncDirect;
    }
}

struct SaveZipOptions {
    std::string                   entry_name        = "gamestate";
    int                           compression_level = 3;
    uint32_t                      serialize_threads = 0u; // 0 = auto
    int                           compress_threads  = 0;  // 0 = auto
    eng::save::ParallelSaveConfig arena_cfg{};
    eng::par::DeterministicPool*  pool              = nullptr;
    bool                          compress_zip      = true;
};

struct SavePipelineTelemetry {
    eng::save::SaveCommitTelemetry spool{};
    uint64_t                       total_calls         = 0u;
    uint64_t                       sp_local_calls      = 0u;
    uint64_t                       mp_local_calls      = 0u;
    uint64_t                       mp_hotjoin_calls    = 0u;
    uint64_t                       last_serialize_us   = 0u;
    uint64_t                       last_entities_count = 0u;
    uint64_t                       last_zip_bytes      = 0u;
};

class SavePipelineBridge {
public:
    using BufferReadyCallback = std::function<bool(const std::vector<uint8_t>& final_bytes)>;
    using CompletionCallback  = std::function<void(bool ok, uint64_t bytes_written)>;

    explicit SavePipelineBridge(size_t max_queue_depth = 8u) noexcept;
    ~SavePipelineBridge();

    SavePipelineBridge(const SavePipelineBridge&) = delete;
    SavePipelineBridge& operator=(const SavePipelineBridge&) = delete;

    // 1-call bridge:
    //   1. Runs deterministic parallel entity serialization into sharded memory buffers
    //      via eng::save::ParallelSaveArena (byte-identical to sequential [0..entity_count-1]).
    //   2. Selects AsyncBackground (SP/MP local) or SyncDirect (MP Hotjoin) via select_commit_mode(ctx).
    //   3. Compresses in-memory via eng::zip::BuildSingleEntryZip (or flattens raw bytes if !opts.compress_zip),
    //      invokes optional on_buffer_ready (e.g. MP Hotjoin network stream handoff), and atomically
    //      commits to target_path if non-empty.
    template <typename SerializeFn>
    bool commit_sharded_zip(
        SaveContext           ctx,
        const std::wstring&   target_path,
        uint32_t              entity_count,
        SerializeFn&&         serialize_one,
        const SaveZipOptions& opts            = {},
        CompletionCallback    on_complete     = {},
        BufferReadyCallback   on_buffer_ready = {})
    {
        eng::save::ShardedSavePayload payload = eng::save::ParallelSaveArena::serialize_entities(
            entity_count,
            opts.serialize_threads,
            std::forward<SerializeFn>(serialize_one),
            opts.pool,
            opts.arena_cfg);

        last_entities_count_.store(static_cast<uint64_t>(entity_count), std::memory_order_relaxed);
        last_serialize_us_.store(payload.serialize_us, std::memory_order_relaxed);

        return commit_payload_zip(
            ctx,
            target_path,
            std::move(payload),
            opts,
            std::move(on_complete),
            std::move(on_buffer_ready));
    }

    // Commits a pre-serialized ShardedSavePayload through the same zip + async/sync spool path.
    bool commit_payload_zip(
        SaveContext                   ctx,
        const std::wstring&           target_path,
        eng::save::ShardedSavePayload payload,
        const SaveZipOptions&         opts            = {},
        CompletionCallback            on_complete     = {},
        BufferReadyCallback           on_buffer_ready = {});

    void barrier_flush();
    void shutdown(bool process_terminating = false);

    [[nodiscard]] SavePipelineTelemetry telemetry() const noexcept;
    [[nodiscard]] bool is_worker_running() const noexcept;

private:
    eng::save::AsyncCommitSpool spool_;
    std::atomic<uint64_t>       total_calls_{0u};
    std::atomic<uint64_t>       sp_local_calls_{0u};
    std::atomic<uint64_t>       mp_local_calls_{0u};
    std::atomic<uint64_t>       mp_hotjoin_calls_{0u};
    std::atomic<uint64_t>       last_serialize_us_{0u};
    std::atomic<uint64_t>       last_entities_count_{0u};
    std::atomic<uint64_t>       last_zip_bytes_{0u};
};

} // namespace ckit::save

namespace ckit {
using save::SaveContext;
using save::select_commit_mode;
using save::SaveZipOptions;
using save::SavePipelineTelemetry;
using save::SavePipelineBridge;
} // namespace ckit
