#include "save_pipeline_bridge.h"
#include "zip_core.h"

#include <utility>

namespace ckit::save {

SavePipelineBridge::SavePipelineBridge(size_t max_queue_depth) noexcept
    : spool_(max_queue_depth) {}

SavePipelineBridge::~SavePipelineBridge() {
    spool_.shutdown(false);
}

bool SavePipelineBridge::commit_payload_zip(
    SaveContext                   ctx,
    const std::wstring&           target_path,
    eng::save::ShardedSavePayload payload,
    const SaveZipOptions&         opts,
    CompletionCallback            on_complete,
    BufferReadyCallback           on_buffer_ready)
{
    total_calls_.fetch_add(1u, std::memory_order_relaxed);
    switch (ctx) {
        case SaveContext::SinglePlayerLocal:
            sp_local_calls_.fetch_add(1u, std::memory_order_relaxed);
            break;
        case SaveContext::MultiplayerLocal:
            mp_local_calls_.fetch_add(1u, std::memory_order_relaxed);
            break;
        case SaveContext::MultiplayerHotjoin:
            mp_hotjoin_calls_.fetch_add(1u, std::memory_order_relaxed);
            break;
    }

    const std::string entry_name = opts.entry_name.empty() ? std::string("gamestate") : opts.entry_name;
    const int comp_level = (opts.compression_level < 1) ? 1
                         : (opts.compression_level > 9 ? 9 : opts.compression_level);
    const int comp_threads = (opts.compress_threads > 0) ? opts.compress_threads : 4;
    const bool compress_zip = opts.compress_zip;

    eng::save::SaveCommitRequest req{};
    req.target_path = target_path;
    req.payload     = std::move(payload);
    req.mode        = select_commit_mode(ctx);
    req.on_complete = std::move(on_complete);

    if (!compress_zip && !on_buffer_ready && !target_path.empty()) {
        // Stream shards directly in AsyncCommitSpool via payload.for_each_chunk()
        // with zero 2x RAM flatten copy.
        last_zip_bytes_.store(static_cast<uint64_t>(req.payload.total_bytes()),
                              std::memory_order_relaxed);
    } else {
        std::atomic<uint64_t>* last_zip_ptr = &last_zip_bytes_;
        req.transform_fn = [entry_name, comp_level, comp_threads, compress_zip, last_zip_ptr,
                            buf_cb = std::move(on_buffer_ready)](
                               const eng::save::ShardedSavePayload& pl,
                               std::vector<uint8_t>& out_bytes) -> bool {
            out_bytes.clear();
            if (!compress_zip) {
                pl.flatten_into(out_bytes);
            } else {
                const uint8_t* raw_ptr = nullptr;
                size_t         raw_len = 0u;
                std::vector<uint8_t> flattened;
                if (pl.shards.size() == 1u) {
                    raw_ptr = pl.shards[0].bytes.data();
                    raw_len = pl.shards[0].bytes.size();
                } else {
                    pl.flatten_into(flattened);
                    raw_ptr = flattened.data();
                    raw_len = flattened.size();
                }

                if (raw_len == 0u || raw_ptr == nullptr) {
                    return false;
                }
                if (!eng::zip::BuildSingleEntryZip(
                        raw_ptr,
                        raw_len,
                        entry_name.c_str(),
                        comp_level,
                        comp_threads,
                        out_bytes)) {
                    return false;
                }
            }

            last_zip_ptr->store(static_cast<uint64_t>(out_bytes.size()), std::memory_order_relaxed);
            if (buf_cb) {
                if (!buf_cb(out_bytes)) {
                    return false;
                }
            }
            return true;
        };
    }

    return spool_.submit(std::move(req));
}

void SavePipelineBridge::barrier_flush() {
    spool_.barrier_flush();
}

void SavePipelineBridge::shutdown(bool process_terminating) {
    spool_.shutdown(process_terminating);
}

SavePipelineTelemetry SavePipelineBridge::telemetry() const noexcept {
    SavePipelineTelemetry t{};
    t.spool               = spool_.telemetry();
    t.total_calls         = total_calls_.load(std::memory_order_relaxed);
    t.sp_local_calls      = sp_local_calls_.load(std::memory_order_relaxed);
    t.mp_local_calls      = mp_local_calls_.load(std::memory_order_relaxed);
    t.mp_hotjoin_calls    = mp_hotjoin_calls_.load(std::memory_order_relaxed);
    t.last_serialize_us   = last_serialize_us_.load(std::memory_order_relaxed);
    t.last_entities_count = last_entities_count_.load(std::memory_order_relaxed);
    t.last_zip_bytes      = last_zip_bytes_.load(std::memory_order_relaxed);
    return t;
}

bool SavePipelineBridge::is_worker_running() const noexcept {
    return spool_.is_worker_running();
}

} // namespace ckit::save
