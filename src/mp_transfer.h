#pragma once
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <string>

namespace ckit::mp {

enum class TransportKind : uint8_t {
    Unknown  = 0,
    SteamP2P = 1,
    Nakama   = 2
};

struct MpTransferPolicy {
    uint32_t steam_chunk_bytes              = 64u * 1024u;   // 64 KB avoids host _alloca stack overflow & O(N^2) copy
    uint32_t nakama_chunk_bytes             = 64u * 1024u;
    uint32_t min_chunk_bytes                = 32u * 1024u;
    uint32_t max_chunk_bytes                = 256u * 1024u;
    uint32_t steam_max_window               = 10u;           // <= 640 KB in-flight (leaves ~384 KB Steam P2P headroom)
    uint32_t nakama_max_window              = 24u;           // <= 1.5 MB in-flight on WebSocket/TCP Nakama
    uint32_t steam_max_in_flight_wire_bytes = 640u * 1024u;  // Hard Steam P2P buffer guard (0 = use max_in_flight_wire_bytes)
    uint32_t max_in_flight_wire_bytes       = 1536u * 1024u; // Nakama / general in-flight wire budget
    double   retransmit_timeout_sec         = 3.0;           // Fast 3.0s Go-Back-N (vs 10-30s vanilla)
    double   rx_flush_grace_sec             = 3.0;
    bool     wire_is_base64                 = true;          // true for Base64 text chunks, false for raw binary chunks
    bool     compress_hotjoin               = true;
    int32_t  hotjoin_zip_level              = 3;
    int32_t  hotjoin_zip_threads            = 8;
};

struct PumpPlan {
    int32_t start_chunk    = 0;
    int32_t end_chunk_excl = 0;
    bool    is_retransmit  = false;
    bool    handled        = false;
};

struct MpTransferStats {
    uint64_t transfers_started     = 0;
    uint64_t transfers_completed   = 0;
    uint64_t chunks_pipelined      = 0;
    uint64_t dup_acks_ignored      = 0;
    uint64_t timeout_retransmits   = 0;
    uint64_t backpressure_pauses   = 0;
    uint64_t large_cliff_rescues   = 0;
    uint64_t flush_boosts_applied  = 0;
    uint64_t readblob_calls        = 0;
    uint64_t readblob_bytes        = 0;
    uint64_t writeblob_calls       = 0;
    uint64_t writeblob_bytes       = 0;
    uint64_t hotjoin_compressed    = 0;
    uint64_t hotjoin_bytes_saved   = 0;
    uint32_t active_send_transfers = 0;
};

size_t EstimateBase64WireBytes(size_t raw_bytes) noexcept;

int32_t ComputeAdaptiveChunkSize(size_t total_bytes,
                                 TransportKind transport,
                                 const MpTransferPolicy& pol) noexcept;

uint32_t ComputeInitialWindow(int32_t chunk_size,
                              TransportKind transport,
                              const MpTransferPolicy& pol) noexcept;

void FastBase64Encode(const uint8_t* src, size_t len, std::string& out_b64);

class TransferWindowManager {
public:
    static constexpr size_t kMaxTrackedTransfers = 64u;

    TransferWindowManager() = default;

    void Configure(const MpTransferPolicy& pol);
    void Reset();

    void OnStartTransfer(uintptr_t transfer_key,
                         size_t total_bytes,
                         int32_t total_chunks,
                         int32_t chunk_size,
                         TransportKind transport,
                         double now_sec);

    void OnTransferDestroyed(uintptr_t transfer_key);

    PumpPlan OnAckReceived(uintptr_t transfer_key, int32_t acked_chunk, double now_sec);

    // Called after each chunk send attempt in the pump loop.
    // Returns false if backpressure was hit (caller must stop pumping for this tick).
    bool OnChunkSendResult(uintptr_t transfer_key, int32_t chunk_idx, bool send_ok, double now_sec);

    PumpPlan OnUpdateTick(uintptr_t transfer_key, double now_sec);

    void NotifyChunkReceived(double now_sec) noexcept;

    bool IsFlushBoostActive(double now_sec) const noexcept;

    void RecordFlushBoost() noexcept { stats_flush_boosts_.fetch_add(1u, std::memory_order_relaxed); }
    void RecordReadBlob(size_t decoded_bytes) noexcept {
        stats_readblob_calls_.fetch_add(1u, std::memory_order_relaxed);
        stats_readblob_bytes_.fetch_add(decoded_bytes, std::memory_order_relaxed);
    }
    void RecordWriteBlob(size_t raw_bytes) noexcept {
        stats_writeblob_calls_.fetch_add(1u, std::memory_order_relaxed);
        stats_writeblob_bytes_.fetch_add(raw_bytes, std::memory_order_relaxed);
    }
    void RecordHotjoinCompressed(size_t raw_bytes, size_t zip_bytes) noexcept {
        stats_hotjoin_compressed_.fetch_add(1u, std::memory_order_relaxed);
        if (raw_bytes > zip_bytes) {
            stats_hotjoin_saved_.fetch_add(raw_bytes - zip_bytes, std::memory_order_relaxed);
        }
    }

    MpTransferStats GetStats() const;

private:
    struct TransferSlot {
        uintptr_t key                 = 0;
        int32_t   total_chunks        = 0;
        int32_t   chunk_size          = 0;
        int32_t   last_acked          = -1;
        int32_t   next_sent           = -1;
        int32_t   max_sent            = -1;
        uint32_t  target_window       = 1;
        uint32_t  retransmit_count    = 0;
        uint32_t  backpressure_streak = 0;
        double    last_progress_sec   = 0.0;
        bool      backpressure_paused = false;
        bool      in_retransmit_probe = false;
        bool      active              = false;
    };

    int FindSlotLocked(uintptr_t key) const noexcept;
    void RecomputeActiveCountLocked() noexcept;

    mutable SRWLOCK  lock_ = SRWLOCK_INIT;
    MpTransferPolicy pol_{};
    TransferSlot     slots_[kMaxTrackedTransfers]{};

    std::atomic<uint32_t> active_send_count_{0};
    std::atomic<int64_t>  last_rx_ms_{INT64_MIN};
    std::atomic<int64_t>  rx_flush_grace_ms_{3000};

    std::atomic<uint64_t> stats_started_{0};
    std::atomic<uint64_t> stats_completed_{0};
    std::atomic<uint64_t> stats_pipelined_{0};
    std::atomic<uint64_t> stats_dup_acks_{0};
    std::atomic<uint64_t> stats_retransmits_{0};
    std::atomic<uint64_t> stats_backpressure_{0};
    std::atomic<uint64_t> stats_cliff_rescues_{0};
    std::atomic<uint64_t> stats_flush_boosts_{0};
    std::atomic<uint64_t> stats_readblob_calls_{0};
    std::atomic<uint64_t> stats_readblob_bytes_{0};
    std::atomic<uint64_t> stats_writeblob_calls_{0};
    std::atomic<uint64_t> stats_writeblob_bytes_{0};
    std::atomic<uint64_t> stats_hotjoin_compressed_{0};
    std::atomic<uint64_t> stats_hotjoin_saved_{0};
};

}
