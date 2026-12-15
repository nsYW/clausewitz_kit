#include "mp_transfer.h"
#include <algorithm>
#include <cstring>

namespace ckit::mp {

namespace {

constexpr char kBase64Alphabet[65] =
    "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

constexpr size_t kVanillaOneMbCliffBytes = 74u * 1024u * 1024u;

struct SrwLockGuard {
    SRWLOCK* lk;
    explicit SrwLockGuard(SRWLOCK* l) noexcept : lk(l) { AcquireSRWLockExclusive(lk); }
    ~SrwLockGuard() noexcept { ReleaseSRWLockExclusive(lk); }
    SrwLockGuard(const SrwLockGuard&) = delete;
    SrwLockGuard& operator=(const SrwLockGuard&) = delete;
};

}

size_t EstimateBase64WireBytes(size_t raw_bytes) noexcept {
    if (raw_bytes == 0u) return 256u;
    const size_t b64_len = ((raw_bytes + 2u) / 3u) * 4u;
    const size_t slices  = (b64_len + 509u) / 510u;
    return b64_len + slices * 4u + 256u;
}

int32_t ComputeAdaptiveChunkSize(size_t total_bytes,
                                 TransportKind transport,
                                 const MpTransferPolicy& pol) noexcept {
    if (total_bytes == 0u) return static_cast<int32_t>(pol.min_chunk_bytes);

    uint32_t target = (transport == TransportKind::SteamP2P)
                          ? pol.steam_chunk_bytes
                          : pol.nakama_chunk_bytes;
    if (target < pol.min_chunk_bytes) target = pol.min_chunk_bytes;
    if (target > pol.max_chunk_bytes) target = pol.max_chunk_bytes;

    // Hard safety cap: Base64 wire payload MUST stay strictly below 1 MB Steam/Nakama limit.
    constexpr uint32_t kSafeRawCap = 640u * 1024u;
    if (target > kSafeRawCap) target = kSafeRawCap;

    // Never exceed total_bytes (avoids degenerate chunk_size > total_bytes).
    if (total_bytes < static_cast<size_t>(target)) {
        return static_cast<int32_t>(total_bytes);
    }
    return static_cast<int32_t>(target);
}

uint32_t ComputeInitialWindow(int32_t chunk_size,
                              TransportKind transport,
                              const MpTransferPolicy& pol) noexcept {
    const uint32_t max_w = (transport == TransportKind::SteamP2P)
                               ? pol.steam_max_window
                               : pol.nakama_max_window;
    if (max_w <= 1u || chunk_size <= 0) return 1u;

    const size_t wire_per_chunk = pol.wire_is_base64
                                      ? EstimateBase64WireBytes(static_cast<size_t>(chunk_size))
                                      : (static_cast<size_t>(chunk_size) + 256u);
    uint32_t budget = pol.max_in_flight_wire_bytes;
    if (transport == TransportKind::SteamP2P && pol.steam_max_in_flight_wire_bytes > 0u) {
        budget = (std::min)(budget, pol.steam_max_in_flight_wire_bytes);
    }
    uint32_t by_bytes = static_cast<uint32_t>(budget / (wire_per_chunk > 0u ? wire_per_chunk : 1u));
    if (by_bytes < 1u) by_bytes = 1u;
    return (by_bytes < max_w) ? by_bytes : max_w;
}

void FastBase64Encode(const uint8_t* src, size_t len, std::string& out_b64) {
    if (!src || len == 0u) {
        out_b64.clear();
        return;
    }
    const size_t out_len = ((len + 2u) / 3u) * 4u;
    out_b64.resize(out_len);
    char* dst = out_b64.data();

    size_t i = 0u;
    size_t o = 0u;
    const size_t full_end = (len / 3u) * 3u;
    while (i < full_end) {
        const uint32_t v = (static_cast<uint32_t>(src[i]) << 16) |
                           (static_cast<uint32_t>(src[i + 1u]) << 8) |
                           static_cast<uint32_t>(src[i + 2u]);
        dst[o + 0u] = kBase64Alphabet[(v >> 18) & 0x3Fu];
        dst[o + 1u] = kBase64Alphabet[(v >> 12) & 0x3Fu];
        dst[o + 2u] = kBase64Alphabet[(v >> 6) & 0x3Fu];
        dst[o + 3u] = kBase64Alphabet[v & 0x3Fu];
        i += 3u;
        o += 4u;
    }

    const size_t rem = len - full_end;
    if (rem == 1u) {
        const uint32_t v = static_cast<uint32_t>(src[i]) << 16;
        dst[o + 0u] = kBase64Alphabet[(v >> 18) & 0x3Fu];
        dst[o + 1u] = kBase64Alphabet[(v >> 12) & 0x3Fu];
        dst[o + 2u] = '=';
        dst[o + 3u] = '=';
    } else if (rem == 2u) {
        const uint32_t v = (static_cast<uint32_t>(src[i]) << 16) |
                           (static_cast<uint32_t>(src[i + 1u]) << 8);
        dst[o + 0u] = kBase64Alphabet[(v >> 18) & 0x3Fu];
        dst[o + 1u] = kBase64Alphabet[(v >> 12) & 0x3Fu];
        dst[o + 2u] = kBase64Alphabet[(v >> 6) & 0x3Fu];
        dst[o + 3u] = '=';
    }
}

void TransferWindowManager::Configure(const MpTransferPolicy& pol) {
    SrwLockGuard g(&lock_);
    pol_ = pol;
    rx_flush_grace_ms_.store(static_cast<int64_t>(pol.rx_flush_grace_sec * 1000.0), std::memory_order_release);
}

void TransferWindowManager::Reset() {
    SrwLockGuard g(&lock_);
    for (auto& s : slots_) s = TransferSlot{};
    active_send_count_.store(0u, std::memory_order_release);
    last_rx_ms_.store(INT64_MIN, std::memory_order_release);
}

int TransferWindowManager::FindSlotLocked(uintptr_t key) const noexcept {
    if (key == 0u) return -1;
    for (size_t i = 0; i < kMaxTrackedTransfers; ++i) {
        if (slots_[i].active && slots_[i].key == key) return static_cast<int>(i);
    }
    return -1;
}

void TransferWindowManager::RecomputeActiveCountLocked() noexcept {
    uint32_t cnt = 0u;
    for (const auto& s : slots_) {
        if (s.active) ++cnt;
    }
    active_send_count_.store(cnt, std::memory_order_release);
}

void TransferWindowManager::OnStartTransfer(uintptr_t transfer_key,
                                            size_t total_bytes,
                                            int32_t total_chunks,
                                            int32_t chunk_size,
                                            TransportKind transport,
                                            double now_sec) {
    if (transfer_key == 0u || total_chunks <= 0 || chunk_size <= 0) return;

    SrwLockGuard g(&lock_);
    int idx = FindSlotLocked(transfer_key);
    if (idx < 0) {
        for (size_t i = 0; i < kMaxTrackedTransfers; ++i) {
            if (!slots_[i].active) {
                idx = static_cast<int>(i);
                break;
            }
        }
    }
    if (idx < 0) {
        idx = 0;
        for (size_t i = 1; i < kMaxTrackedTransfers; ++i) {
            if (slots_[i].last_progress_sec < slots_[idx].last_progress_sec) {
                idx = static_cast<int>(i);
            }
        }
    }

    TransferSlot& s       = slots_[idx];
    s.key                 = transfer_key;
    s.total_chunks        = total_chunks;
    s.chunk_size          = chunk_size;
    s.last_acked          = -1;
    s.next_sent           = -1;
    s.max_sent            = -1;
    s.target_window       = ComputeInitialWindow(chunk_size, transport, pol_);
    s.retransmit_count    = 0u;
    s.backpressure_streak = 0u;
    s.last_progress_sec   = now_sec;
    s.backpressure_paused = false;
    s.in_retransmit_probe = false;
    s.active              = true;

    RecomputeActiveCountLocked();
    stats_started_.fetch_add(1u, std::memory_order_relaxed);
    if (total_bytes >= kVanillaOneMbCliffBytes) {
        stats_cliff_rescues_.fetch_add(1u, std::memory_order_relaxed);
    }
}

void TransferWindowManager::OnTransferDestroyed(uintptr_t transfer_key) {
    if (transfer_key == 0u) return;
    SrwLockGuard g(&lock_);
    const int idx = FindSlotLocked(transfer_key);
    if (idx >= 0) {
        slots_[idx].active = false;
        slots_[idx].key    = 0u;
        RecomputeActiveCountLocked();
    }
}

PumpPlan TransferWindowManager::OnAckReceived(uintptr_t transfer_key, int32_t acked_chunk, double now_sec) {
    PumpPlan plan{};
    SrwLockGuard g(&lock_);
    const int idx = FindSlotLocked(transfer_key);
    if (idx < 0) return plan;

    TransferSlot& s = slots_[idx];
    plan.handled = true;

    if (acked_chunk <= s.last_acked && !(acked_chunk == -1 && s.next_sent == -1)) {
        stats_dup_acks_.fetch_add(1u, std::memory_order_relaxed);
        return plan;
    }

    if (acked_chunk > s.max_sent && !(acked_chunk == -1 && s.next_sent == -1)) {
        return plan;
    }

    if (acked_chunk > s.last_acked) {
        s.last_acked          = acked_chunk;
        if (acked_chunk > s.next_sent) s.next_sent = acked_chunk;
        s.last_progress_sec   = now_sec;
        s.backpressure_streak = 0u;
        s.in_retransmit_probe = false;
    } else if (acked_chunk == -1 && s.next_sent == -1) {
        s.last_progress_sec   = now_sec;
        s.backpressure_streak = 0u;
        s.in_retransmit_probe = false;
    }

    if (s.last_acked >= s.total_chunks - 1) {
        s.active = false;
        s.key    = 0u;
        RecomputeActiveCountLocked();
        stats_completed_.fetch_add(1u, std::memory_order_relaxed);
        return plan;
    }

    const int32_t desired_max = (std::min)(s.total_chunks - 1, s.last_acked + static_cast<int32_t>(s.target_window));
    if (s.next_sent < desired_max) {
        plan.start_chunk    = s.next_sent + 1;
        plan.end_chunk_excl = desired_max + 1;
        s.backpressure_paused = false;
    }
    return plan;
}

bool TransferWindowManager::OnChunkSendResult(uintptr_t transfer_key,
                                              int32_t chunk_idx,
                                              bool send_ok,
                                              double now_sec) {
    (void)now_sec;
    SrwLockGuard g(&lock_);
    const int idx = FindSlotLocked(transfer_key);
    if (idx < 0) return send_ok;

    TransferSlot& s = slots_[idx];
    if (send_ok) {
        if (chunk_idx > s.next_sent) s.next_sent = chunk_idx;
        if (chunk_idx > s.max_sent)  s.max_sent  = chunk_idx;
        if (chunk_idx > s.last_acked + 1) {
            stats_pipelined_.fetch_add(1u, std::memory_order_relaxed);
        }
        s.backpressure_paused = false;
        s.backpressure_streak = 0u;
        return true;
    }

    s.backpressure_paused = true;
    s.backpressure_streak++;
    if (s.backpressure_streak >= 4u && s.target_window > 1u) {
        s.target_window = (std::max)(1u, s.target_window / 2u);
        s.backpressure_streak = 0u;
    }
    stats_backpressure_.fetch_add(1u, std::memory_order_relaxed);
    return false;
}

PumpPlan TransferWindowManager::OnUpdateTick(uintptr_t transfer_key, double now_sec) {
    PumpPlan plan{};
    SrwLockGuard g(&lock_);
    const int idx = FindSlotLocked(transfer_key);
    if (idx < 0) return plan;

    TransferSlot& s = slots_[idx];
    if (s.last_acked >= s.total_chunks - 1) {
        s.active = false;
        s.key    = 0u;
        RecomputeActiveCountLocked();
        stats_completed_.fetch_add(1u, std::memory_order_relaxed);
        plan.handled = true;
        return plan;
    }

    // Before kickoff ACK (-1) arrives (nothing sent yet), let vanilla CLargeFile::Update handle
    // initial CStartFileTransfer timeout / abort cleanly so lost kickoff never hangs forever.
    if (s.max_sent < 0 && s.next_sent < 0 && s.last_acked < 0 && !s.backpressure_paused && !s.in_retransmit_probe) {
        return plan;
    }

    plan.handled = true;

    if (s.backpressure_paused) {
        const int32_t eff_window = s.in_retransmit_probe ? 1 : static_cast<int32_t>(s.target_window);
        const int32_t desired_max = (std::min)(s.total_chunks - 1, s.last_acked + eff_window);
        if (s.next_sent < desired_max) {
            s.backpressure_paused = false;
            plan.start_chunk      = s.next_sent + 1;
            plan.end_chunk_excl   = desired_max + 1;
            plan.is_retransmit    = s.in_retransmit_probe;
            return plan;
        }
    }

    if (s.next_sent > s.last_acked && (now_sec - s.last_progress_sec) >= pol_.retransmit_timeout_sec) {
        constexpr uint32_t kMaxRetransmitsBeforeVanillaFallback = 16u;
        if (s.retransmit_count >= kMaxRetransmitsBeforeVanillaFallback) {
            s.active = false;
            s.key    = 0u;
            RecomputeActiveCountLocked();
            plan.handled = false;
            return plan;
        }
        if (s.target_window > 1u) {
            s.target_window = (std::max)(1u, s.target_window / 2u);
        }
        s.retransmit_count++;
        s.next_sent           = s.last_acked;
        s.last_progress_sec   = now_sec;
        s.backpressure_paused = false;
        s.in_retransmit_probe = true;
        plan.start_chunk      = s.last_acked + 1;
        plan.end_chunk_excl   = s.last_acked + 2;
        plan.is_retransmit    = true;
        stats_retransmits_.fetch_add(1u, std::memory_order_relaxed);
    }
    return plan;
}

void TransferWindowManager::NotifyChunkReceived(double now_sec) noexcept {
    const int64_t ms = static_cast<int64_t>(now_sec * 1000.0);
    last_rx_ms_.store(ms, std::memory_order_release);
}

bool TransferWindowManager::IsFlushBoostActive(double now_sec) const noexcept {
    if (active_send_count_.load(std::memory_order_acquire) > 0u) return true;
    const int64_t last_rx = last_rx_ms_.load(std::memory_order_acquire);
    if (last_rx == INT64_MIN) return false;
    const int64_t now_ms   = static_cast<int64_t>(now_sec * 1000.0);
    const int64_t grace_ms = rx_flush_grace_ms_.load(std::memory_order_acquire);
    return (now_ms >= last_rx) && ((now_ms - last_rx) <= grace_ms);
}

MpTransferStats TransferWindowManager::GetStats() const {
    MpTransferStats st{};
    st.transfers_started     = stats_started_.load(std::memory_order_relaxed);
    st.transfers_completed   = stats_completed_.load(std::memory_order_relaxed);
    st.chunks_pipelined      = stats_pipelined_.load(std::memory_order_relaxed);
    st.dup_acks_ignored      = stats_dup_acks_.load(std::memory_order_relaxed);
    st.timeout_retransmits   = stats_retransmits_.load(std::memory_order_relaxed);
    st.backpressure_pauses   = stats_backpressure_.load(std::memory_order_relaxed);
    st.large_cliff_rescues   = stats_cliff_rescues_.load(std::memory_order_relaxed);
    st.flush_boosts_applied  = stats_flush_boosts_.load(std::memory_order_relaxed);
    st.readblob_calls        = stats_readblob_calls_.load(std::memory_order_relaxed);
    st.readblob_bytes        = stats_readblob_bytes_.load(std::memory_order_relaxed);
    st.writeblob_calls       = stats_writeblob_calls_.load(std::memory_order_relaxed);
    st.writeblob_bytes       = stats_writeblob_bytes_.load(std::memory_order_relaxed);
    st.hotjoin_compressed    = stats_hotjoin_compressed_.load(std::memory_order_relaxed);
    st.hotjoin_bytes_saved   = stats_hotjoin_saved_.load(std::memory_order_relaxed);
    st.active_send_transfers = active_send_count_.load(std::memory_order_relaxed);
    return st;
}

}
