#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>
#include "algo_bit_ops.h"

namespace ckit::oos {

struct Hash128 {
    uint64_t lo = 0ULL;
    uint64_t hi = 0ULL;

    bool operator==(const Hash128& o) const noexcept { return lo == o.lo && hi == o.hi; }
    bool operator!=(const Hash128& o) const noexcept { return !(*this == o); }
};

enum class SubsysId : uint8_t {
    RngState       = 0u,
    CountryEcon    = 1u,
    PopJobs        = 2u,
    FleetsCombat   = 3u,
    ModifiersCache = 4u,
    FlagsVars      = 5u,
    DiplomacyWars  = 6u,
    TriggersEvents = 7u,
    Count          = 8u
};

bool     HasHardwareCrc32cPclmul() noexcept;
uint32_t Crc32cSoftSlice8(uint32_t init_crc, const void* data, size_t len) noexcept;
uint32_t Crc32cHardware(uint32_t init_crc, const void* data, size_t len) noexcept;
uint32_t Crc32cAuto(uint32_t init_crc, const void* data, size_t len) noexcept;

Hash128 HashCanonicalView128(uint32_t entity_id, const void* canonical_bytes, size_t len) noexcept;

[[nodiscard]] inline uint64_t Mix64(uint64_t x) noexcept {
    return ::eng::algo::bits::Mix64(x);
}

[[nodiscard]] inline uint64_t Rotl64(uint64_t x, uint32_t r) noexcept {
    return (x << r) | (x >> (64u - r));
}

[[nodiscard]] inline Hash128 CombineMerkle128(const Hash128& l, const Hash128& r) noexcept {
    const uint64_t a = Mix64(l.lo ^ 0x9E3779B97F4A7C15ULL);
    const uint64_t b = Rotl64(Mix64(r.lo ^ 0xBF58476D1CE4E5B9ULL), 29u);
    const uint64_t c = Mix64(l.hi ^ 0x94D049BB133111EBULL);
    const uint64_t d = Rotl64(Mix64(r.hi ^ 0x517CC1B727220A95ULL), 17u);
    return Hash128{ a ^ b ^ d, c ^ d ^ Rotl64(a, 13u) };
}

struct DayMerkleSnapshot {
    int32_t day = -1;
    Hash128 root{};
    Hash128 subsys[8]{};
};

template <uint32_t kMaxEntities = 4096u>
class SubsysMerkleTree {
    static_assert((kMaxEntities % 64u) == 0u, "kMaxEntities must be multiple of 64");

public:
    static constexpr uint32_t kNumChunks = kMaxEntities / 64u;
    static constexpr uint32_t kDirtyWords = (kNumChunks + 63u) / 64u;

    void Reset() noexcept {
        std::memset(leaves_, 0, sizeof(leaves_));
        std::memset(chunks_, 0, sizeof(chunks_));
        std::memset(dirty_chunks_, 0, sizeof(dirty_chunks_));
        root_ = Hash128{};
        any_dirty_ = false;
    }

    void UpdateEntity(uint32_t entity_id, const void* canonical_bytes, size_t len) noexcept {
        if (entity_id >= kMaxEntities) return;
        const Hash128 h = HashCanonicalView128(entity_id, canonical_bytes, len);
        if (leaves_[entity_id] == h) return;
        leaves_[entity_id] = h;
        const uint32_t c = entity_id >> 6u;
        dirty_chunks_[c >> 6u] |= (1ULL << (c & 63u));
        any_dirty_ = true;
    }

    [[nodiscard]] Hash128 CommitAndGetRoot() noexcept {
        if (!any_dirty_) return root_;
        for (uint32_t w = 0u; w < kDirtyWords; ++w) {
            uint64_t m = dirty_chunks_[w];
            dirty_chunks_[w] = 0ULL;
            while (m != 0ULL) {
                uint32_t bit = 0u;
                uint64_t tmp = m;
                while ((tmp & 1ULL) == 0ULL) { tmp >>= 1u; ++bit; }
                const uint32_t c = (w << 6u) | bit;
                if (c < kNumChunks) {
                    const uint32_t base = c << 6u;
                    Hash128 acc{};
                    for (uint32_t i = 0u; i < 64u; ++i) {
                        acc = CombineMerkle128(acc, leaves_[base + i]);
                    }
                    chunks_[c] = acc;
                }
                m &= (m - 1ULL);
            }
        }
        Hash128 r{};
        for (uint32_t c = 0u; c < kNumChunks; ++c) {
            r = CombineMerkle128(r, chunks_[c]);
        }
        root_      = r;
        any_dirty_ = false;
        return root_;
    }

    [[nodiscard]] Hash128 ChunkHash(uint32_t chunk_idx) const noexcept {
        return (chunk_idx < kNumChunks) ? chunks_[chunk_idx] : Hash128{};
    }

    [[nodiscard]] Hash128 LeafHash(uint32_t entity_id) const noexcept {
        return (entity_id < kMaxEntities) ? leaves_[entity_id] : Hash128{};
    }

    [[nodiscard]] uint32_t FindFirstDivergingEntity(const SubsysMerkleTree& peer) const noexcept {
        if (any_dirty_ || peer.any_dirty_) return 0xFFFFFFFFu;
        if (root_ == peer.root_) return 0xFFFFFFFFu;
        for (uint32_t c = 0u; c < kNumChunks; ++c) {
            if (chunks_[c] != peer.chunks_[c]) {
                const uint32_t base = c << 6u;
                for (uint32_t i = 0u; i < 64u; ++i) {
                    if (leaves_[base + i] != peer.leaves_[base + i]) {
                        return base + i;
                    }
                }
            }
        }
        return 0xFFFFFFFFu;
    }

private:
    Hash128  leaves_[kMaxEntities]{};
    Hash128  chunks_[kNumChunks]{};
    uint64_t dirty_chunks_[kDirtyWords]{};
    Hash128  root_{};
    bool     any_dirty_ = false;
};

class MerkleOosLocator {
public:
    static constexpr uint32_t kRingDays    = 64u;
    static constexpr uint32_t kRingMask    = kRingDays - 1u;
    static constexpr uint32_t kMaxEntities = 4096u;

    struct ComparisonInfo {
        uint32_t common_days = 0u;
        bool history_truncated = false;
    };

    void Reset() noexcept {
        for (uint32_t s = 0u; s < 8u; ++s) trees_[s].Reset();
        for (uint32_t d = 0u; d < kRingDays; ++d) ring_[d] = DayMerkleSnapshot{};
        ring_count_ = 0u;
    }

    void UpdateEntity(SubsysId subsys, uint32_t entity_id, const void* canonical_bytes, size_t len) noexcept {
        const uint32_t idx = static_cast<uint32_t>(subsys);
        if (idx < 8u) {
            trees_[idx].UpdateEntity(entity_id, canonical_bytes, len);
        }
    }

    DayMerkleSnapshot CommitDay(int32_t day) noexcept {
        DayMerkleSnapshot snap{};
        snap.day = day;
        Hash128 root{};
        for (uint32_t s = 0u; s < 8u; ++s) {
            snap.subsys[s] = trees_[s].CommitAndGetRoot();
            root = CombineMerkle128(root, snap.subsys[s]);
        }
        snap.root = root;
        if (ring_count_ != 0u) {
            const int32_t previous = ring_[(ring_count_ - 1u) & kRingMask].day;
            if (day < previous) ring_count_ = 0u;
            else if (day == previous) --ring_count_;
        }
        ring_[ring_count_ & kRingMask] = snap;
        ++ring_count_;
        return snap;
    }

    [[nodiscard]] int32_t FindFirstDivergingDay(const MerkleOosLocator& peer,
                                                int32_t& out_day,
                                                SubsysId& out_subsys,
                                                uint32_t& out_entity_id,
                                                ComparisonInfo* info = nullptr) const noexcept {
        out_day       = -1;
        out_subsys    = SubsysId::Count;
        out_entity_id = 0xFFFFFFFFu;
        ComparisonInfo coverage{0u, ring_count_ > kRingDays || peer.ring_count_ > kRingDays};
        uint64_t a = ring_count_ > kRingDays ? ring_count_ - kRingDays : 0u;
        uint64_t b = peer.ring_count_ > kRingDays ? peer.ring_count_ - kRingDays : 0u;
        int32_t first = -1;
        while (a < ring_count_ && b < peer.ring_count_) {
            const auto& sa = ring_[a & kRingMask];
            const auto& sb = peer.ring_[b & kRingMask];
            if (sa.day < sb.day) { ++a; continue; }
            if (sb.day < sa.day) { ++b; continue; }
            if (first < 0 && sa.root != sb.root) {
                first = static_cast<int32_t>(coverage.common_days);
                out_day = sa.day;
                for (uint32_t s = 0u; s < 8u; ++s) {
                    if (sa.subsys[s] == sb.subsys[s]) continue;
                    out_subsys = static_cast<SubsysId>(s);
                    if (a + 1u == ring_count_ && b + 1u == peer.ring_count_) {
                        out_entity_id = trees_[s].FindFirstDivergingEntity(peer.trees_[s]);
                    }
                    break;
                }
            }
            ++coverage.common_days;
            ++a;
            ++b;
        }
        if (info) *info = coverage;
        return first;
    }

    [[nodiscard]] const SubsysMerkleTree<kMaxEntities>& SubsysTree(SubsysId s) const noexcept {
        return trees_[static_cast<uint32_t>(s) & 7u];
    }

private:
    SubsysMerkleTree<kMaxEntities> trees_[8]{};
    DayMerkleSnapshot              ring_[kRingDays]{};
    uint64_t                       ring_count_ = 0u;
};

}
