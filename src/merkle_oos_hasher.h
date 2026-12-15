#pragma once
// 4-Layer Hardware CRC32C + PCLMULQDQ Merkle OOS Locator (Book 23 Section 4.3).
//   - Bit-exact across all x86-64 CPUs: runtime CPUID selects SSE4.2 CRC32C + PCLMULQDQ 3-way parallel
//     folding (24 B/cycle), automatically falling back to bit-identical Slice-by-8 software CRC32C.
//   - Dual-seed 128-bit leaf & internal hashes (Channel B rotates word by 17 bits; internal nodes use
//     Mix64(L) ^ rotl64(Mix64(R), 29) to defeat GF(2) linearity and commutativity).
//   - 4-Layer Tree: L0 Root (128b) -> L1[0..7] Subsystems -> L2[chunk64] dirty-bitset chunks -> L3[entity_id].
//   - 64-Day ring buffer enables 6-step binary search to locate exact first divergence (Day, Subsys, EntityID).

#include <cstddef>
#include <cstdint>
#include <cstring>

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

// Runtime-dispatched CRC32C (Castagnoli 0x82F63B78): SSE4.2 + PCLMULQDQ 3-way vs Slice-by-8 fallback.
bool     HasHardwareCrc32cPclmul() noexcept;
uint32_t Crc32cSoftSlice8(uint32_t init_crc, const void* data, size_t len) noexcept;
uint32_t Crc32cHardware(uint32_t init_crc, const void* data, size_t len) noexcept;
uint32_t Crc32cAuto(uint32_t init_crc, const void* data, size_t len) noexcept;

// Non-linear 128-bit leaf hash (dual independent CRC32C channels + SplitMix64 finalizer).
Hash128 HashCanonicalView128(uint32_t entity_id, const void* canonical_bytes, size_t len) noexcept;

// Non-commutative internal Merkle combiner: Mix64(L) ^ rotl64(Mix64(R), 29).
[[nodiscard]] inline uint64_t Mix64(uint64_t x) noexcept {
    x ^= x >> 30u;
    x *= 0xBF58476D1CE4E5B9ULL;
    x ^= x >> 27u;
    x *= 0x94D049BB133111EBULL;
    x ^= x >> 31u;
    return x;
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

// Per-subsystem incremental L3->L2->L1 Merkle ledger (default 4096 entities = 64 L2 chunks of 64 entities).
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

    // Update a single entity leaf from its pointer-free canonical view; marks only its L2 chunk dirty.
    void UpdateEntity(uint32_t entity_id, const void* canonical_bytes, size_t len) noexcept {
        if (entity_id >= kMaxEntities) return;
        const Hash128 h = HashCanonicalView128(entity_id, canonical_bytes, len);
        if (leaves_[entity_id] == h) return;
        leaves_[entity_id] = h;
        const uint32_t c = entity_id >> 6u;
        dirty_chunks_[c >> 6u] |= (1ULL << (c & 63u));
        any_dirty_ = true;
    }

    // Recompute only dirty L2 chunks, then roll up L1 root in O(dirty_chunks * 64 + kNumChunks).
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

    // Drill-down diff against a peer tree: returns first diverging entity_id, or UINT32_MAX if identical.
    [[nodiscard]] uint32_t FindFirstDivergingEntity(const SubsysMerkleTree& peer) const noexcept {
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

// Full 4-Layer OOS Locator with 64-Day Ring Buffer (< 1 MB total footprint).
class MerkleOosLocator {
public:
    static constexpr uint32_t kRingDays    = 64u;
    static constexpr uint32_t kRingMask    = kRingDays - 1u;
    static constexpr uint32_t kMaxEntities = 4096u;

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
        ring_[ring_count_ & kRingMask] = snap;
        ++ring_count_;
        return snap;
    }

    // 6-step binary search across the 64-day ring to find the exact first day of divergence.
    // Returns index into ring history (0 = oldest available), or -1 if all retained days match.
    [[nodiscard]] int32_t FindFirstDivergingDay(const MerkleOosLocator& peer,
                                                int32_t& out_day,
                                                SubsysId& out_subsys,
                                                uint32_t& out_entity_id) const noexcept {
        out_day       = -1;
        out_subsys    = SubsysId::Count;
        out_entity_id = 0xFFFFFFFFu;
        const uint32_t avail_a = (ring_count_ < kRingDays) ? ring_count_ : kRingDays;
        const uint32_t avail_b = (peer.ring_count_ < kRingDays) ? peer.ring_count_ : kRingDays;
        const uint32_t n = (avail_a < avail_b) ? avail_a : avail_b;
        if (n == 0u) return -1;

        const uint32_t start_a = ring_count_ - n;
        const uint32_t start_b = peer.ring_count_ - n;
        auto get_a = [&](uint32_t k) -> const DayMerkleSnapshot& { return ring_[(start_a + k) & kRingMask]; };
        auto get_b = [&](uint32_t k) -> const DayMerkleSnapshot& { return peer.ring_[(start_b + k) & kRingMask]; };

        if (get_a(n - 1u).root == get_b(n - 1u).root) return -1;

        uint32_t lo = 0u;
        uint32_t hi = n - 1u;
        while (lo < hi) {
            const uint32_t mid = lo + ((hi - lo) >> 1);
            if (get_a(mid).root != get_b(mid).root) hi = mid;
            else lo = mid + 1u;
        }
        const DayMerkleSnapshot& sa = get_a(lo);
        const DayMerkleSnapshot& sb = get_b(lo);
        out_day = sa.day;
        for (uint32_t s = 0u; s < 8u; ++s) {
            if (sa.subsys[s] != sb.subsys[s]) {
                out_subsys = static_cast<SubsysId>(s);
                if (lo == n - 1u) {
                    out_entity_id = trees_[s].FindFirstDivergingEntity(peer.trees_[s]);
                }
                break;
            }
        }
        return static_cast<int32_t>(lo);
    }

    [[nodiscard]] const SubsysMerkleTree<kMaxEntities>& SubsysTree(SubsysId s) const noexcept {
        return trees_[static_cast<uint32_t>(s) & 7u];
    }

private:
    SubsysMerkleTree<kMaxEntities> trees_[8]{};
    DayMerkleSnapshot              ring_[kRingDays]{};
    uint32_t                       ring_count_ = 0u;
};

} // namespace ckit::oos
