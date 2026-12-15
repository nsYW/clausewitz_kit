#include "merkle_oos_hasher.h"

#include <atomic>
#include <immintrin.h>

#if defined(_MSC_VER)
#include <intrin.h>
#endif

namespace ckit::oos {

namespace {

constexpr uint32_t kCrc32cPoly = 0x82F63B78u;

struct Crc32cTables {
    uint32_t t[8][256]{};

    Crc32cTables() noexcept {
        for (uint32_t i = 0u; i < 256u; ++i) {
            uint32_t c = i;
            for (int k = 0; k < 8; ++k) {
                c = (c & 1u) ? ((c >> 1u) ^ kCrc32cPoly) : (c >> 1u);
            }
            t[0][i] = c;
        }
        for (uint32_t i = 0u; i < 256u; ++i) {
            uint32_t c = t[0][i];
            for (int k = 1; k < 8; ++k) {
                c = t[0][c & 0xFFu] ^ (c >> 8u);
                t[k][i] = c;
            }
        }
    }
};

const Crc32cTables& GetSoftTables() noexcept {
    static const Crc32cTables s_tbl{};
    return s_tbl;
}

// Compute GF(2) CRC32C shift operator x^(nbits) mod P(x) in bit-reflected representation.
// Used to combine 3 parallel CRC32C lanes with PCLMULQDQ bit-identically to serial CRC32C.
uint32_t Crc32cShiftZeroBits(uint32_t crc, size_t nbits) noexcept {
    const auto& tbl = GetSoftTables().t;
    const size_t nbytes = nbits >> 3u;
    const size_t rem    = nbits & 7u;
    for (size_t i = 0u; i < nbytes; ++i) {
        crc = tbl[0][crc & 0xFFu] ^ (crc >> 8u);
    }
    for (size_t i = 0u; i < rem; ++i) {
        crc = (crc & 1u) ? ((crc >> 1u) ^ kCrc32cPoly) : (crc >> 1u);
    }
    return crc;
}

// Multiply a 32-bit CRC state by the precomputed GF(2) constant for advancing `L` zero bytes:
//   CRC(A || B || C) == CRC(A * x^(16K)) ^ CRC(B * x^(8K)) ^ CRC(C).
// In bit-reflected CRC32C, `clmul(c, k)` occupies bits 0..62 (representing x * C(x) * K(x) in a
// 64-bit word), so `_mm_crc32_u64(0, clmul(c, k))` computes C(x) * K(x) * x^33 mod P(x).
// Setting K(x) = x^(8*L - 33) mod P(x) yields exact C(x) * x^(8*L) mod P(x) for any L >= 5.
struct FoldConstants {
    static constexpr size_t kLaneBytes = 256u; // 3 * 256 = 768 B per 3-way parallel block
    uint64_t k_1lane = 0ULL; // shift by 1 * 256 bytes
    uint64_t k_2lane = 0ULL; // shift by 2 * 256 bytes

    FoldConstants() noexcept {
        k_1lane = static_cast<uint64_t>(Crc32cShiftZeroBits(0x80000000u, 8u * kLaneBytes - 33u));
        k_2lane = static_cast<uint64_t>(Crc32cShiftZeroBits(0x80000000u, 16u * kLaneBytes - 33u));
    }
};

const FoldConstants& GetFoldConstants() noexcept {
    static const FoldConstants s_k{};
    return s_k;
}

std::atomic<int> g_hw_caps{-1}; // -1=unprobed, 0=none, 1=sse42, 2=sse42+pclmul

int ProbeHwCaps() noexcept {
    int cached = g_hw_caps.load(std::memory_order_acquire);
    if (cached >= 0) return cached;
    int caps = 0;
#if defined(_MSC_VER) && defined(_M_X64)
    int regs[4]{};
    __cpuid(regs, 1);
    const bool has_sse42  = (static_cast<uint32_t>(regs[2]) & (1u << 20)) != 0u;
    const bool has_pclmul = (static_cast<uint32_t>(regs[2]) & (1u << 1)) != 0u;
    if (has_sse42) caps = has_pclmul ? 2 : 1;
#endif
    g_hw_caps.store(caps, std::memory_order_release);
    return caps;
}

} // namespace

bool HasHardwareCrc32cPclmul() noexcept {
    return ProbeHwCaps() >= 2;
}

uint32_t Crc32cSoftSlice8(uint32_t init_crc, const void* data, size_t len) noexcept {
    const auto* p = static_cast<const uint8_t*>(data);
    if (!p || len == 0u) return init_crc;
    const auto& tbl = GetSoftTables().t;
    uint32_t crc = init_crc;

    while (len >= 8u) {
        uint32_t lo = 0u, hi = 0u;
        std::memcpy(&lo, p, 4u);
        std::memcpy(&hi, p + 4u, 4u);
        crc ^= lo;
        crc = tbl[7][crc & 0xFFu] ^
              tbl[6][(crc >> 8u) & 0xFFu] ^
              tbl[5][(crc >> 16u) & 0xFFu] ^
              tbl[4][(crc >> 24u) & 0xFFu] ^
              tbl[3][hi & 0xFFu] ^
              tbl[2][(hi >> 8u) & 0xFFu] ^
              tbl[1][(hi >> 16u) & 0xFFu] ^
              tbl[0][(hi >> 24u) & 0xFFu];
        p += 8u;
        len -= 8u;
    }
    while (len > 0u) {
        crc = tbl[0][(crc ^ *p++) & 0xFFu] ^ (crc >> 8u);
        --len;
    }
    return crc;
}

uint32_t Crc32cHardware(uint32_t init_crc, const void* data, size_t len) noexcept {
#if defined(_MSC_VER) && defined(_M_X64)
    const int caps = ProbeHwCaps();
    if (caps <= 0) return Crc32cSoftSlice8(init_crc, data, len);

    const auto* p = static_cast<const uint8_t*>(data);
    if (!p || len == 0u) return init_crc;

    uint64_t crc = static_cast<uint64_t>(init_crc);

    // 3-way parallel hardware CRC32C + PCLMULQDQ folding for large blocks (e.g. MT19937[624] = 2496 B).
    // Exploits all 3 cycles of _mm_crc32_u64 latency -> 24 B/cycle throughput, 100% bit-exact with serial!
    if (caps >= 2 && len >= 3u * FoldConstants::kLaneBytes) {
        const auto& fk = GetFoldConstants();
        constexpr size_t kStride = FoldConstants::kLaneBytes;
        const __m128i k1_vec = _mm_cvtsi64_si128(static_cast<long long>(fk.k_1lane));
        const __m128i k2_vec = _mm_cvtsi64_si128(static_cast<long long>(fk.k_2lane));

        while (len >= 3u * kStride) {
            uint64_t c0 = crc;
            uint64_t c1 = 0ULL;
            uint64_t c2 = 0ULL;
            const uint8_t* p0 = p;
            const uint8_t* p1 = p + kStride;
            const uint8_t* p2 = p + 2u * kStride;
            for (size_t off = 0u; off < kStride; off += 8u) {
                uint64_t w0 = 0ULL, w1 = 0ULL, w2 = 0ULL;
                std::memcpy(&w0, p0 + off, 8u);
                std::memcpy(&w1, p1 + off, 8u);
                std::memcpy(&w2, p2 + off, 8u);
                c0 = _mm_crc32_u64(c0, w0);
                c1 = _mm_crc32_u64(c1, w1);
                c2 = _mm_crc32_u64(c2, w2);
            }
            // Fold c0 by 2*kStride zero bytes and c1 by 1*kStride zero bytes using PCLMULQDQ
            const __m128i prod0 = _mm_clmulepi64_si128(_mm_cvtsi64_si128(static_cast<long long>(c0)), k2_vec, 0x00);
            const __m128i prod1 = _mm_clmulepi64_si128(_mm_cvtsi64_si128(static_cast<long long>(c1)), k1_vec, 0x00);
            const uint64_t f0 = _mm_crc32_u64(0ULL, static_cast<uint64_t>(_mm_cvtsi128_si64(prod0)));
            const uint64_t f1 = _mm_crc32_u64(0ULL, static_cast<uint64_t>(_mm_cvtsi128_si64(prod1)));
            crc = (f0 ^ f1 ^ c2) & 0xFFFFFFFFULL;
            p   += 3u * kStride;
            len -= 3u * kStride;
        }
    }

    while (len >= 8u) {
        uint64_t w = 0ULL;
        std::memcpy(&w, p, 8u);
        crc = _mm_crc32_u64(crc, w);
        p += 8u;
        len -= 8u;
    }
    if (len >= 4u) {
        uint32_t w = 0u;
        std::memcpy(&w, p, 4u);
        crc = static_cast<uint64_t>(_mm_crc32_u32(static_cast<uint32_t>(crc), w));
        p += 4u;
        len -= 4u;
    }
    while (len > 0u) {
        crc = static_cast<uint64_t>(_mm_crc32_u8(static_cast<uint32_t>(crc), *p++));
        --len;
    }
    return static_cast<uint32_t>(crc);
#else
    return Crc32cSoftSlice8(init_crc, data, len);
#endif
}

uint32_t Crc32cAuto(uint32_t init_crc, const void* data, size_t len) noexcept {
    return (ProbeHwCaps() > 0) ? Crc32cHardware(init_crc, data, len) : Crc32cSoftSlice8(init_crc, data, len);
}

Hash128 HashCanonicalView128(uint32_t entity_id, const void* canonical_bytes, size_t len) noexcept {
    const uint32_t seed_a = static_cast<uint32_t>(0x9E3779B9u ^ (entity_id * 0x85EBCA6Bu));
    const uint32_t seed_b = static_cast<uint32_t>(0x517CC1B7u ^ (entity_id * 0xC2B2AE35u));

    const uint32_t crc_a = Crc32cAuto(seed_a, canonical_bytes, len);

    // Channel B: break GF(2) linearity by hashing rotated 64-bit words + length salt.
    uint64_t acc_b = static_cast<uint64_t>(seed_b) | (static_cast<uint64_t>(len) << 32u);
    const auto* p = static_cast<const uint8_t*>(canonical_bytes);
    size_t rem = len;
    while (p && rem >= 8u) {
        uint64_t w = 0ULL;
        std::memcpy(&w, p, 8u);
        acc_b = Mix64(acc_b ^ Rotl64(w, 17u));
        p += 8u;
        rem -= 8u;
    }
    if (p && rem > 0u) {
        uint64_t tail = 0ULL;
        std::memcpy(&tail, p, rem);
        acc_b = Mix64(acc_b ^ Rotl64(tail, 17u));
    }
    const uint32_t crc_b = Crc32cAuto(seed_b ^ crc_a, &acc_b, sizeof(acc_b));

    const uint64_t lo = Mix64((static_cast<uint64_t>(crc_a) << 32u) | static_cast<uint64_t>(crc_b));
    const uint64_t hi = Mix64(acc_b ^ (static_cast<uint64_t>(crc_b) << 32u) ^ static_cast<uint64_t>(entity_id));
    return Hash128{ lo, hi };
}

} // namespace ckit::oos
