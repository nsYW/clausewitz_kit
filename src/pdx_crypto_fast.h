#pragma once
// -----------------------------------------------------------------------------
// clausewitz_kit: Fast Bit-Exact RFC-1321 MD5 Transform & 4x-ILP MurmurHash3-32
// Direct little-endian block loads, register-scheduled 64-round MD5 compression,
// and 4-way ILP unrolled MurmurHash3_x86_32.
// 100% bit-exact, header-only, zero dependencies, Win7-safe.
// -----------------------------------------------------------------------------

#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace ckit::crypto {

// -----------------------------------------------------------------------------
// RFC-1321 MD5 64-byte block compression (direct LE memcpy + register-scheduled
// 64 rounds; eliminates per-byte unpack overhead in legacy Clausewitz MD5).
// -----------------------------------------------------------------------------
inline void Md5TransformFast(uint32_t state[4], const uint8_t block[64]) noexcept {
    uint32_t x[16];
    std::memcpy(x, block, 64u);

    uint32_t a = state[0];
    uint32_t b = state[1];
    uint32_t c = state[2];
    uint32_t d = state[3];

    auto ff = [](uint32_t& a_, uint32_t b_, uint32_t c_, uint32_t d_, uint32_t x_, int s, uint32_t ac) noexcept {
        a_ += ((b_ & c_) | (~b_ & d_)) + x_ + ac;
        a_ = std::rotl(a_, s) + b_;
    };
    auto gg = [](uint32_t& a_, uint32_t b_, uint32_t c_, uint32_t d_, uint32_t x_, int s, uint32_t ac) noexcept {
        a_ += ((b_ & d_) | (c_ & ~d_)) + x_ + ac;
        a_ = std::rotl(a_, s) + b_;
    };
    auto hh = [](uint32_t& a_, uint32_t b_, uint32_t c_, uint32_t d_, uint32_t x_, int s, uint32_t ac) noexcept {
        a_ += (b_ ^ c_ ^ d_) + x_ + ac;
        a_ = std::rotl(a_, s) + b_;
    };
    auto ii = [](uint32_t& a_, uint32_t b_, uint32_t c_, uint32_t d_, uint32_t x_, int s, uint32_t ac) noexcept {
        a_ += (c_ ^ (b_ | ~d_)) + x_ + ac;
        a_ = std::rotl(a_, s) + b_;
    };

    // Round 1
    ff(a, b, c, d, x[ 0],  7, 0xd76aa478u); ff(d, a, b, c, x[ 1], 12, 0xe8c7b756u);
    ff(c, d, a, b, x[ 2], 17, 0x242070dbu); ff(b, c, d, a, x[ 3], 22, 0xc1bdceeeu);
    ff(a, b, c, d, x[ 4],  7, 0xf57c0fafu); ff(d, a, b, c, x[ 5], 12, 0x4787c62au);
    ff(c, d, a, b, x[ 6], 17, 0xa8304613u); ff(b, c, d, a, x[ 7], 22, 0xfd469501u);
    ff(a, b, c, d, x[ 8],  7, 0x698098d8u); ff(d, a, b, c, x[ 9], 12, 0x8b44f7afu);
    ff(c, d, a, b, x[10], 17, 0xffff5bb1u); ff(b, c, d, a, x[11], 22, 0x895cd7beu);
    ff(a, b, c, d, x[12],  7, 0x6b901122u); ff(d, a, b, c, x[13], 12, 0xfd987193u);
    ff(c, d, a, b, x[14], 17, 0xa679438eu); ff(b, c, d, a, x[15], 22, 0x49b40821u);

    // Round 2
    gg(a, b, c, d, x[ 1],  5, 0xf61e2562u); gg(d, a, b, c, x[ 6],  9, 0xc040b340u);
    gg(c, d, a, b, x[11], 14, 0x265e5a51u); gg(b, c, d, a, x[ 0], 20, 0xe9b6c7aau);
    gg(a, b, c, d, x[ 5],  5, 0xd62f105du); gg(d, a, b, c, x[10],  9, 0x02441453u);
    gg(c, d, a, b, x[15], 14, 0xd8a1e681u); gg(b, c, d, a, x[ 4], 20, 0xe7d3fbc8u);
    gg(a, b, c, d, x[ 9],  5, 0x21e1cde6u); gg(d, a, b, c, x[14],  9, 0xc33707d6u);
    gg(c, d, a, b, x[ 3], 14, 0xf4d50d87u); gg(b, c, d, a, x[ 8], 20, 0x455a14edu);
    gg(a, b, c, d, x[13],  5, 0xa9e3e905u); gg(d, a, b, c, x[ 2],  9, 0xfcefa3f8u);
    gg(c, d, a, b, x[ 7], 14, 0x676f02d9u); gg(b, c, d, a, x[12], 20, 0x8d2a4c8au);

    // Round 3
    hh(a, b, c, d, x[ 5],  4, 0xfffa3942u); hh(d, a, b, c, x[ 8], 11, 0x8771f681u);
    hh(c, d, a, b, x[11], 16, 0x6d9d6122u); hh(b, c, d, a, x[14], 23, 0xfde5380cu);
    hh(a, b, c, d, x[ 1],  4, 0xa4beea44u); hh(d, a, b, c, x[ 4], 11, 0x4bdecfa9u);
    hh(c, d, a, b, x[ 7], 16, 0xf6bb4b60u); hh(b, c, d, a, x[10], 23, 0xbebfbc70u);
    hh(a, b, c, d, x[13],  4, 0x289b7ec6u); hh(d, a, b, c, x[ 0], 11, 0xeaa127fau);
    hh(c, d, a, b, x[ 3], 16, 0xd4ef3085u); hh(b, c, d, a, x[ 6], 23, 0x04881d05u);
    hh(a, b, c, d, x[ 9],  4, 0xd9d4d039u); hh(d, a, b, c, x[12], 11, 0xe6db99e5u);
    hh(c, d, a, b, x[15], 16, 0x1fa27cf8u); hh(b, c, d, a, x[ 2], 23, 0xc4ac5665u);

    // Round 4
    ii(a, b, c, d, x[ 0],  6, 0xf4292244u); ii(d, a, b, c, x[ 7], 10, 0x432aff97u);
    ii(c, d, a, b, x[14], 15, 0xab9423a7u); ii(b, c, d, a, x[ 5], 21, 0xfc93a039u);
    ii(a, b, c, d, x[12],  6, 0x655b59c3u); ii(d, a, b, c, x[ 3], 10, 0x8f0ccc92u);
    ii(c, d, a, b, x[10], 15, 0xffeff47du); ii(b, c, d, a, x[ 1], 21, 0x85845dd1u);
    ii(a, b, c, d, x[ 8],  6, 0x6fa87e4fu); ii(d, a, b, c, x[15], 10, 0xfe2ce6e0u);
    ii(c, d, a, b, x[ 6], 15, 0xa3014314u); ii(b, c, d, a, x[13], 21, 0x4e0811a1u);
    ii(a, b, c, d, x[ 4],  6, 0xf7537e82u); ii(d, a, b, c, x[11], 10, 0xbd3af235u);
    ii(c, d, a, b, x[ 2], 15, 0x2ad7d2bbu); ii(b, c, d, a, x[ 9], 21, 0xeb86d391u);

    state[0] += a;
    state[1] += b;
    state[2] += c;
    state[3] += d;
}

// -----------------------------------------------------------------------------
// MurmurHash3_x86_32 finalizer (fmix32).
// -----------------------------------------------------------------------------
[[nodiscard]] inline constexpr uint32_t MurmurHash3_32_Fmix(uint32_t h) noexcept {
    h ^= h >> 16;
    h *= 0x85EBCA6Bu;
    h ^= h >> 13;
    h *= 0xC2B2AE35u;
    h ^= h >> 16;
    return h;
}

// -----------------------------------------------------------------------------
// Clausewitz incremental MurmurHash3_stream state update (4x ILP-unrolled k1
// pre-mix hides 6-cycle imul/rol latency off the serial h1 chain).
// Note: (rotl(h1 ^ k, 13) + 0xFADDAF14u) * 5u == rotl(h1 ^ k, 13) * 5u + 0xE6546B64u
//       modulo 2^32 (exact algebraic identity, saves one add in LEA/ADD scheduling).
// `carry` packs up to 3 buffered tail bytes in bits [31:8] and count (0..3) in [1:0].
// -----------------------------------------------------------------------------
inline void MurmurHash3_32_StreamUpdate(uint32_t* h1_ptr,
                                        uint32_t* carry_ptr,
                                        const uint8_t* data,
                                        size_t len) noexcept {
    if (!h1_ptr || !carry_ptr || !data || len == 0u) return;

    uint32_t h1    = *h1_ptr;
    uint32_t carry = *carry_ptr;
    uint32_t rem   = carry & 3u;

    auto mix_k1 = [&](uint32_t k) noexcept {
        k *= 0xCC9E2D51u;
        k = std::rotl(k, 15);
        k *= 0x1B873593u;
        h1 ^= k;
        h1 = std::rotl(h1, 13);
        h1 = (h1 + 0xFADDAF14u) * 5u;
    };

    const uint32_t need = (0u - rem) & 3u;
    if (need != 0u && static_cast<size_t>(need) <= len) {
        len -= static_cast<size_t>(need);
        for (uint32_t j = 0u; j < need; ++j) {
            carry = (static_cast<uint32_t>(*data++) << 24) | (carry >> 8);
            if (++rem == 4u) {
                mix_k1(carry);
                rem = 0u;
            }
        }
    }

    const size_t n4 = len & ~size_t(3u);
    const uint8_t* p = data;
    const uint8_t* const end = data + n4;

    // 4-way ILP unroll: overlap 4 independent k1 chains on superscalar ALU/MUL ports.
    while (p + 16 <= end) {
        uint32_t w0, w1, w2, w3;
        std::memcpy(&w0, p +  0, 4u);
        std::memcpy(&w1, p +  4, 4u);
        std::memcpy(&w2, p +  8, 4u);
        std::memcpy(&w3, p + 12, 4u);
        p += 16;

        const uint32_t k0 = std::rotl(w0 * 0xCC9E2D51u, 15) * 0x1B873593u;
        const uint32_t k1 = std::rotl(w1 * 0xCC9E2D51u, 15) * 0x1B873593u;
        const uint32_t k2 = std::rotl(w2 * 0xCC9E2D51u, 15) * 0x1B873593u;
        const uint32_t k3 = std::rotl(w3 * 0xCC9E2D51u, 15) * 0x1B873593u;

        h1 = (std::rotl(h1 ^ k0, 13) + 0xFADDAF14u) * 5u;
        h1 = (std::rotl(h1 ^ k1, 13) + 0xFADDAF14u) * 5u;
        h1 = (std::rotl(h1 ^ k2, 13) + 0xFADDAF14u) * 5u;
        h1 = (std::rotl(h1 ^ k3, 13) + 0xFADDAF14u) * 5u;
    }
    while (p < end) {
        uint32_t w;
        std::memcpy(&w, p, 4u);
        p += 4;
        mix_k1(w);
    }

    size_t tail = len - n4;
    while (tail > 0u) {
        carry = (static_cast<uint32_t>(*p++) << 24) | (carry >> 8);
        --tail;
        if (++rem == 4u) {
            mix_k1(carry);
            rem = 0u;
        }
    }

    *h1_ptr    = h1;
    *carry_ptr = (carry & 0xFFFFFF00u) | rem;
}

// -----------------------------------------------------------------------------
// One-shot 4x-ILP MurmurHash3_x86_32 (100% bit-exact with reference MurmurHash3_x86_32).
// -----------------------------------------------------------------------------
[[nodiscard]] inline uint32_t MurmurHash3_32_Stream(const uint8_t* data,
                                                    size_t len,
                                                    uint32_t seed = 0u) noexcept {
    constexpr uint32_t c1 = 0xCC9E2D51u;
    constexpr uint32_t c2 = 0x1B873593u;
    uint32_t h1 = seed;

    if (data && len > 0u) {
        const size_t n4 = len & ~size_t(3u);
        const uint8_t* p = data;
        const uint8_t* const end = data + n4;

        // 4-way ILP unroll: overlap 4 independent k1 multiply-rotate-multiply chains.
        while (p + 16 <= end) {
            uint32_t w0, w1, w2, w3;
            std::memcpy(&w0, p +  0, 4u);
            std::memcpy(&w1, p +  4, 4u);
            std::memcpy(&w2, p +  8, 4u);
            std::memcpy(&w3, p + 12, 4u);
            p += 16;

            const uint32_t k0 = std::rotl(w0 * c1, 15) * c2;
            const uint32_t k1 = std::rotl(w1 * c1, 15) * c2;
            const uint32_t k2 = std::rotl(w2 * c1, 15) * c2;
            const uint32_t k3 = std::rotl(w3 * c1, 15) * c2;

            h1 = (std::rotl(h1 ^ k0, 13) + 0xFADDAF14u) * 5u;
            h1 = (std::rotl(h1 ^ k1, 13) + 0xFADDAF14u) * 5u;
            h1 = (std::rotl(h1 ^ k2, 13) + 0xFADDAF14u) * 5u;
            h1 = (std::rotl(h1 ^ k3, 13) + 0xFADDAF14u) * 5u;
        }
        while (p < end) {
            uint32_t w;
            std::memcpy(&w, p, 4u);
            p += 4;
            const uint32_t k = std::rotl(w * c1, 15) * c2;
            h1 = (std::rotl(h1 ^ k, 13) + 0xFADDAF14u) * 5u;
        }

        uint32_t tail_k = 0u;
        switch (len & 3u) {
        case 3u: tail_k ^= static_cast<uint32_t>(p[2]) << 16; [[fallthrough]];
        case 2u: tail_k ^= static_cast<uint32_t>(p[1]) << 8;  [[fallthrough]];
        case 1u: tail_k ^= static_cast<uint32_t>(p[0]);
                 tail_k = std::rotl(tail_k * c1, 15) * c2;
                 h1 ^= tail_k;
                 break;
        default: break;
        }
    }

    h1 ^= static_cast<uint32_t>(len);
    return MurmurHash3_32_Fmix(h1);
}

} // namespace ckit::crypto
