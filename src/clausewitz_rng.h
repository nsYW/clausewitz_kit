#pragma once
#include "var_simd_avx2.h"
#include <cstdint>

namespace eng::cw {

__forceinline uint32_t Mt19937NextFast(int32_t* state, int32_t* idx_ptr, bool has_avx2) noexcept {
    const int32_t cur_idx = *idx_ptr;
    if (cur_idx != 0) {
        int32_t y = state[cur_idx];
        y ^= (y >> 11);
        y ^= static_cast<int32_t>((static_cast<uint32_t>(y) & 0xFF3A58ADu) << 7);
        y ^= static_cast<int32_t>((static_cast<uint32_t>(y) & 0xFFFFDF8Cu) << 15);
        y ^= (y >> 18);
        const int32_t next_idx = cur_idx + 1;
        *idx_ptr = (next_idx < 624) ? next_idx : 0;
        return static_cast<uint32_t>(y);
    }
    return has_avx2
        ? algo::bitset_simd::Mt19937NextClausewitzAvx2(state, idx_ptr)
        : algo::bitset_simd::Mt19937NextClausewitzScalar(state, idx_ptr);
}

}
