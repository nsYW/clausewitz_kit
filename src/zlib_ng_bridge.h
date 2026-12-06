#pragma once
// -----------------------------------------------------------------------------
// clausewitz_kit: ABI-Safe Legacy zlib 1.2.x -> SIMD zlib-ng v2.2.x Drop-In Bridge
// Intercepts legacy scalar zlib 1.2.8 calls in Paradox Clausewitz binaries and
// routes them through AVX2/AVX-512/VPCLMULQDQ zlib-ng while maintaining 100%
// RFC-1950/1951/1952 bit-compatibility and magic-tagged passthrough safety.
// -----------------------------------------------------------------------------

#include <cstddef>
#include <cstdint>

namespace ckit::zng {

// Exact Win64 LLP64 ABI layout of zlib 1.2.8 z_stream (sizeof == 0x58).
struct LegacyZStream {
    const uint8_t* next_in;    // +0x00
    uint32_t       avail_in;   // +0x08
    uint32_t       total_in;   // +0x0C (unsigned long on Win64 = 32-bit)
    uint8_t*       next_out;   // +0x10
    uint32_t       avail_out;  // +0x18
    uint32_t       total_out;  // +0x1C (unsigned long on Win64 = 32-bit)
    const char*    msg;        // +0x20
    void*          state;      // +0x28 (opaque internal_state*)
    void*          zalloc;     // +0x30
    void*          zfree;      // +0x38
    void*          opaque;     // +0x40
    int32_t        data_type;  // +0x48
    uint32_t       adler;      // +0x4C (unsigned long on Win64 = 32-bit)
    uint32_t       reserved;   // +0x50
    uint32_t       pad_;       // +0x54
};
static_assert(sizeof(LegacyZStream) == 0x58, "LegacyZStream must match Win64 zlib 1.2.8 (0x58 B)");
static_assert(offsetof(LegacyZStream, state) == 0x28, "LegacyZStream::state must be at +0x28");

struct ZlibTargetAddresses {
    uintptr_t deflate_init2 = 0;
    uintptr_t deflate       = 0;
    uintptr_t deflate_end   = 0;
    uintptr_t deflate_reset = 0;
    uintptr_t inflate_init2 = 0;
    uintptr_t inflate_init  = 0;
    uintptr_t inflate       = 0;
    uintptr_t inflate_end   = 0;
    uintptr_t inflate_reset = 0;
    uintptr_t crc32         = 0;
    uintptr_t adler32       = 0;
};

struct ZlibBridgeConfig {
    bool    enable_deflate = true;
    bool    enable_inflate = true;
    bool    enable_crc32   = true;
    bool    enable_adler32 = true;
    // Optional level cap for deflate (0 = honor caller level verbatim; e.g. 3 or 4 caps slow level 6/9).
    int32_t deflate_level_cap = 0;
    // Safety guard: when true, refuse to hook the inflate group unless `addrs.inflate_reset`
    // is ALSO provided and successfully hooked. Multi-chunk decoders (e.g. libpng reading
    // multi-IDAT PNGs) call inflateReset() between chunks; hooking inflateInit_/inflateInit2_
    // without inflateReset() lets legacy inflateReset() dereference ZngBridgeState* as a
    // legacy zlib 1.2.x internal_state* and crash. Default false for backwards compatibility.
    bool    require_inflate_reset = false;
};

struct ZlibBridgeStats {
    uint32_t hooks_installed   = 0;
    uint64_t deflate_inits     = 0;
    uint64_t inflate_inits     = 0;
    bool     deflate_active    = false;
    bool     inflate_active    = false;
    bool     crc32_active      = false;
    bool     adler32_active    = false;
};

// Installs detour hooks on the resolved legacy zlib 1.2.x entry points.
// Requires full deflate group (init2+deflate+end) to enable deflate, and inflate group
// (init2+inflate+end) to enable inflate, so state lifetimes are always matched.
uint32_t InstallZlibNgBridgeHooks(const ZlibTargetAddresses& addrs,
                                  const ZlibBridgeConfig& cfg = ZlibBridgeConfig{});

ZlibBridgeStats GetZlibBridgeStats() noexcept;

// Direct bridge entrypoints (also exposed for offline unit testing).
int      BridgeDeflateInit2(LegacyZStream* strm, int level, int method, int windowBits,
                            int memLevel, int strategy, const char* version, int stream_size);
int      BridgeDeflate(LegacyZStream* strm, int flush);
int      BridgeDeflateEnd(LegacyZStream* strm);
int      BridgeDeflateReset(LegacyZStream* strm);
int      BridgeInflateInit2(LegacyZStream* strm, int windowBits, const char* version, int stream_size);
int      BridgeInflateInit(LegacyZStream* strm, const char* version, int stream_size);
int      BridgeInflate(LegacyZStream* strm, int flush);
int      BridgeInflateEnd(LegacyZStream* strm);
int      BridgeInflateReset(LegacyZStream* strm);
uint32_t BridgeCrc32(uint32_t crc, const uint8_t* buf, uint32_t len) noexcept;
uint32_t BridgeAdler32(uint32_t adler, const uint8_t* buf, uint32_t len) noexcept;

} // namespace ckit::zng
