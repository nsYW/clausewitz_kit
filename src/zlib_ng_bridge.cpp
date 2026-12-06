#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include "zlib_ng_bridge.h"
#include "hook_util.h"
#include "x64_len_dec.h"
#include "zlib-ng.h"

#include <atomic>
#include <cstdint>
#include <cstring>
#include <new>

namespace ckit::zng {

namespace {

constexpr uint64_t kBridgeMagic1 = 0x5A4E474252494447ULL; // "ZNGBRIDG"
constexpr uint64_t kBridgeMagic2 = 0xA5B1B8BDADB6BB88ULL; // ~kBridgeMagic1 ^ 0xFF

struct ZngBridgeState {
    uint64_t   magic1     = kBridgeMagic1;
    uint64_t   magic2     = kBridgeMagic2;
    uint8_t    is_deflate = 0;
    uint8_t    pad_[7]{};
    zng_stream zng{};
};

inline ZngBridgeState* TryExtractBridgeState(const LegacyZStream* strm, uint8_t expect_deflate) noexcept {
    if (!strm || !strm->state) return nullptr;
    const uintptr_t p = reinterpret_cast<uintptr_t>(strm->state);
    if (p < 0x10000ULL || (p & 7u) != 0u) return nullptr;
    auto* st = reinterpret_cast<ZngBridgeState*>(strm->state);
    if (st->magic1 != kBridgeMagic1 || st->magic2 != kBridgeMagic2 || st->is_deflate != expect_deflate) {
        return nullptr;
    }
    return st;
}

inline void SyncIn(const LegacyZStream* legacy, zng_stream& zng) noexcept {
    zng.next_in   = legacy->next_in;
    zng.avail_in  = legacy->avail_in;
    zng.next_out  = legacy->next_out;
    zng.avail_out = legacy->avail_out;
}

inline void SyncOut(LegacyZStream* legacy, const zng_stream& zng) noexcept {
    legacy->next_in   = zng.next_in;
    legacy->avail_in  = zng.avail_in;
    legacy->total_in  = static_cast<uint32_t>(zng.total_in);
    legacy->next_out  = zng.next_out;
    legacy->avail_out = zng.avail_out;
    legacy->total_out = static_cast<uint32_t>(zng.total_out);
    legacy->msg       = zng.msg;
    legacy->data_type = zng.data_type;
    legacy->adler     = zng.adler;
}

using FnDeflateInit2 = int(__cdecl*)(LegacyZStream*, int, int, int, int, int, const char*, int);
using FnDeflate      = int(__cdecl*)(LegacyZStream*, int);
using FnDeflateEnd   = int(__cdecl*)(LegacyZStream*);
using FnDeflateReset = int(__cdecl*)(LegacyZStream*);
using FnInflateInit2 = int(__cdecl*)(LegacyZStream*, int, const char*, int);
using FnInflateInit  = int(__cdecl*)(LegacyZStream*, const char*, int);
using FnInflate      = int(__cdecl*)(LegacyZStream*, int);
using FnInflateEnd   = int(__cdecl*)(LegacyZStream*);
using FnInflateReset = int(__cdecl*)(LegacyZStream*);
using FnCrc32        = uint32_t(__cdecl*)(uint32_t, const uint8_t*, uint32_t);
using FnAdler32      = uint32_t(__cdecl*)(uint32_t, const uint8_t*, uint32_t);

FnDeflateInit2 g_orig_deflate_init2 = nullptr;
FnDeflate      g_orig_deflate       = nullptr;
FnDeflateEnd   g_orig_deflate_end   = nullptr;
FnDeflateReset g_orig_deflate_reset = nullptr;
FnInflateInit2 g_orig_inflate_init2 = nullptr;
FnInflateInit  g_orig_inflate_init  = nullptr;
FnInflate      g_orig_inflate       = nullptr;
FnInflateEnd   g_orig_inflate_end   = nullptr;
FnInflateReset g_orig_inflate_reset = nullptr;
FnCrc32        g_orig_crc32         = nullptr;
FnAdler32      g_orig_adler32       = nullptr;

ZlibBridgeConfig g_cfg{};
uint32_t g_hooks_installed = 0;
bool g_deflate_active = false;
bool g_inflate_active = false;
bool g_crc32_active   = false;
bool g_adler32_active = false;

std::atomic<uint64_t> g_deflate_inits{0};
std::atomic<uint64_t> g_inflate_inits{0};

} // namespace

int BridgeDeflateInit2(LegacyZStream* strm, int level, int method, int windowBits,
                       int memLevel, int strategy, const char* version, int stream_size) {
    if (!version || version[0] != '1' || stream_size != static_cast<int>(sizeof(LegacyZStream))) {
        return Z_VERSION_ERROR;
    }
    if (!strm) return Z_STREAM_ERROR;

    if (g_cfg.deflate_level_cap > 0 && level > g_cfg.deflate_level_cap) {
        level = g_cfg.deflate_level_cap;
    }

    auto* st = new (std::nothrow) ZngBridgeState();
    if (!st) return Z_MEM_ERROR;
    st->is_deflate = 1u;

    const int rc = zng_deflateInit2(&st->zng, level, method, windowBits, memLevel, strategy);
    if (rc != Z_OK) {
        st->magic1 = 0ULL;
        st->magic2 = 0ULL;
        delete st;
        strm->state = nullptr;
        return rc;
    }

    strm->state     = st;
    strm->msg       = st->zng.msg;
    strm->total_in  = 0u;
    strm->total_out = 0u;
    strm->data_type = st->zng.data_type;
    strm->adler     = st->zng.adler;
    g_deflate_inits.fetch_add(1u, std::memory_order_relaxed);
    return Z_OK;
}

int BridgeDeflate(LegacyZStream* strm, int flush) {
    ZngBridgeState* st = TryExtractBridgeState(strm, 1u);
    if (!st) {
        return g_orig_deflate ? g_orig_deflate(strm, flush) : Z_STREAM_ERROR;
    }
    SyncIn(strm, st->zng);
    const int rc = zng_deflate(&st->zng, flush);
    SyncOut(strm, st->zng);
    return rc;
}

int BridgeDeflateEnd(LegacyZStream* strm) {
    ZngBridgeState* st = TryExtractBridgeState(strm, 1u);
    if (!st) {
        return g_orig_deflate_end ? g_orig_deflate_end(strm) : Z_STREAM_ERROR;
    }
    const int rc = zng_deflateEnd(&st->zng);
    strm->msg   = st->zng.msg;
    strm->state = nullptr;
    st->magic1  = 0ULL;
    st->magic2  = 0ULL;
    delete st;
    return rc;
}

int BridgeDeflateReset(LegacyZStream* strm) {
    ZngBridgeState* st = TryExtractBridgeState(strm, 1u);
    if (!st) {
        return g_orig_deflate_reset ? g_orig_deflate_reset(strm) : Z_STREAM_ERROR;
    }
    SyncIn(strm, st->zng);
    const int rc = zng_deflateReset(&st->zng);
    SyncOut(strm, st->zng);
    return rc;
}

int BridgeInflateInit2(LegacyZStream* strm, int windowBits, const char* version, int stream_size) {
    if (!version || version[0] != '1' || stream_size != static_cast<int>(sizeof(LegacyZStream))) {
        return Z_VERSION_ERROR;
    }
    if (!strm) return Z_STREAM_ERROR;

    auto* st = new (std::nothrow) ZngBridgeState();
    if (!st) return Z_MEM_ERROR;
    st->is_deflate = 0u;

    const int rc = zng_inflateInit2(&st->zng, windowBits);
    if (rc != Z_OK) {
        st->magic1 = 0ULL;
        st->magic2 = 0ULL;
        delete st;
        strm->state = nullptr;
        return rc;
    }

    strm->state     = st;
    strm->msg       = st->zng.msg;
    strm->total_in  = 0u;
    strm->total_out = 0u;
    strm->data_type = st->zng.data_type;
    strm->adler     = st->zng.adler;
    g_inflate_inits.fetch_add(1u, std::memory_order_relaxed);
    return Z_OK;
}

int BridgeInflateInit(LegacyZStream* strm, const char* version, int stream_size) {
    return BridgeInflateInit2(strm, 15, version, stream_size);
}

int BridgeInflate(LegacyZStream* strm, int flush) {
    ZngBridgeState* st = TryExtractBridgeState(strm, 0u);
    if (!st) {
        return g_orig_inflate ? g_orig_inflate(strm, flush) : Z_STREAM_ERROR;
    }
    SyncIn(strm, st->zng);
    const int rc = zng_inflate(&st->zng, flush);
    SyncOut(strm, st->zng);
    return rc;
}

int BridgeInflateEnd(LegacyZStream* strm) {
    ZngBridgeState* st = TryExtractBridgeState(strm, 0u);
    if (!st) {
        return g_orig_inflate_end ? g_orig_inflate_end(strm) : Z_STREAM_ERROR;
    }
    const int rc = zng_inflateEnd(&st->zng);
    strm->msg   = st->zng.msg;
    strm->state = nullptr;
    st->magic1  = 0ULL;
    st->magic2  = 0ULL;
    delete st;
    return rc;
}

int BridgeInflateReset(LegacyZStream* strm) {
    ZngBridgeState* st = TryExtractBridgeState(strm, 0u);
    if (!st) {
        return g_orig_inflate_reset ? g_orig_inflate_reset(strm) : Z_STREAM_ERROR;
    }
    SyncIn(strm, st->zng);
    const int rc = zng_inflateReset(&st->zng);
    SyncOut(strm, st->zng);
    return rc;
}

uint32_t BridgeCrc32(uint32_t crc, const uint8_t* buf, uint32_t len) noexcept {
    return zng_crc32(crc, buf, len);
}

uint32_t BridgeAdler32(uint32_t adler, const uint8_t* buf, uint32_t len) noexcept {
    return zng_adler32(adler, buf, len);
}

uint32_t InstallZlibNgBridgeHooks(const ZlibTargetAddresses& addrs, const ZlibBridgeConfig& cfg) {
    g_cfg = cfg;
    uint32_t count = 0u;

    auto hook_one = [&](const char* name, uintptr_t target, void* detour, void** orig_out) -> bool {
        if (!target) return false;
        const size_t near_len = sig_x64::AutoComputeNearLen(reinterpret_cast<const uint8_t*>(target), 24, 5);
        const size_t abs_len  = sig_x64::AutoComputeNearLen(reinterpret_cast<const uint8_t*>(target), 24, 14);
        if (near_len < 5u) return false;
        void* orig = nullptr;
        if (!perf_hook::InstallInlineAuto(name, target, near_len, abs_len ? abs_len : 14u, detour, &orig)) {
            return false;
        }
        *orig_out = orig;
        ++count;
        return true;
    };

    // Deflate group: install deflate/end/reset BEFORE deflateInit2 so any newly created
    // ZngBridgeState is guaranteed to be handled by BridgeDeflate & BridgeDeflateEnd!
    if (cfg.enable_deflate && addrs.deflate_init2 && addrs.deflate && addrs.deflate_end) {
        const bool ok_def   = hook_one("zlib!deflate",      addrs.deflate,       reinterpret_cast<void*>(&BridgeDeflate),      reinterpret_cast<void**>(&g_orig_deflate));
        const bool ok_end   = hook_one("zlib!deflateEnd",   addrs.deflate_end,   reinterpret_cast<void*>(&BridgeDeflateEnd),   reinterpret_cast<void**>(&g_orig_deflate_end));
        if (addrs.deflate_reset) {
            (void)hook_one("zlib!deflateReset", addrs.deflate_reset, reinterpret_cast<void*>(&BridgeDeflateReset), reinterpret_cast<void**>(&g_orig_deflate_reset));
        }
        if (ok_def && ok_end) {
            if (hook_one("zlib!deflateInit2_", addrs.deflate_init2, reinterpret_cast<void*>(&BridgeDeflateInit2), reinterpret_cast<void**>(&g_orig_deflate_init2))) {
                g_deflate_active = true;
            }
        }
    }

    // Inflate group: install inflate/end/reset BEFORE inflateInit2_/inflateInit_!
    // SAFETY WARNING: Multi-chunk decoders (such as libpng decoding multi-IDAT PNGs) call
    // inflateReset() between chunks. If inflateInit_/inflateInit2_ is hooked WITHOUT
    // inflateReset(), legacy inflateReset() will interpret our ZngBridgeState* as a legacy
    // zlib 1.2.x internal_state* and crash! Set `cfg.require_inflate_reset = true` to
    // hard-block enabling inflate unless `addrs.inflate_reset` is present and hooked.
    const bool has_any_inflate_init = (addrs.inflate_init2 != 0u) || (addrs.inflate_init != 0u);
    const bool inflate_reset_allowed = (!cfg.require_inflate_reset) || (addrs.inflate_reset != 0u);
    if (cfg.enable_inflate && has_any_inflate_init && addrs.inflate && addrs.inflate_end && inflate_reset_allowed) {
        const bool ok_inf = hook_one("zlib!inflate",    addrs.inflate,     reinterpret_cast<void*>(&BridgeInflate),    reinterpret_cast<void**>(&g_orig_inflate));
        const bool ok_end = hook_one("zlib!inflateEnd", addrs.inflate_end, reinterpret_cast<void*>(&BridgeInflateEnd), reinterpret_cast<void**>(&g_orig_inflate_end));
        bool ok_reset = !cfg.require_inflate_reset;
        if (addrs.inflate_reset) {
            ok_reset = hook_one("zlib!inflateReset", addrs.inflate_reset, reinterpret_cast<void*>(&BridgeInflateReset), reinterpret_cast<void**>(&g_orig_inflate_reset));
        }
        if (ok_inf && ok_end && (!cfg.require_inflate_reset || ok_reset)) {
            bool any_init_ok = false;
            if (addrs.inflate_init2) {
                if (hook_one("zlib!inflateInit2_", addrs.inflate_init2, reinterpret_cast<void*>(&BridgeInflateInit2), reinterpret_cast<void**>(&g_orig_inflate_init2))) {
                    any_init_ok = true;
                }
            }
            if (addrs.inflate_init) {
                if (hook_one("zlib!inflateInit_", addrs.inflate_init, reinterpret_cast<void*>(&BridgeInflateInit), reinterpret_cast<void**>(&g_orig_inflate_init))) {
                    any_init_ok = true;
                }
            }
            if (any_init_ok) {
                g_inflate_active = true;
            }
        }
    }

    auto hook_pure_replace = [&](const char* name, uintptr_t target, void* detour) -> bool {
        if (!target) return false;
        // Try standard trampoline hook first if prologue is RIP-free.
        const size_t near_len = sig_x64::AutoComputeNearLen(reinterpret_cast<const uint8_t*>(target), 24, 5);
        if (near_len >= 5u) {
            const size_t abs_len = sig_x64::AutoComputeNearLen(reinterpret_cast<const uint8_t*>(target), 24, 14);
            void* dummy_orig = nullptr;
            if (perf_hook::InstallInlineAuto(name, target, near_len, abs_len ? abs_len : 14u, detour, &dummy_orig)) {
                ++count;
                return true;
            }
        }
        // Pure-replacement fallback (never calls original, e.g. crc32_little with RIP-rel LEA in prologue):
        // decode instruction boundary >= 5B ignoring RIP-rel, emit 14B near relay stub, patch 5B near jmp!
        const auto* code = reinterpret_cast<const uint8_t*>(target);
        size_t patch_len = 0u;
        while (patch_len < 5u && patch_len < 24u) {
            const sig_x64::InsnInfo ins = sig_x64::DecodeInsn(code + patch_len, 24u - patch_len);
            if (ins.len == 0u || ins.is_branch_or_call) return false;
            patch_len += ins.len;
        }
        if (patch_len < 5u || patch_len > 24u) return false;
        bool is_near = false;
        void* stub = perf_hook::AllocNearStubForAnchor(target, 16u, &is_near);
        if (!stub || !is_near) {
            perf_hook::SealNearPool();
            return false;
        }
        auto* s = reinterpret_cast<uint8_t*>(stub);
        s[0] = 0xFFu; s[1] = 0x25u; s[2] = 0u; s[3] = 0u; s[4] = 0u; s[5] = 0u;
        const uint64_t dst = reinterpret_cast<uint64_t>(detour);
        std::memcpy(s + 6, &dst, 8u);
        if (!perf_hook::InstallRawNear5Jump(name, target, code, patch_len, stub)) {
            perf_hook::SealNearPool();
            return false;
        }
        ++count;
        return true;
    };

    if (cfg.enable_crc32 && addrs.crc32) {
        if (hook_pure_replace("zlib!crc32", addrs.crc32, reinterpret_cast<void*>(&BridgeCrc32))) {
            g_crc32_active = true;
        }
    }

    if (cfg.enable_adler32 && addrs.adler32) {
        if (hook_pure_replace("zlib!adler32", addrs.adler32, reinterpret_cast<void*>(&BridgeAdler32))) {
            g_adler32_active = true;
        }
    }

    g_hooks_installed = count;
    return count;
}

ZlibBridgeStats GetZlibBridgeStats() noexcept {
    ZlibBridgeStats s{};
    s.hooks_installed = g_hooks_installed;
    s.deflate_inits   = g_deflate_inits.load(std::memory_order_relaxed);
    s.inflate_inits   = g_inflate_inits.load(std::memory_order_relaxed);
    s.deflate_active  = g_deflate_active;
    s.inflate_active  = g_inflate_active;
    s.crc32_active    = g_crc32_active;
    s.adler32_active  = g_adler32_active;
    return s;
}

} // namespace ckit::zng
