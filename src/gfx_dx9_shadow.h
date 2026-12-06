#pragma once
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include "hook_util.h"
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <type_traits>
#include <vector>

namespace ckit::gfx_dx9 {

struct VbShadow {
    const void* d3d_vb = nullptr;
    uint32_t    offset = 0;
    uint32_t    stride = 0;
    bool        valid  = false;
};

struct TexShadow {
    const void* d3d_tex = nullptr;
    uint8_t     srgb    = 0;
    bool        valid   = false;
};

constexpr uint32_t kMaxVbStreams = 8;
constexpr uint32_t kMaxPsTex     = 16;
constexpr uint32_t kMaxPsRegs    = 224;
constexpr uint32_t kMaxVsRegs    = 256;

struct D3D9ShadowState {
    const void* active_ctx = nullptr;

    bool     scissor_valid = false;
    uint64_t last_scissor  = 0;

    bool        ib_valid = false;
    const void* last_ib  = nullptr;

    VbShadow  vb[kMaxVbStreams]{};
    TexShadow ps_tex[kMaxPsTex]{};

    uint64_t ps_valid_bits[4]{};
    uint64_t vs_valid_bits[4]{};
    alignas(16) float ps_regs[kMaxPsRegs * 4]{};
    alignas(16) float vs_regs[kMaxVsRegs * 4]{};

    void InvalidateAll() noexcept {
        active_ctx    = nullptr;
        scissor_valid = false;
        ib_valid      = false;
        for (uint32_t i = 0; i < kMaxVbStreams; ++i) vb[i].valid = false;
        for (uint32_t i = 0; i < kMaxPsTex; ++i) ps_tex[i].valid = false;
        std::memset(ps_valid_bits, 0, sizeof(ps_valid_bits));
        std::memset(vs_valid_bits, 0, sizeof(vs_valid_bits));
    }

    __forceinline void EnsureContext(const void* ctx) noexcept {
        if (active_ctx != ctx) {
            InvalidateAll();
            active_ctx = ctx;
        }
    }
};

__forceinline bool AreRegBitsSet(const uint64_t bits[4], uint32_t start, uint32_t cnt) noexcept {
    if (cnt == 0u) return true;
    if (start >= 256u || cnt > 256u - start) return false;
    for (uint32_t i = 0; i < cnt; ++i) {
        const uint32_t r = start + i;
        if ((bits[r >> 6] & (1ULL << (r & 63u))) == 0ULL) return false;
    }
    return true;
}

__forceinline void SetRegBits(uint64_t bits[4], uint32_t start, uint32_t cnt) noexcept {
    if (start >= 256u) return;
    const uint32_t lim = (cnt > 256u - start) ? (256u - start) : cnt;
    for (uint32_t i = 0; i < lim; ++i) {
        const uint32_t r = start + i;
        bits[r >> 6] |= (1ULL << (r & 63u));
    }
}

__forceinline void ClearRegBits(uint64_t bits[4], uint32_t start, uint32_t cnt, uint32_t max_regs) noexcept {
    const uint32_t cap = (max_regs < 256u) ? max_regs : 256u;
    if (start >= cap) return;
    const uint32_t lim = (cnt > cap - start) ? (cap - start) : cnt;
    for (uint32_t i = 0; i < lim; ++i) {
        const uint32_t r = start + i;
        bits[r >> 6] &= ~(1ULL << (r & 63u));
    }
}

inline bool SafeReadSlot64(uintptr_t addr, LONG64& out) noexcept {
    if (!addr) return false;
    __try {
        out = *reinterpret_cast<const volatile LONG64*>(addr);
        return true;
    } __except (EXCEPTION_EXECUTE_HANDLER) {
        return false;
    }
}

template <typename FnPtr>
inline bool SwapDataTableSlot(uintptr_t module_base, uintptr_t slot_rva, uintptr_t expected_fn_rva,
                              FnPtr detour, FnPtr* out_orig) {
    if (!module_base || !slot_rva || !expected_fn_rva) return false;
    const uintptr_t slot_addr = module_base + slot_rva;
    void* const expected = reinterpret_cast<void*>(module_base + expected_fn_rva);
    void* prev = nullptr;
    if (!perf_hook::SwapPtrSlotLocked(slot_addr, reinterpret_cast<void*>(detour), expected, &prev)) {
        if (out_orig) *out_orig = nullptr;
        return false;
    }
    if (out_orig) *out_orig = reinterpret_cast<FnPtr>(prev);
    return true;
}

template <typename FnPtr>
inline void RestoreDataTableSlot(uintptr_t module_base, uintptr_t slot_rva, FnPtr& orig) {
    if (!module_base || !slot_rva || !orig) return;
    const uintptr_t slot_addr = module_base + slot_rva;
    perf_hook::SwapPtrSlotLocked(slot_addr, reinterpret_cast<void*>(orig), nullptr, nullptr);
    orig = nullptr;
}

// -----------------------------------------------------------------------------
// TextureDescCache
// Maps (wrapper, native_tex) -> TextureLevel0Desc to eliminate redundant
// IDirect3DTexture9::GetLevelDesc(0) calls that contend on D3D9's device lock.
// Fixed power-of-2 table with bounded linear probing (zero hot-path allocs).
// -----------------------------------------------------------------------------
struct TextureLevel0Desc {
    uint32_t width  = 0u;
    uint32_t height = 0u;
    uint32_t format = 0u;
    uint32_t levels = 0u;

    [[nodiscard]] bool operator==(const TextureLevel0Desc& o) const noexcept {
        return width == o.width && height == o.height && format == o.format && levels == o.levels;
    }
    [[nodiscard]] bool operator!=(const TextureLevel0Desc& o) const noexcept {
        return !(*this == o);
    }
};

struct TextureDescCacheStats {
    uint64_t hits          = 0u;
    uint64_t misses        = 0u;
    uint64_t stores        = 0u;
    uint64_t evictions     = 0u;
    uint64_t device_resets = 0u;
};

class TextureDescCache {
public:
    static constexpr size_t kDefaultCapacity = 4096u;
    static constexpr size_t kProbeWindow     = 16u;

    explicit TextureDescCache(size_t capacity = kDefaultCapacity) {
        size_t cap = 16u;
        while (cap < capacity && cap < (1u << 24)) {
            cap <<= 1u;
        }
        mask_ = cap - 1u;
        slots_.resize(cap);
    }

    [[nodiscard]] bool lookup(uintptr_t wrapper,
                              uintptr_t native_tex,
                              TextureLevel0Desc& out_desc) noexcept {
        if (wrapper == 0u || native_tex == 0u || slots_.empty()) {
            ++stats_.misses;
            return false;
        }
        const size_t base = bucket_index(wrapper);
        for (size_t p = 0u; p < kProbeWindow; ++p) {
            const Slot& s = slots_[(base + p) & mask_];
            if (s.state == kEmpty) {
                break;
            }
            if (s.state == kOccupied && s.wrapper == wrapper && s.native_tex == native_tex) {
                out_desc = s.desc;
                ++stats_.hits;
                return true;
            }
        }
        ++stats_.misses;
        return false;
    }

    void store(uintptr_t wrapper,
               uintptr_t native_tex,
               const TextureLevel0Desc& desc) noexcept {
        if (wrapper == 0u || native_tex == 0u || slots_.empty()) {
            return;
        }
        const size_t base = bucket_index(wrapper);
        size_t match_idx  = kNoSlot;
        size_t stale_idx  = kNoSlot;
        size_t first_free = kNoSlot;
        size_t probe_end  = kProbeWindow;
        bool   tombstoned_extra = false;

        for (size_t p = 0u; p < kProbeWindow; ++p) {
            const size_t idx = (base + p) & mask_;
            Slot& s = slots_[idx];
            if (s.state == kEmpty) {
                if (first_free == kNoSlot) first_free = idx;
                probe_end = p;
                break;
            }
            if (s.state == kTombstone) {
                if (first_free == kNoSlot) first_free = idx;
            } else if (s.state == kOccupied && s.wrapper == wrapper) {
                if (s.native_tex == native_tex && match_idx == kNoSlot) {
                    match_idx = idx;
                } else if (stale_idx == kNoSlot) {
                    stale_idx = idx;
                } else {
                    s.state      = kTombstone;
                    s.wrapper    = 0u;
                    s.native_tex = 0u;
                    ++tombstones_;
                    ++stats_.evictions;
                    tombstoned_extra = true;
                }
            }
        }

        if (match_idx != kNoSlot) {
            slots_[match_idx].desc = desc;
            if (stale_idx != kNoSlot) {
                Slot& st = slots_[stale_idx];
                st.state      = kTombstone;
                st.wrapper    = 0u;
                st.native_tex = 0u;
                ++tombstones_;
                ++stats_.evictions;
                tombstoned_extra = true;
            }
            if (tombstoned_extra) {
                cleanup_trailing_tombstones(base, probe_end);
                maybe_compact();
            }
            ++stats_.stores;
            return;
        }

        if (stale_idx != kNoSlot) {
            Slot& dst      = slots_[stale_idx];
            dst.wrapper    = wrapper;
            dst.native_tex = native_tex;
            dst.desc       = desc;
            dst.state      = kOccupied;
            ++stats_.evictions;
            ++stats_.stores;
            if (tombstoned_extra) {
                cleanup_trailing_tombstones(base, probe_end);
                maybe_compact();
            }
            return;
        }

        if (first_free == kNoSlot) {
            first_free = (base + (evict_cursor_++ & (kProbeWindow - 1u))) & mask_;
            ++stats_.evictions;
        }
        Slot& dst = slots_[first_free];
        if (dst.state == kTombstone && tombstones_ > 0u) {
            --tombstones_;
        }
        dst.wrapper    = wrapper;
        dst.native_tex = native_tex;
        dst.desc       = desc;
        dst.state      = kOccupied;
        ++stats_.stores;
    }

    // Evicts all cached descriptors associated with `wrapper` (e.g. on CTexture release/reload).
    size_t evict_wrapper(uintptr_t wrapper) noexcept {
        if (wrapper == 0u || slots_.empty()) {
            return 0u;
        }
        const size_t base = bucket_index(wrapper);
        size_t evicted    = 0u;
        size_t probe_end  = kProbeWindow;
        for (size_t p = 0u; p < kProbeWindow; ++p) {
            Slot& s = slots_[(base + p) & mask_];
            if (s.state == kEmpty) {
                probe_end = p;
                break;
            }
            if (s.state == kOccupied && s.wrapper == wrapper) {
                s.state      = kTombstone;
                s.wrapper    = 0u;
                s.native_tex = 0u;
                ++tombstones_;
                ++evicted;
                ++stats_.evictions;
            }
        }
        if (evicted > 0u) {
            cleanup_trailing_tombstones(base, probe_end);
            maybe_compact();
        }
        return evicted;
    }

    // Clears all cached entries on D3D9 Reset / LostDevice.
    void on_device_reset() noexcept {
        for (Slot& s : slots_) {
            s.state      = kEmpty;
            s.wrapper    = 0u;
            s.native_tex = 0u;
            s.desc       = TextureLevel0Desc{};
        }
        evict_cursor_ = 0u;
        tombstones_   = 0u;
        ++stats_.device_resets;
    }

    [[nodiscard]] const TextureDescCacheStats& stats() const noexcept { return stats_; }
    [[nodiscard]] size_t capacity() const noexcept { return slots_.size(); }
    [[nodiscard]] size_t tombstone_count() const noexcept { return tombstones_; }

    void reset_stats() noexcept {
        stats_ = TextureDescCacheStats{};
    }

private:
    static constexpr uint8_t kEmpty     = 0u;
    static constexpr uint8_t kOccupied  = 1u;
    static constexpr uint8_t kTombstone = 2u;
    static constexpr size_t  kNoSlot    = static_cast<size_t>(-1);

    struct Slot {
        uintptr_t         wrapper    = 0u;
        uintptr_t         native_tex = 0u;
        TextureLevel0Desc desc{};
        uint8_t           state      = kEmpty;
    };

    void cleanup_trailing_tombstones(size_t base, size_t probe_end) noexcept {
        if (slots_.empty() || probe_end == 0u) {
            return;
        }
        if (slots_[(base + probe_end) & mask_].state != kEmpty) {
            return;
        }
        for (size_t p = probe_end; p > 0u; --p) {
            Slot& prev = slots_[(base + p - 1u) & mask_];
            if (prev.state == kTombstone) {
                prev.state = kEmpty;
                if (tombstones_ > 0u) {
                    --tombstones_;
                }
            } else {
                break;
            }
        }
    }

    void maybe_compact() noexcept {
        if (slots_.empty() || tombstones_ <= (slots_.size() / 4u)) {
            return;
        }
        try {
            std::vector<Slot> fresh(slots_.size());
            for (const Slot& old : slots_) {
                if (old.state != kOccupied) {
                    continue;
                }
                const size_t base = bucket_index(old.wrapper);
                size_t target = kNoSlot;
                for (size_t p = 0u; p < kProbeWindow; ++p) {
                    const size_t idx = (base + p) & mask_;
                    if (fresh[idx].state == kEmpty) {
                        target = idx;
                        break;
                    }
                }
                if (target == kNoSlot) {
                    target = (base + (evict_cursor_++ & (kProbeWindow - 1u))) & mask_;
                    ++stats_.evictions;
                }
                fresh[target] = old;
            }
            slots_.swap(fresh);
            tombstones_ = 0u;
        } catch (...) {
            // Leave table intact on allocation failure; remain noexcept-safe.
        }
    }

    [[nodiscard]] size_t bucket_index(uintptr_t wrapper) const noexcept {
        uint64_t x = static_cast<uint64_t>(wrapper);
        x ^= x >> 30u;
        x *= 0xBF58476D1CE4E5B9ULL;
        x ^= x >> 27u;
        x *= 0x94D049BB133111EBULL;
        x ^= x >> 31u;
        return static_cast<size_t>(x) & mask_;
    }

    std::vector<Slot>     slots_;
    size_t                mask_         = 0u;
    size_t                evict_cursor_ = 0u;
    size_t                tombstones_   = 0u;
    TextureDescCacheStats stats_{};
};

// -----------------------------------------------------------------------------
// GfxUploadCoalescer
// Stages dynamic RGBA/byte pixel upload requests keyed by `slot_ptr` (e.g.,
// minimap, mapmode color texture, province map texture). Repeated writes to the
// same `slot_ptr` before draw overwrite the staged buffer in-place, then
// `flush(fn)` dispatches each dirty slot once in deterministic `slot_ptr` order.
//
// Threading contract: single-threaded (must be called on the D3D9 render/main
// thread or under external synchronization). Re-entrant callbacks inside
// `flush(fn)` (calling `clear()`, `evict_slot()`, or `stage()`) are safe.
// -----------------------------------------------------------------------------
struct GfxUploadRegion {
    uintptr_t            slot_ptr  = 0u;
    uint32_t             width     = 0u;
    uint32_t             height    = 0u;
    uint32_t             row_pitch = 0u;
    uint32_t             format    = 0u;
    std::vector<uint8_t> pixels;
};

struct GfxUploadCoalescerStats {
    uint64_t stages               = 0u;
    uint64_t coalesced_overwrites = 0u;
    uint64_t flushes              = 0u;
    uint64_t uploads_dispatched   = 0u;
    uint64_t bytes_staged         = 0u;
    uint64_t bytes_dispatched     = 0u;
    uint64_t clears               = 0u;
};

class GfxUploadCoalescer {
public:
    GfxUploadCoalescer() = default;

    // Stages pixel data for `slot_ptr`. Overwrites existing dirty buffer in-place
    // (reusing allocated buffer capacity) and increments `coalesced_overwrites`.
    void stage(uintptr_t slot_ptr,
               const void* data,
               size_t byte_len,
               uint32_t width = 0u,
               uint32_t height = 0u,
               uint32_t row_pitch = 0u,
               uint32_t format = 0u) {
        if (slot_ptr == 0u || data == nullptr || byte_len == 0u) {
            return;
        }
        if (row_pitch > 0u && height > 0u &&
            (static_cast<uint64_t>(row_pitch) * static_cast<uint64_t>(height) >
             static_cast<uint64_t>(byte_len))) {
            return;
        }

        auto it = std::lower_bound(
            entries_.begin(), entries_.end(), slot_ptr,
            [](const StagedSlot& e, uintptr_t key) noexcept {
                return e.region.slot_ptr < key;
            });

        if (it != entries_.end() && it->region.slot_ptr == slot_ptr) {
            if (it->dirty) {
                ++stats_.coalesced_overwrites;
            } else {
                it->dirty = true;
                ++dirty_count_;
            }
            it->region.width     = width;
            it->region.height    = height;
            it->region.row_pitch = row_pitch;
            it->region.format    = format;
            it->region.pixels.resize(byte_len);
            std::memcpy(it->region.pixels.data(), data, byte_len);
        } else {
            StagedSlot slot{};
            slot.region.slot_ptr  = slot_ptr;
            slot.region.width     = width;
            slot.region.height    = height;
            slot.region.row_pitch = row_pitch;
            slot.region.format    = format;
            slot.region.pixels.resize(byte_len);
            std::memcpy(slot.region.pixels.data(), data, byte_len);
            slot.dirty = true;
            entries_.insert(it, std::move(slot));
            ++dirty_count_;
        }

        ++stats_.stages;
        stats_.bytes_staged += static_cast<uint64_t>(byte_len);
    }

    // Dispatches every dirty slot exactly once in deterministic ascending `slot_ptr` order.
    // Re-entrancy safe: moves dirty entries into a local batch before invoking `fn`, so
    // `fn` may safely call `clear()`, `evict_slot()`, or `stage()` (e.g. on D3DERR_DEVICELOST).
    // Accepts:
    //   - fn(const GfxUploadRegion&)
    //   - fn(uintptr_t slot_ptr, const uint8_t* data, size_t len, uint32_t width, uint32_t height, uint32_t row_pitch, uint32_t format)
    //   - fn(uintptr_t slot_ptr, const uint8_t* data, size_t len)
    template <typename UploadFn>
    size_t flush(UploadFn&& fn) {
        if (dirty_count_ == 0u) {
            return 0u;
        }

        std::vector<StagedSlot> batch;
        batch.reserve(dirty_count_);
        for (StagedSlot& entry : entries_) {
            if (!entry.dirty) {
                continue;
            }
            entry.dirty = false;
            StagedSlot item{};
            item.region.slot_ptr  = entry.region.slot_ptr;
            item.region.width     = entry.region.width;
            item.region.height    = entry.region.height;
            item.region.row_pitch = entry.region.row_pitch;
            item.region.format    = entry.region.format;
            item.region.pixels    = std::move(entry.region.pixels);
            item.dirty            = false;
            batch.push_back(std::move(item));
        }
        dirty_count_ = 0u;

        size_t dispatched = 0u;
        for (const StagedSlot& item : batch) {
            const GfxUploadRegion& r = item.region;
            const uint64_t bytes = static_cast<uint64_t>(r.pixels.size());
            if constexpr (std::is_invocable_v<UploadFn&, const GfxUploadRegion&>) {
                fn(r);
            } else if constexpr (std::is_invocable_v<UploadFn&, uintptr_t, const uint8_t*, size_t,
                                                     uint32_t, uint32_t, uint32_t, uint32_t>) {
                fn(r.slot_ptr, r.pixels.data(), r.pixels.size(),
                   r.width, r.height, r.row_pitch, r.format);
            } else {
                static_assert(std::is_invocable_v<UploadFn&, uintptr_t, const uint8_t*, size_t>,
                              "GfxUploadCoalescer::flush UploadFn must accept "
                              "(const GfxUploadRegion&), (uintptr_t, const uint8_t*, size_t), "
                              "or (uintptr_t, const uint8_t*, size_t, u32, u32, u32, u32)");
                fn(r.slot_ptr, r.pixels.data(), r.pixels.size());
            }
            ++dispatched;
            ++stats_.uploads_dispatched;
            stats_.bytes_dispatched += bytes;
        }
        if (dispatched > 0u) {
            ++stats_.flushes;
        }
        return dispatched;
    }

    void evict_slot(uintptr_t slot_ptr) noexcept {
        auto it = std::lower_bound(
            entries_.begin(), entries_.end(), slot_ptr,
            [](const StagedSlot& e, uintptr_t key) noexcept {
                return e.region.slot_ptr < key;
            });
        if (it != entries_.end() && it->region.slot_ptr == slot_ptr) {
            if (it->dirty && dirty_count_ > 0u) {
                --dirty_count_;
            }
            entries_.erase(it);
        }
    }

    // Clears all staged buffers (call on D3D9 device reset or shutdown).
    void clear() noexcept {
        entries_.clear();
        dirty_count_ = 0u;
        ++stats_.clears;
    }

    [[nodiscard]] size_t pending_count() const noexcept { return dirty_count_; }
    [[nodiscard]] bool   has_pending() const noexcept { return dirty_count_ > 0u; }
    [[nodiscard]] size_t tracked_slots() const noexcept { return entries_.size(); }
    [[nodiscard]] const GfxUploadCoalescerStats& stats() const noexcept { return stats_; }

    void reset_stats() noexcept {
        stats_ = GfxUploadCoalescerStats{};
    }

private:
    struct StagedSlot {
        GfxUploadRegion region{};
        bool            dirty = false;
    };

    std::vector<StagedSlot> entries_;
    size_t                  dirty_count_ = 0u;
    GfxUploadCoalescerStats stats_{};
};

}
