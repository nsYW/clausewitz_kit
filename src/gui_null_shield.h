#pragma once
// -----------------------------------------------------------------------------
// clausewitz_kit: Generic CGui Deleted-Object Compaction & Null-Crash Shield
// Prevents vanilla Clausewitz NULL-widget dereference during massive late-game
// UI teardowns while preserving exact compaction order and re-entrant dtor safety.
// -----------------------------------------------------------------------------

#include <atomic>
#include <cstddef>
#include <cstdint>

namespace ckit::gui {

struct GuiCleanupLayout {
    size_t   off_list1_ptr;     // e.g. 0x100
    size_t   off_list1_cnt;     // e.g. 0x10C
    size_t   off_list2_ptr;     // e.g. 0xE8
    size_t   off_list2_cnt;     // e.g. 0xF4
    size_t   off_post_sub;      // e.g. 0xB8
    size_t   off_busy_flag;     // e.g. 0x161 (16-bit {busy, dirty})
    size_t   off_dirty_flag;    // e.g. 0x162
    size_t   off_widget_flags;  // e.g. 0x75
    uint8_t  widget_del_mask;   // e.g. 0x04
    size_t   widget_dtor_slot;  // e.g. 7 (0x38 / 8)
};

// Re-entrant, null-safe Clausewitz CGui::CleanupDeletedGuiObjects executor.
// Re-reads list2 pointer and count on every iteration so destructors that push
// or reallocate list2 remain 100% consistent with vanilla engine behavior.
template <typename PostCleanupFn>
inline void CleanupDeletedGuiObjectsSafe(uint8_t* gui,
                                         const GuiCleanupLayout& lay,
                                         PostCleanupFn post_cleanup,
                                         std::atomic<uint64_t>& null_rescued_counter) {
    if (!gui || gui[lay.off_dirty_flag] == 0u || gui[lay.off_busy_flag] != 0u) return;

    gui[lay.off_busy_flag]  = 1u;
    gui[lay.off_dirty_flag] = 0u;

    // Pass 1: compact observer/secondary pointer list (no destructors invoked)
    const int32_t n1 = *reinterpret_cast<const int32_t*>(gui + lay.off_list1_cnt);
    if (n1 > 0) {
        uint8_t** const list1 = *reinterpret_cast<uint8_t***>(gui + lay.off_list1_ptr);
        if (!list1) {
            null_rescued_counter.fetch_add(1u, std::memory_order_relaxed);
            *reinterpret_cast<int32_t*>(gui + lay.off_list1_cnt) = 0;
        } else {
            int32_t dst1 = 0;
            for (int32_t i = 0; i < n1; ++i) {
                uint8_t* const obj = list1[i];
                if (!obj) {
                    null_rescued_counter.fetch_add(1u, std::memory_order_relaxed);
                    continue;
                }
                if ((obj[lay.off_widget_flags] & lay.widget_del_mask) != 0u) {
                    continue;
                }
                if (dst1 != i) {
                    list1[dst1] = obj;
                }
                ++dst1;
            }
            if (dst1 < n1) {
                *reinterpret_cast<int32_t*>(gui + lay.off_list1_cnt) = dst1;
            }
        }
    }

    // Pass 2: destroy & compact primary widget list (re-reads ptr & count on every step)
    int32_t dst2 = 0;
    for (int32_t i = 0; i < *reinterpret_cast<const int32_t*>(gui + lay.off_list2_cnt); ++i) {
        uint8_t** const list2 = *reinterpret_cast<uint8_t***>(gui + lay.off_list2_ptr);
        if (!list2) {
            null_rescued_counter.fetch_add(1u, std::memory_order_relaxed);
            break;
        }
        uint8_t* const obj = list2[i];
        if (!obj) {
            null_rescued_counter.fetch_add(1u, std::memory_order_relaxed);
            continue;
        }
        if ((obj[lay.off_widget_flags] & lay.widget_del_mask) != 0u) {
            // Clear slot before deleting dtor so any re-entrant inspection cannot observe a dangling pointer.
            list2[i] = nullptr;
            const void* const* const vt = *reinterpret_cast<const void* const* const*>(obj);
            if (vt && vt[lay.widget_dtor_slot]) {
                using FnDeletingDtor = void(__fastcall*)(void*, uint32_t);
                reinterpret_cast<FnDeletingDtor>(vt[lay.widget_dtor_slot])(obj, 1u);
            } else {
                null_rescued_counter.fetch_add(1u, std::memory_order_relaxed);
            }
        } else {
            if (dst2 != i) {
                list2[dst2] = obj;
            }
            ++dst2;
        }
    }
    if (*reinterpret_cast<const int32_t*>(gui + lay.off_list2_cnt) > dst2) {
        *reinterpret_cast<int32_t*>(gui + lay.off_list2_cnt) = dst2;
    }

    post_cleanup(*reinterpret_cast<void* const*>(gui + lay.off_post_sub));
    gui[lay.off_busy_flag] = 0u;
}

} // namespace ckit::gui
