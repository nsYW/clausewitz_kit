#pragma once
// Iterative pre-order DFS for Clausewitz II CGraphics::Render2dTree (zero recursion, invisible-leaf skip).

#include <xmmintrin.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

namespace ckit::gui {

struct PdxPtrArray {
    void**  data;
    int32_t cap;
    int32_t size;
};

using FnPtrArrPushBack = void(__fastcall*)(void* arr, void* const* elem_ptr);
using Fn2dGetPos       = float*(__fastcall*)(uint8_t* node, float* out_xy);
using Fn2dGetSize      = const int32_t*(__fastcall*)(uint8_t* node, int32_t* tmp_wh);
using Fn2dHitTest      = float(__fastcall*)(
    uint8_t* node,
    uint64_t packed_xy,
    void* z64,
    void* z12a,
    void* z12b,
    uint8_t flag);

inline __forceinline void PushBackPtr(PdxPtrArray* arr, void* ptr, FnPtrArrPushBack slow_push) noexcept {
    if (arr->size >= 0 && arr->size < arr->cap && arr->data != nullptr) {
        arr->data[arr->size] = ptr;
        arr->size += 1;
    } else if (slow_push != nullptr) {
        slow_push(arr, &ptr);
    }
}

inline __forceinline void Prefetch2dChildrenHead(uint8_t* const* kids, int32_t cnt) noexcept {
    const int32_t n = (cnt < 4) ? cnt : 4;
    for (int32_t k = 0; k < n; ++k) {
        const uint8_t* const g = kids[k];
        if (g != nullptr) {
            _mm_prefetch(reinterpret_cast<const char*>(g + 0x140), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(g + 0xC0), _MM_HINT_T0);
        }
    }
}

// Tight transform + clip path for invisible containers (vis == 0, ccnt > 0).
inline __forceinline void EvalInvisibleContainer2d(uint8_t* node,
                                                   const int32_t viewport_wh[2],
                                                   float in_x,
                                                   float in_y,
                                                   float in_s,
                                                   const int32_t* parent_clip,
                                                   float& out_x,
                                                   float& out_y,
                                                   float& out_s,
                                                   int32_t out_clip[4],
                                                   bool& has_out_clip) noexcept {
    const float s = in_s;
    out_s = s;
    const float node_scale = *reinterpret_cast<const float*>(node + 0x124);
    if (std::fabs(node_scale) > 0.001f) {
        out_s = node_scale * s;
    }

    const float local_x = *reinterpret_cast<const float*>(node + 0x80);
    const float local_y = *reinterpret_cast<const float*>(node + 0x84);
    float x = in_x + local_x;
    float y = local_y + in_y;
    const float ds = s - 1.0f;
    if (std::fabs(ds) > 0.001f) {
        if (node[0x144] != 0u) {
            x = (ds * local_x) + x;
            y = (ds * local_y) + y;
        } else {
            const float half_w = static_cast<float>(viewport_wh[0]) * 0.5f;
            x = ((half_w + local_x) * ds) + x;
            const float half_h = static_cast<float>(viewport_wh[1]) * 0.5f;
            y = ((local_y - half_h) * ds) + y;
        }
    }

    out_x = x;
    out_y = y;

    *reinterpret_cast<float*>(node + 0x90) = out_s;
    *reinterpret_cast<float*>(node + 0xA4) = out_s;
    *reinterpret_cast<float*>(node + 0xC0) = x;
    *reinterpret_cast<float*>(node + 0xC4) = y;
    *reinterpret_cast<float*>(node + 0xC8) = 0.0f;

    has_out_clip = false;
    const int32_t clip_mode = *reinterpret_cast<const int32_t*>(node + 0x168);
    if (clip_mode == 0) {
        if (parent_clip != nullptr) {
            std::memcpy(out_clip, parent_clip, 16u);
            has_out_clip = true;
        }
    } else if (clip_mode == 1) {
        std::memcpy(out_clip, node + 0x158, 16u);
        if (parent_clip != nullptr) {
            if (out_clip[0] < parent_clip[0]) out_clip[0] = parent_clip[0];
            if (out_clip[1] < parent_clip[1]) out_clip[1] = parent_clip[1];
            if (parent_clip[2] < out_clip[2]) out_clip[2] = parent_clip[2];
            if (parent_clip[3] < out_clip[3]) out_clip[3] = parent_clip[3];
        }
        has_out_clip = true;
    }
}

// Transform + clip + emit + hit-test path for visible nodes (vis != 0).
inline __forceinline void EvalVisibleNode2d(uint8_t* node,
                                            uint8_t mode_flags,
                                            uint8_t b_gui_flag,
                                            const int32_t viewport_wh[2],
                                            const float gui_scale_vec[2],
                                            const float mouse_pos[2],
                                            float in_x,
                                            float in_y,
                                            float in_s,
                                            const int32_t* parent_clip,
                                            PdxPtrArray* out_render,
                                            PdxPtrArray* out_hit,
                                            PdxPtrArray* out_overlay,
                                            FnPtrArrPushBack slow_push,
                                            float& out_x,
                                            float& out_y,
                                            float& out_s,
                                            int32_t out_clip[4],
                                            bool& has_out_clip) noexcept {
    const float s = in_s;
    out_s = s;

    const float local_x = *reinterpret_cast<const float*>(node + 0x80);
    const float local_y = *reinterpret_cast<const float*>(node + 0x84);
    float x = in_x + local_x;
    float y = local_y + in_y;
    const float ds = s - 1.0f;
    if (std::fabs(ds) > 0.001f) {
        if (node[0x144] != 0u) {
            x = (ds * local_x) + x;
            y = (ds * local_y) + y;
        } else {
            const float half_w = static_cast<float>(viewport_wh[0]) * 0.5f;
            x = ((half_w + local_x) * ds) + x;
            const float half_h = static_cast<float>(viewport_wh[1]) * 0.5f;
            y = ((local_y - half_h) * ds) + y;
        }
    }

    out_x = x;
    out_y = y;

    *reinterpret_cast<float*>(node + 0x90) = out_s;
    *reinterpret_cast<float*>(node + 0xA4) = out_s;
    *reinterpret_cast<float*>(node + 0xC0) = x;
    *reinterpret_cast<float*>(node + 0xC4) = y;
    *reinterpret_cast<float*>(node + 0xC8) = 0.0f;

    has_out_clip = false;
    bool write_node_clip = false;
    const int32_t clip_mode = *reinterpret_cast<const int32_t*>(node + 0x168);
    if (clip_mode == 0) {
        if (parent_clip != nullptr) {
            std::memcpy(out_clip, parent_clip, 16u);
            write_node_clip = true;
            has_out_clip = true;
        }
    } else if (clip_mode == 1) {
        std::memcpy(out_clip, node + 0x158, 16u);
        if (parent_clip != nullptr) {
            if (out_clip[0] < parent_clip[0]) out_clip[0] = parent_clip[0];
            if (out_clip[1] < parent_clip[1]) out_clip[1] = parent_clip[1];
            if (parent_clip[2] < out_clip[2]) out_clip[2] = parent_clip[2];
            if (parent_clip[3] < out_clip[3]) out_clip[3] = parent_clip[3];
            write_node_clip = true;
        }
        has_out_clip = true;
    }

    if (write_node_clip) {
        node[0x155] = 1u;
        std::memcpy(node + 0x158, out_clip, 16u);
    }

    if (out_render != nullptr) {
        PushBackPtr(out_render, node, slow_push);
    }

    if ((mode_flags & 2u) != 0u) {
        bool is_hit = false;
        if (node[0x41] != 0u && b_gui_flag == 0u) {
            is_hit = true;
        } else if (*reinterpret_cast<const void* const*>(node + 0x148) != nullptr) {
            bool clip_ok = true;
            if (node[0x155] != 0u) {
                const float mx = mouse_pos[0] * gui_scale_vec[0];
                const float my = mouse_pos[1] * gui_scale_vec[1];
                const int32_t* const nr = reinterpret_cast<const int32_t*>(node + 0x158);
                if ((static_cast<float>(nr[0]) > mx) ||
                    (mx > static_cast<float>(nr[2])) ||
                    (static_cast<float>(nr[1]) > my) ||
                    (my > static_cast<float>(nr[3]))) {
                    clip_ok = false;
                }
            }
            if (clip_ok) {
                float test_pos[2] = { mouse_pos[0], mouse_pos[1] };
                if (std::fabs(out_s - 1.0f) > 0.001f) {
                    float obj_pos[2]{};
                    int32_t obj_size_buf[4]{};
                    void* const* vt = *reinterpret_cast<void* const* const*>(node);
                    reinterpret_cast<Fn2dGetPos>(vt[0x150u / 8u])(node, obj_pos);
                    test_pos[0] = ((test_pos[0] - obj_pos[0]) / out_s) + obj_pos[0];
                    vt = *reinterpret_cast<void* const* const*>(node);
                    const int32_t* const sz = reinterpret_cast<Fn2dGetSize>(vt[0x158u / 8u])(node, obj_size_buf);
                    const float pivot_y = static_cast<float>(sz[1]) + obj_pos[1];
                    test_pos[1] = ((test_pos[1] - pivot_y) / out_s) + pivot_y;
                }
                uint64_t packed_pos = 0u;
                std::memcpy(&packed_pos, test_pos, sizeof(packed_pos));
                alignas(16) uint8_t z64[64]{};
                uint32_t z12a[3]{};
                uint32_t z12b[3]{};
                void* const* const vt = *reinterpret_cast<void* const* const*>(node);
                const float res = reinterpret_cast<Fn2dHitTest>(vt[0x78u / 8u])(
                    node, packed_pos, z64, z12a, z12b, 0u);
                if (!(res == 0.0f)) {
                    is_hit = true;
                }
            }
        }
        if (is_hit) {
            PushBackPtr(out_hit, node, slow_push);
        }
    }

    if ((mode_flags & 1u) != 0u && *reinterpret_cast<const void* const*>(node + 0x148) != nullptr) {
        PushBackPtr(out_overlay, node, slow_push);
    }
}

struct RenderDfsFrame {
    uint8_t* const* children;
    int32_t         next_idx;
    int32_t         count;
    float           px;
    float           py;
    float           ps;
    uint8_t         has_clip;
    int32_t         clip[4];
};

inline void Render2dTreeIterative(const uint8_t* gfx,
                                  const float* init_pos,
                                  uint8_t* root,
                                  const int32_t* init_clip,
                                  PdxPtrArray* out_render,
                                  PdxPtrArray* out_hit,
                                  PdxPtrArray* out_overlay,
                                  float init_scale,
                                  uint8_t b_gui_flag,
                                  FnPtrArrPushBack slow_push,
                                  uint64_t& out_leaf_skips) noexcept {
    int32_t viewport_wh[2]{};
    float   gui_scale_vec[2]{};
    float   mouse_pos[2]{};
    std::memcpy(viewport_wh, gfx + 0x178, sizeof(viewport_wh));
    std::memcpy(gui_scale_vec, gfx + 0x1D8, sizeof(gui_scale_vec));
    std::memcpy(mouse_pos, gfx + 0x40, sizeof(mouse_pos));

    const uint8_t mode_flags = static_cast<uint8_t>(
        (out_hit != nullptr ? 2u : 0u) | (out_overlay != nullptr ? 1u : 0u));

    const uint8_t root_vis = root[0x154];
    const int32_t root_raw_ccnt = *reinterpret_cast<const int32_t*>(root + 0xDC);
    if (root_vis == 0u && root_raw_ccnt <= 0) {
        out_leaf_skips += 1u;
        return;
    }
    const int32_t root_ccnt = (root_raw_ccnt > 0 && root[0x138] != 0u) ? root_raw_ccnt : 0;
    if (root_vis == 0u && root_ccnt == 0) {
        out_leaf_skips += 1u;
        return;
    }

    float root_x = 0.0f;
    float root_y = 0.0f;
    float root_s = init_scale;
    int32_t root_clip[4]{};
    bool root_has_clip = false;

    if (root_vis == 0u) {
        EvalInvisibleContainer2d(root, viewport_wh,
                                 init_pos[0], init_pos[1], init_scale, init_clip,
                                 root_x, root_y, root_s, root_clip, root_has_clip);
    } else {
        EvalVisibleNode2d(root, mode_flags, b_gui_flag,
                          viewport_wh, gui_scale_vec, mouse_pos,
                          init_pos[0], init_pos[1], init_scale, init_clip,
                          out_render, out_hit, out_overlay, slow_push,
                          root_x, root_y, root_s, root_clip, root_has_clip);
    }

    if (root_ccnt <= 0) {
        return;
    }

    uint8_t* const* const root_children = *reinterpret_cast<uint8_t* const* const*>(root + 0xD0);
    if (root_children == nullptr) {
        return;
    }

    Prefetch2dChildrenHead(root_children, root_ccnt);

    constexpr size_t kInlineStackCap = 128u;
    RenderDfsFrame inline_stack[kInlineStackCap];
    std::vector<RenderDfsFrame> overflow_stack;
    size_t sp = 1u;

    inline_stack[0].children = root_children;
    inline_stack[0].next_idx = 0;
    inline_stack[0].count    = root_ccnt;
    inline_stack[0].px       = root_x;
    inline_stack[0].py       = root_y;
    inline_stack[0].ps       = root_s;
    inline_stack[0].has_clip = root_has_clip ? 1u : 0u;
    if (root_has_clip) {
        std::memcpy(inline_stack[0].clip, root_clip, sizeof(root_clip));
    }

    auto get_frame = [&](size_t idx) noexcept -> RenderDfsFrame& {
        return (idx < kInlineStackCap) ? inline_stack[idx] : overflow_stack[idx - kInlineStackCap];
    };

    uint64_t leaf_skips = 0u;
    while (sp > 0u) {
        RenderDfsFrame& top = get_frame(sp - 1u);
        uint8_t* const* const children = top.children;
        int32_t idx                    = top.next_idx;
        const int32_t count            = top.count;
        const float px                 = top.px;
        const float py                 = top.py;
        const float ps                 = top.ps;
        const uint8_t has_clip         = top.has_clip;
        const int32_t* const pclip     = (has_clip != 0u) ? top.clip : nullptr;

        bool descended = false;
        for (; idx < count; ++idx) {
            if (idx < count - 12) {
                const uint8_t* const pf = children[idx + 12];
                if (pf != nullptr) {
                    _mm_prefetch(reinterpret_cast<const char*>(pf + 0x140), _MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char*>(pf + 0xC0), _MM_HINT_T0);
                }
            }

            uint8_t* const child = children[idx];
            if (child == nullptr) {
                continue;
            }

            const uint8_t vis = child[0x154];
            const int32_t raw_ccnt = *reinterpret_cast<const int32_t*>(child + 0xDC);
            if (vis == 0u && raw_ccnt <= 0) {
                ++leaf_skips;
                continue;
            }
            const int32_t ccnt = (raw_ccnt > 0 && child[0x138] != 0u) ? raw_ccnt : 0;
            if (vis == 0u && ccnt == 0) {
                ++leaf_skips;
                continue;
            }

            float cx = 0.0f;
            float cy = 0.0f;
            float cs = ps;
            int32_t cclip[4]{};
            bool chas_clip = false;

            if (vis == 0u) {
                EvalInvisibleContainer2d(child, viewport_wh,
                                         px, py, ps, pclip,
                                         cx, cy, cs, cclip, chas_clip);
            } else {
                EvalVisibleNode2d(child, mode_flags, b_gui_flag,
                                  viewport_wh, gui_scale_vec, mouse_pos,
                                  px, py, ps, pclip,
                                  out_render, out_hit, out_overlay, slow_push,
                                  cx, cy, cs, cclip, chas_clip);
            }

            if (ccnt > 0) {
                uint8_t* const* const gchildren = *reinterpret_cast<uint8_t* const* const*>(child + 0xD0);
                if (gchildren != nullptr) {
                    Prefetch2dChildrenHead(gchildren, ccnt);
                    const int32_t next_sibling = idx + 1;
                    if (next_sibling >= count) {
                        top.children = gchildren;
                        top.next_idx = 0;
                        top.count    = ccnt;
                        top.px       = cx;
                        top.py       = cy;
                        top.ps       = cs;
                        top.has_clip = chas_clip ? 1u : 0u;
                        if (chas_clip) {
                            std::memcpy(top.clip, cclip, sizeof(cclip));
                        }
                    } else {
                        top.next_idx = next_sibling;
                        RenderDfsFrame nf{};
                        nf.children = gchildren;
                        nf.next_idx = 0;
                        nf.count    = ccnt;
                        nf.px       = cx;
                        nf.py       = cy;
                        nf.ps       = cs;
                        nf.has_clip = chas_clip ? 1u : 0u;
                        if (chas_clip) {
                            std::memcpy(nf.clip, cclip, sizeof(cclip));
                        }
                        if (sp < kInlineStackCap) {
                            inline_stack[sp] = nf;
                        } else {
                            const size_t oidx = sp - kInlineStackCap;
                            if (oidx == overflow_stack.size()) {
                                overflow_stack.push_back(nf);
                            } else {
                                overflow_stack[oidx] = nf;
                            }
                        }
                        ++sp;
                    }
                    descended = true;
                    break;
                }
            }
        }

        if (!descended) {
            --sp;
        }
    }

    out_leaf_skips += leaf_skips;
}

} // namespace ckit::gui
