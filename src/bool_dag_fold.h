#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <initializer_list>

namespace ckit::jit {

static constexpr uint32_t kMaxBoolExprNodes   = 64u;
static constexpr uint32_t kMaxBoolExprEdges   = 256u;
static constexpr uint32_t kMaxBoolUnwrapDepth = 6u;
static constexpr uint16_t kInvalidBoolNode    = 0xFFFFu;

enum class BoolOp : uint8_t {
    kAnd        = 0u,
    kOr         = 1u,
    kNor        = 2u,
    kNot        = 3u,
    kLeaf       = 4u,
    kConstTrue  = 5u,
    kConstFalse = 6u,
    kWrapper    = 7u
};

enum class FoldResultKind : uint8_t {
    kConstTrue  = 0u,
    kConstFalse = 1u,
    kEvalList   = 2u
};

enum class FoldItemKind : uint8_t {
    kLeaf    = 0u,
    kSubExpr = 1u
};

struct BoolExprNode {
    uint64_t canonical_key = 0u;
    uint32_t leaf_id       = 0u;
    uint16_t first_child   = 0u;
    uint16_t child_count   = 0u;
    uint16_t cost          = 1u;
    BoolOp   op            = BoolOp::kConstTrue;
    bool     is_pure       = true;
    bool     invert        = false;
    uint8_t  pad_[3]       = {};
};
static_assert(alignof(BoolExprNode) <= 8u);

struct BoolExprTree {
    BoolExprNode nodes[kMaxBoolExprNodes]{};
    uint16_t     edges[kMaxBoolExprEdges]{};
    uint32_t     node_count = 0u;
    uint32_t     edge_count = 0u;
    bool         overflowed = false;
    uint8_t      pad_[3]    = {};

    void Reset() noexcept {
        node_count = 0u;
        edge_count = 0u;
        overflowed = false;
    }

    uint16_t AddNode(const BoolExprNode& node) noexcept {
        if (overflowed || node_count >= kMaxBoolExprNodes) {
            overflowed = true;
            return kInvalidBoolNode;
        }
        const uint16_t idx = static_cast<uint16_t>(node_count++);
        nodes[idx]         = node;
        return idx;
    }

    uint16_t AddConstTrue() noexcept {
        BoolExprNode n{};
        n.op      = BoolOp::kConstTrue;
        n.cost    = 0u;
        n.is_pure = true;
        return AddNode(n);
    }

    uint16_t AddConstFalse() noexcept {
        BoolExprNode n{};
        n.op      = BoolOp::kConstFalse;
        n.cost    = 0u;
        n.is_pure = true;
        return AddNode(n);
    }

    uint16_t AddLeaf(uint32_t leaf_id,
                     uint64_t canonical_key = 0u,
                     uint16_t cost = 1u,
                     bool is_pure = true,
                     bool invert = false) noexcept {
        BoolExprNode n{};
        n.op            = BoolOp::kLeaf;
        n.leaf_id       = leaf_id;
        n.canonical_key = canonical_key;
        n.cost          = cost;
        n.is_pure       = is_pure;
        n.invert        = invert;
        return AddNode(n);
    }

    uint16_t AddOp(BoolOp op,
                   const uint16_t* children,
                   uint32_t count,
                   bool is_pure = true,
                   uint32_t opaque_leaf_id = 0u) noexcept {
        if (count > 0u && !children) {
            overflowed = true;
            return kInvalidBoolNode;
        }
        if (overflowed || node_count >= kMaxBoolExprNodes ||
            count > kMaxBoolExprEdges - edge_count) {
            overflowed = true;
            return kInvalidBoolNode;
        }
        BoolExprNode n{};
        n.op          = op;
        n.leaf_id     = opaque_leaf_id;
        n.first_child = static_cast<uint16_t>(edge_count);
        n.child_count = static_cast<uint16_t>(count);
        n.cost        = 0u;
        n.is_pure     = is_pure;
        for (uint32_t i = 0u; i < count; ++i) {
            edges[edge_count++] = children[i];
        }
        return AddNode(n);
    }

    uint16_t AddOp(BoolOp op,
                   std::initializer_list<uint16_t> children,
                   bool is_pure = true,
                   uint32_t opaque_leaf_id = 0u) noexcept {
        return AddOp(op, children.begin(), static_cast<uint32_t>(children.size()), is_pure, opaque_leaf_id);
    }

    uint16_t AddAnd(const uint16_t* children, uint32_t count, bool is_pure = true, uint32_t opaque_leaf_id = 0u) noexcept {
        return AddOp(BoolOp::kAnd, children, count, is_pure, opaque_leaf_id);
    }
    uint16_t AddAnd(std::initializer_list<uint16_t> children, bool is_pure = true, uint32_t opaque_leaf_id = 0u) noexcept {
        return AddOp(BoolOp::kAnd, children, is_pure, opaque_leaf_id);
    }

    uint16_t AddOr(const uint16_t* children, uint32_t count, bool is_pure = true, uint32_t opaque_leaf_id = 0u) noexcept {
        return AddOp(BoolOp::kOr, children, count, is_pure, opaque_leaf_id);
    }
    uint16_t AddOr(std::initializer_list<uint16_t> children, bool is_pure = true, uint32_t opaque_leaf_id = 0u) noexcept {
        return AddOp(BoolOp::kOr, children, is_pure, opaque_leaf_id);
    }

    uint16_t AddNor(const uint16_t* children, uint32_t count, bool is_pure = true, uint32_t opaque_leaf_id = 0u) noexcept {
        return AddOp(BoolOp::kNor, children, count, is_pure, opaque_leaf_id);
    }
    uint16_t AddNor(std::initializer_list<uint16_t> children, bool is_pure = true, uint32_t opaque_leaf_id = 0u) noexcept {
        return AddOp(BoolOp::kNor, children, is_pure, opaque_leaf_id);
    }

    uint16_t AddNot(uint16_t child, bool is_pure = true, uint32_t opaque_leaf_id = 0u) noexcept {
        return AddOp(BoolOp::kNot, &child, 1u, is_pure, opaque_leaf_id);
    }

    uint16_t AddWrapper(uint16_t child, bool is_pure = true, uint32_t opaque_leaf_id = 0u) noexcept {
        return AddOp(BoolOp::kWrapper, &child, 1u, is_pure, opaque_leaf_id);
    }
};
static_assert(alignof(BoolExprTree) <= 8u);

struct FoldedBoolItem {
    uint64_t     canonical_key = 0u;
    uint32_t     leaf_id       = 0u;
    uint16_t     node_idx      = kInvalidBoolNode;
    uint16_t     cost          = 1u;
    FoldItemKind kind          = FoldItemKind::kLeaf;
    bool         is_pure       = true;
    bool         invert        = false;
    uint8_t      pad_          = 0u;
};
static_assert(alignof(FoldedBoolItem) <= 8u);

struct FoldedBoolPlan {
    FoldedBoolItem items[kMaxBoolExprNodes]{};
    uint32_t       count                    = 0u;
    FoldResultKind kind                     = FoldResultKind::kConstTrue;
    BoolOp         eval_op                  = BoolOp::kAnd;
    bool           force_short_circuit_tail = false;
    bool           has_barrier              = false;
    bool           overflowed               = false;
    uint8_t        pad_[3]                  = {};

    [[nodiscard]] constexpr bool ShortCircuitValue() const noexcept {
        return eval_op == BoolOp::kOr;
    }

    [[nodiscard]] constexpr bool DefaultReturnValue() const noexcept {
        if (force_short_circuit_tail) {
            return ShortCircuitValue();
        }
        return eval_op != BoolOp::kOr;
    }

    [[nodiscard]] constexpr bool TriggersShortCircuit(bool item_val) const noexcept {
        return (eval_op == BoolOp::kAnd) ? !item_val : item_val;
    }
};
static_assert(alignof(FoldedBoolPlan) <= 8u);

namespace detail {

struct BoolFoldCtx {
    const BoolExprNode* nodes            = nullptr;
    uint32_t            node_count       = 0u;
    const uint16_t*     edges            = nullptr;
    uint32_t            edge_count       = 0u;
    uint32_t            max_unwrap_depth = kMaxBoolUnwrapDepth;
    uint64_t            done_mask        = 0u;
    bool                subtree_pure[kMaxBoolExprNodes]{};
    uint16_t            subtree_cost[kMaxBoolExprNodes]{};
    bool                invalid          = false;

    void ComputeSubtreeInfo(uint16_t u, uint64_t visiting_mask) noexcept {
        if (u >= node_count) {
            invalid = true;
            return;
        }
        const uint64_t bit = 1ULL << u;
        if ((visiting_mask & bit) != 0u) {
            invalid         = true;
            subtree_pure[u] = false;
            return;
        }
        if ((done_mask & bit) != 0u) {
            return;
        }
        const BoolExprNode& n = nodes[u];
        if (n.op == BoolOp::kConstTrue || n.op == BoolOp::kConstFalse) {
            subtree_pure[u] = true;
            subtree_cost[u] = 0u;
            done_mask |= bit;
            return;
        }
        if (n.op == BoolOp::kLeaf) {
            subtree_pure[u] = n.is_pure;
            subtree_cost[u] = n.cost;
            done_mask |= bit;
            return;
        }
        if (static_cast<uint32_t>(n.first_child) + static_cast<uint32_t>(n.child_count) > edge_count) {
            invalid         = true;
            subtree_pure[u] = false;
            subtree_cost[u] = 1u;
            done_mask |= bit;
            return;
        }
        bool     pure  = n.is_pure;
        uint32_t total = n.cost;
        const uint64_t next_vis = visiting_mask | bit;
        for (uint16_t i = 0u; i < n.child_count; ++i) {
            const uint16_t c = edges[n.first_child + i];
            ComputeSubtreeInfo(c, next_vis);
            if (c < node_count) {
                pure = pure && subtree_pure[c];
                total += subtree_cost[c];
                if (total > 0xFFFFu) total = 0xFFFFu;
            } else {
                pure = false;
            }
        }
        subtree_pure[u] = pure;
        subtree_cost[u] = static_cast<uint16_t>(total);
        done_mask |= bit;
    }

    static bool PushItem(FoldedBoolPlan& plan, const FoldedBoolItem& item) noexcept {
        if (plan.count >= kMaxBoolExprNodes) {
            plan.overflowed = true;
            return false;
        }
        plan.items[plan.count++] = item;
        return true;
    }

    static bool ConstShortCircuitsOp(BoolOp eval_op, bool const_val) noexcept {
        return (eval_op == BoolOp::kAnd) ? !const_val : const_val;
    }

    static FoldResultKind ShortCircuitResultKind(BoolOp eval_op) noexcept {
        return (eval_op == BoolOp::kOr) ? FoldResultKind::kConstTrue : FoldResultKind::kConstFalse;
    }

    static FoldResultKind DefaultResultKind(BoolOp eval_op) noexcept {
        return (eval_op == BoolOp::kOr) ? FoldResultKind::kConstFalse : FoldResultKind::kConstTrue;
    }

    // Unwraps pure single-child chains (kNot, kWrapper, 1-child kAnd/kOr/kNor) within depth budget.
    void UnwrapNode(uint16_t& u, bool& neg, uint32_t& depth, uint64_t& active_mask) const noexcept {
        while (u < node_count && depth < max_unwrap_depth) {
            const BoolExprNode& n = nodes[u];
            if (!n.is_pure) break;
            if (n.op == BoolOp::kNot && n.child_count == 1u) {
                const uint16_t c = edges[n.first_child];
                if (c >= node_count || (active_mask & (1ULL << c)) != 0u) break;
                active_mask |= (1ULL << c);
                u   = c;
                neg = !neg;
                ++depth;
                continue;
            }
            if ((n.op == BoolOp::kWrapper || n.op == BoolOp::kAnd || n.op == BoolOp::kOr) &&
                n.child_count == 1u) {
                const uint16_t c = edges[n.first_child];
                if (c >= node_count || (active_mask & (1ULL << c)) != 0u) break;
                active_mask |= (1ULL << c);
                u = c;
                ++depth;
                continue;
            }
            if (n.op == BoolOp::kNor && n.child_count == 1u) {
                const uint16_t c = edges[n.first_child];
                if (c >= node_count || (active_mask & (1ULL << c)) != 0u) break;
                active_mask |= (1ULL << c);
                u   = c;
                neg = !neg;
                ++depth;
                continue;
            }
            break;
        }
    }

    static bool CanFlattenInto(BoolOp target_op, BoolOp child_op, bool child_neg, bool& out_sub_neg) noexcept {
        if (target_op == BoolOp::kAnd) {
            if (child_op == BoolOp::kAnd && !child_neg) { out_sub_neg = false; return true; }
            if (child_op == BoolOp::kOr  &&  child_neg) { out_sub_neg = true;  return true; }
            if (child_op == BoolOp::kNor && !child_neg) { out_sub_neg = true;  return true; }
            return false;
        }
        // Both kOr and kNor accept nested OR / NOT(NOR) / NOT(AND) children directly.
        if (child_op == BoolOp::kOr  && !child_neg) { out_sub_neg = false; return true; }
        if (child_op == BoolOp::kNor &&  child_neg) { out_sub_neg = false; return true; }
        if (child_op == BoolOp::kAnd &&  child_neg) { out_sub_neg = true;  return true; }
        return false;
    }

    void EmitChildInto(FoldedBoolPlan& plan,
                       BoolOp target_op,
                       uint16_t raw_child,
                       bool child_neg,
                       uint32_t depth,
                       uint64_t active_mask,
                       bool& short_circuited) const noexcept {
        if (short_circuited || plan.overflowed) return;
        if (raw_child >= node_count || (active_mask & (1ULL << raw_child)) != 0u) {
            plan.overflowed = true;
            return;
        }

        uint16_t u     = raw_child;
        bool     neg   = child_neg;
        uint32_t d     = depth;
        uint64_t amask = active_mask | (1ULL << raw_child);
        UnwrapNode(u, neg, d, amask);

        const BoolExprNode& n = nodes[u];
        if (n.op == BoolOp::kConstTrue || n.op == BoolOp::kConstFalse) {
            const bool val = (n.op == BoolOp::kConstTrue) ? !neg : neg;
            if (ConstShortCircuitsOp(target_op, val)) {
                short_circuited = true;
            }
            return;
        }

        if (n.op == BoolOp::kLeaf) {
            FoldedBoolItem item{};
            item.canonical_key = n.canonical_key;
            item.leaf_id       = n.leaf_id;
            item.node_idx      = u;
            item.cost          = n.cost;
            item.kind          = FoldItemKind::kLeaf;
            item.is_pure       = n.is_pure;
            item.invert        = (n.invert != neg);
            PushItem(plan, item);
            return;
        }

        // Empty pure combinator or wrapper folds to its identity constant.
        if (n.is_pure && n.child_count == 0u) {
            bool val = true;
            if (n.op == BoolOp::kOr) val = false;
            if (neg) val = !val;
            if (ConstShortCircuitsOp(target_op, val)) {
                short_circuited = true;
            }
            return;
        }

        // Flattenable pure nested operator within depth budget.
        bool sub_neg = false;
        if (n.is_pure && d < max_unwrap_depth && CanFlattenInto(target_op, n.op, neg, sub_neg)) {
            for (uint16_t i = 0u; i < n.child_count; ++i) {
                EmitChildInto(plan, target_op, edges[n.first_child + i], sub_neg, d + 1u, amask, short_circuited);
                if (short_circuited || plan.overflowed) return;
            }
            return;
        }

        // Non-flattenable sub-expression: recursively fold it to detect constant/single-item collapses.
        if (n.is_pure && d < max_unwrap_depth) {
            const FoldedBoolPlan sub = FoldNode(u, neg, d + 1u, amask);
            if (sub.overflowed) {
                plan.overflowed = true;
                return;
            }
            if (sub.kind == FoldResultKind::kConstTrue || sub.kind == FoldResultKind::kConstFalse) {
                const bool val = (sub.kind == FoldResultKind::kConstTrue);
                if (ConstShortCircuitsOp(target_op, val)) {
                    short_circuited = true;
                }
                return;
            }
            if (sub.count == 1u && !sub.force_short_circuit_tail) {
                PushItem(plan, sub.items[0]);
                return;
            }
            // If sub-expression simplified to a flattenable operator, splice its items in.
            bool splice_invert = false;
            bool can_splice    = false;
            if (target_op == BoolOp::kAnd) {
                if (sub.eval_op == BoolOp::kAnd) { can_splice = true; splice_invert = false; }
                else if (sub.eval_op == BoolOp::kNor) { can_splice = true; splice_invert = true; }
            } else {
                if (sub.eval_op == BoolOp::kOr) { can_splice = true; splice_invert = false; }
            }
            if (can_splice) {
                for (uint32_t i = 0u; i < sub.count; ++i) {
                    FoldedBoolItem it = sub.items[i];
                    if (splice_invert) it.invert = !it.invert;
                    if (!PushItem(plan, it)) return;
                }
                if (sub.force_short_circuit_tail) {
                    short_circuited = true;
                }
                return;
            }
            FoldedBoolItem opaque{};
            opaque.canonical_key = 0u;
            opaque.leaf_id       = n.leaf_id;
            opaque.node_idx      = u;
            opaque.cost          = subtree_cost[u];
            opaque.kind          = FoldItemKind::kSubExpr;
            opaque.is_pure       = !sub.has_barrier;
            opaque.invert        = neg;
            PushItem(plan, opaque);
            return;
        }

        FoldedBoolItem opaque{};
        opaque.canonical_key = 0u;
        opaque.leaf_id       = n.leaf_id;
        opaque.node_idx      = u;
        opaque.cost          = subtree_cost[u];
        opaque.kind          = FoldItemKind::kSubExpr;
        opaque.is_pure       = n.is_pure && subtree_pure[u];
        opaque.invert        = neg;
        PushItem(plan, opaque);
    }

    static void FinalizeShortCircuitAndDedup(FoldedBoolPlan& plan, bool short_circuited) noexcept {
        if (plan.overflowed) return;

        // First apply short-circuit constant trimming while preserving preceding barriers.
        if (short_circuited) {
            int32_t last_barrier = -1;
            for (uint32_t i = 0u; i < plan.count; ++i) {
                if (!plan.items[i].is_pure) {
                    last_barrier = static_cast<int32_t>(i);
                }
            }
            if (last_barrier < 0) {
                plan.kind                     = ShortCircuitResultKind(plan.eval_op);
                plan.count                    = 0u;
                plan.force_short_circuit_tail = false;
                plan.has_barrier              = false;
                return;
            }
            plan.count                    = static_cast<uint32_t>(last_barrier + 1);
            plan.force_short_circuit_tail = true;
        }

        // Pure-segment deduplication (never crosses an impure barrier).
        uint32_t write_idx       = 0u;
        uint32_t seg_write_start = 0u;
        int32_t  last_barrier    = -1;
        for (uint32_t i = 0u; i < plan.count; ++i) {
            const FoldedBoolItem cur = plan.items[i];
            if (!cur.is_pure) {
                plan.items[write_idx] = cur;
                last_barrier          = static_cast<int32_t>(write_idx);
                ++write_idx;
                seg_write_start = write_idx;
                continue;
            }
            bool drop_cur    = false;
            bool seg_collide = false;
            if (cur.kind == FoldItemKind::kLeaf && cur.canonical_key != 0u) {
                for (uint32_t k = seg_write_start; k < write_idx; ++k) {
                    const FoldedBoolItem& prev = plan.items[k];
                    if (prev.kind == FoldItemKind::kLeaf && prev.canonical_key == cur.canonical_key) {
                        if (prev.invert == cur.invert) {
                            drop_cur = true;
                        } else {
                            seg_collide = true;
                        }
                        break;
                    }
                }
            }
            if (seg_collide) {
                if (last_barrier < 0) {
                    plan.kind                     = ShortCircuitResultKind(plan.eval_op);
                    plan.count                    = 0u;
                    plan.force_short_circuit_tail = false;
                    plan.has_barrier              = false;
                    return;
                }
                write_idx                     = static_cast<uint32_t>(last_barrier + 1);
                plan.force_short_circuit_tail = true;
                break;
            }
            if (!drop_cur) {
                plan.items[write_idx++] = cur;
            }
        }
        plan.count = write_idx;

        if (plan.count == 0u) {
            plan.kind                     = plan.DefaultReturnValue() ? FoldResultKind::kConstTrue : FoldResultKind::kConstFalse;
            plan.force_short_circuit_tail = false;
            plan.has_barrier              = false;
            return;
        }

        if (plan.count == 1u && !plan.force_short_circuit_tail && plan.eval_op == BoolOp::kNor) {
            plan.eval_op         = BoolOp::kAnd;
            plan.items[0].invert = !plan.items[0].invert;
        }

        plan.kind        = FoldResultKind::kEvalList;
        plan.has_barrier = (last_barrier >= 0);
    }

    FoldedBoolPlan FoldNode(uint16_t raw_u, bool raw_neg, uint32_t depth, uint64_t active_mask) const noexcept {
        FoldedBoolPlan plan{};
        if (raw_u >= node_count) {
            plan.kind       = FoldResultKind::kConstFalse;
            plan.overflowed = true;
            return plan;
        }

        uint16_t u     = raw_u;
        bool     neg   = raw_neg;
        uint32_t d     = depth;
        uint64_t amask = active_mask | (1ULL << raw_u);
        UnwrapNode(u, neg, d, amask);

        const BoolExprNode& n = nodes[u];
        if (n.op == BoolOp::kConstTrue || n.op == BoolOp::kConstFalse) {
            const bool val = (n.op == BoolOp::kConstTrue) ? !neg : neg;
            plan.kind      = val ? FoldResultKind::kConstTrue : FoldResultKind::kConstFalse;
            return plan;
        }

        if (n.op == BoolOp::kLeaf) {
            plan.kind    = FoldResultKind::kEvalList;
            plan.eval_op = BoolOp::kAnd;
            FoldedBoolItem item{};
            item.canonical_key = n.canonical_key;
            item.leaf_id       = n.leaf_id;
            item.node_idx      = u;
            item.cost          = n.cost;
            item.kind          = FoldItemKind::kLeaf;
            item.is_pure       = n.is_pure;
            item.invert        = (n.invert != neg);
            plan.items[0]      = item;
            plan.count         = 1u;
            plan.has_barrier   = !item.is_pure;
            return plan;
        }

        if (!n.is_pure || (d >= max_unwrap_depth &&
                           (depth > 0u || n.op == BoolOp::kWrapper || n.op == BoolOp::kNot || n.child_count == 1u))) {
            plan.kind    = FoldResultKind::kEvalList;
            plan.eval_op = BoolOp::kAnd;
            FoldedBoolItem item{};
            item.canonical_key = 0u;
            item.leaf_id       = n.leaf_id;
            item.node_idx      = u;
            item.cost          = subtree_cost[u];
            item.kind          = FoldItemKind::kSubExpr;
            item.is_pure       = n.is_pure && subtree_pure[u];
            item.invert        = neg;
            plan.items[0]      = item;
            plan.count         = 1u;
            plan.has_barrier   = !item.is_pure;
            return plan;
        }

        // Pure kNot with 0 or >1 children behaves as kNor; kWrapper with >1 behaves as kAnd.
        BoolOp op = n.op;
        if (op == BoolOp::kNot) op = BoolOp::kNor;
        else if (op == BoolOp::kWrapper) op = BoolOp::kAnd;

        BoolOp eff_op       = BoolOp::kAnd;
        bool   neg_children = false;
        if (op == BoolOp::kAnd) {
            eff_op       = neg ? BoolOp::kOr : BoolOp::kAnd;
            neg_children = neg;
        } else if (op == BoolOp::kOr) {
            eff_op       = neg ? BoolOp::kNor : BoolOp::kOr;
            neg_children = false;
        } else {
            eff_op       = neg ? BoolOp::kOr : BoolOp::kNor;
            neg_children = false;
        }

        if (n.child_count == 0u) {
            plan.kind = DefaultResultKind(eff_op);
            return plan;
        }

        plan.kind    = FoldResultKind::kEvalList;
        plan.eval_op = eff_op;
        bool short_circuited = false;
        const uint32_t child_depth = (depth == 0u) ? d : (d + 1u);
        for (uint16_t i = 0u; i < n.child_count; ++i) {
            EmitChildInto(plan, eff_op, edges[n.first_child + i], neg_children, child_depth, amask, short_circuited);
            if (short_circuited || plan.overflowed) break;
        }
        FinalizeShortCircuitAndDedup(plan, short_circuited);
        return plan;
    }
};

} // namespace detail

inline FoldedBoolPlan FlattenAndFoldBoolExpr(const BoolExprNode* nodes,
                                             uint32_t node_count,
                                             const uint16_t* edges,
                                             uint32_t edge_count,
                                             uint16_t root_idx,
                                             uint32_t max_unwrap_depth = kMaxBoolUnwrapDepth) noexcept {
    FoldedBoolPlan out{};
    if (!nodes || node_count == 0u || node_count > kMaxBoolExprNodes || root_idx >= node_count) {
        out.kind       = FoldResultKind::kConstFalse;
        out.overflowed = true;
        return out;
    }
    if (edge_count > 0u && !edges) {
        out.kind       = FoldResultKind::kConstFalse;
        out.overflowed = true;
        return out;
    }
    detail::BoolFoldCtx ctx{};
    ctx.nodes            = nodes;
    ctx.node_count       = node_count;
    ctx.edges            = edges;
    ctx.edge_count       = edge_count;
    ctx.max_unwrap_depth = (max_unwrap_depth <= kMaxBoolUnwrapDepth) ? max_unwrap_depth : kMaxBoolUnwrapDepth;
    ctx.ComputeSubtreeInfo(root_idx, 0u);
    if (ctx.invalid) {
        out.kind       = FoldResultKind::kConstFalse;
        out.overflowed = true;
        return out;
    }
    return ctx.FoldNode(root_idx, false, 0u, 0u);
}

inline FoldedBoolPlan FlattenAndFoldBoolExpr(const BoolExprTree& tree,
                                             uint16_t root_idx,
                                             uint32_t max_unwrap_depth = kMaxBoolUnwrapDepth) noexcept {
    if (tree.overflowed) {
        FoldedBoolPlan out{};
        out.kind       = FoldResultKind::kConstFalse;
        out.overflowed = true;
        return out;
    }
    return FlattenAndFoldBoolExpr(tree.nodes, tree.node_count, tree.edges, tree.edge_count, root_idx, max_unwrap_depth);
}

template <typename EvalLeafFn>
inline bool EvaluateBoolExprTree(const BoolExprNode* nodes,
                                 uint32_t node_count,
                                 const uint16_t* edges,
                                 uint32_t edge_count,
                                 uint16_t node_idx,
                                 EvalLeafFn&& eval_leaf,
                                 uint64_t visiting_mask = 0u) noexcept {
    if (!nodes || node_idx >= node_count || node_idx >= kMaxBoolExprNodes) return false;
    if (edge_count > 0u && !edges) return false;
    const uint64_t bit = 1ULL << node_idx;
    if ((visiting_mask & bit) != 0u) return false;
    const uint64_t next_vis = visiting_mask | bit;
    const BoolExprNode& n = nodes[node_idx];
    switch (n.op) {
        case BoolOp::kConstTrue:
            return true;
        case BoolOp::kConstFalse:
            return false;
        case BoolOp::kLeaf: {
            const bool v = eval_leaf(n.leaf_id);
            return n.invert ? !v : v;
        }
        case BoolOp::kNot: {
            if (n.child_count == 0u) return true;
            if (static_cast<uint32_t>(n.first_child) + static_cast<uint32_t>(n.child_count) > edge_count) return false;
            if (n.child_count == 1u) {
                return !EvaluateBoolExprTree(nodes, node_count, edges, edge_count, edges[n.first_child], eval_leaf, next_vis);
            }
            for (uint16_t i = 0u; i < n.child_count; ++i) {
                if (EvaluateBoolExprTree(nodes, node_count, edges, edge_count, edges[n.first_child + i], eval_leaf, next_vis)) {
                    return false;
                }
            }
            return true;
        }
        case BoolOp::kWrapper: {
            if (n.child_count == 0u) return true;
            if (static_cast<uint32_t>(n.first_child) + static_cast<uint32_t>(n.child_count) > edge_count) return false;
            for (uint16_t i = 0u; i < n.child_count; ++i) {
                if (!EvaluateBoolExprTree(nodes, node_count, edges, edge_count, edges[n.first_child + i], eval_leaf, next_vis)) {
                    return false;
                }
            }
            return true;
        }
        case BoolOp::kAnd: {
            if (static_cast<uint32_t>(n.first_child) + static_cast<uint32_t>(n.child_count) > edge_count) return false;
            for (uint16_t i = 0u; i < n.child_count; ++i) {
                if (!EvaluateBoolExprTree(nodes, node_count, edges, edge_count, edges[n.first_child + i], eval_leaf, next_vis)) {
                    return false;
                }
            }
            return true;
        }
        case BoolOp::kOr: {
            if (static_cast<uint32_t>(n.first_child) + static_cast<uint32_t>(n.child_count) > edge_count) return false;
            for (uint16_t i = 0u; i < n.child_count; ++i) {
                if (EvaluateBoolExprTree(nodes, node_count, edges, edge_count, edges[n.first_child + i], eval_leaf, next_vis)) {
                    return true;
                }
            }
            return false;
        }
        case BoolOp::kNor: {
            if (static_cast<uint32_t>(n.first_child) + static_cast<uint32_t>(n.child_count) > edge_count) return false;
            for (uint16_t i = 0u; i < n.child_count; ++i) {
                if (EvaluateBoolExprTree(nodes, node_count, edges, edge_count, edges[n.first_child + i], eval_leaf, next_vis)) {
                    return false;
                }
            }
            return true;
        }
    }
    return false;
}

template <typename EvalLeafFn>
inline bool EvaluateBoolExprTree(const BoolExprTree& tree, uint16_t root_idx, EvalLeafFn&& eval_leaf) noexcept {
    return EvaluateBoolExprTree(tree.nodes, tree.node_count, tree.edges, tree.edge_count, root_idx, eval_leaf);
}

template <typename EvalLeafFn>
inline bool EvaluateFoldedBoolPlan(const FoldedBoolPlan& plan,
                                   const BoolExprNode* nodes,
                                   uint32_t node_count,
                                   const uint16_t* edges,
                                   uint32_t edge_count,
                                   EvalLeafFn&& eval_leaf) noexcept {
    if (plan.kind == FoldResultKind::kConstTrue) return true;
    if (plan.kind == FoldResultKind::kConstFalse) return false;
    for (uint32_t i = 0u; i < plan.count; ++i) {
        const FoldedBoolItem& it = plan.items[i];
        bool v = false;
        if (it.kind == FoldItemKind::kLeaf) {
            v = eval_leaf(it.leaf_id);
        } else {
            v = EvaluateBoolExprTree(nodes, node_count, edges, edge_count, it.node_idx, eval_leaf);
        }
        if (it.invert) v = !v;
        if (plan.TriggersShortCircuit(v)) {
            return plan.ShortCircuitValue();
        }
    }
    return plan.DefaultReturnValue();
}

template <typename EvalLeafFn>
inline bool EvaluateFoldedBoolPlan(const FoldedBoolPlan& plan,
                                   const BoolExprTree& tree,
                                   EvalLeafFn&& eval_leaf) noexcept {
    return EvaluateFoldedBoolPlan(plan, tree.nodes, tree.node_count, tree.edges, tree.edge_count, eval_leaf);
}

} // namespace ckit::jit

namespace ckit {
using jit::BoolOp;
using jit::FoldResultKind;
using jit::FoldItemKind;
using jit::BoolExprNode;
using jit::BoolExprTree;
using jit::FoldedBoolItem;
using jit::FoldedBoolPlan;
using jit::FlattenAndFoldBoolExpr;
using jit::EvaluateBoolExprTree;
using jit::EvaluateFoldedBoolPlan;
} // namespace ckit
