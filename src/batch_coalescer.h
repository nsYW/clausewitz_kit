#pragma once
// Nestable batch coalescers, Phreak same-frame annihilation staging, and 64-domain topological DAG coalescer.

#include <algorithm>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <type_traits>

namespace ckit::batch {

// Main-thread nestable dirty-flag coalescer; flushes once on outermost Scope exit.
class NestableBatchCoalescer {
public:
    using FlushFn = void(*)(void* ctx);

    explicit NestableBatchCoalescer(FlushFn flush_fn = nullptr, void* ctx = nullptr) noexcept
        : flush_fn_(flush_fn), ctx_(ctx) {}

    void SetFlushCallback(FlushFn flush_fn, void* ctx = nullptr) noexcept {
        flush_fn_ = flush_fn;
        ctx_      = ctx;
    }

    void Begin() noexcept {
        ++depth_;
    }

    bool TryDefer() noexcept {
        if (in_flush_) return false;
        if (depth_ > 0u) {
            dirty_ = true;
            ++coalesced_count_;
            return true;
        }
        return false;
    }

    void End() {
        if (depth_ == 0u) return;
        --depth_;
        if (depth_ == 0u && dirty_) {
            dirty_ = false;
            ++flush_count_;
            if (flush_fn_ && !in_flush_) {
                struct FlushGuard {
                    bool& flag;
                    explicit FlushGuard(bool& f) noexcept : flag(f) { flag = true; }
                    ~FlushGuard() noexcept { flag = false; }
                    FlushGuard(const FlushGuard&) = delete;
                    FlushGuard& operator=(const FlushGuard&) = delete;
                } guard(in_flush_);
                flush_fn_(ctx_);
            }
        }
    }

    [[nodiscard]] uint32_t Depth() const noexcept { return depth_; }
    [[nodiscard]] bool IsActive() const noexcept { return depth_ > 0u; }
    [[nodiscard]] bool IsInFlush() const noexcept { return in_flush_; }
    [[nodiscard]] uint64_t CoalescedCount() const noexcept { return coalesced_count_; }
    [[nodiscard]] uint64_t FlushCount() const noexcept { return flush_count_; }

    class Scope {
    public:
        explicit Scope(NestableBatchCoalescer& c) noexcept : c_(c) { c_.Begin(); }
        ~Scope() { c_.End(); }
        Scope(const Scope&) = delete;
        Scope& operator=(const Scope&) = delete;
    private:
        NestableBatchCoalescer& c_;
    };

private:
    FlushFn  flush_fn_        = nullptr;
    void*    ctx_             = nullptr;
    uint32_t depth_           = 0u;
    bool     dirty_           = false;
    bool     in_flush_        = false;
    uint64_t coalesced_count_ = 0u;
    uint64_t flush_count_     = 0u;
};

// RAII guard for native engine nestable scopes; checks optional re-entrancy predicate.
class NativeScopeGuard {
public:
    using FnVoid      = void(*)();
    using FnCanEnter  = bool(*)();

    NativeScopeGuard(FnVoid begin_fn, FnVoid end_fn, FnCanEnter can_enter = nullptr) noexcept
        : end_fn_(end_fn) {
        if (begin_fn && end_fn && (!can_enter || can_enter())) {
            begin_fn();
            engaged_ = true;
        }
    }

    ~NativeScopeGuard() {
        if (engaged_ && end_fn_) {
            end_fn_();
        }
    }

    [[nodiscard]] bool Engaged() const noexcept { return engaged_; }

    NativeScopeGuard(const NativeScopeGuard&) = delete;
    NativeScopeGuard& operator=(const NativeScopeGuard&) = delete;

private:
    FnVoid end_fn_  = nullptr;
    bool   engaged_ = false;
};

// Main-thread/thread_local re-entrant deferred rebuild coalescer (zero heap/atomics).
class ScopedDeferredCoalescer {
public:
    using PlainFn = void(*)();
    using FlushFn = void(*)(void* ctx);

    explicit ScopedDeferredCoalescer(PlainFn flush_fn = nullptr) noexcept
        : plain_flush_fn_(flush_fn) {}

    ScopedDeferredCoalescer(FlushFn flush_fn, void* ctx) noexcept
        : ctx_flush_fn_(flush_fn), ctx_(ctx) {}

    void SetFlushCallback(PlainFn flush_fn) noexcept {
        plain_flush_fn_ = flush_fn;
        ctx_flush_fn_   = nullptr;
        ctx_            = nullptr;
    }

    void SetFlushCallback(FlushFn flush_fn, void* ctx) noexcept {
        ctx_flush_fn_   = flush_fn;
        ctx_            = ctx;
        plain_flush_fn_ = nullptr;
    }

    void Enter() noexcept {
        ++depth_;
    }

    template <typename Fn>
    bool DeferOrRun(Fn&& fn) {
        if (!in_flush_ && depth_ > 0u) {
            dirty_ = true;
            ++saved_count_;
            if constexpr (std::is_convertible_v<std::decay_t<Fn>, PlainFn>) {
                if (!ctx_flush_fn_ && !plain_flush_fn_) {
                    deferred_plain_fn_ = static_cast<PlainFn>(fn);
                }
            }
            return true;
        }
        fn();
        return false;
    }

    bool FlushNow() {
        if (!dirty_ || in_flush_) return false;
        dirty_ = false;
        if (ctx_flush_fn_) {
            ++flush_count_;
            FlushGuard guard(in_flush_);
            ctx_flush_fn_(ctx_);
            return true;
        }
        if (plain_flush_fn_) {
            ++flush_count_;
            FlushGuard guard(in_flush_);
            plain_flush_fn_();
            return true;
        }
        if (deferred_plain_fn_) {
            ++flush_count_;
            FlushGuard guard(in_flush_);
            PlainFn fn = deferred_plain_fn_;
            deferred_plain_fn_ = nullptr;
            fn();
            return true;
        }
        return false;
    }

    template <typename Fn>
    bool FlushNow(Fn&& flush_fn) {
        if (!dirty_ || in_flush_) return false;
        dirty_ = false;
        deferred_plain_fn_ = nullptr;
        ++flush_count_;
        FlushGuard guard(in_flush_);
        flush_fn();
        return true;
    }

    void Leave() {
        if (depth_ == 0u) return;
        --depth_;
        if (depth_ == 0u && dirty_) {
            (void)FlushNow();
        }
    }

    template <typename Fn>
    void Leave(Fn&& flush_fn) {
        if (depth_ == 0u) return;
        --depth_;
        if (depth_ == 0u && dirty_) {
            (void)FlushNow(static_cast<Fn&&>(flush_fn));
        }
    }

    [[nodiscard]] uint32_t Depth() const noexcept { return depth_; }
    [[nodiscard]] bool     IsActive() const noexcept { return depth_ > 0u; }
    [[nodiscard]] bool     IsDirty() const noexcept { return dirty_; }
    [[nodiscard]] bool     IsInFlush() const noexcept { return in_flush_; }
    [[nodiscard]] uint64_t SavedCount() const noexcept { return saved_count_; }
    [[nodiscard]] uint64_t saved_count() const noexcept { return saved_count_; }
    [[nodiscard]] uint64_t FlushCount() const noexcept { return flush_count_; }

    void ResetStats() noexcept {
        saved_count_ = 0u;
        flush_count_ = 0u;
    }

    class Scope {
    public:
        explicit Scope(ScopedDeferredCoalescer& c) noexcept : c_(c) { c_.Enter(); }
        ~Scope() { c_.Leave(); }
        Scope(const Scope&) = delete;
        Scope& operator=(const Scope&) = delete;
    private:
        ScopedDeferredCoalescer& c_;
    };

private:
    struct FlushGuard {
        bool& flag;
        explicit FlushGuard(bool& f) noexcept : flag(f) { flag = true; }
        ~FlushGuard() noexcept { flag = false; }
        FlushGuard(const FlushGuard&) = delete;
        FlushGuard& operator=(const FlushGuard&) = delete;
    };

    FlushFn  ctx_flush_fn_      = nullptr;
    void*    ctx_               = nullptr;
    PlainFn  plain_flush_fn_    = nullptr;
    PlainFn  deferred_plain_fn_ = nullptr;
    uint32_t depth_             = 0u;
    bool     dirty_             = false;
    bool     in_flush_          = false;
    uint64_t saved_count_       = 0u;
    uint64_t flush_count_       = 0u;
};

// Phreak same-frame annihilation algebra: Insert o Delete = None; deterministic ascending entity_id drain.
enum class PhreakOp : uint8_t {
    None   = 0u,
    Insert = 1u,
    Update = 2u,
    Delete = 3u
};

[[nodiscard]] constexpr PhreakOp ComposePhreakOp(PhreakOp prev, PhreakOp next) noexcept {
    if (prev == PhreakOp::None) return next;
    if (next == PhreakOp::None) return prev;
    switch (prev) {
        case PhreakOp::Insert:
            if (next == PhreakOp::Delete) return PhreakOp::None; // Insert o Delete = bottom (annihilate)
            return PhreakOp::Insert;                             // Insert o {Insert, Update} = Insert
        case PhreakOp::Update:
            return (next == PhreakOp::Delete) ? PhreakOp::Delete : PhreakOp::Update;
        case PhreakOp::Delete:
            return (next == PhreakOp::Delete) ? PhreakOp::Delete : PhreakOp::Update;
        case PhreakOp::None:
        default:
            return next;
    }
}

template <size_t kCapacity = 256u>
class PhreakStagingTable {
    static_assert((kCapacity & (kCapacity - 1u)) == 0u && kCapacity >= 16u,
                  "PhreakStagingTable kCapacity must be a power of two >= 16");

public:
    static constexpr uint32_t kEmptyKey = 0xFFFFFFFFu;

    struct StagedItem {
        uint32_t entity_id = kEmptyKey;
        PhreakOp op        = PhreakOp::None;
    };

    void Clear() noexcept {
        for (size_t i = 0u; i < kCapacity; ++i) {
            slots_[i].entity_id = kEmptyKey;
            slots_[i].op        = PhreakOp::None;
        }
        active_count_ = 0u;
    }

    bool Stage(uint32_t entity_id, PhreakOp op) noexcept {
        if (entity_id == kEmptyKey || op == PhreakOp::None) return true;
        uint32_t pos = HashId(entity_id) & kMask;
        size_t first_free = kCapacity;
        for (size_t probe = 0u; probe < kCapacity; ++probe) {
            StagedItem& s = slots_[pos];
            if (s.entity_id == entity_id) {
                const PhreakOp combined = ComposePhreakOp(s.op, op);
                if (combined == PhreakOp::None) {
                    s.op = PhreakOp::None;
                    if (active_count_ > 0u) --active_count_;
                    ++annihilated_count_;
                } else {
                    if (s.op == PhreakOp::None) ++active_count_;
                    s.op = combined;
                }
                ++staged_count_;
                return true;
            }
            if (s.entity_id == kEmptyKey) {
                const size_t target = (first_free < kCapacity) ? first_free : static_cast<size_t>(pos);
                slots_[target].entity_id = entity_id;
                slots_[target].op        = op;
                ++active_count_;
                ++staged_count_;
                return true;
            }
            if (s.op == PhreakOp::None && first_free == kCapacity) {
                first_free = pos;
            }
            pos = (pos + 1u) & kMask;
        }
        if (first_free < kCapacity) {
            slots_[first_free].entity_id = entity_id;
            slots_[first_free].op        = op;
            ++active_count_;
            ++staged_count_;
            return true;
        }
        return false;
    }

    template <typename EmitFn>
    uint32_t DrainSorted(EmitFn&& emit_fn) {
        if (active_count_ == 0u) {
            Clear();
            return 0u;
        }
        StagedItem sorted[kCapacity]{};
        uint32_t n = 0u;
        for (size_t i = 0u; i < kCapacity; ++i) {
            if (slots_[i].entity_id != kEmptyKey && slots_[i].op != PhreakOp::None) {
                sorted[n++] = slots_[i];
            }
            slots_[i].entity_id = kEmptyKey;
            slots_[i].op        = PhreakOp::None;
        }
        active_count_ = 0u;
        std::sort(sorted, sorted + n, [](const StagedItem& a, const StagedItem& b) noexcept {
            return a.entity_id < b.entity_id;
        });
        for (uint32_t i = 0u; i < n; ++i) {
            emit_fn(sorted[i].entity_id, sorted[i].op);
        }
        return n;
    }

    [[nodiscard]] PhreakOp Lookup(uint32_t entity_id) const noexcept {
        if (entity_id == kEmptyKey) return PhreakOp::None;
        uint32_t pos = HashId(entity_id) & kMask;
        for (size_t probe = 0u; probe < kCapacity; ++probe) {
            const StagedItem& s = slots_[pos];
            if (s.entity_id == entity_id) return s.op;
            if (s.entity_id == kEmptyKey) return PhreakOp::None;
            pos = (pos + 1u) & kMask;
        }
        return PhreakOp::None;
    }

    [[nodiscard]] uint32_t ActiveCount() const noexcept { return active_count_; }
    [[nodiscard]] uint64_t StagedCount() const noexcept { return staged_count_; }
    [[nodiscard]] uint64_t AnnihilatedCount() const noexcept { return annihilated_count_; }

private:
    static constexpr uint32_t kMask = static_cast<uint32_t>(kCapacity - 1u);

    static uint32_t HashId(uint32_t x) noexcept {
        x ^= x >> 16u;
        x *= 0x7FEB352Du;
        x ^= x >> 15u;
        x *= 0x846CA68Bu;
        x ^= x >> 16u;
        return x;
    }

    StagedItem slots_[kCapacity]{};
    uint32_t   active_count_      = 0u;
    uint64_t   staged_count_      = 0u;
    uint64_t   annihilated_count_ = 0u;
};

// 64-domain topological DAG coalescer (u < v) with O(1) ancestor ReadBarrier and ascending entity flush.
class TemporalCascadeCoalescer {
public:
    static constexpr uint32_t kMaxDomains  = 64u;
    static constexpr uint32_t kMaxEntities = 1024u;
    static constexpr uint32_t kEntityWords = kMaxEntities / 64u;

    using GlobalFlushFn = void(*)(void* ctx);
    using EntityFlushFn = void(*)(void* ctx, uint32_t entity_id);

    struct Domain {
        GlobalFlushFn global_flush     = nullptr;
        EntityFlushFn entity_flush     = nullptr;
        void*         ctx              = nullptr;
        uint64_t      dirty_bits[kEntityWords]{};
        uint8_t       is_entity_scoped = 0u;
        uint8_t       in_flush         = 0u;
    };

    TemporalCascadeCoalescer() noexcept {
        Reset();
    }

    void Reset() noexcept {
        dirty_domains_   = 0ULL;
        in_flush_mask_   = 0ULL;
        depth_           = 0u;
        native_locked_   = 0u;
        coalesced_count_ = 0ULL;
        flush_count_     = 0ULL;
        for (uint32_t i = 0u; i < kMaxDomains; ++i) {
            anc_mask_[i] = (1ULL << i);
            domains_[i]  = Domain{};
        }
        staging_.Clear();
    }

    bool RegisterGlobalDomain(uint32_t dom_id, GlobalFlushFn flush_fn, void* ctx = nullptr) noexcept {
        if (dom_id >= kMaxDomains) return false;
        Domain& d = domains_[dom_id];
        d.global_flush     = flush_fn;
        d.entity_flush     = nullptr;
        d.ctx              = ctx;
        d.is_entity_scoped = 0u;
        d.in_flush         = 0u;
        in_flush_mask_    &= ~(1ULL << dom_id);
        return true;
    }

    bool RegisterEntityDomain(uint32_t dom_id, EntityFlushFn flush_fn, void* ctx = nullptr) noexcept {
        if (dom_id >= kMaxDomains) return false;
        Domain& d = domains_[dom_id];
        d.global_flush     = nullptr;
        d.entity_flush     = flush_fn;
        d.ctx              = ctx;
        d.is_entity_scoped = 1u;
        d.in_flush         = 0u;
        in_flush_mask_    &= ~(1ULL << dom_id);
        std::memset(d.dirty_bits, 0, sizeof(d.dirty_bits));
        return true;
    }

    // Requires upstream_dom < downstream_dom to enforce DAG acyclicity.
    bool AddDependency(uint32_t upstream_dom, uint32_t downstream_dom) noexcept {
        if (upstream_dom >= downstream_dom || downstream_dom >= kMaxDomains) return false;
        anc_mask_[downstream_dom] |= anc_mask_[upstream_dom];
        const uint64_t down_bit = (1ULL << downstream_dom);
        for (uint32_t k = downstream_dom + 1u; k < kMaxDomains; ++k) {
            if ((anc_mask_[k] & down_bit) != 0ULL) {
                anc_mask_[k] |= anc_mask_[downstream_dom];
            }
        }
        return true;
    }

    void Enter() noexcept { ++depth_; }

    void Leave() noexcept {
        if (depth_ == 0u) return;
        --depth_;
        if (depth_ == 0u && dirty_domains_ != 0ULL) {
            FlushMaskTopoOrder(~0ULL);
        }
    }

    __forceinline void ReadBarrier(uint32_t dom_id) noexcept {
        if (dom_id >= kMaxDomains) [[unlikely]] return;
        const uint64_t need = dirty_domains_ & anc_mask_[dom_id];
        if (need == 0ULL) [[likely]] return;
        FlushMaskTopoOrder(anc_mask_[dom_id]);
    }

    __forceinline bool TryCoalesce(uint32_t dom_id, uint32_t entity_id = 0xFFFFFFFFu) noexcept {
        if (dom_id >= kMaxDomains || depth_ == 0u || domains_[dom_id].in_flush != 0u) {
            return false;
        }
        Domain& d = domains_[dom_id];
        if (d.is_entity_scoped != 0u) {
            if (entity_id >= kMaxEntities) return false;
            d.dirty_bits[entity_id >> 6u] |= (1ULL << (entity_id & 63u));
        }
        dirty_domains_ |= (1ULL << dom_id);
        ++coalesced_count_;
        return true;
    }

    void FlushMaskTopoOrder(uint64_t allowed_mask) noexcept {
        for (;;) {
            const uint64_t pending = dirty_domains_ & allowed_mask & ~in_flush_mask_;
            if (pending == 0ULL) break;
            const uint32_t id = static_cast<uint32_t>(std::countr_zero(pending));
            const uint64_t bit = (1ULL << id);
            Domain& d = domains_[id];
            dirty_domains_ &= ~bit;
            in_flush_mask_ |= bit;
            d.in_flush = 1u;
            ++flush_count_;
            if (d.is_entity_scoped != 0u && d.entity_flush != nullptr) {
                for (uint32_t w = 0u; w < kEntityWords; ++w) {
                    uint64_t bits = d.dirty_bits[w];
                    d.dirty_bits[w] = 0ULL;
                    while (bits != 0ULL) {
                        const uint32_t b = static_cast<uint32_t>(std::countr_zero(bits));
                        bits &= (bits - 1ULL);
                        d.entity_flush(d.ctx, (w << 6u) | b);
                    }
                }
            } else if (d.global_flush != nullptr) {
                d.global_flush(d.ctx);
            }
            d.in_flush = 0u;
            in_flush_mask_ &= ~bit;
        }
    }

    void FlushAll() noexcept {
        if (dirty_domains_ != 0ULL) {
            FlushMaskTopoOrder(~0ULL);
        }
    }

    bool StageMutation(uint32_t entity_id, PhreakOp op) noexcept {
        return staging_.Stage(entity_id, op);
    }

    template <typename EmitFn>
    uint32_t DrainMutationsSorted(EmitFn&& emit_fn) {
        return staging_.DrainSorted(static_cast<EmitFn&&>(emit_fn));
    }

    [[nodiscard]] PhreakStagingTable<256u>&       Staging() noexcept { return staging_; }
    [[nodiscard]] const PhreakStagingTable<256u>& Staging() const noexcept { return staging_; }

    void SetNativeLocked(bool locked) noexcept { native_locked_ = locked ? 1u : 0u; }
    [[nodiscard]] bool     IsNativeLocked() const noexcept { return native_locked_ != 0u; }
    [[nodiscard]] uint32_t Depth() const noexcept { return depth_; }
    [[nodiscard]] bool     IsActive() const noexcept { return depth_ > 0u; }
    [[nodiscard]] uint64_t DirtyDomainsMask() const noexcept { return dirty_domains_; }
    [[nodiscard]] uint64_t AncestorMask(uint32_t dom_id) const noexcept {
        return (dom_id < kMaxDomains) ? anc_mask_[dom_id] : 0ULL;
    }
    [[nodiscard]] uint64_t CoalescedCount() const noexcept { return coalesced_count_; }
    [[nodiscard]] uint64_t FlushCount() const noexcept { return flush_count_; }

    class Scope {
    public:
        explicit Scope(TemporalCascadeCoalescer& c) noexcept : c_(c) { c_.Enter(); }
        ~Scope() noexcept { c_.Leave(); }
        Scope(const Scope&) = delete;
        Scope& operator=(const Scope&) = delete;
    private:
        TemporalCascadeCoalescer& c_;
    };

private:
    uint64_t                 dirty_domains_   = 0ULL;
    uint64_t                 in_flush_mask_   = 0ULL;
    uint32_t                 depth_           = 0u;
    uint32_t                 native_locked_   = 0u;
    uint64_t                 coalesced_count_ = 0ULL;
    uint64_t                 flush_count_     = 0ULL;
    uint64_t                 anc_mask_[kMaxDomains]{};
    Domain                   domains_[kMaxDomains]{};
    PhreakStagingTable<256u> staging_{};
};

} // namespace ckit::batch

namespace ckit {
using batch::ScopedDeferredCoalescer;
using batch::PhreakOp;
using batch::ComposePhreakOp;
using batch::PhreakStagingTable;
using batch::TemporalCascadeCoalescer;
} // namespace ckit
