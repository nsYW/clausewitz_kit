#pragma once
// -----------------------------------------------------------------------------
// clausewitz_kit: Nestable Batch Coalescer & External Scope RAII Guards.
// Coalesces O(K * N) synchronous cascades (e.g. civil-war mass country creation,
// theatre rebuilds, targeted decision refreshes) into a single O(1 * N) flush.
// -----------------------------------------------------------------------------

#include <cstdint>
#include <type_traits>

namespace ckit::batch {

// Main-thread nestable dirty-flag coalescer.
// Calls `flush_fn(ctx)` once when the outermost Scope exits and >= 1 MarkDirty() occurred.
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

    // Returns true if deferred (inside active batch), false if caller should execute immediately.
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

// Strict RAII wrapper for native engine nestable scopes (such as HOI4's
// BeginOccupationBundle 0xf6fd90 / EndOccupationBundle 0xf75440).
// Checks optional re-entrancy guard before entering/exiting to prevent engine fatal-lock errors.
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

// Re-entrant depth-tracked deferred rebuild coalescer.
// Collapses repeated O(N) rebuild cascades inside nested scopes into a single flush.
//
// Usage patterns (zero heap allocation, zero atomics — intended for main-thread / thread_local):
//   1. Bound callback:
//        ScopedDeferredCoalescer c(&RebuildDirtyAreas);
//        { ScopedDeferredCoalescer::Scope g(c); c.DeferOrRun(&RebuildDirtyAreas); }
//   2. Auto-captured plain function / captureless lambda via DeferOrRun(fn):
//        ScopedDeferredCoalescer c;
//        c.Enter();
//        c.DeferOrRun(orig_rebuild_fn);  // deferred, increments saved_count
//        c.FlushNow();                   // optional mid-batch flush (e.g. before script on_actions)
//        c.Leave();                      // flushes once on outermost exit if dirty
//   3. Capturing lambda with explicit flush callable:
//        c.Enter();
//        c.DeferOrRun([&]() { mgr->Rebuild(); });
//        c.Leave([&]() { mgr->Rebuild(); });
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

    // Defers execution when inside an active batch scope (depth > 0 and not currently flushing),
    // marking dirty and incrementing saved_count. Otherwise invokes `fn()` immediately.
    // Returns true if deferred, false if executed immediately.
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

    // Immediately flushes any pending deferred rebuild (e.g. before mod on_actions scripts
    // observe engine state mid-batch). Returns true if a flush executed.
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

} // namespace ckit::batch

namespace ckit {
using batch::ScopedDeferredCoalescer;
} // namespace ckit
