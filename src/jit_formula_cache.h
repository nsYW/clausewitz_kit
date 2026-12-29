#pragma once

#include "jit_x64.h"
#include <atomic>
#include <memory>
#include <utility>
#include <windows.h>

namespace ckit::jit {

template<class Layout, unsigned IndexBits, uint16_t HotThreshold, int32_t MaxNodes>
class FormulaJitCache {
    static_assert(IndexBits > 0 && IndexBits < 32 && HotThreshold > 0 && MaxNodes > 0);
    static constexpr size_t kSlots = size_t{1} << IndexBits;

    static constexpr uint64_t kRecompileBytes = 4u * 1024u * 1024u;
    static constexpr uint32_t kRetryLimit = 256u * HotThreshold;
    static constexpr uintptr_t kPending = 2u;

    struct Snapshot {
        uintptr_t formula_ptr = 0;
        int64_t base_val = 0;
        uintptr_t nodes_ptr = 0;
        int32_t node_count = 0;
        bool all_constants = false;
        std::unique_ptr<FormulaNodeDesc[]> nodes;

        template<bool ConstantOnly>
        __forceinline bool MatchNode(const uint8_t* const* arr, int32_t i) const noexcept {
            const auto& d = nodes[i];
            const auto* node = arr[i];
            if (reinterpret_cast<uintptr_t>(node) != d.node_ptr ||
                Layout::Trigger(node) != d.trigger_fn) return false;
            const auto* mul = Layout::Multiplier(node);
            const auto* add = Layout::Addend(node);
            if constexpr (ConstantOnly) {
                if (!Layout::IsConstant(mul) || !Layout::IsConstant(add)) return false;
                return ((Layout::Constant(mul) ^ d.mul_const) |
                        (Layout::Constant(add) ^ d.add_const)) == 0;
            } else {
                if (Layout::IsConstant(mul) != d.mul_is_const ||
                    Layout::IsConstant(add) != d.add_is_const ||
                    (d.mul_is_const && Layout::Constant(mul) != d.mul_const) ||
                    (d.add_is_const && Layout::Constant(add) != d.add_const)) return false;
            }
            return true;
        }

        template<bool ConstantOnly>
        __forceinline bool MatchNodes(int32_t count) const noexcept {
            const auto* const* arr = reinterpret_cast<const uint8_t* const*>(nodes_ptr);
            int32_t i = 0;
            if constexpr (ConstantOnly) {
                for (; i + 3 < count; i += 4) {
                    if (!MatchNode<true>(arr, i) || !MatchNode<true>(arr, i + 1) ||
                        !MatchNode<true>(arr, i + 2) || !MatchNode<true>(arr, i + 3)) return false;
                }
            }
            for (; i < count; ++i) {
                if (!MatchNode<ConstantOnly>(arr, i)) return false;
            }
            return true;
        }

        bool Matches(const uint8_t* f, int32_t count) const noexcept {
            if (formula_ptr != reinterpret_cast<uintptr_t>(f) || node_count != count ||
                base_val != Layout::Base(f) || nodes_ptr != Layout::Nodes(f)) return false;
            return all_constants ? MatchNodes<true>(count) : MatchNodes<false>(count);
        }
    };

    struct Retry {
        Snapshot candidate;
        uintptr_t previous = 0;
        uintptr_t retained = 0;
        uint32_t hits = 0;
        uint32_t threshold = HotThreshold;
        uint8_t fast_attempts = 4;
    };

    struct alignas(64) Slot {
        std::atomic<uintptr_t> jit_fn{0};
        SRWLOCK readers = SRWLOCK_INIT;
        Snapshot active;
        std::unique_ptr<Retry> retry;

        uintptr_t Lookup(const uint8_t* f, int32_t count) noexcept {
            if (!TryAcquireSRWLockShared(&readers)) return 0;
            auto fn = jit_fn.load(std::memory_order_acquire);
            if (fn > kPending && !active.Matches(f, count))
                fn = active.formula_ptr == reinterpret_cast<uintptr_t>(f) ? kPending : 0;
            ReleaseSRWLockShared(&readers);
            return fn;
        }

        void PublishReplacement(uintptr_t fn, uintptr_t previous) noexcept {
            AcquireSRWLockExclusive(&readers);
            std::swap(active, retry->candidate);
            retry->retained = previous;
            jit_fn.store(fn, std::memory_order_release);
            ReleaseSRWLockExclusive(&readers);
        }
    };
    static_assert(sizeof(Slot) == 64);

    alignas(64) Slot slots_[kSlots]{};
    alignas(64) std::atomic<uint16_t> hot_[kSlots]{};
    SRWLOCK writer_ = SRWLOCK_INIT;
    std::atomic<uint64_t> compiled_{0};
    uint64_t recompile_bytes_ = 0;

    static bool Capture(Snapshot& out, const uint8_t* f) {
        const auto base_val = Layout::Base(f);
        const auto nodes_p = Layout::Nodes(f);
        const auto count = Layout::Count(f);
        if (count <= 0 || count > MaxNodes || !Layout::ValidAddress(nodes_p)) return false;
        if (!out.nodes || out.node_count < count)
            out.nodes = std::make_unique<FormulaNodeDesc[]>(count);
        bool all_constants = true;
        const auto* const* arr = reinterpret_cast<const uint8_t* const*>(nodes_p);
        for (int32_t i = 0; i < count; ++i) {
            const auto* node = arr[i];
            if (!Layout::ValidAddress(reinterpret_cast<uintptr_t>(node))) return false;
            const auto trig = Layout::Trigger(node);
            if (!Layout::ValidTrigger(trig)) return false;
            auto& nd = out.nodes[i];
            nd.node_ptr = reinterpret_cast<uintptr_t>(node);
            nd.trigger_fn = trig;
            const auto* mul = Layout::Multiplier(node);
            nd.mul_is_const = Layout::IsConstant(mul);
            if (nd.mul_is_const) nd.mul_const = Layout::Constant(mul);
            else {
                all_constants = false;
                nd.mul_sv_ptr = reinterpret_cast<uintptr_t>(mul);
            }
            const auto* add = Layout::Addend(node);
            nd.add_is_const = Layout::IsConstant(add);
            if (nd.add_is_const) nd.add_const = Layout::Constant(add);
            else {
                all_constants = false;
                nd.add_sv_ptr = reinterpret_cast<uintptr_t>(add);
            }
        }
        out.formula_ptr = reinterpret_cast<uintptr_t>(f);
        out.base_val = base_val;
        out.nodes_ptr = nodes_p;
        out.node_count = count;
        out.all_constants = all_constants;
        return true;
    }

    static uintptr_t Compile(const Snapshot& input) {
        FormulaDesc desc{};
        desc.base_val = input.base_val;
        Layout::BindRuntime(desc);
        desc.nodes = input.nodes.get();
        desc.node_count = static_cast<uint32_t>(input.node_count);
        return reinterpret_cast<uintptr_t>(CompileFormulaToX64(desc));
    }

    template<class Session>
    uintptr_t RetryLocked(Slot& sl, const uint8_t* f, int32_t count,
                          const Session& session, uint64_t epoch) {
        const auto state = sl.jit_fn.load(std::memory_order_relaxed);
        if (state < kPending || sl.active.formula_ptr != reinterpret_cast<uintptr_t>(f) ||
            session.read_epoch() != epoch) return 0;
        if (sl.active.Matches(f, count)) {
            if (state != kPending) return state;
            sl.jit_fn.store(sl.retry->previous, std::memory_order_release);
            return sl.retry->previous;
        }
        if (state != kPending && sl.retry && sl.retry->retained &&
            sl.retry->candidate.Matches(f, count)) {
            const auto fn = sl.retry->retained;
            sl.PublishReplacement(fn, state);
            return fn;
        }
        if (recompile_bytes_ >= kRecompileBytes) {
            if (state == kPending) sl.jit_fn.store(sl.retry->previous, std::memory_order_release);
            return 0;
        }
        if (!sl.retry) sl.retry = std::make_unique<Retry>();
        auto& r = *sl.retry;
        if (state != kPending || !r.candidate.Matches(f, count)) {
            if (state != kPending) r.previous = state;
            else sl.jit_fn.store(r.previous, std::memory_order_release);
            r.retained = 0;
            if (!Capture(r.candidate, f)) return 0;
            r.hits = 0;
            sl.jit_fn.store(kPending, std::memory_order_release);
        }
        if (++r.hits < r.threshold) return 0;

        sl.jit_fn.store(r.previous, std::memory_order_release);
        if (session.read_epoch() != epoch) return 0;
        if (r.fast_attempts) --r.fast_attempts;
        if (!r.fast_attempts && r.threshold < kRetryLimit) r.threshold *= 2u;
        const uint64_t before = GetJitBytesEmitted();
        const uintptr_t fn = Compile(r.candidate);
        if (!fn) return 0;
        recompile_bytes_ += GetJitBytesEmitted() - before;
        if (session.read_epoch() != epoch || !r.candidate.Matches(f, count)) return 0;
        sl.PublishReplacement(fn, r.previous);
        compiled_.fetch_add(1u, std::memory_order_relaxed);
        return fn;
    }

    template<class Session>
    __declspec(noinline) JitFormulaFn RetryChanged(Slot& sl, const uint8_t* f, int32_t count,
                                                   const Session& session, uint64_t epoch) noexcept {
        if (!TryAcquireSRWLockExclusive(&writer_)) return nullptr;
        uintptr_t fn = 0;
        try {
            fn = RetryLocked(sl, f, count, session, epoch);
        } catch (...) {
        }
        ReleaseSRWLockExclusive(&writer_);
        return fn && session.read_epoch() == epoch ? reinterpret_cast<JitFormulaFn>(fn) : nullptr;
    }

    template<class Session>
    __declspec(noinline) bool CompileHot(const uint8_t* f, size_t idx, const Session& session, uint64_t epoch) noexcept {
        auto& hits = hot_[idx];
        if (hits.load(std::memory_order_relaxed) >= HotThreshold ||
            hits.fetch_add(1u, std::memory_order_relaxed) + 1u != HotThreshold) return false;
        AcquireSRWLockExclusive(&writer_);
        auto& sl = slots_[idx];
        if (sl.jit_fn.load(std::memory_order_relaxed) == 0u && session.read_epoch() == epoch) {
            uintptr_t fn = 1u;
            try {
                if (Capture(sl.active, f)) {
                    if (const auto code = Compile(sl.active)) {
                        fn = code;
                        compiled_.fetch_add(1u, std::memory_order_relaxed);
                    }
                }
            } catch (...) {
            }
            if (fn == 1u) sl.active.nodes.reset();
            sl.jit_fn.store(fn, std::memory_order_release);
        }
        ReleaseSRWLockExclusive(&writer_);
        return true;
    }

public:
    template<class Session>
    __forceinline JitFormulaFn Lookup(const uint8_t* f, int32_t count, const Session& session, uint64_t epoch) noexcept {
        const auto fp = reinterpret_cast<uintptr_t>(f);
        const size_t idx = static_cast<size_t>(((fp >> 4) * 0x9E3779B97F4A7C15ULL) >> (64 - IndexBits));
        auto& sl = slots_[idx];
        auto state = sl.jit_fn.load(std::memory_order_acquire);
        if (state > kPending || (state == 0u && CompileHot(f, idx, session, epoch))) {
            state = sl.Lookup(f, count);
            if (state > kPending)
                return session.read_epoch() == epoch ? reinterpret_cast<JitFormulaFn>(state) : nullptr;
        }
        return state == kPending ? RetryChanged(sl, f, count, session, epoch) : nullptr;
    }

    void Reset() noexcept {
        AcquireSRWLockExclusive(&writer_);
        for (size_t i = 0; i < kSlots; ++i) {
            auto& sl = slots_[i];
            AcquireSRWLockExclusive(&sl.readers);
            sl.jit_fn.store(0u, std::memory_order_release);
            sl.active.nodes.reset();
            sl.retry.reset();
            ReleaseSRWLockExclusive(&sl.readers);
            hot_[i].store(0u, std::memory_order_relaxed);
        }
        ReleaseSRWLockExclusive(&writer_);
    }

    uint64_t CompiledCount() const noexcept { return compiled_.load(std::memory_order_relaxed); }

    void SeedForTest(size_t i, uintptr_t fn, uint16_t hits) noexcept {
        slots_[i].jit_fn.store(fn, std::memory_order_release);
        hot_[i].store(hits, std::memory_order_relaxed);
    }

    bool IsColdForTest(size_t i) const noexcept {
        return slots_[i].jit_fn.load(std::memory_order_acquire) == 0u &&
               hot_[i].load(std::memory_order_relaxed) == 0u;
    }
};

}
