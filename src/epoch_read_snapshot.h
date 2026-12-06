#pragma once
// -----------------------------------------------------------------------------
// clausewitz_kit: 64-Byte Aligned Epoch-Stamped Dense Read Snapshot
// Immutable strategic-query snapshot container (e.g., country strength,
// diplomacy, threat, supply arrays) with O(1) epoch invalidation, deterministic
// ascending-index rebuild, cache-line-aligned contiguous backing storage, and
// double-blind equivalence verification.
// 100% standard C++20, header-only, Win7-safe, MP & Ironman deterministic.
// -----------------------------------------------------------------------------

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <new>
#include <span>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

namespace ckit {

namespace detail {

template <typename T, size_t Alignment>
class AlignedAllocator {
    static_assert(Alignment >= alignof(void*) && (Alignment & (Alignment - 1u)) == 0u,
                  "AlignedAllocator Alignment must be a power of 2 >= alignof(void*)");

public:
    using value_type = T;
    static constexpr size_t kAlignment = (Alignment > alignof(T)) ? Alignment : alignof(T);

    template <typename U>
    struct rebind {
        using other = AlignedAllocator<U, Alignment>;
    };

    constexpr AlignedAllocator() noexcept = default;

    template <typename U>
    constexpr AlignedAllocator(const AlignedAllocator<U, Alignment>&) noexcept {}

    [[nodiscard]] T* allocate(size_t n) {
        if (n == 0u) {
            return nullptr;
        }
        if (n > (std::numeric_limits<size_t>::max)() / sizeof(T)) {
            throw std::bad_alloc();
        }
        const size_t bytes = n * sizeof(T);
        return static_cast<T*>(::operator new(bytes, std::align_val_t{kAlignment}));
    }

    void deallocate(T* p, size_t) noexcept {
        if (p != nullptr) {
            ::operator delete(p, std::align_val_t{kAlignment});
        }
    }

    template <typename U>
    [[nodiscard]] constexpr bool operator==(const AlignedAllocator<U, Alignment>&) const noexcept {
        return true;
    }

    template <typename U>
    [[nodiscard]] constexpr bool operator!=(const AlignedAllocator<U, Alignment>&) const noexcept {
        return false;
    }
};

template <typename T>
struct DefaultSnapshotEqual {
    [[nodiscard]] bool operator()(const T& a, const T& b) const noexcept {
        if constexpr (requires(const T& x, const T& y) { { x == y } -> std::convertible_to<bool>; }) {
            return static_cast<bool>(a == b);
        } else {
            static_assert(std::has_unique_object_representations_v<T>,
                          "EpochReadSnapshot::verify_against requires operator==, a custom EqFn, "
                          "or a T with unique object representations (no padding/floating-point).");
            return std::memcmp(&a, &b, sizeof(T)) == 0;
        }
    }
};

} // namespace detail

struct EpochReadSnapshotStats {
    uint64_t rebuilds          = 0u;
    uint64_t invalidations     = 0u;
    uint64_t verify_checks     = 0u;
    uint64_t verify_mismatches = 0u;
};

// Concurrency contract (Single-Writer / Quiescent-Read Phase):
// - `bump_epoch()` / `invalidate()` are lock-free and safe from any mutation hook.
// - `rebuild()` / `ensure_fresh()` / `clear()` / `reserve()` must execute on a single
//   writer thread while no concurrent reader is dereferencing `data_` / `view()`.
// - Lock-free concurrent reads (`view()`, `operator[]`, `at()`, `try_at()`, `is_fresh()`)
//   are safe during quiescent read phases once `rebuild()` publishes `built_epoch_` with
//   release semantics.
template <typename T>
class alignas(64) EpochReadSnapshot {
    static_assert(std::is_default_constructible_v<T>,
                  "EpochReadSnapshot<T> requires T to be default-constructible");

public:
    using value_type     = T;
    using allocator_type = detail::AlignedAllocator<T, 64u>;
    using Stats          = EpochReadSnapshotStats;

    static constexpr size_t kAlignment = allocator_type::kAlignment;

    EpochReadSnapshot() noexcept = default;
    EpochReadSnapshot(const EpochReadSnapshot&) = delete;
    EpochReadSnapshot& operator=(const EpochReadSnapshot&) = delete;

    // O(1) epoch invalidation. Safe to call from any mutation hook.
    void bump_epoch() noexcept {
        uint64_t next = epoch_.fetch_add(1u, std::memory_order_acq_rel) + 1u;
        if (next == 0u) [[unlikely]] {
            // Skip sentinel epoch 0 on 64-bit wraparound.
            epoch_.fetch_add(1u, std::memory_order_acq_rel);
        }
        stats_invalidations_.fetch_add(1u, std::memory_order_relaxed);
    }

    // Alias for bump_epoch().
    void invalidate() noexcept {
        bump_epoch();
    }

    // Rebuilds the dense 64-byte-aligned snapshot array in deterministic ascending
    // index order [0 .. count - 1] and stamps built_epoch_ to the observed epoch.
    // Clears built_epoch_ to 0 before mutating `data_` so any thrown exception leaves
    // the snapshot cleanly stale.
    // Supports either `T fn(size_t idx)` or `void fn(size_t idx, T& out)`.
    template <typename FillFn>
    void rebuild(size_t count, FillFn&& fn) {
        built_epoch_.store(0u, std::memory_order_release);
        const uint64_t target_epoch = epoch_.load(std::memory_order_acquire);
        data_.resize(count);
        for (size_t i = 0u; i < count; ++i) {
            if constexpr (std::is_invocable_v<FillFn&, size_t, T&>) {
                data_[i] = T{};
                fn(i, data_[i]);
            } else {
                static_assert(std::is_invocable_r_v<T, FillFn&, size_t>,
                              "EpochReadSnapshot::rebuild FillFn must be invocable as "
                              "T(size_t) or void(size_t, T&)");
                data_[i] = fn(i);
            }
        }
        built_epoch_.store(target_epoch, std::memory_order_release);
        stats_rebuilds_.fetch_add(1u, std::memory_order_relaxed);
    }

    // Lazy rebuild helper: rebuilds only if stale (or if element count changed).
    // Returns true if a rebuild occurred, false if the existing snapshot was already fresh.
    template <typename FillFn>
    bool ensure_fresh(size_t count, FillFn&& fn) {
        if (is_fresh() && data_.size() == count) {
            return false;
        }
        rebuild(count, std::forward<FillFn>(fn));
        return true;
    }

    // O(1) freshness check against current atomic epoch.
    [[nodiscard]] bool is_fresh() const noexcept {
        const uint64_t built = built_epoch_.load(std::memory_order_acquire);
        const uint64_t cur   = epoch_.load(std::memory_order_acquire);
        return (built != 0u) && (built == cur);
    }

    [[nodiscard]] uint64_t current_epoch() const noexcept {
        return epoch_.load(std::memory_order_acquire);
    }

    [[nodiscard]] uint64_t built_epoch() const noexcept {
        return built_epoch_.load(std::memory_order_acquire);
    }

    // Read-only contiguous span over the 64-byte-aligned dense array.
    [[nodiscard]] std::span<const T> view() const noexcept {
        return std::span<const T>(data_.data(), data_.size());
    }

    [[nodiscard]] const T* data() const noexcept {
        return data_.data();
    }

    [[nodiscard]] size_t size() const noexcept {
        return data_.size();
    }

    [[nodiscard]] size_t capacity() const noexcept {
        return data_.capacity();
    }

    [[nodiscard]] bool empty() const noexcept {
        return data_.empty();
    }

    // Bounds-checked element access.
    [[nodiscard]] const T& at(size_t idx) const {
        if (idx >= data_.size()) {
            throw std::out_of_range("EpochReadSnapshot::at index out of range");
        }
        return data_[idx];
    }

    // Unchecked element access for hot loops after bounds check.
    [[nodiscard]] const T& operator[](size_t idx) const noexcept {
        return data_[idx];
    }

    // Non-throwing pointer lookup; returns nullptr if stale or out of range.
    [[nodiscard]] const T* try_at(size_t idx) const noexcept {
        if (!is_fresh() || idx >= data_.size()) {
            return nullptr;
        }
        return &data_[idx];
    }

    // Double-blind equivalence checker for a single index.
    // Accepts `T ref_fn()` or `T ref_fn(size_t idx)`.
    // Increments `verify_mismatches` if snapshot is stale, idx is out of range,
    // or snapshot value disagrees with the reference oracle.
    // If `epoch_` bumps concurrently while `ref_fn()` executes, returns false
    // WITHOUT recording a false OOS mismatch.
    template <typename RefFn, typename EqFn = detail::DefaultSnapshotEqual<T>>
    [[nodiscard]] bool verify_against(size_t idx, RefFn&& ref_fn, EqFn&& eq = EqFn{}) const {
        stats_verify_checks_.fetch_add(1u, std::memory_order_relaxed);
        const uint64_t built       = built_epoch_.load(std::memory_order_acquire);
        const uint64_t start_epoch = epoch_.load(std::memory_order_acquire);
        if (built == 0u || built != start_epoch || idx >= data_.size()) {
            stats_verify_mismatches_.fetch_add(1u, std::memory_order_relaxed);
            return false;
        }
        T expected{};
        if constexpr (std::is_invocable_r_v<T, RefFn&, size_t>) {
            expected = ref_fn(idx);
        } else {
            static_assert(std::is_invocable_r_v<T, RefFn&>,
                          "EpochReadSnapshot::verify_against RefFn must be invocable as "
                          "T() or T(size_t)");
            expected = ref_fn();
        }
        if (epoch_.load(std::memory_order_acquire) != start_epoch ||
            built_epoch_.load(std::memory_order_acquire) != start_epoch) {
            return false;
        }
        if (!static_cast<bool>(eq(data_[idx], expected))) {
            stats_verify_mismatches_.fetch_add(1u, std::memory_order_relaxed);
            return false;
        }
        return true;
    }

    // Verifies every index [0 .. size() - 1] in deterministic ascending order.
    template <typename RefFn, typename EqFn = detail::DefaultSnapshotEqual<T>>
    [[nodiscard]] bool verify_all(RefFn&& ref_fn, EqFn&& eq = EqFn{}) const {
        bool all_ok = is_fresh();
        if (!all_ok) {
            stats_verify_checks_.fetch_add(1u, std::memory_order_relaxed);
            stats_verify_mismatches_.fetch_add(1u, std::memory_order_relaxed);
            return false;
        }
        for (size_t i = 0u; i < data_.size(); ++i) {
            if (!verify_against(i, ref_fn, eq)) {
                all_ok = false;
            }
        }
        return all_ok;
    }

    void reserve(size_t cap) {
        data_.reserve(cap);
    }

    void clear() noexcept {
        built_epoch_.store(0u, std::memory_order_release);
        data_.clear();
    }

    [[nodiscard]] Stats stats() const noexcept {
        Stats s{};
        s.rebuilds          = stats_rebuilds_.load(std::memory_order_relaxed);
        s.invalidations     = stats_invalidations_.load(std::memory_order_relaxed);
        s.verify_checks     = stats_verify_checks_.load(std::memory_order_relaxed);
        s.verify_mismatches = stats_verify_mismatches_.load(std::memory_order_relaxed);
        return s;
    }

    void reset_stats() noexcept {
        stats_rebuilds_.store(0u, std::memory_order_relaxed);
        stats_invalidations_.store(0u, std::memory_order_relaxed);
        stats_verify_checks_.store(0u, std::memory_order_relaxed);
        stats_verify_mismatches_.store(0u, std::memory_order_relaxed);
    }

private:
    alignas(64) std::atomic<uint64_t> epoch_{1u};
    alignas(64) std::atomic<uint64_t> built_epoch_{0u};
    std::vector<T, allocator_type>    data_{};

    std::atomic<uint64_t>         stats_rebuilds_{0u};
    std::atomic<uint64_t>         stats_invalidations_{0u};
    mutable std::atomic<uint64_t> stats_verify_checks_{0u};
    mutable std::atomic<uint64_t> stats_verify_mismatches_{0u};
};

} // namespace ckit
