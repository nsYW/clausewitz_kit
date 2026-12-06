#pragma once
// -----------------------------------------------------------------------------
// clausewitz_kit: In-Place Sparse Modifier Reset Buffer & Immutable Shared
// Modifier Template Table.
// Eliminates per-tick full modifier array clears/reallocations and per-thread
// static modifier deep copies across EU4, HOI4, and Stellaris.
// Strictly header-only C++20, Win7-safe, 100% deterministic & MP-safe.
// -----------------------------------------------------------------------------

#include <algorithm>
#include <atomic>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

namespace ckit::mod {

// -----------------------------------------------------------------------------
// ModifierResetStats & ModifierResetBuffer<SlotT>
//
// Tracks touched modifier indices in a compact `dirty_indices_` vector paired
// with a deduplicating bitset so `reset_in_place()` zeroes ONLY touched slots
// in O(active) time, falling back to a linear clear when `active > size / 2`.
// Preserves all backing vector capacities across ticks (zero heap alloc/free).
// -----------------------------------------------------------------------------
struct ModifierResetStats {
    uint64_t touches              = 0u;
    uint64_t sparse_resets        = 0u;
    uint64_t full_resets          = 0u;
    uint64_t slots_cleared_sparse = 0u;
    uint64_t slots_cleared_full   = 0u;
};

template <typename SlotT>
class ModifierResetBuffer {
    static_assert(std::is_default_constructible_v<SlotT> && std::is_copy_assignable_v<SlotT>,
                  "ModifierResetBuffer SlotT must be default-constructible and copy-assignable");

    static bool check_default_is_all_zero() noexcept {
        if constexpr (!std::is_trivially_copyable_v<SlotT>) {
            return false;
        } else {
            const SlotT def{};
            unsigned char bytes[sizeof(SlotT)]{};
            std::memcpy(bytes, &def, sizeof(SlotT));
            for (size_t i = 0u; i < sizeof(SlotT); ++i) {
                if (bytes[i] != 0u) {
                    return false;
                }
            }
            return true;
        }
    }

    static bool default_is_all_zero() noexcept {
        static const bool kZero = check_default_is_all_zero();
        return kZero;
    }

    void mark_dirty(size_t idx) noexcept {
        const size_t word = idx >> 6u;
        const uint64_t bit = uint64_t{1u} << (idx & 63u);
        if ((dirty_bitmap_[word] & bit) == 0u) {
            dirty_bitmap_[word] |= bit;
            dirty_indices_.push_back(static_cast<uint32_t>(idx));
        }
        ++stats_.touches;
    }

public:
    using value_type = SlotT;
    using Stats      = ModifierResetStats;

    ModifierResetBuffer() noexcept = default;

    explicit ModifierResetBuffer(size_t slot_count) {
        init(slot_count);
    }

    // Allocates backing storage once for `slot_count` modifier slots.
    // All subsequent ticks reuse this capacity with zero heap allocations.
    void init(size_t slot_count) {
        if (slot_count > static_cast<size_t>((std::numeric_limits<uint32_t>::max)())) {
            throw std::length_error("ModifierResetBuffer slot_count exceeds uint32_t");
        }
        slots_.assign(slot_count, SlotT{});
        const size_t words = (slot_count + 63u) >> 6u;
        dirty_bitmap_.assign(words, 0u);
        dirty_indices_.clear();
        dirty_indices_.reserve(slot_count);
    }

    // Marks slot `idx` dirty (O(1) deduplicated) and returns a mutable reference.
    [[nodiscard]] SlotT& touch(size_t idx) {
        if (idx >= slots_.size()) {
            throw std::out_of_range("ModifierResetBuffer::touch index out of range");
        }
        mark_dirty(idx);
        return slots_[idx];
    }

    // Unchecked hot-path touch for callers that already validated `idx < size()`.
    [[nodiscard]] SlotT& touch_unchecked(size_t idx) noexcept {
        mark_dirty(idx);
        return slots_[idx];
    }

    void set(size_t idx, const SlotT& value) {
        touch(idx) = value;
    }

    template <typename DeltaT = SlotT>
        requires requires(SlotT& s, const DeltaT& d) { s += d; }
    void add(size_t idx, const DeltaT& delta) {
        touch(idx) += delta;
    }

    [[nodiscard]] const SlotT& get(size_t idx) const {
        if (idx >= slots_.size()) {
            throw std::out_of_range("ModifierResetBuffer::get index out of range");
        }
        return slots_[idx];
    }

    [[nodiscard]] const SlotT& operator[](size_t idx) const noexcept {
        return slots_[idx];
    }

    [[nodiscard]] bool is_dirty(size_t idx) const noexcept {
        if (idx >= slots_.size()) {
            return false;
        }
        return (dirty_bitmap_[idx >> 6u] & (uint64_t{1u} << (idx & 63u))) != 0u;
    }

    // Resets all touched slots back to default `SlotT{}` in-place without
    // freeing or reallocating any backing buffer.
    void reset_in_place() noexcept(
        std::is_trivially_copyable_v<SlotT> ||
        (std::is_nothrow_default_constructible_v<SlotT> &&
         std::is_nothrow_copy_assignable_v<SlotT>)) {
        const size_t active = dirty_indices_.size();
        if (active == 0u) {
            return;
        }
        const size_t count = slots_.size();
        if (active > (count >> 1u)) {
            if constexpr (std::is_trivially_copyable_v<SlotT>) {
                if (default_is_all_zero()) {
                    std::memset(slots_.data(), 0, count * sizeof(SlotT));
                } else {
                    std::fill(slots_.begin(), slots_.end(), SlotT{});
                }
            } else {
                std::fill(slots_.begin(), slots_.end(), SlotT{});
            }
            if (!dirty_bitmap_.empty()) {
                std::memset(dirty_bitmap_.data(), 0, dirty_bitmap_.size() * sizeof(uint64_t));
            }
            dirty_indices_.clear();
            ++stats_.full_resets;
            stats_.slots_cleared_full += static_cast<uint64_t>(count);
            return;
        }

        for (uint32_t idx : dirty_indices_) {
            slots_[idx] = SlotT{};
            dirty_bitmap_[idx >> 6u] = 0u;
        }
        dirty_indices_.clear();
        ++stats_.sparse_resets;
        stats_.slots_cleared_sparse += static_cast<uint64_t>(active);
    }

    [[nodiscard]] std::span<const SlotT> view() const noexcept {
        return std::span<const SlotT>(slots_.data(), slots_.size());
    }

    [[nodiscard]] std::span<const uint32_t> dirty_indices() const noexcept {
        return std::span<const uint32_t>(dirty_indices_.data(), dirty_indices_.size());
    }

    [[nodiscard]] size_t active_count() const noexcept { return dirty_indices_.size(); }
    [[nodiscard]] size_t size() const noexcept { return slots_.size(); }
    [[nodiscard]] size_t capacity() const noexcept { return slots_.capacity(); }
    [[nodiscard]] size_t dirty_capacity() const noexcept { return dirty_indices_.capacity(); }
    [[nodiscard]] const Stats& stats() const noexcept { return stats_; }

    void reset_stats() noexcept {
        stats_ = Stats{};
    }

private:
    std::vector<SlotT>    slots_{};
    std::vector<uint32_t> dirty_indices_{};
    std::vector<uint64_t> dirty_bitmap_{};
    Stats                 stats_{};
};

// -----------------------------------------------------------------------------
// DefaultModifierKeyHasher<KeyT>
// Deterministic, stdlib-independent 64-bit mixer supporting integral, enum,
// pointer, std::string/std::string_view, and unique-representation POD keys.
// -----------------------------------------------------------------------------
template <typename KeyT>
struct DefaultModifierKeyHasher {
    [[nodiscard]] static constexpr uint64_t Mix64(uint64_t x) noexcept {
        x ^= x >> 30u;
        x *= 0xBF58476D1CE4E5B9ULL;
        x ^= x >> 27u;
        x *= 0x94D049BB133111EBULL;
        x ^= x >> 31u;
        return x;
    }

    [[nodiscard]] static uint64_t HashBytes(const void* data, size_t len) noexcept {
        const auto* p = static_cast<const unsigned char*>(data);
        uint64_t h = 0xCBF29CE484222325ULL;
        for (size_t i = 0u; i < len; ++i) {
            h ^= static_cast<uint64_t>(p[i]);
            h *= 0x100000001B3ULL;
        }
        return Mix64(h);
    }

    [[nodiscard]] uint64_t operator()(const KeyT& key) const noexcept {
        if constexpr (std::is_integral_v<KeyT>) {
            return Mix64(static_cast<uint64_t>(key));
        } else if constexpr (std::is_enum_v<KeyT>) {
            using UnderlyingT = std::underlying_type_t<KeyT>;
            return Mix64(static_cast<uint64_t>(static_cast<UnderlyingT>(key)));
        } else if constexpr (std::is_pointer_v<KeyT>) {
            return Mix64(static_cast<uint64_t>(reinterpret_cast<uintptr_t>(key)));
        } else if constexpr (std::is_same_v<KeyT, std::string> ||
                             std::is_same_v<KeyT, std::string_view>) {
            return HashBytes(key.data(), key.size());
        } else {
            static_assert(
                std::has_unique_object_representations_v<KeyT>,
                "DefaultModifierKeyHasher requires an integral, enum, pointer, string, or "
                "padding-free trivially-copyable KeyT; provide a custom Hasher otherwise.");
            return HashBytes(&key, sizeof(KeyT));
        }
    }

    template <typename LookupT>
        requires (std::is_same_v<KeyT, std::string> && std::is_same_v<LookupT, std::string_view>)
    [[nodiscard]] uint64_t operator()(LookupT sv) const noexcept {
        return HashBytes(sv.data(), sv.size());
    }
};

// -----------------------------------------------------------------------------
// SharedModifierTable<KeyT, ModT, Hasher>
//
// Post-initialization immutable read-only table of static modifier templates
// (buildings, ideas, policies, traits, technologies).
// - Populate during single-threaded startup via `insert()` / `emplace()`.
// - Call `freeze()` to build a compact power-of-2 open-addressed lookup index
//   over dense immutable storage.
// - After `freeze()`, `get(key)` returns a zero-copy `const ModT*` in O(1)
//   with zero locks and zero heap allocations across arbitrary worker threads.
// -----------------------------------------------------------------------------
template <
    typename KeyT,
    typename ModT,
    typename Hasher = DefaultModifierKeyHasher<KeyT>>
class SharedModifierTable {
public:
    struct Entry {
        KeyT key;
        ModT value;
    };

private:
    static constexpr uint32_t kEmptySlot = (std::numeric_limits<uint32_t>::max)();

    struct IndexSlot {
        uint64_t hash      = 0u;
        uint32_t entry_idx = kEmptySlot;
    };

    static size_t next_power_of_two(size_t n) noexcept {
        size_t cap = 16u;
        while (cap < n) {
            if (cap > ((std::numeric_limits<size_t>::max)() >> 1u)) {
                return cap;
            }
            cap <<= 1u;
        }
        return cap;
    }

    template <typename LookupT>
    [[nodiscard]] const ModT* lookup_impl(const LookupT& key) const noexcept {
        if (frozen_.load(std::memory_order_acquire)) {
            if (index_slots_.empty()) {
                return nullptr;
            }
            const uint64_t h = hasher_(key);
            const size_t mask = index_slots_.size() - 1u;
            size_t pos = static_cast<size_t>(h) & mask;
            for (;;) {
                const IndexSlot& s = index_slots_[pos];
                if (s.entry_idx == kEmptySlot) {
                    return nullptr;
                }
                if (s.hash == h && entries_[s.entry_idx].key == key) {
                    return &entries_[s.entry_idx].value;
                }
                pos = (pos + 1u) & mask;
            }
        }
        for (const Entry& e : entries_) {
            if (e.key == key) {
                return &e.value;
            }
        }
        return nullptr;
    }

public:
    using key_type    = KeyT;
    using mapped_type = ModT;
    using hasher_type = Hasher;

    SharedModifierTable() = default;
    explicit SharedModifierTable(Hasher hasher) : hasher_(std::move(hasher)) {}

    SharedModifierTable(const SharedModifierTable&) = delete;
    SharedModifierTable& operator=(const SharedModifierTable&) = delete;

    void reserve(size_t count) {
        if (frozen_.load(std::memory_order_acquire)) {
            return;
        }
        entries_.reserve(count);
    }

    // Inserts or updates a static modifier template prior to `freeze()`.
    // Returns false if the table is already frozen or entry limit is reached.
    bool insert(const KeyT& key, ModT value) {
        if (frozen_.load(std::memory_order_acquire)) {
            return false;
        }
        for (Entry& e : entries_) {
            if (e.key == key) {
                e.value = std::move(value);
                return true;
            }
        }
        if (entries_.size() >= static_cast<size_t>(kEmptySlot - 1u)) {
            return false;
        }
        entries_.push_back(Entry{key, std::move(value)});
        return true;
    }

    template <typename... Args>
    bool emplace(const KeyT& key, Args&&... args) {
        return insert(key, ModT(std::forward<Args>(args)...));
    }

    // Seals the table and builds a compact power-of-2 open-addressed index
    // (load factor <= 50%) for lock-free O(1) concurrent worker reads.
    void freeze() {
        if (frozen_.load(std::memory_order_acquire)) {
            return;
        }
        entries_.shrink_to_fit();
        index_slots_.clear();
        if (!entries_.empty()) {
            const size_t min_slots = (entries_.size() <= ((std::numeric_limits<size_t>::max)() >> 1u))
                ? (entries_.size() * 2u)
                : entries_.size();
            const size_t table_cap = next_power_of_two(min_slots);
            index_slots_.assign(table_cap, IndexSlot{0u, kEmptySlot});
            const size_t mask = table_cap - 1u;
            for (uint32_t i = 0u; i < static_cast<uint32_t>(entries_.size()); ++i) {
                const uint64_t h = hasher_(entries_[i].key);
                size_t pos = static_cast<size_t>(h) & mask;
                while (index_slots_[pos].entry_idx != kEmptySlot) {
                    pos = (pos + 1u) & mask;
                }
                index_slots_[pos].hash      = h;
                index_slots_[pos].entry_idx = i;
            }
        }
        frozen_.store(true, std::memory_order_release);
    }

    // Lock-free O(1) zero-copy lookup after `freeze()`.
    [[nodiscard]] const ModT* get(const KeyT& key) const noexcept {
        return lookup_impl(key);
    }

    // Zero-alloc transparent string_view lookup when KeyT is std::string.
    template <typename LookupT>
        requires (std::is_same_v<KeyT, std::string> && std::is_same_v<LookupT, std::string_view>)
    [[nodiscard]] const ModT* get(LookupT key) const noexcept {
        return lookup_impl(key);
    }

    [[nodiscard]] const ModT* get_by_index(size_t dense_idx) const noexcept {
        if (dense_idx >= entries_.size()) {
            return nullptr;
        }
        return &entries_[dense_idx].value;
    }

    [[nodiscard]] std::span<const Entry> entries() const noexcept {
        return std::span<const Entry>(entries_.data(), entries_.size());
    }

    [[nodiscard]] bool is_frozen() const noexcept {
        return frozen_.load(std::memory_order_acquire);
    }

    [[nodiscard]] size_t size() const noexcept { return entries_.size(); }
    [[nodiscard]] bool empty() const noexcept { return entries_.empty(); }

    // Single-threaded quiescent reset for mod reload or teardown.
    void unfreeze_and_clear() noexcept {
        frozen_.store(false, std::memory_order_release);
        index_slots_.clear();
        entries_.clear();
    }

private:
    std::vector<Entry>     entries_{};
    std::vector<IndexSlot> index_slots_{};
    std::atomic<bool>      frozen_{false};
    Hasher                 hasher_{};
};

} // namespace ckit::mod

namespace ckit {
using mod::ModifierResetStats;
using mod::ModifierResetBuffer;
using mod::DefaultModifierKeyHasher;
using mod::SharedModifierTable;
} // namespace ckit
