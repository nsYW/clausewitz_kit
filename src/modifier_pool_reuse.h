#pragma once
// Sparse in-place modifier reset buffer & post-freeze immutable shared modifier table.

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

#include "ptr_hash.h"

namespace ckit::mod {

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
        if constexpr (!std::is_trivially_copyable_v<SlotT>) {
            return false;
        } else if constexpr (std::is_arithmetic_v<SlotT> || std::is_enum_v<SlotT> || std::is_pointer_v<SlotT>) {
            return true;
        } else {
            static std::atomic<int> s_state{-1};
            int v = s_state.load(std::memory_order_acquire);
            if (v < 0) {
                v = check_default_is_all_zero() ? 1 : 0;
                s_state.store(v, std::memory_order_release);
            }
            return v != 0;
        }
    }

    void mark_dirty(size_t idx) noexcept {
        const size_t word = idx >> 6u;
        const uint64_t bit = uint64_t{1u} << (idx & 63u);
        const uint64_t prev = dirty_bitmap_[word];
        if ((prev & bit) == 0u) {
            if (prev == 0u) {
                dirty_words_.push_back(static_cast<uint32_t>(word));
            }
            dirty_bitmap_[word] = prev | bit;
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

    void init(size_t slot_count) {
        if (slot_count > static_cast<size_t>((std::numeric_limits<uint32_t>::max)())) {
            throw std::length_error("ModifierResetBuffer slot_count exceeds uint32_t");
        }
        slots_.assign(slot_count, SlotT{});
        const size_t words = (slot_count + 63u) >> 6u;
        dirty_bitmap_.assign(words, 0u);
        dirty_words_.clear();
        dirty_words_.reserve(words);
        dirty_indices_.clear();
        dirty_indices_.reserve(slot_count);
    }

    [[nodiscard]] SlotT& touch(size_t idx) {
        if (idx >= slots_.size()) {
            throw std::out_of_range("ModifierResetBuffer::touch index out of range");
        }
        mark_dirty(idx);
        return slots_[idx];
    }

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
            dirty_words_.clear();
            dirty_indices_.clear();
            ++stats_.full_resets;
            stats_.slots_cleared_full += static_cast<uint64_t>(count);
            return;
        }

        for (uint32_t idx : dirty_indices_) {
            slots_[idx] = SlotT{};
        }
        for (uint32_t w : dirty_words_) {
            dirty_bitmap_[w] = 0u;
        }
        dirty_words_.clear();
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
    std::vector<uint32_t> dirty_words_{};
    std::vector<uint64_t> dirty_bitmap_{};
    Stats                 stats_{};
};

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

// Populate single-threaded via insert()/emplace(), then freeze() for lock-free concurrent get().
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

    void rebuild_index_slots(size_t min_slots) {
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

    template <typename LookupT>
    [[nodiscard]] const ModT* lookup_impl(const LookupT& key) const noexcept {
        (void)frozen_.load(std::memory_order_acquire);
        if (use_ptrhash_) {
            if (entries_.empty()) {
                return nullptr;
            }
            const uint64_t h    = hasher_(key);
            const uint32_t slot = ptr_hash_.LookupSlot(h);
            if (slot < entries_.size() && entries_[slot].key == key) {
                return &entries_[slot].value;
            }
            return nullptr;
        }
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
        if (count > 0u) {
            const size_t min_slots = (count <= ((std::numeric_limits<size_t>::max)() >> 1u))
                ? (count * 2u)
                : count;
            const size_t target_cap = next_power_of_two(min_slots);
            if (target_cap > index_slots_.size()) {
                rebuild_index_slots(target_cap);
            }
        }
    }

    bool insert(const KeyT& key, ModT value) {
        if (frozen_.load(std::memory_order_acquire)) {
            return false;
        }
        const size_t next_count = entries_.size() + 1u;
        const size_t min_slots = (next_count <= ((std::numeric_limits<size_t>::max)() >> 1u))
            ? (next_count * 2u)
            : next_count;
        if (index_slots_.empty() || min_slots > index_slots_.size()) {
            rebuild_index_slots(min_slots);
        }

        const uint64_t h = hasher_(key);
        const size_t mask = index_slots_.size() - 1u;
        size_t pos = static_cast<size_t>(h) & mask;
        for (;;) {
            IndexSlot& s = index_slots_[pos];
            if (s.entry_idx == kEmptySlot) {
                if (entries_.size() >= static_cast<size_t>(kEmptySlot - 1u)) {
                    return false;
                }
                const uint32_t new_idx = static_cast<uint32_t>(entries_.size());
                entries_.push_back(Entry{key, std::move(value)});
                s.hash      = h;
                s.entry_idx = new_idx;
                return true;
            }
            if (s.hash == h && entries_[s.entry_idx].key == key) {
                entries_[s.entry_idx].value = std::move(value);
                return true;
            }
            pos = (pos + 1u) & mask;
        }
    }

    template <typename... Args>
    bool emplace(const KeyT& key, Args&&... args) {
        return insert(key, ModT(std::forward<Args>(args)...));
    }

    void freeze() {
        if (frozen_.load(std::memory_order_acquire)) {
            return;
        }
        use_ptrhash_ = false;
        ptr_hash_.Clear();
        entries_.shrink_to_fit();
        if (entries_.empty()) {
            index_slots_.clear();
        } else {
            const size_t min_slots = (entries_.size() <= ((std::numeric_limits<size_t>::max)() >> 1u))
                ? (entries_.size() * 2u)
                : entries_.size();
            const size_t ideal_cap = next_power_of_two(min_slots);
            if (index_slots_.size() != ideal_cap) {
                rebuild_index_slots(ideal_cap);
            }
        }
        frozen_.store(true, std::memory_order_release);
    }

    // Opt-in PtrHash MPHF freeze (falls back to standard freeze() on build failure).
    bool freeze_ptrhash() {
        if (frozen_.load(std::memory_order_acquire)) {
            return use_ptrhash_;
        }
        const size_t n = entries_.size();
        if (n == 0u) {
            std::vector<IndexSlot>().swap(index_slots_);
            ptr_hash_.Clear();
            use_ptrhash_ = false;
            frozen_.store(true, std::memory_order_release);
            return true;
        }

        std::vector<uint64_t> hashes(n);
        for (size_t i = 0u; i < n; ++i) {
            hashes[i] = hasher_(entries_[i].key);
        }

        eng::algo::PtrHashIndex mph;
        if (!mph.Build(hashes)) {
            freeze();
            return false;
        }

        // In-place cycle permutation into MPHF slot order (avoids default-ctor requirement).
        std::vector<uint32_t> dest(n);
        for (size_t i = 0u; i < n; ++i) {
            dest[i] = mph.LookupSlot(hashes[i]);
        }
        for (size_t i = 0u; i < n; ++i) {
            while (dest[i] != static_cast<uint32_t>(i)) {
                const uint32_t d = dest[i];
                std::swap(entries_[i], entries_[d]);
                std::swap(dest[i], dest[d]);
            }
        }

        entries_.shrink_to_fit();
        std::vector<IndexSlot>().swap(index_slots_);
        ptr_hash_    = std::move(mph);
        use_ptrhash_ = true;
        frozen_.store(true, std::memory_order_release);
        return true;
    }

    [[nodiscard]] bool using_ptrhash() const noexcept {
        return use_ptrhash_;
    }

    [[nodiscard]] size_t index_bytes() const noexcept {
        return use_ptrhash_ ? ptr_hash_.SizeBytes() : (index_slots_.size() * sizeof(IndexSlot));
    }

    [[nodiscard]] const ModT* get(const KeyT& key) const noexcept {
        return lookup_impl(key);
    }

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

    // Must be called single-threaded during quiescent reload/teardown.
    void unfreeze_and_clear() noexcept {
        frozen_.store(false, std::memory_order_release);
        use_ptrhash_ = false;
        ptr_hash_.Clear();
        index_slots_.clear();
        entries_.clear();
    }

private:
    std::vector<Entry>      entries_{};
    std::vector<IndexSlot>  index_slots_{};
    std::atomic<bool>       frozen_{false};
    Hasher                  hasher_{};
    eng::algo::PtrHashIndex ptr_hash_{};
    bool                    use_ptrhash_{false};
};

} // namespace ckit::mod

namespace ckit {
using mod::ModifierResetStats;
using mod::ModifierResetBuffer;
using mod::DefaultModifierKeyHasher;
using mod::SharedModifierTable;
} // namespace ckit
