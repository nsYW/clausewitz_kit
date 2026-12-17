#pragma once
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <algorithm>
#include <atomic>
#include <bit>
#include <cstdint>
#include <memory>
#include <new>
#include <unordered_map>
#include <vector>
#if defined(_MSC_VER)
#include <intrin.h>
#elif defined(__x86_64__)
#include <immintrin.h>
#endif

namespace eng::cw {

template <size_t NumLayers = 4u, uint32_t CacheSz = 16384u>
class GeoSemiJoinIndex {
    static_assert(NumLayers >= 1u && NumLayers <= 8u, "NumLayers must be in [1, 8]");
    static_assert(CacheSz >= 2u && (CacheSz & (CacheSz - 1u)) == 0u, "CacheSz must be a power of 2 >= 2");
    static constexpr uint32_t kCacheMask  = CacheSz - 1u;
    static constexpr uint32_t kCacheShift = 64u - static_cast<uint32_t>(std::countr_zero(CacheSz));

    struct ScopedSrwExclusive {
        SRWLOCK* lock;
        explicit ScopedSrwExclusive(SRWLOCK* l) noexcept : lock(l) { AcquireSRWLockExclusive(lock); }
        ~ScopedSrwExclusive() noexcept { ReleaseSRWLockExclusive(lock); }
        ScopedSrwExclusive(const ScopedSrwExclusive&) = delete;
        ScopedSrwExclusive& operator=(const ScopedSrwExclusive&) = delete;
    };

    struct ListSlot {
        std::atomic<uintptr_t>      trig_ptr{0};
        const std::vector<int32_t>* list_ptr = nullptr;
        uint8_t                     status   = 0;
    };

public:
    struct Snapshot {
        uint64_t  ses_ep           = 0;
        uintptr_t state_ptr        = 0;
        uintptr_t items_ptr        = 0;
        int32_t   items_cnt        = 0;
        int32_t   total_valid_cnt  = 0;

        std::vector<int32_t> empty_ids;
        std::unordered_map<const void*, std::vector<int32_t>> layers[NumLayers];
        std::vector<std::unique_ptr<std::vector<int32_t>>>    owned_unions;

        ListSlot cache[CacheSz]{};
        SRWLOCK  cache_lock = SRWLOCK_INIT;

        void AddEntry(size_t layer, const void* group_ptr, int32_t item_id, bool dedup_back = false) {
            if (layer >= NumLayers || !group_ptr) return;
            auto& vec = layers[layer][group_ptr];
            if (!dedup_back || vec.empty() || vec.back() != item_id) {
                vec.push_back(item_id);
            }
        }

        __forceinline bool LookupCached(uintptr_t key, const std::vector<int32_t>*& out_list, uint8_t& out_status) const noexcept {
            if (key == 0u) return false;
            const uint32_t s0 = static_cast<uint32_t>((key * 0x9E3779B97F4A7C15ULL) >> kCacheShift) & kCacheMask;
            for (uint32_t p = 0; p < 8u; ++p) {
                const ListSlot& s = cache[(s0 + p) & kCacheMask];
                const uintptr_t cur = s.trig_ptr.load(std::memory_order_acquire);
                if (cur == key) {
                    out_list   = s.list_ptr;
                    out_status = s.status;
                    return true;
                }
                if (cur == 0u) return false;
            }
            return false;
        }

        const std::vector<int32_t>* CacheLeafResult(uintptr_t key, size_t layer, const void* target_ptr) {
            const std::vector<int32_t>* list_ptr = nullptr;
            uint8_t status = 2u;
            if (target_ptr && layer < NumLayers) {
                status = 1u;
                auto it = layers[layer].find(target_ptr);
                list_ptr = (it != layers[layer].end()) ? &it->second : &empty_ids;
            }
            if (key == 0u) {
                return (status == 1u) ? list_ptr : nullptr;
            }
            const uint32_t s0 = static_cast<uint32_t>((key * 0x9E3779B97F4A7C15ULL) >> kCacheShift) & kCacheMask;
            {
                ScopedSrwExclusive lk(&cache_lock);
                for (uint32_t p = 0; p < 8u; ++p) {
                    ListSlot& s = cache[(s0 + p) & kCacheMask];
                    const uintptr_t cur = s.trig_ptr.load(std::memory_order_relaxed);
                    if (cur == 0u) {
                        s.list_ptr = list_ptr;
                        s.status   = status;
                        s.trig_ptr.store(key, std::memory_order_release);
                        break;
                    }
                    if (cur == key) break;
                }
            }
            return (status == 1u) ? list_ptr : nullptr;
        }

        const std::vector<int32_t>* CacheUnionResult(uintptr_t key, std::vector<int32_t>&& merged, uint8_t status, bool& out_exact) {
            out_exact = false;
            if (key == 0u) return nullptr;
            const uint32_t s0 = static_cast<uint32_t>((key * 0x9E3779B97F4A7C15ULL) >> kCacheShift) & kCacheMask;
            const std::vector<int32_t>* pub = nullptr;
            ScopedSrwExclusive lk(&cache_lock);
            for (uint32_t p = 0; p < 8u; ++p) {
                ListSlot& s = cache[(s0 + p) & kCacheMask];
                const uintptr_t cur = s.trig_ptr.load(std::memory_order_relaxed);
                if (cur == key) {
                    if (s.status == 1u || s.status == 3u) {
                        out_exact = (s.status == 1u);
                        pub = s.list_ptr;
                    }
                    return pub;
                }
                if (cur == 0u) {
                    if (status == 1u || status == 3u) {
                        if (merged.empty()) {
                            pub = &empty_ids;
                        } else {
                            auto up = std::make_unique<std::vector<int32_t>>(std::move(merged));
                            pub = up.get();
                            owned_unions.push_back(std::move(up));
                        }
                    }
                    s.list_ptr = pub;
                    s.status   = status;
                    s.trig_ptr.store(key, std::memory_order_release);
                    out_exact = (status == 1u);
                    return pub;
                }
            }
            return nullptr;
        }
    };

    class ReadGuard {
    public:
        ReadGuard() noexcept = default;
        ReadGuard(const GeoSemiJoinIndex* owner, Snapshot* snap, size_t shard_idx = kInvalidShard) noexcept
            : owner_(owner), snap_(snap), shard_idx_(shard_idx) {}
        ~ReadGuard() noexcept { Reset(); }

        ReadGuard(const ReadGuard&) = delete;
        ReadGuard& operator=(const ReadGuard&) = delete;

        ReadGuard(ReadGuard&& o) noexcept
            : owner_(o.owner_), snap_(o.snap_), shard_idx_(o.shard_idx_) {
            o.owner_     = nullptr;
            o.snap_      = nullptr;
            o.shard_idx_ = kInvalidShard;
        }
        ReadGuard& operator=(ReadGuard&& o) noexcept {
            if (this != &o) {
                Reset();
                owner_       = o.owner_;
                snap_        = o.snap_;
                shard_idx_   = o.shard_idx_;
                o.owner_     = nullptr;
                o.snap_      = nullptr;
                o.shard_idx_ = kInvalidShard;
            }
            return *this;
        }

        Snapshot* Get() const noexcept { return snap_; }
        Snapshot* operator->() const noexcept { return snap_; }
        explicit operator bool() const noexcept { return snap_ != nullptr; }

        void Reset() noexcept {
            if (owner_) {
                if (shard_idx_ < kReaderShards) {
                    owner_->EndReadOnShard(shard_idx_);
                } else {
                    owner_->EndRead();
                }
                owner_     = nullptr;
                snap_      = nullptr;
                shard_idx_ = kInvalidShard;
            }
        }

    private:
        const GeoSemiJoinIndex* owner_     = nullptr;
        Snapshot*               snap_      = nullptr;
        size_t                  shard_idx_ = kInvalidShard;
    };

private:
    static constexpr size_t kReaderShards = 64u;
    static constexpr size_t kInvalidShard = ~size_t(0u);

    struct alignas(64) ReaderShard {
        std::atomic<uint32_t> count{0u};
    };

    std::atomic<Snapshot*>         cur_{nullptr};
    std::unique_ptr<ReaderShard[]> reader_shards_;
    SRWLOCK                        build_lock_ = SRWLOCK_INIT;
    std::vector<Snapshot*>         retired_;

    static inline size_t CurrentThreadShard() noexcept {
        uint32_t tid = static_cast<uint32_t>(GetCurrentThreadId());
        tid ^= tid >> 16u;
        tid *= 0x85EBCA6Bu;
        tid ^= tid >> 13u;
        return static_cast<size_t>(tid) & (kReaderShards - 1u);
    }

    size_t BeginReadOnShard() const noexcept {
        const size_t idx = CurrentThreadShard();
        if (reader_shards_) {
            reader_shards_[idx].count.fetch_add(1u, std::memory_order_acq_rel);
        }
        return idx;
    }

    void EndReadOnShard(size_t idx) const noexcept {
        if (reader_shards_ && idx < kReaderShards) {
            reader_shards_[idx].count.fetch_sub(1u, std::memory_order_release);
        }
    }

    [[nodiscard]] bool HasNoActiveReaders() const noexcept {
        if (!reader_shards_) return true;
        for (size_t i = 0u; i < kReaderShards; ++i) {
            if (reader_shards_[i].count.load(std::memory_order_acquire) != 0u) {
                return false;
            }
        }
        return true;
    }

    void DrainActiveReaders() const noexcept {
        FlushProcessWriteBuffers();
        for (uint32_t spin = 0; spin < 1024u; ++spin) {
            if (HasNoActiveReaders()) return;
#if defined(_M_X64) || defined(__x86_64__)
            _mm_pause();
#endif
        }
        for (uint32_t wait = 0; wait < 250u; ++wait) {
            if (HasNoActiveReaders()) return;
            if (wait < 16u) {
                SwitchToThread();
            } else {
                Sleep(1);
            }
        }
    }

public:
    GeoSemiJoinIndex() : reader_shards_(std::make_unique<ReaderShard[]>(kReaderShards)) {}
    GeoSemiJoinIndex(const GeoSemiJoinIndex&) = delete;
    GeoSemiJoinIndex& operator=(const GeoSemiJoinIndex&) = delete;

    ~GeoSemiJoinIndex() noexcept {
        Reset(false);
        Snapshot* leftover_cur = cur_.exchange(nullptr, std::memory_order_acq_rel);
        delete leftover_cur;
        for (Snapshot* p : retired_) delete p;
        retired_.clear();
    }

    void BeginRead() const noexcept {
        (void)BeginReadOnShard();
    }

    void EndRead() const noexcept {
        EndReadOnShard(CurrentThreadShard());
    }

    template <typename BuildFn>
    Snapshot* GetOrBuild(uint64_t ses_ep, uintptr_t state_ptr, uintptr_t items_ptr, int32_t items_cnt, BuildFn&& builder) {
        Snapshot* cur = cur_.load(std::memory_order_acquire);
        if (cur && cur->ses_ep == ses_ep && cur->state_ptr == state_ptr &&
            cur->items_ptr == items_ptr && cur->items_cnt == items_cnt) {
            return cur;
        }
        std::vector<Snapshot*> to_delete;
        Snapshot* raw_snap = nullptr;
        {
            ScopedSrwExclusive lk(&build_lock_);
            cur = cur_.load(std::memory_order_relaxed);
            if (cur && cur->ses_ep == ses_ep && cur->state_ptr == state_ptr &&
                cur->items_ptr == items_ptr && cur->items_cnt == items_cnt) {
                return cur;
            }
            std::unique_ptr<Snapshot> snap(new (std::nothrow) Snapshot());
            if (!snap) {
                return nullptr;
            }
            snap->ses_ep    = ses_ep;
            snap->state_ptr = state_ptr;
            snap->items_ptr = items_ptr;
            snap->items_cnt = items_cnt;
            builder(*snap);
            if (cur) retired_.reserve(retired_.size() + 1u);
            raw_snap = snap.release();
            cur_.store(raw_snap, std::memory_order_seq_cst);
            if (cur) retired_.push_back(cur);
            if (!retired_.empty() && HasNoActiveReaders()) {
                FlushProcessWriteBuffers();
                if (HasNoActiveReaders()) {
                    to_delete.swap(retired_);
                }
            }
        }
        for (Snapshot* p : to_delete) delete p;
        return raw_snap;
    }

    template <typename BuildFn>
    ReadGuard AcquireOrBuild(uint64_t ses_ep, uintptr_t state_ptr, uintptr_t items_ptr, int32_t items_cnt, BuildFn&& builder) {
        size_t shard = BeginReadOnShard();
        Snapshot* cur = cur_.load(std::memory_order_acquire);
        if (cur && cur->ses_ep == ses_ep && cur->state_ptr == state_ptr &&
            cur->items_ptr == items_ptr && cur->items_cnt == items_cnt) {
            return ReadGuard(this, cur, shard);
        }
        EndReadOnShard(shard);
        Snapshot* built = GetOrBuild(ses_ep, state_ptr, items_ptr, items_cnt, std::forward<BuildFn>(builder));
        if (!built) return ReadGuard();
        shard = BeginReadOnShard();
        Snapshot* latest = cur_.load(std::memory_order_acquire);
        if (!latest) {
            EndReadOnShard(shard);
            return ReadGuard();
        }
        return ReadGuard(this, latest, shard);
    }

    void Reset(bool process_terminating = false) noexcept {
        if (process_terminating) {
            cur_.store(nullptr, std::memory_order_relaxed);
            return;
        }
        std::vector<Snapshot*> to_delete;
        {
            ScopedSrwExclusive lk(&build_lock_);
            Snapshot* cur = cur_.exchange(nullptr, std::memory_order_seq_cst);
            if (cur) retired_.push_back(cur);
            DrainActiveReaders();
            FlushProcessWriteBuffers();
            if (HasNoActiveReaders()) {
                to_delete.swap(retired_);
            }
        }
        for (Snapshot* p : to_delete) delete p;
    }
};

}
