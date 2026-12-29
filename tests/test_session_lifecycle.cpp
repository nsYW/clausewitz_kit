#include "session_lifecycle.h"
#include "jit_formula_cache.h"
#include "micro_ir.h"
#include "physfs_async_save_spool.h"

#include <atomic>
#include <cstdio>
#include <thread>

using Bus = ckit::lifecycle::SessionLifecycleBus<4>;

static Bus bus;
static unsigned read_calls, write_calls;
static bool valid = true;

static void OnReadReset() noexcept {
    ++read_calls;
    valid &= (bus.read_epoch() & 1u) != 0;
}

static void OnWriteReset() noexcept {
    ++write_calls;
    valid &= (bus.writeback_epoch() & 1u) != 0 && (bus.read_epoch() & 1u) != 0;
    valid &= bus.observed_world() == 0;
}

template <class Publish>
static bool CheckPublication(const char* label, Publish publish) {
    Bus local;
    if (local.PollWorldPointer(1) || local.read_epoch() != 2) return false;
    constexpr uintptr_t rounds = 300000;
    std::atomic<bool> ready{false}, stop{false};
    uint64_t mismatches = 0;
    std::thread observer([&] {
        ready.store(true, std::memory_order_release);
        do {
            const auto world = local.observed_world();
            const auto epoch = local.read_epoch();
            if ((epoch & 1u) == 0 && epoch < 2 * world) ++mismatches;
        } while (!stop.load(std::memory_order_acquire));
    });
    while (!ready.load(std::memory_order_acquire)) std::this_thread::yield();
    for (uintptr_t k = 2; k <= rounds; ++k) publish(local, k);
    stop.store(true, std::memory_order_release);
    observer.join();
    std::printf("%s stale even epochs = %llu\n", label, static_cast<unsigned long long>(mismatches));
    return mismatches == 0 && local.read_epoch() == 2 * rounds && local.observed_world() == rounds;
}

struct TestFormula {
    int64_t add = 1;
    int64_t mul = 100000;
    const uint8_t* node = reinterpret_cast<const uint8_t*>(this);
};

struct TestLayout {
    static inline bool fail = false;
    static inline std::atomic<uint64_t>* bump = nullptr;
    static int64_t Base(const uint8_t*) { return 100000; }
    static int32_t Count(const uint8_t*) { return 1; }
    static uintptr_t Nodes(const uint8_t* p) {
        return reinterpret_cast<uintptr_t>(&reinterpret_cast<const TestFormula*>(p)->node);
    }
    static bool ValidAddress(uintptr_t p) { return p != 0; }
    static uint8_t Always(const void*, void*) { return 1; }
    static uintptr_t Trigger(const uint8_t*) { return reinterpret_cast<uintptr_t>(&Always); }
    static bool ValidTrigger(uintptr_t fn) { return fn == Trigger(nullptr); }
    static const uint8_t* Multiplier(const uint8_t* p) { return p + offsetof(TestFormula, mul); }
    static const uint8_t* Addend(const uint8_t* p) { return p; }
    static bool IsConstant(const uint8_t*) { return true; }
    static int64_t Constant(const uint8_t* p) { return *reinterpret_cast<const int64_t*>(p); }
    static void BindRuntime(ckit::jit::FormulaDesc&) {
        if (fail) throw 1;
        if (bump) bump->fetch_add(2);
    }
};

static bool CheckFormulaReplacement() {
    struct Epoch {
        std::atomic<uint64_t> value{2};
        uint64_t read_epoch() const { return value.load(); }
    } session;
    ckit::jit::FormulaJitCache<TestLayout, 1, 4, 1> cache;
    TestFormula f;
    auto lookup = [&](TestFormula& input) {
        auto fn = cache.Lookup(reinterpret_cast<const uint8_t*>(&input), 1, session, session.read_epoch());
        int64_t out = -1;
        if (fn) fn(&input, &out, nullptr);
        return out;
    };
    auto warm = [&](int64_t add) {
        f.add = add;
        for (int i = 0; i < 3; ++i) if (lookup(f) != -1) return false;
        return lookup(f) == 100000 + add;
    };
    if (!warm(1)) return false;
    for (int i = 0; i < 128; ++i) {
        f.add = 2 + (i & 1);
        if (lookup(f) != -1) return false;
    }
    f.add = 1;
    if (lookup(f) != 100001 || cache.CompiledCount() != 1 || !warm(2)) return false;
    for (int i = 0; i < 64; ++i) {
        f.add = 1 + (i & 1);
        if (lookup(f) != 100000 + f.add) return false;
    }
    if (cache.CompiledCount() != 2 || !warm(3) || !warm(4) || !warm(5)) return false;
    f.add = 6;
    for (int i = 0; i < 7; ++i) if (lookup(f) != -1) return false;
    if (lookup(f) != 100006 || cache.CompiledCount() != 6) return false;

    cache.Reset();
    if (!warm(6)) return false;
    f.add = 7;
    TestLayout::fail = true;
    for (int i = 0; i < 4; ++i) if (lookup(f) != -1) return false;
    TestLayout::fail = false;
    f.add = 6;
    if (lookup(f) != 100006) return false;
    f.add = 7;
    TestLayout::bump = &session.value;
    for (int i = 0; i < 4; ++i) if (lookup(f) != -1) return false;
    TestLayout::bump = nullptr;
    if (cache.CompiledCount() != 7) return false;
    cache.Reset();
    if (!warm(7)) return false;

    TestFormula pool[3];
    const auto slot = [](const TestFormula& x) {
        return ((reinterpret_cast<uintptr_t>(&x) >> 4) * 0x9E3779B97F4A7C15ULL) >> 63;
    };
    const int first = slot(pool[0]) == slot(pool[1]) ? 0 : 2;
    const int second = slot(pool[first]) == slot(pool[1]) ? 1 : 0;
    cache.Reset();
    for (int k = 0; k < 4; ++k) lookup(pool[first]);
    for (int k = 0; k < 32; ++k) if (lookup(pool[second]) != -1) return false;
    if (lookup(pool[first]) != 100001) return false;
    cache.Reset();
    if (!warm(7)) return false;

    std::atomic<bool> start{false}, mismatch{false};
    auto read = [&] {
        while (!start.load()) std::this_thread::yield();
        for (int i = 0; i < 4096; ++i) {
            const auto v = lookup(f);
            if (v != -1 && v != 100007) mismatch = true;
        }
    };
    std::thread a(read), b(read);
    start = true;
    for (int i = 0; i < 16; ++i) {
        session.value.fetch_add(2);
        cache.Reset();
        std::this_thread::yield();
    }
    a.join();
    b.join();
    return !mismatch.load();
}

static bool CheckImportedTable() {
    using namespace ckit::ir;
    FlatTable table{};
    VarChunk chunk{};
    table.bound_cv.store(11);
    table.bound_head.store(22);
    table.chunks[1].store(&chunk);
    table.max_chunk.store(2);
    table.has_dirty.store(1);
    chunk.val[0] = 99;
    chunk.dirty[1] = chunk.present[1] = 8;
    if (FlatHasAnyPresent(&table) || MatchesImportedTable(&table, 11, 22)) return false;
    table.state.store(2);
    if (!FlatHasAnyPresent(&table) || !MatchesImportedTable(&table, 11, 22) ||
        MatchesImportedTable(&table, 12, 22) || MatchesImportedTable(&table, 11, 23)) return false;
    ClearTableChunks(&table);
    return !FlatHasAnyPresent(&table) && !table.has_dirty.load() && !chunk.val[0] &&
           !chunk.dirty[1] && table.chunks[1].load() == &chunk && MatchesImportedTable(&table, 11, 22);
}

static bool CheckCacheScopes() {
    using namespace ckit::lifecycle;
    using A = MutationScope<struct Flags>;
    using B = MutationScope<struct Tags>;
    {
        A first;
        { A nested; B other; if (!A::Active() || !B::Active()) return false; }
        if (!A::Active() || B::Active()) return false;
    }
    if (A::Active()) return false;
    ReadOnlyEpoch epoch;
    unsigned reads = 0;
    auto current = [&] { return epoch.Current([&] { ++reads; return 7u; }); };
    if (current() || reads || epoch.Active()) return false;
    epoch.Enter();
    epoch.Enter();
    if (current() != PackEpochs(1, 7)) return false;
    epoch.Leave();
    if (!epoch.Active() || current() != PackEpochs(1, 7)) return false;
    epoch.Leave();
    epoch.Leave();
    if (epoch.Active() || current() || reads != 2) return false;
    epoch.Enter();
    if (current() != PackEpochs(2, 7)) return false;
    epoch.Leave();
    static_assert(PackEpochs(0, 0) == 1 && PackEpochs(UINT32_MAX, UINT32_MAX) == UINT64_MAX);
    static_assert(PackEpochs20_22_22(0x100000, 0x400000, 0x400000) == 1);
    static_assert(PackEpochs20_22_22(1, 2, 3) == ((1ull << 44) | (2ull << 22) | 3u));
    return true;
}

static bool CheckSaveOptions() {
    using namespace ckit::save;
    const auto bounded = +[](const char* p) noexcept { return IsLocalSavePath<512, false>(p, ".hoi4", ".tmp"); };
    const auto single = [](const char* p) noexcept { return IsLocalSavePath<0, true>(p, ".sav"); };
    if (!bounded("/SaVe GaMeS/MP_1.HoI4") || !bounded("save games\\x.tmp") ||
        !single("save games/sub/X.SAV") || single("save games/Mp_X.sav") ||
        single("save games/MP_test/X.sav") || bounded("save games/X.sav") ||
        single("save games/../X.sav") || single("save games/.sav") ||
        bounded("save games//X.tmp") || bounded("save games/a?.tmp") || single(nullptr)) return false;
    const auto path = std::string("save games/") + std::string(496, 'x') + ".hoi4";
    if (!bounded(path.c_str()) || bounded(("x" + path).c_str()) ||
        bounded((std::string("save games/") + std::string(497, 'x') + ".hoi4").c_str())) return false;
    LocalSaveOptions options{};
    options.log_channel = 12;
    options.skip_set_buffer_hook = options.confirm_all_writes = true;
    options.is_mp_active_fn = +[]() noexcept { return true; };
    const auto config = LocalSpoolConfig(options, bounded, 1u << 28, true);
    return config.flush_before_open_write && config.initial_reserve_bytes == (4u << 20) &&
           config.max_spool_bytes == (1u << 28) && config.should_spool_path == bounded &&
           config.is_bypass_active == options.is_mp_active_fn && config.log_channel == 12 &&
           config.confirm_all_writes && config.skip_set_buffer_hook;
}

int main() {
    if (!CheckFormulaReplacement()) {
        std::fprintf(stderr, "Formula cache replacement failed\n");
        return 1;
    }
    ckit::jit::ShutdownJit();
    if (!CheckImportedTable() || !CheckCacheScopes() || !CheckSaveOptions()) return 1;
    if (!bus.RegisterReadOnlyCache(OnReadReset) || !bus.RegisterWriteBackStore(OnWriteReset)) return 1;
    bus.NotifyWorldInitBegin(1);
    if (!bus.is_in_load_bracket() || bus.read_epoch() != 2 || bus.PollWorldPointer(1)) return 1;
    bus.NotifyPostSaveLoad(1);
    if (bus.is_in_load_bracket() || bus.read_epoch() != 4 || bus.writeback_epoch() != 2) return 1;
    uintptr_t previous = 0;
    if (!bus.PollWorldPointer(2, &previous) || previous != 1 || bus.read_epoch() != 6) return 1;
    bus.NotifyPreWorldDestroy();
    if (!valid || read_calls != 3 || write_calls != 1 || bus.read_epoch() != 8 || bus.writeback_epoch() != 4) return 1;
    bus.Reset();
    if (bus.read_epoch() != 10 || bus.writeback_epoch() != 6 || bus.read_only_count() || bus.write_back_count()) return 1;
    if (!bus.RegisterReadOnlyCache(OnReadReset) || !bus.RegisterWriteBackStore(OnWriteReset)) return 1;
    if (bus.PollWorldPointer(7)) return 1;
    bus.NotifyWorldInitBegin(0);
    if (!valid || !bus.is_in_load_bracket() || bus.observed_world() ||
        read_calls != 4 || write_calls != 1 || bus.read_epoch() != 12) return 1;
    bus.NotifyWorldInitBegin(0);
    if (bus.PollWorldPointer(7) || bus.read_epoch() != 12 || bus.observed_world() != 7) return 1;
    bus.NotifyPostSaveLoad(7);
    if (!valid || read_calls != 5 || write_calls != 1 || bus.is_in_load_bracket()) return 1;

    bool ok = CheckPublication("PollWorldPointer", [](Bus& b, uintptr_t p) { b.PollWorldPointer(p); });
    ok &= CheckPublication("NotifyWorldInitBegin", [](Bus& b, uintptr_t p) { b.NotifyWorldInitBegin(p); });
    ok &= CheckPublication("NotifyPostSaveLoad", [](Bus& b, uintptr_t p) { b.NotifyPostSaveLoad(p); });
    return ok ? 0 : 1;
}
