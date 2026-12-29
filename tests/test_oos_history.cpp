#include "merkle_oos_hasher.h"
#include <cstdio>
#include <memory>

using namespace ckit::oos;

#define CHECK(condition) do { if (!(condition)) { std::printf("FAIL line %d: %s\n", __LINE__, #condition); return 1; } } while (0)

int main() {
    auto host = std::make_unique<MerkleOosLocator>();
    auto peer = std::make_unique<MerkleOosLocator>();
    auto update = [](MerkleOosLocator& p, uint32_t id, uint32_t value) {
        p.UpdateEntity(SubsysId::PopJobs, id, &value, sizeof value);
    };
    int32_t day = -1;
    uint32_t id = 0;
    SubsysId sub{};
    MerkleOosLocator::ComparisonInfo info;
    auto compare = [&] { return host->FindFirstDivergingDay(*peer, day, sub, id, &info); };
    update(*host, 20, 1);
    update(*peer, 20, 2);
    host->CommitDay(1);
    peer->CommitDay(1);
    CHECK(compare() == 0 && day == 1 && id == 20);
    update(*peer, 3, 42);
    CHECK(compare() == 0 && day == 1 && sub == SubsysId::PopJobs);
    std::printf("pending peer update: committed entity 20, reported %u\n", id);
    CHECK(id == UINT32_MAX || id == 20);
    peer->CommitDay(1);
    CHECK(compare() == 0 && day == 1 && id == 3);
    update(*host, 2, 11);
    CHECK(compare() == 0 && day == 1 && (id == UINT32_MAX || id == 3));
    host->CommitDay(1);
    CHECK(compare() == 0 && day == 1 && id == 2);
    host->Reset();
    peer->Reset();
    for (int d = 1; d <= 100000; ++d) {
        const uint32_t entity = static_cast<uint32_t>(d / 97) % 4096;
        update(*host, entity, d);
        update(*peer, entity, d + (d % 97 == 0));
        if ((d & 1) == 0) host->CommitDay(d);
        host->CommitDay(d);
        peer->CommitDay(d);
        int last = d - d % 97;
        const int start = d > 64 ? d - 63 : 1;
        const int expected = last >= start ? last - start : -1;
        CHECK(compare() == expected);
        CHECK(info.common_days == static_cast<uint32_t>(d - start + 1));
        CHECK(info.history_truncated == (d > 64));
        CHECK(day == (expected >= 0 ? last : -1));
        CHECK(id == (d == last ? entity : UINT32_MAX));
    }
    std::puts("PASS pending updates, duplicate dates, 100000 days of transient divergence and recovery");
}
