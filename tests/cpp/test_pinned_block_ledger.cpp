// PinnedBlockLedger, the bookkeeping of a device's page-locked blocks, with made-up blocks and a
// made-up clock: no GPU.
#include "pinned_block_ledger.hpp"

#include <cassert>
#include <vector>

using avp::PinnedBlockLedger;
using Chore = PinnedBlockLedger::Chore;
using namespace std::chrono_literals;

namespace {

PinnedBlockLedger::Clock::time_point now{};
std::vector<std::vector<uint8_t>> memory;   // the "driver's" blocks

// What the keeper does: every chore until there is none. Returns the blocks made.
int keep(PinnedBlockLedger &ledger, int *trimmed = nullptr, std::vector<std::string> *over_budget = nullptr) {
    int grown = 0;
    for (;;) {
        Chore chore = ledger.next(now);
        if (over_budget) over_budget->insert(over_budget->end(), chore.over_budget.begin(), chore.over_budget.end());
        if (chore.kind == Chore::None) return grown;
        if (chore.kind == Chore::Grow) {
            memory.emplace_back(chore.bytes);
            ledger.grown(memory.back().data(), chore.bytes, now);
            ++grown;
        } else {
            assert(chore.block && !ledger.holds(chore.block));
            if (trimmed) ++*trimmed;
        }
    }
}

}   // namespace

int main() {
    memory.reserve(1000);
    const size_t kBlock = 1000, kOther = 3000;
    PinnedBlockLedger ledger(0, 30s);
    int decoder = 0, restarted = 0, uploader = 0, other = 0;

    // A decoder opens wanting 3 blocks ahead: the keeper makes them before any frame asks.
    ledger.want(&decoder, kBlock, 3, "clip");
    assert(keep(ledger) == 3 && ledger.bytes() == 3 * kBlock && ledger.spareBytes() == 3 * kBlock);
    uint8_t *taken[5];
    for (int i = 0; i < 3; ++i) assert((taken[i] = ledger.take(&decoder, kBlock)) && ledger.holds(taken[i]));
    // It turns out to want more: none ready (the frame is copied), one more made, not three.
    assert(!ledger.take(&decoder, kBlock));
    assert(!ledger.take(&decoder, kBlock));
    assert(keep(ledger) == 1);
    assert((taken[3] = ledger.take(&decoder, kBlock)));
    assert(!ledger.take(&decoder, kBlock) && keep(ledger) == 1 && (taken[4] = ledger.take(&decoder, kBlock)));

    // Closed: its blocks come back spare, nothing is freed, and the restarted decoder of the
    // same layout takes them all with no block made.
    ledger.forget(&decoder);
    for (uint8_t *block: taken) ledger.give(&decoder, block, now);
    assert(ledger.spareBytes() == 5 * kBlock);
    ledger.want(&restarted, kBlock, 3, "clip");
    int trimmed = 0;
    assert(keep(ledger, &trimmed) == 0 && trimmed == 0);
    for (int i = 0; i < 5; ++i) assert((taken[i] = ledger.take(&restarted, kBlock)));
    assert(ledger.bytes() == 5 * kBlock && ledger.spareBytes() == 0);

    // Given back beyond what anyone wants: kept for the linger, then freed one chore at a time.
    ledger.forget(&restarted);
    for (uint8_t *block: taken) ledger.give(&restarted, block, now);
    assert(ledger.next(now).kind == Chore::None && ledger.next(now).wake == now + 30s);
    now += 30s;
    assert(ledger.next(now).kind == Chore::Trim && ledger.bytes() == 4 * kBlock);
    assert(keep(ledger, &trimmed) == 0 && trimmed == 4 && ledger.bytes() == 0);

    // A budget: blocks of another size are not made past it, the owner is named once, and spare
    // blocks nobody wants are freed at once to make room.
    ledger.setBudget(4 * kBlock);
    ledger.want(&uploader, kBlock, 2, "uploader");
    assert(keep(ledger) == 2);
    ledger.forget(&uploader);   // both spare, unwanted, within the linger
    std::vector<std::string> named;
    trimmed = 0;
    ledger.want(&other, kOther, 2, "big clip");
    assert(keep(ledger, &trimmed, &named) == 1 && trimmed == 2);   // 2 spare freed, one 3000 fits 4000
    assert(named == std::vector<std::string>{"big clip"} && ledger.bytes() == kOther);
    assert(ledger.take(&other, kOther) && !ledger.take(&other, kOther));
    named.clear();
    assert(keep(ledger, nullptr, &named) == 0 && named.empty());   // named once only

    // The driver refused a block: not asked again before the retry.
    ledger.setBudget(0);
    ledger.refused(now + 1s);
    Chore chore = ledger.next(now);
    assert(chore.kind == Chore::None && chore.wake == now + 1s);
    now += 1s;
    assert(ledger.next(now).kind == Chore::Grow);
    return 0;
}
