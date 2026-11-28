// Downstream key slots over the keyer's pool of sources (key_slots.hpp): a swap on air waits for
// the new source's frame or its deadline, an invisible key and a cut switch at once, two keys may
// share an input, and the subscriptions the keyer keeps are exactly the inputs some key names.
//   g++ -std=c++17 -Isrc tests/mixer/test_key_slots.cpp -o /tmp/test_key_slots   (tests/mixer/test_dsk_slots.py runs it)
#include "mixer/primitives/key_slots.hpp"
#include <cassert>
#include <cstdio>

using avp::mixer::KeySlots;
using Swap = KeySlots::Swap;

static constexpr int64_t kSecond = 1000000000;

static void first_assignment_and_cut_switch_at_once() {
    KeySlots s(4);   // layers: program, two keys, fade to black
    s.assign(1, 3, Swap::WhenReady, 0, kSecond, true);   // no input yet: nothing on screen to keep
    assert(s.slots[1].input == 3u && !s.slots[1].pending);
    s.assign(1, 4, Swap::Cut, 0, kSecond, true);
    assert(s.slots[1].input == 4u && !s.slots[1].pending);
    assert(!s.resolve(1, false, 0));
}

static void on_air_swap_waits_for_a_frame() {
    KeySlots s(3);
    s.assign(1, 1, Swap::Cut, 0, kSecond, true);
    s.assign(1, 2, Swap::WhenReady, 10, kSecond, true);
    assert(s.slots[1].input == 1u && s.slots[1].pending == 2u);
    // Both inputs stay subscribed while it waits: the old one is on screen, the new one must start.
    assert(s.wanted(3) == std::vector<bool>({false, true, true}));
    assert(!s.resolve(1, false, 20));
    assert(s.slots[1].input == 1u);
    assert(s.resolve(1, true, 30));
    assert(s.slots[1].input == 2u && !s.slots[1].pending);
    assert(s.wanted(3) == std::vector<bool>({false, false, true}));
}

static void a_dead_source_takes_over_at_its_deadline() {
    KeySlots s(3);
    s.assign(1, 1, Swap::Cut, 0, kSecond, true);
    s.assign(1, 2, Swap::WhenReady, 100, kSecond, true);
    assert(!s.resolve(1, false, 100 + kSecond - 1));
    assert(s.resolve(1, false, 100 + kSecond));
    assert(s.slots[1].input == 2u);
}

static void an_invisible_key_switches_at_once() {
    KeySlots s(3);
    s.assign(1, 1, Swap::Cut, 0, kSecond, true);
    s.assign(1, 2, Swap::WhenReady, 0, kSecond, false);
    assert(s.slots[1].input == 2u && !s.slots[1].pending);
    // A key that faded out while its swap waited takes the new source on the next frame.
    s.assign(1, 1, Swap::WhenReady, 0, kSecond, true);
    assert(s.slots[1].pending == 1u);
    assert(s.resolve(1, false, 5, false) && s.slots[1].input == 1u);
}

static void two_keys_share_one_input() {
    KeySlots s(4);
    s.assign(1, 1, Swap::Cut, 0, 0, true);
    s.assign(2, 1, Swap::Cut, 0, 0, true);
    assert(s.wanted(3) == std::vector<bool>({false, true, false}));
    s.assign(2, 2, Swap::Cut, 0, 0, true);
    // The first key still draws input 1: only the input no key names any more is let go.
    assert(s.wanted(3) == std::vector<bool>({false, true, true}));
}

static void reassigning_the_current_input_cancels_a_swap_and_clearing_is_immediate() {
    KeySlots s(3);
    s.assign(1, 1, Swap::Cut, 0, kSecond, true);
    s.assign(1, 2, Swap::WhenReady, 0, kSecond, true);
    s.assign(1, 1, Swap::WhenReady, 0, kSecond, true);
    assert(s.slots[1].input == 1u && !s.slots[1].pending && !s.resolve(1, true, 2 * kSecond));
    s.assign(1, 2, Swap::WhenReady, 0, kSecond, true);
    s.assign(1, std::nullopt, Swap::WhenReady, 0, kSecond, true);   // removal while pending
    assert(!s.slots[1].input && !s.slots[1].pending);
    assert(s.wanted(3) == std::vector<bool>({false, false, false}));
}

int main() {
    first_assignment_and_cut_switch_at_once();
    on_air_swap_waits_for_a_frame();
    a_dead_source_takes_over_at_its_deadline();
    an_invisible_key_switches_at_once();
    two_keys_share_one_input();
    reassigning_the_current_input_cancels_a_swap_and_clearing_is_immediate();
    std::puts("key slots: ok");
    return 0;
}
