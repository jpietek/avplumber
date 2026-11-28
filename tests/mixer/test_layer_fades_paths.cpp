// Layers of a scene drawn inside another scene's named item (fade_keys, layer_fades.hpp): such a
// layer answers to the outer item and to its own, each with its own described state, and its level
// and opacity are the products of theirs. One key per layer is the plain fade_key, unchanged.
//   g++ -std=c++17 -D__STDC_CONSTANT_MACROS -Isrc -Ideps/avcpp/src -Ideps/include $(pkg-config --cflags --libs libavutil)
//     tests/mixer/test_layer_fades_paths.cpp -o test_layer_fades_paths   (tests/mixer/test_scene_refs.py runs it)
#include "mixer/primitives/layer_fades.hpp"
#include <cassert>
#include <cmath>
#include <stdexcept>

void print_stack_trace() {}

using namespace avp::mixer;

static constexpr double kPeriod = 0.02;
static bool near(double a, double b, double eps = 1e-6) { return std::fabs(a - b) <= eps; }

// studio/monitor holds scene two_box: two_box/cam on, two_box/cam2 described off; pack drawn
// inline in studio without an id on its item keeps its single key; a plain layer.
static std::vector<LayerSpec> scene() {
    return parseLayersArray(Parameters::parse(R"([
        {"input": 0, "fade_keys": [{"key": "studio/monitor"}, {"key": "two_box/cam"}], "opacity": 0.5},
        {"input": 1, "fade_keys": [{"key": "studio/monitor"}, {"key": "two_box/cam2", "off": true}]},
        {"input": 2, "fade_keys": [{"key": "studio/monitor", "off": true}, {"key": "two_box/cam"}]},
        {"input": 3, "fade_key": "pack/bug"},
        {"input": 4}])"));
}

static std::vector<float> at(LayerFades &fades, double t) {
    auto layers = scene();
    fades.advance(t, kPeriod, t);
    fades.resolve(layers);
    std::vector<float> out;
    for (const auto &l : layers) out.push_back(l.opacity);
    return out;
}

static void each_key_keeps_its_described_state() {
    LayerFades fades;
    const auto o = at(fades, 1.0);
    assert(near(o[0], 0.5) && o[1] == 0.f && o[2] == 0.f && o[3] == 1.f && o[4] == 1.f);
}

static void the_outer_item_switches_every_layer_inside_it() {
    LayerFades fades;
    fades.apply({{"key", "studio/monitor"}, {"on", false}, {"seconds", 0}}, 1.0);
    auto o = at(fades, 1.0);
    assert(o[0] == 0.f && o[1] == 0.f && o[2] == 0.f && o[3] == 1.f);
    // On again: each inner item's own description decides again (cam2 stays off).
    fades.apply({{"key", "studio/monitor"}, {"on", true}, {"seconds", 0}}, 1.02);
    o = at(fades, 1.02);
    assert(near(o[0], 0.5) && o[1] == 0.f && o[2] == 1.f);
    // The inner item on with the outer one on: drawn; the outer off again hides it whatever the inner says.
    fades.apply({{"key", "two_box/cam2"}, {"on", true}, {"seconds", 0}}, 1.04);
    o = at(fades, 1.04);
    assert(o[1] == 1.f);
    fades.apply({{"key", "studio/monitor"}, {"on", false}, {"seconds", 0}}, 1.06);
    o = at(fades, 1.06);
    assert(o[1] == 0.f);
    // Reset of the outer key: back to its description (on for input 1), the inner state kept.
    fades.apply({{"key", "studio/monitor"}, {"reset", true}}, 1.08);
    o = at(fades, 1.08);
    assert(o[1] == 1.f && o[2] == 0.f);
}

static void levels_and_opacities_multiply() {
    LayerFades fades;
    fades.apply({{"key", "studio/monitor"}, {"on", false}, {"seconds", 1}, {"curve", "linear"}}, 1.0);
    fades.apply({{"key", "two_box/cam"}, {"opacity", 0.5}}, 1.0);
    fades.apply({{"key", "studio/monitor"}, {"opacity", 0.8}}, 1.0);
    at(fades, 1.0);
    const auto o = at(fades, 1.48);   // half way out (KeyFade's ramp starts a tick before the command's)
    LayerSpec layer = scene()[0];
    assert(near(fades.level(layer), 0.5, 1e-3));
    assert(near(o[0], 0.5 * 0.5 * 0.8 * 0.5, 1e-3));   // description x cam's x monitor's opacity x level
}

static void identity_is_not_appearance() {
    auto a = scene(), b = scene();
    b[0].fade_keys.pop_back();
    b[1].fade_keys.clear();
    assert(a[0] == b[0] && a[1] == b[1]);
}

static void malformed_paths_are_refused() {
    for (const char *bad : {R"([{"input": 0, "fade_keys": "a/b"}])",
                            R"([{"input": 0, "fade_keys": [{"key": "a/b"}], "fade_key": "a/b"}])",
                            R"([{"input": 0, "fade_keys": [{"key": "a/b"}], "off": true}])",
                            R"([{"input": 0, "fade_keys": [{"key": ""}]}])",
                            R"([{"input": 0, "fade_keys": [{"key": "a/b", "off": 1}]}])",
                            R"([{"input": 0, "fade_keys": ["a/b"]}])"}) {
        bool threw = false;
        try {
            parseLayersArray(Parameters::parse(bad));
        } catch (const std::exception &) {
            threw = true;
        }
        assert(threw);
    }
}

int main() {
    each_key_keeps_its_described_state();
    the_outer_item_switches_every_layer_inside_it();
    levels_and_opacities_multiply();
    identity_is_not_appearance();
    malformed_paths_are_refused();
    return 0;
}
