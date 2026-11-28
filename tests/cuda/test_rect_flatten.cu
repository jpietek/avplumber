// NVIDIA integration test of flattened scenes (composite_planes_flatten, its lean twin for bilinear,
// untransformed combos, which must draw the same frame, and the alpha layer kind):
// a combo of alpha layers flattened at its own size into an alpha layer (yuva_frame.hpp) and keyed
// 1:1 over a program must equal the same layers drawn directly over that program.
// Premultiplied "over" is associative; what differs is where each path rounds, so per plane:
//   - a sample no layer covers is the program, bit for bit;
//   - a sample whose top covering layer is opaque is that layer, bit for bit;
//   - with n soft layers (0 < alpha < 1) on a sample: at most 1 code apart for n <= 1, at most
//     min(n, 3) for n >= 2 with at most 1 % of those above 1; mean at most 0.35 over the covered
//     soft samples.
// The same key with Ac replaced by the box mean of A must FAIL on chroma: where layers overlap
// inside one chroma block the compounded coverage is not the mean of the luma alphas, which is
// why the layout carries Ac.
// One launch that leaves the tiles no layer reaches (AvpRectAlphaOut::keep), as the flatten node and
// the keyer draw, must give the same frame byte for byte and leave those tiles untouched.
// Formats NV12, NV16, P010, P210; graphics transfer SDR and PQ.
//   nvcc -std=c++17 -O2 -gencode arch=compute_89,code=compute_89 -I/usr/local/include \
//        tests/cuda/test_rect_flatten.cu -lcuda -o /tmp/test_rect_flatten
#include <cuda.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <iostream>
#include <memory>
#include <random>
#include <string>
#include <vector>
#include "../../src/nodes/hwaccel/cuda_rect_scale.cu"
#include "../../src/nodes/hwaccel/cuda_rect_sampler.h"
#include "../../src/mixer/primitives/compositor_affine.hpp"
#include "rect_test_harness.cuh"

using avp::mixer::LayerTransform;

static constexpr int kProgramW = 640, kProgramH = 360;
// The combo's own canvas and where it sits on the program (even, as content bounds are).
static constexpr int kComboW = 448, kComboH = 256, kOriginX = 64, kOriginY = 40;

struct PlaneResult {
    size_t covered = 0, soft = 0, stacked = 0, stacked_over_one = 0;
    double soft_sum = 0, plane_sum = 0;
    size_t samples = 0;
    std::string failure;
};

// Compares the keyed flatten `keyed` with the direct draw `direct`. `alone[i]` is layer i flattened
// alone: its A and Ac say where it covers and where it is soft. `resampled[i]`: the layer's alpha is
// interpolated (scaled, filtered or transformed), so where its stored A is full the alpha it was
// blended with may have been a fraction of a code below: such a sample counts as soft, not opaque.
static PlaneResult comparePlane(int plane, const Surface &direct, const Surface &keyed, const Surface &program,
                                const std::vector<std::unique_ptr<Surface>> &alone, const std::vector<bool> &resampled) {
    PlaneResult r;
    const int max = direct.maxCode(), sub_y = plane ? direct.format.sub_y : 0;
    const int ox = kOriginX >> plane, oy = kOriginY >> sub_y;
    const auto fail = [&](int x, int y, int c, const char *what, int n) {
        if (!r.failure.empty()) return;
        char text[200];
        std::snprintf(text, sizeof text, "plane %d (%d,%d) lane %d: %s (direct %d, keyed %d, program %d, %d soft layers)", plane,
                      x, y, c, what, direct.code(plane, x, y, c), keyed.code(plane, x, y, c), program.code(plane, x, y, c), n);
        r.failure = text;
    };
    for (int y = 0; y < direct.rows(plane); ++y)
        for (int x = 0; x < direct.groups(plane); ++x) {
            int soft = 0;
            bool covered = false, top_opaque = false;
            const int cx = x - ox, cy = y - oy;
            if (cx >= 0 && cy >= 0 && cx < alone[0]->groups(plane) && cy < alone[0]->rows(plane))
                for (size_t i = 0; i < alone.size(); ++i) {
                    const int a = alone[i]->code(2 + plane, cx, cy);
                    if (a == 0) continue;
                    covered = true;
                    top_opaque = a == max && !resampled[i];
                    soft += !top_opaque;
                }
            for (int c = 0; c < direct.lanes(plane); ++c) {
                const int d = std::abs(direct.code(plane, x, y, c) - keyed.code(plane, x, y, c));
                ++r.samples;
                r.plane_sum += d;
                if (!covered) {
                    if (keyed.code(plane, x, y, c) != program.code(plane, x, y, c)) fail(x, y, c, "an uncovered sample is not the program", 0);
                    if (d) fail(x, y, c, "an uncovered sample differs", 0);
                    continue;
                }
                ++r.covered;
                if (top_opaque && d) fail(x, y, c, "a sample under an opaque top layer differs", soft);
                if (!soft) {
                    if (d > 1) fail(x, y, c, "more than 1 code apart without a soft layer", soft);
                    continue;
                }
                ++r.soft;
                r.soft_sum += d;
                if (soft == 1) {
                    if (d > 1) fail(x, y, c, "more than 1 code apart under one soft layer", soft);
                    continue;
                }
                ++r.stacked;
                r.stacked_over_one += d > 1;
                if (d > std::min(soft, 3)) fail(x, y, c, "beyond min(n, 3) codes under stacked soft layers", soft);
            }
        }
    char text[160];
    if (r.failure.empty() && r.soft && r.soft_sum / double(r.soft) > 0.35) {
        std::snprintf(text, sizeof text, "plane %d: mean %.3f over the soft samples (limit 0.35)", plane, r.soft_sum / double(r.soft));
        r.failure = text;
    }
    return r;
}

struct Outcome {
    PlaneResult planes[2];
    bool ok() const { return planes[0].failure.empty() && planes[1].failure.empty(); }
};

// The entry CudaRectDraw::draw takes for `layers` on an ordinary canvas (compositeEntry), for a
// table of packed and YUV layers only: what the scene draws inline, unflattened.
static Kernel inlineEntry(const std::vector<AvpRectLayer> &layers) {
    avp::mixer::TableKinds k;
    for (const AvpRectLayer &l : layers) {
        const bool packed = l.kind >= AVP_RECT_KIND_RGB;
        k.rgb = k.rgb || packed;
        k.fade = k.fade || (packed && l.mul < 1.f);
        k.affine = k.affine || l.affine;
        k.filter = k.filter || l.filter != AVP_RECT_FILTER_BILINEAR;
        k.rgb_filter = k.rgb_filter || (packed && l.filter != AVP_RECT_FILTER_BILINEAR);
        k.wide = k.wide || l.filter == AVP_RECT_FILTER_AREA || l.filter == AVP_RECT_FILTER_MULTISAMPLE8 ||
                 l.filter == AVP_RECT_FILTER_BICUBIC;
    }
    using E = avp::mixer::CompositeEntry;
    switch (avp::mixer::compositeEntry(k, 2)) {
    case E::Full: return composite_planes;
    case E::Opacity: return composite_planes_opacity;
    case E::Filter: return composite_planes_filter;
    case E::RgbFilter: return composite_planes_rgb_filter;
    case E::Affine: return composite_planes_affine;
    default: throw std::runtime_error("inlineEntry: a table this test does not build");
    }
}

// Draws `combo` (entries on the combo's own canvas) both ways over `program`. `ablate`: the key
// reads the box mean of A in place of Ac. A combo without alpha layers is also drawn inline by the
// entry an ordinary canvas takes (inlineEntry): the flatten pair must draw every member as that
// entry does (packed layers under every filter included), within a code where nvcc rounds the two
// entries' arithmetic differently.
static Outcome flattenAndKey(const Format &format, int transfer, const Surface &program, const std::vector<AvpRectLayer> &combo,
                             bool ablate = false) {
    const AvpRectLayer base = surfaceEntry(program, {0, 0, kProgramW, kProgramH}, {0, 0, kProgramW, kProgramH}, false);
    std::vector<AvpRectLayer> on_program{base};
    for (const AvpRectLayer &layer : combo) on_program.push_back(movedBy(layer, kOriginX, kOriginY, format.sub_y));
    Surface direct(format, kProgramW, kProgramH, false);
    // The entry that draws everything, on an ordinary canvas: the layers' own arithmetic, no alpha out.
    compose(composite_planes_flatten, direct, on_program, transfer);
    direct.download();
    std::string inline_differs;
    if (std::none_of(combo.begin(), combo.end(), [](const AvpRectLayer &l) { return l.kind == AVP_RECT_KIND_YUVA; })) {
        Surface drawn(format, kProgramW, kProgramH, false);
        compose(inlineEntry(on_program), drawn, on_program, transfer);
        drawn.download();
        size_t apart = 0;
        for (int p = 0; p < 2; ++p)
            for (int y = 0; y < drawn.rows(p); ++y)
                for (int x = 0; x < drawn.groups(p); ++x)
                    for (int c = 0; c < drawn.lanes(p); ++c) {
                        const int d = std::abs(drawn.code(p, x, y, c) - direct.code(p, x, y, c));
                        if (d > 1 && inline_differs.empty())
                            inline_differs = " drawn inline, plane " + std::to_string(p) + " " + std::to_string(x) + "," +
                                             std::to_string(y) + " is " + std::to_string(d) + " codes from the flatten entry";
                        apart += d > 0;
                    }
        std::cout << "  inline entry against the flatten entry: " << apart << " samples a code apart\n";
    }

    Surface flat(format, kComboW, kComboH, true);
    compose(composite_planes_flatten, flat, combo, transfer);
    flat.download();
    // A combo of bilinear, untransformed layers takes the lean flatten entry: the same frame.
    bool lean_differs = false;
    const bool lean_applies =
        std::none_of(combo.begin(), combo.end(), [](const AvpRectLayer &l) { return l.affine || l.filter != AVP_RECT_FILTER_BILINEAR; });
    if (lean_applies) {
        Surface lean(format, kComboW, kComboH, true);
        compose(composite_planes_flatten_lean, lean, combo, transfer);
        lean.download();
        lean_differs = !lean.sameAs(flat);
    }
    // One launch that leaves the tiles no layer reaches (AvpRectAlphaOut::keep 1), into a clear
    // buffer: the same frame, by the full pair and by the lean entry.
    bool sparse_differs = false;
    for (Kernel entry : {Kernel(composite_planes_flatten), lean_applies ? Kernel(composite_planes_flatten_lean) : nullptr}) {
        if (!entry) continue;
        Surface sparse(format, kComboW, kComboH, true);
        compose(composite_planes_flatten_lean, sparse, {}, transfer);
        compose(entry, sparse, combo, transfer, nullptr, 1);
        sparse.download();
        sparse_differs = sparse_differs || !sparse.sameAs(flat);
    }
    if (ablate) {
        const int bh = 1 << format.sub_y;
        flat.fill([&](int p, int x, int y, int c) {
            if (p != 3) return flat.code(p, x, y, c);
            int sum = 0;
            for (int j = 0; j < bh; ++j) for (int i = 0; i < 2; ++i) sum += flat.code(2, x * 2 + i, y * bh + j);
            return (sum + bh) / (2 * bh);
        });
    }
    Surface keyed(format, kProgramW, kProgramH, false);
    compose(composite_planes_yuva, keyed,
            {base, surfaceEntry(flat, {0, 0, kComboW, kComboH}, {kOriginX, kOriginY, kComboW, kComboH}, true)}, transfer);
    keyed.download();
    // The key as the keyer draws it: over a copy of the program, one launch that leaves the tiles
    // only the program reaches (keep 2). The same frame as the launch that writes all of them.
    Surface over_copy(format, kProgramW, kProgramH, false);
    for (int p = 0; p < 2; ++p) over_copy.host[p] = program.host[p];
    over_copy.upload();
    compose(composite_planes_yuva, over_copy,
            {base, surfaceEntry(flat, {0, 0, kComboW, kComboH}, {kOriginX, kOriginY, kComboW, kComboH}, true)}, transfer, nullptr, 2);
    over_copy.download();
    const bool over_copy_differs = !ablate && !over_copy.sameAs(keyed);

    std::vector<std::unique_ptr<Surface>> alone;
    std::vector<bool> resampled;
    for (const AvpRectLayer &layer : combo) {
        resampled.push_back(layer.kind != AVP_RECT_KIND_YUV &&
                            (layer.affine || layer.filter != AVP_RECT_FILTER_BILINEAR || layer.dw[0] != layer.sw[0] ||
                             layer.dh[0] != layer.sh[0]));
        alone.push_back(std::make_unique<Surface>(format, kComboW, kComboH, true));
        compose(composite_planes_flatten, *alone.back(), {layer}, transfer);
        alone.back()->download();
    }
    Outcome out;
    for (int p = 0; p < 2; ++p) out.planes[p] = comparePlane(p, direct, keyed, program, alone, resampled);
    if (lean_differs) out.planes[0].failure += " the lean flatten entry drew another frame";
    if (sparse_differs) out.planes[0].failure += " the flatten that leaves unreached tiles drew another frame";
    if (over_copy_differs) out.planes[0].failure += " the key over a program copy drew another frame";
    out.planes[0].failure += inline_differs;
    return out;
}

// The stacked soft samples of one format's cases, per plane. The share of them more than one code
// apart is judged over all of the cases: one case may hold fewer than a hundred such samples, of
// which a single one is already over 1 %.
struct Stacked { size_t samples[2] = {0, 0}, over_one[2] = {0, 0}; };

static void report(const std::string &name, const Outcome &o, Stacked &total) {
    for (int p = 0; p < 2; ++p) {
        const PlaneResult &r = o.planes[p];
        total.samples[p] += r.stacked;
        total.over_one[p] += r.stacked_over_one;
        std::printf("  %-34s %s  soft %7zu  stacked %6zu (>1: %4zu)  soft mean %.3f  plane mean %.4f\n", name.c_str(),
                    p ? "chroma" : "luma  ", r.soft, r.stacked, r.stacked_over_one, r.soft ? r.soft_sum / double(r.soft) : 0.,
                    r.plane_sum / double(r.samples));
    }
    if (!o.ok()) throw std::runtime_error(name + ": " + (o.planes[0].failure.empty() ? o.planes[1].failure : o.planes[0].failure));
}

// Soft-edged graphics: colour noise under an alpha that ramps from the edges and has an opaque core.
static auto softGraphic(std::mt19937 &rng, int w, int h, int ramp) {
    return [&rng, w, h, ramp](int x, int y, unsigned char *px) {
        for (int c = 0; c < 3; ++c) px[c] = static_cast<unsigned char>(rng());
        const int edge = std::min(std::min(x, w - 1 - x), std::min(y, h - 1 - y));
        px[3] = static_cast<unsigned char>(std::min(255, edge * 255 / ramp));
    };
}

static void runFormat(const Format &format, int transfer, std::mt19937 &rng) {
    const std::string tag = std::string(format.name) + (transfer == 1 ? " pq" : " sdr");
    std::cout << tag << "\n";
    Surface program(format, kProgramW, kProgramH, false), camera(format, 160, 96, false);
    program.noise(rng);
    camera.noise(rng);
    const Rgba premultiplied(240, 120, true, softGraphic(rng, 240, 120, 24));
    const Rgba straight(200, 100, false, softGraphic(rng, 200, 100, 16));
    const Rgba blob(16, 16, false, softGraphic(rng, 16, 16, 9));
    const Rgba column(1, 16, false, [](int, int, unsigned char *px) { px[0] = 255; px[1] = 16; px[2] = 16; px[3] = 255; });
    // An alpha layer as a member: a soft graphic flattened on its own first (a nested combo).
    Surface member(format, 128, 96, true);
    compose(composite_planes_flatten, member, {rgbaEntry(straight, {30, 2, 128, 96}, {0, 0, 128, 96}, format, true)}, transfer);
    member.download();

    // The reference combo: at least three alpha inputs, each with its own transform.
    std::vector<AvpRectLayer> combo;
    combo.push_back(surfaceEntry(camera, {0, 0, 160, 96}, {20, 10, 160, 96}, false));                       // an opaque box
    combo.push_back(rgbaEntry(premultiplied, {0, 0, 240, 120}, {150, 30, 160, 80}, format, true, 1.f,       // 1.5:1, area
                              AVP_RECT_FILTER_AREA));
    {
        AvpRectLayer rotated = surfaceEntry(member, {0, 0, 128, 96}, {60, 130, 128, 96}, true);            // 15 degrees about a pivot
        LayerTransform t;
        t.crop = t.edges = {0, 0, 128, 96};
        t.box = {60, 130, 128, 96};
        t.rotation_deg = 15;
        t.pivot_x = 100; t.pivot_y = 150;
        t.clip = {0, 0, kComboW, kComboH};
        makeAffine(rotated, t, format, format.sub_y);
        combo.push_back(rotated);
    }
    {
        AvpRectLayer flipped = rgbaEntry(straight, {20, 10, 160, 80}, {260, 130, 160, 80}, format, true, 0.6f);   // cropped, mirrored, 60 %
        LayerTransform t;
        t.crop = t.edges = {20, 10, 160, 80};
        t.box = {260, 130, 160, 80};
        t.pivot_x = 340; t.pivot_y = 170;
        t.flip_h = true;
        t.clip = {0, 0, kComboW, kComboH};
        makeAffine(flipped, t, format, 0);
        combo.push_back(flipped);
    }
    // Two, then three soft layers overlapping inside the same chroma blocks (odd offsets).
    combo.push_back(rgbaEntry(blob, {0, 0, 16, 16}, {331, 21, 16, 16}, format, true));
    combo.push_back(rgbaEntry(blob, {0, 0, 16, 16}, {334, 24, 16, 16}, format, true));
    combo.push_back(rgbaEntry(blob, {0, 0, 16, 16}, {337, 27, 16, 16}, format, true, 0.7f));
    // Two opaque columns, each over one column of the same chroma blocks: their compounded chroma
    // coverage is 3/4 where the mean of their luma alphas is 1.
    combo.push_back(rgbaEntry(column, {0, 0, 1, 16}, {400, 20, 1, 16}, format, true));
    combo.push_back(rgbaEntry(column, {0, 0, 1, 16}, {401, 20, 1, 16}, format, true));
    Stacked stacked;
    report(tag + " combo", flattenAndKey(format, transfer, program, combo), stacked);
    {
        // Packed members only, under the filters a browser page or a graphic gets when it is scaled
        // (area, 8 samples, the cubic): the scene drawn inline takes composite_planes_rgb_filter.
        std::vector<AvpRectLayer> packed;
        packed.push_back(rgbaEntry(premultiplied, {0, 0, 240, 120}, {150, 30, 160, 80}, format, true, 1.f,
                                   AVP_RECT_FILTER_AREA));
        packed.push_back(rgbaEntry(premultiplied, {0, 0, 240, 120}, {10, 10, 80, 40}, format, true, 1.f,
                                   AVP_RECT_FILTER_AREA));                                                  // 3:1, area
        packed.push_back(rgbaEntry(straight, {0, 0, 200, 100}, {20, 140, 100, 50}, format, true, 1.f,
                                   AVP_RECT_FILTER_MULTISAMPLE8));
        packed.push_back(rgbaEntry(straight, {0, 0, 200, 100}, {250, 150, 150, 75}, format, false, 1.f,
                                   AVP_RECT_FILTER_AREA));                                                  // opaque
        packed.push_back(rgbaEntry(blob, {0, 0, 16, 16}, {331, 21, 24, 24}, format, true, 1.f, AVP_RECT_FILTER_BICUBIC));
        report(tag + " packed members, filtered", flattenAndKey(format, transfer, program, packed), stacked);
    }

    const Outcome ablated = flattenAndKey(format, transfer, program, combo, true);
    if (ablated.planes[1].failure.empty())
        throw std::runtime_error(tag + ": the key drawn with the mean of A for Ac passed; the test does not see chroma coverage");
    std::cout << "  without Ac (expected to fail): " << ablated.planes[1].failure << "\n";

    {
        // keep leaves a tile no layer reaches exactly as it was: noise stays noise beside a drawn blob.
        Surface kept(format, kComboW, kComboH, true), before(format, kComboW, kComboH, true);
        kept.noise(rng);
        for (int p = 0; p < 4; ++p) before.host[p] = kept.host[p];
        const AvpRectLayer one = rgbaEntry(blob, {0, 0, 16, 16}, {300, 100, 16, 16}, format, true);
        for (Kernel entry : {Kernel(composite_planes_flatten), Kernel(composite_planes_flatten_lean)}) {
            compose(entry, kept, {one}, transfer, nullptr, 1);
            kept.download();
            // The blob's tiles: 128 x 8 luma samples, and chroma tiles of twice the rows on 4:2:0.
            size_t drawn = 0;
            for (int p = 0; p < 4; ++p)
                for (int y = 0; y < kept.rows(p); ++y)
                    for (int x = 0; x < kept.groups(p); ++x) {
                        const int lx = x << (p & 1), ly = p & 1 ? y << format.sub_y : y;
                        const bool near = lx >= 256 && lx < 384 && ly >= 96 && ly < 128;
                        for (int c = 0; c < kept.lanes(p); ++c) {
                            const bool changed = kept.code(p, x, y, c) != before.code(p, x, y, c);
                            if (!near && changed) throw std::runtime_error(tag + ": a tile no layer reaches was written");
                            drawn += changed;
                        }
                    }
            if (!drawn) throw std::runtime_error(tag + ": the reached tiles were not drawn");
        }
    }
    for (int stack = 0; stack < 6; ++stack) {
        std::vector<AvpRectLayer> layers;
        const int count = 3 + int(rng() % 4);
        for (int i = 0; i < count; ++i) {
            const auto even = [&](int limit) { return int(rng() % (limit / 2)) * 2; };
            const float opacity = rng() % 3 ? 1.f : 0.25f + 0.25f * float(rng() % 3);
            switch (rng() % 5) {
            case 0:
                layers.push_back(surfaceEntry(camera, {0, 0, 160, 96}, {even(kComboW - 160), even(kComboH - 96), 160, 96}, false));
                break;
            case 1:   // an alpha layer 1:1, faded or not
                layers.push_back(surfaceEntry(member, {0, 0, 128, 96}, {even(kComboW - 128), even(kComboH - 96), 128, 96}, true, opacity));
                break;
            case 2: {   // scaled, each filter the packed layers have
                const int filters[] = {AVP_RECT_FILTER_BILINEAR, AVP_RECT_FILTER_MULTISAMPLE4, AVP_RECT_FILTER_AREA};
                const int w = 80 + int(rng() % 120), h = 40 + int(rng() % 60);
                layers.push_back(rgbaEntry(premultiplied, {0, 0, 240, 120}, {int(rng() % (kComboW - w)), int(rng() % (kComboH - h)), w, h},
                                           format, true, opacity, filters[rng() % 3]));
                break;
            }
            case 3:
                layers.push_back(rgbaEntry(straight, {0, 0, 200, 100}, {int(rng() % (kComboW - 200)), int(rng() % (kComboH - 100)), 200, 100},
                                           format, true, opacity));
                break;
            default:
                layers.push_back(rgbaEntry(blob, {0, 0, 16, 16}, {int(rng() % (kComboW - 64)), int(rng() % (kComboH - 64)), 64, 64},
                                           format, true, opacity));
            }
        }
        report(tag + " random stack " + std::to_string(stack), flattenAndKey(format, transfer, program, layers), stacked);
    }
    for (int p = 0; p < 2; ++p) {
        std::printf("  %s %s: %zu of %zu stacked soft samples more than 1 code apart\n", tag.c_str(), p ? "chroma" : "luma",
                    stacked.over_one[p], stacked.samples[p]);
        if (double(stacked.over_one[p]) > 0.01 * double(stacked.samples[p]))
            throw std::runtime_error(tag + ": over 1 % of the stacked soft samples are more than 1 code apart");
    }
}

int main() {
    try {
        CUcontext context = nullptr;
        check(cuInit(0), "initialize CUDA");
        check(cuDevicePrimaryCtxRetain(&context, 0), "retain primary context");
        check(cuCtxSetCurrent(context), "set context");
        std::mt19937 rng(20261127);
        for (const Format *format : {&NV12, &NV16, &P010, &P210})
            for (int transfer : {2, 1}) runFormat(*format, transfer, rng);
        std::cout << "PASS test_rect_flatten\n";
        return 0;
    } catch (const std::exception &e) {
        std::cerr << "FAIL: " << e.what() << "\n";
        return 1;
    }
}
