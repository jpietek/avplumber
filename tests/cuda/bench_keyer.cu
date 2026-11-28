// Cost of the downstream keyer's pass on this GPU, at 1080p, as mixer_keyer draws it:
//   controls    the program alone (a 1:1 YUV blit) and the program copy keys are drawn over;
//   pages       four full-canvas, mostly transparent graphics pages (a lower third's band), keyed
//               as packed RGBA in one launch, without and with alpha occupancy (the cull of
//               transparent tiles), and the reduction that makes a page's occupancy;
//   reference   the reference combo, a ticker, a lower third and two corner bugs: (A) four
//               separate keys composed within their rectangles over the program copy, today's
//               way; (B) the same four as one flattened scene, flattened and then keyed (B key)
//               by one launch each that leaves the tiles nothing reaches, and in total (B flatten
//               + key); before that, a launch per content rectangle; the flatten by the lean
//               entry the host picks for such combos, and by the full pair;
//   clips       (C) four full-canvas, mostly transparent alpha clips (one graphic each): as four
//               keys without and with occupancy, with the reductions a playing clip needs every
//               frame, and as one combo (flattened, then keyed with the occupancy of its alpha).
//   storage     one alpha source keyed as each canvas.alpha_layer stores it: a lower third
//               (1016x172) as premultiplied bgra (the packed entry) and as yuva (the alpha layer's
//               entry), 1:1 over the program; then in a table with an area-filtered PiP (4:1),
//               where bgra keeps composite_planes_filter and yuva takes composite_planes_yuva_filter
//               (the flatten pair before it), against that table without the key.
// NV12 SDR, NV16 SDR (4:2:2: a third more samples per key area), P010 SDR, P210 SDR and P010 PQ. Acceptance (milestone 1 of the DSK work; doc/mixer.md): 4 pages with
// occupancy at most 0.12 ms on an RTX 5080 (NV12); B key <= A; B total <= A + 0.02 ms;
// C with occupancy, counting the reductions a playing clip pays every frame, <= half of C without.
// Printed, with the verdicts, at the end of each format.
//   nvcc -std=c++17 -O2 -gencode arch=compute_89,code=compute_89 -I/usr/local/include \
//        tests/cuda/bench_keyer.cu -lcuda -o /tmp/bench_keyer
//   /tmp/bench_keyer          the table (under a minute); exit 2 when an acceptance was missed
#include <cuda.h>
#include <cstdio>
#include <iostream>
#include <random>
#include <string>
#include "../../src/nodes/hwaccel/cuda_rect_scale.cu"
#include "../../src/nodes/hwaccel/cuda_rect_sampler.h"
#include "rect_test_harness.cuh"
#include "rect_bench.cuh"

static constexpr int kW = 1920, kH = 1080;
struct Graphic { const char *name; Box box; };
static const Graphic kCombo[] = {{"ticker", {0, 968, 1920, 80}}, {"lower third", {32, 764, 1016, 172}},
                                 {"bug left", {32, 32, 304, 152}}, {"bug right", {1584, 32, 304, 152}}};

static bool accept(const char *what, float value, float limit) {
    const bool ok = value <= limit;
    std::printf("  %-58s %.3f <= %.3f ms: %s\n", what, value, limit, ok ? "met" : "MISSED");
    return ok;
}

static bool bench(const Format &format, int transfer, std::mt19937 &rng) {
    std::printf("%s %s, 1080p\n", format.name, transfer == 1 ? "PQ" : "SDR");
    Surface program(format, kW, kH, false), keyed(format, kW, kH, false), flat(format, kW, kH, true),
        drawn(format, kW, kH, true), clip_flat(format, kW, kH, true);
    program.noise(rng);
    const AvpRectLayer base = surfaceEntry(program, {0, 0, kW, kH}, {0, 0, kW, kH}, false);
    const unsigned straight = 0xFFu << 24, alpha_plane = format.bytes == 2 ? 0xFFFFu : 0xFFu;

    // Four full-canvas pages, each a lower third's band (rows 800 to 1000).
    std::vector<std::unique_ptr<Rgba>> pages;
    std::vector<std::unique_ptr<Occupancy>> page_occ;
    std::vector<AvpRectLayer> pages_plain{base}, pages_culled{base};
    for (int k = 0; k < 4; ++k) {
        pages.push_back(graphic(kW, kH, {0, 800, kW, 200}, rng));
        page_occ.push_back(std::make_unique<Occupancy>(pages.back()->device, pages.back()->pitch, 4, straight, kW, kH));
        pages_plain.push_back(rgbaEntry(*pages.back(), {0, 0, kW, kH}, {0, 0, kW, kH}, format, true));
        pages_culled.push_back(page_occ.back()->with(pages_plain.back()));
    }
    Launch program_only(composite_planes_yuv, keyed, {base}, transfer);
    Launch pages_whole(composite_planes, keyed, pages_plain, transfer);
    Launch pages_whole_occ(composite_planes, keyed, pages_culled, transfer);

    // The reference combo (A): its graphics at their own size, keyed within their rectangles.
    std::vector<std::unique_ptr<Rgba>> graphics;
    std::vector<AvpRectLayer> combo, keys{base};
    std::vector<RectViewport> rects;
    for (const Graphic &g : kCombo) {
        graphics.push_back(graphic(g.box.w, g.box.h, {0, 0, g.box.w, g.box.h}, rng));
        combo.push_back(rgbaEntry(*graphics.back(), {0, 0, g.box.w, g.box.h}, g.box, format, true));
        keys.push_back(combo.back());
        rects.push_back(avp::mixer::alignViewport(g.box.x, g.box.y, g.box.w, g.box.h, kW, kH));
    }
    Launches separate;
    for (const RectViewport &r : rects) separate.push_back(std::make_unique<Launch>(composite_planes, keyed, keys, transfer, &r));
    // (B): flattened per content rectangle, keyed as its content rectangles (avp.alpha.rects).
    // The entry the host picks for a flatten of bilinear, untransformed layers (compositeEntry).
    const Kernel flattener = composite_planes_flatten_lean;
    for (Surface *surface : {&flat, &drawn}) Launch(flattener, *surface, {}, transfer).run();
    for (const RectViewport &r : rects) Launch(flattener, flat, combo, transfer, &r).run();
    Launches flatten, flatten_full, key_parts;
    for (const RectViewport &r : rects) {
        flatten.push_back(std::make_unique<Launch>(flattener, drawn, combo, transfer, &r));
        flatten_full.push_back(std::make_unique<Launch>(composite_planes_flatten, drawn, combo, transfer, &r));
    }
    std::vector<AvpRectLayer> parts{base};
    for (const RectViewport &r : rects) parts.push_back(surfaceEntry(flat, {r.x, r.y, r.w, r.h}, {r.x, r.y, r.w, r.h}, true));
    for (const RectViewport &r : rects) key_parts.push_back(std::make_unique<Launch>(composite_planes_yuva, keyed, parts, transfer, &r));
    // As the host draws both now: one launch over the canvas that leaves the tiles no layer (the
    // flatten) or only the program copy (the key) reaches (AvpRectAlphaOut::keep).
    Launch flatten_one(flattener, drawn, combo, transfer, nullptr, 1), key_one(composite_planes_yuva, keyed, parts, transfer, nullptr, 2);

    // (C): four full-canvas clips, one graphic each where the combo has it.
    std::vector<std::unique_ptr<Rgba>> clips;
    std::vector<std::unique_ptr<Occupancy>> clip_occ;
    std::vector<AvpRectLayer> clips_plain{base}, clips_culled{base}, clip_members;
    for (const Graphic &g : kCombo) {
        clips.push_back(graphic(kW, kH, g.box, rng));
        clip_occ.push_back(std::make_unique<Occupancy>(clips.back()->device, clips.back()->pitch, 4, straight, kW, kH));
        clip_members.push_back(rgbaEntry(*clips.back(), {0, 0, kW, kH}, {0, 0, kW, kH}, format, true));
        clips_plain.push_back(clip_members.back());
        clips_culled.push_back(clip_occ.back()->with(clip_members.back()));
    }
    Launch clips_whole(composite_planes, keyed, clips_plain, transfer);
    Launch clips_whole_occ(composite_planes, keyed, clips_culled, transfer);
    // As a combo: flattened over the whole canvas (its members culled by their own occupancy),
    // then keyed as one alpha layer with the occupancy of its A plane.
    std::vector<AvpRectLayer> members_culled;
    for (size_t k = 0; k < clip_members.size(); ++k) members_culled.push_back(clip_occ[k]->with(clip_members[k]));
    Launch(flattener, clip_flat, members_culled, transfer).run();
    Occupancy flat_occ(clip_flat.device[2], clip_flat.pitch, format.bytes, alpha_plane, kW, kH);
    Launch clips_flatten(flattener, drawn, members_culled, transfer);
    Launch clips_key(composite_planes_yuva, keyed, {base, flat_occ.with(surfaceEntry(clip_flat, {0, 0, kW, kH}, {0, 0, kW, kH}, true))},
                     transfer);
    check(cuCtxSynchronize(), "prepare");

    const auto reduceAll = [](const std::vector<std::unique_ptr<Occupancy>> &all) { for (const auto &o : all) o->reduce(); };
    enum { kProgram, kCopy, kPages, kPagesOcc, kReduce, kA, kBFlattenRects, kBFlattenFull, kBKeyRects, kBFlatten, kBKey, kBTotal, kC,
           kCOcc, kCOccReduce, kCombo };
    std::vector<Row> rows{
        {"control: program only, 1:1 YUV blit", [&] { program_only.run(); }, {}},
        {"control: program copy", [&] { copyProgram(program, keyed); }, {}},
        {"pages: 4 full-canvas, one launch", [&] { pages_whole.run(); }, {}},
        {"pages: 4 full-canvas, one launch, occupancy", [&] { pages_whole_occ.run(); }, {}},
        {"pages: occupancy reduction of one page", [&] { page_occ[0]->reduce(); }, {}},
        {"reference A: 4 separate keys, program copy + 4 rectangles", [&] { copyProgram(program, keyed); runAll(separate); }, {}},
        {"reference B: flatten, a launch per content rectangle (before)", [&] { runAll(flatten); }, {}},
        {"reference B: flatten with the full flatten pair (before the lean entry)", [&] { runAll(flatten_full); }, {}},
        {"reference B: key, program copy + 4 content rectangles (before)", [&] { copyProgram(program, keyed); runAll(key_parts); }, {}},
        {"reference B: flatten, one launch", [&] { flatten_one.run(); }, {}},
        {"reference B: key, program copy + one launch", [&] { copyProgram(program, keyed); key_one.run(); }, {}},
        {"reference B: flatten + key", [&] { flatten_one.run(); copyProgram(program, keyed); key_one.run(); }, {}},
        {"clips C: 4 full-canvas keys", [&] { clips_whole.run(); }, {}},
        {"clips C: 4 full-canvas keys, occupancy", [&] { clips_whole_occ.run(); }, {}},
        {"clips C: 4 full-canvas keys, occupancy + 4 reductions", [&] { reduceAll(clip_occ); clips_whole_occ.run(); }, {}},
        {"clips C: as a combo, flatten + reduction + key", [&] { clips_flatten.run(); flat_occ.reduce(); clips_key.run(); }, {}},
    };
    measure(rows);
    bool ok = true;
    if (&format == &NV12) ok = accept("4 full-canvas pages with occupancy (5080 target)", rows[kPagesOcc].median(), 0.12f) && ok;
    ok = accept("reference B key <= A", rows[kBKey].median(), rows[kA].median()) && ok;
    ok = accept("reference B flatten + key <= A + 0.02", rows[kBTotal].median(), rows[kA].median() + 0.02f) && ok;
    // A playing clip's frame changes every tick, so the keyer reduces its occupancy every tick: the
    // row without the reductions is what a still costs, not a clip.
    ok = accept("clips C, occupancy + reductions <= half of C", rows[kCOccReduce].median(), 0.5f * rows[kC].median()) && ok;
    std::printf("  clips C as a combo: %.3f ms against %.3f separate with reductions\n", rows[kCombo].median(),
                rows[kCOccReduce].median());
    return ok;
}

// What canvas.alpha_layer costs a key: the same graphic stored as bgra and as yuva (the packed
// graphic flattened into the canvas's alpha layer, the picture alpha_to_yuva makes of it).
static void storage(const Format &format, std::mt19937 &rng) {
    std::printf("%s SDR, 1080p: one key by its storage\n", format.name);
    Surface program(format, kW, kH, false), keyed(format, kW, kH, false), camera(format, kW, kH, false), layer(format, 1016, 172, true);
    program.noise(rng);
    camera.noise(rng);
    const Box at{32, 764, 1016, 172}, pip{1360, 60, 480, 270};
    const auto picture = graphic(at.w, at.h, {0, 0, at.w, at.h}, rng, true);
    const AvpRectLayer base = surfaceEntry(program, {0, 0, kW, kH}, {0, 0, kW, kH}, false),
                       small = surfaceEntry(camera, {0, 0, kW, kH}, pip, false, 1.f, AVP_RECT_FILTER_AREA),
                       packed = rgbaEntry(*picture, {0, 0, at.w, at.h}, at, format, true);
    Launch(composite_planes_flatten_lean, layer, {}).run();
    Launch(composite_planes_flatten_lean, layer, {rgbaEntry(*picture, {0, 0, at.w, at.h}, {0, 0, at.w, at.h}, format, true)}).run();
    const AvpRectLayer yuva = surfaceEntry(layer, {0, 0, at.w, at.h}, at, true);
    Launch key_bgra(composite_planes, keyed, {base, packed}), key_yuva(composite_planes_yuva, keyed, {base, yuva}),
        pip_only(composite_planes_yuv_wide_filter, keyed, {base, small}), pip_bgra(composite_planes_filter, keyed, {base, small, packed}),
        pip_yuva(composite_planes_yuva_filter, keyed, {base, small, yuva}), pip_flatten(composite_planes_flatten, keyed, {base, small, yuva});
    check(cuCtxSynchronize(), "prepare");
    std::vector<Row> rows{
        {"key 1:1 over the program, bgra (composite_planes)", [&] { key_bgra.run(); }, {}},
        {"key 1:1 over the program, yuva (composite_planes_yuva)", [&] { key_yuva.run(); }, {}},
        {"program + area PiP, no key (composite_planes_yuv_wide_filter)", [&] { pip_only.run(); }, {}},
        {"program + area PiP + key, bgra (composite_planes_filter)", [&] { pip_bgra.run(); }, {}},
        {"program + area PiP + key, yuva (composite_planes_yuva_filter)", [&] { pip_yuva.run(); }, {}},
        {"program + area PiP + key, yuva (flatten pair, before)", [&] { pip_flatten.run(); }, {}},
    };
    measure(rows);
}

int main() {
    CUcontext context = nullptr;
    try {
        check(cuInit(0), "initialize CUDA");
        check(cuDevicePrimaryCtxRetain(&context, 0), "retain primary context");
        check(cuCtxSetCurrent(context), "set context");
        std::mt19937 rng(20261128);
        bool ok = true;
        for (const Format *format : {&NV12, &NV16, &P010, &P210}) ok = bench(*format, 2, rng) && ok;
        ok = bench(P010, 1, rng) && ok;
        for (const Format *format : {&NV12, &NV16, &P010, &P210}) storage(*format, rng);
        return ok ? 0 : 2;
    } catch (const std::exception &e) {
        std::cerr << "FAIL: " << e.what() << "\n";
        return 1;
    }
}
