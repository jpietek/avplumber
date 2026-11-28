// Cost of the downstream keyer's pass on this GPU, at 1080p, as mixer_keyer draws it:
//   controls    the program alone (a 1:1 YUV blit) and the program copy keys are drawn over;
//   pages       four full-canvas, mostly transparent graphics pages (a lower third's band), keyed
//               as packed RGBA in one launch, without and with alpha occupancy (the cull of
//               transparent tiles), and the reduction that makes a page's occupancy;
//   reference   the reference combo, a ticker, a lower third and two corner bugs: (A) four
//               separate keys composed within their rectangles over the program copy, today's
//               way; (B) the same four as one flattened scene, flattened per content rectangle,
//               then keyed as its content rectangles (B key) and in total (B flatten + key); the
//               flatten by the lean entry the host picks for such combos, and by the full pair;
//   clips       (C) four full-canvas, mostly transparent alpha clips (one graphic each): as four
//               keys without and with occupancy, with the reductions a playing clip needs every
//               frame, and as one combo (flattened, then keyed with the occupancy of its alpha).
// NV12 SDR and P010 PQ. Acceptance (milestone 1 of the DSK work; doc/mixer.md): 4 pages with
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

// Straight colour noise; alpha opaque inside `box` with an 8-pixel soft edge, 0 elsewhere.
static std::unique_ptr<Rgba> graphic(int w, int h, Box box, std::mt19937 &rng) {
    return std::make_unique<Rgba>(w, h, false, [&](int x, int y, unsigned char *px) {
        for (int c = 0; c < 3; ++c) px[c] = static_cast<unsigned char>(rng());
        const int edge = std::min(std::min(x - box.x, box.x + box.w - 1 - x), std::min(y - box.y, box.y + box.h - 1 - y));
        px[3] = static_cast<unsigned char>(edge < 0 ? 0 : std::min(255, (edge + 1) * 32));
    });
}

// The occupancy of a source frame, as CudaRectDraw::occupancy makes it.
struct Occupancy {
    int stride, rows;
    CUdeviceptr map = 0;
    unsigned long long src;
    int pitch, step;
    unsigned mask;
    Occupancy(unsigned long long src_, int pitch_, int step_, unsigned mask_)
        : stride((kW + AVP_OCC_W - 1) / AVP_OCC_W), rows((kH + AVP_OCC_H - 1) / AVP_OCC_H), src(src_), pitch(pitch_), step(step_),
          mask(mask_) {
        check(cuMemAlloc(&map, size_t(stride) * rows), "allocate occupancy");
        reduce();
        check(cuCtxSynchronize(), "reduce");
    }
    ~Occupancy() { cuMemFree(map); }
    void reduce() const {
        alpha_occupancy<<<dim3(stride, rows), dim3(AVP_OCC_W, 8)>>>(src, 0, pitch, step, mask, kW, kH,
                                                                     reinterpret_cast<unsigned char *>(map), stride);
    }
    AvpRectLayer with(AvpRectLayer layer) const {
        layer.occ = map;
        layer.occ_stride = stride;
        layer.occ_rows = rows;
        return layer;
    }
};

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
        page_occ.push_back(std::make_unique<Occupancy>(pages.back()->device, pages.back()->pitch, 4, straight));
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

    // (C): four full-canvas clips, one graphic each where the combo has it.
    std::vector<std::unique_ptr<Rgba>> clips;
    std::vector<std::unique_ptr<Occupancy>> clip_occ;
    std::vector<AvpRectLayer> clips_plain{base}, clips_culled{base}, clip_members;
    for (const Graphic &g : kCombo) {
        clips.push_back(graphic(kW, kH, g.box, rng));
        clip_occ.push_back(std::make_unique<Occupancy>(clips.back()->device, clips.back()->pitch, 4, straight));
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
    Occupancy flat_occ(clip_flat.device[2], clip_flat.pitch, format.bytes, alpha_plane);
    Launch clips_flatten(flattener, drawn, members_culled, transfer);
    Launch clips_key(composite_planes_yuva, keyed, {base, flat_occ.with(surfaceEntry(clip_flat, {0, 0, kW, kH}, {0, 0, kW, kH}, true))},
                     transfer);
    check(cuCtxSynchronize(), "prepare");

    const auto reduceAll = [](const std::vector<std::unique_ptr<Occupancy>> &all) { for (const auto &o : all) o->reduce(); };
    enum { kProgram, kCopy, kPages, kPagesOcc, kReduce, kA, kBFlatten, kBFlattenFull, kBKey, kBTotal, kC, kCOcc, kCOccReduce, kCombo };
    std::vector<Row> rows{
        {"control: program only, 1:1 YUV blit", [&] { program_only.run(); }, {}},
        {"control: program copy", [&] { copyProgram(program, keyed); }, {}},
        {"pages: 4 full-canvas, one launch", [&] { pages_whole.run(); }, {}},
        {"pages: 4 full-canvas, one launch, occupancy", [&] { pages_whole_occ.run(); }, {}},
        {"pages: occupancy reduction of one page", [&] { page_occ[0]->reduce(); }, {}},
        {"reference A: 4 separate keys, program copy + 4 rectangles", [&] { copyProgram(program, keyed); runAll(separate); }, {}},
        {"reference B: flatten, a launch per content rectangle", [&] { runAll(flatten); }, {}},
        {"reference B: flatten with the full flatten pair (before the lean entry)", [&] { runAll(flatten_full); }, {}},
        {"reference B: key, program copy + 4 content rectangles", [&] { copyProgram(program, keyed); runAll(key_parts); }, {}},
        {"reference B: flatten + key", [&] { runAll(flatten); copyProgram(program, keyed); runAll(key_parts); }, {}},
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

int main() {
    CUcontext context = nullptr;
    try {
        check(cuInit(0), "initialize CUDA");
        check(cuDevicePrimaryCtxRetain(&context, 0), "retain primary context");
        check(cuCtxSetCurrent(context), "set context");
        std::mt19937 rng(20261128);
        const bool sdr = bench(NV12, 2, rng), pq = bench(P010, 1, rng);
        return sdr && pq ? 0 : 2;
    } catch (const std::exception &e) {
        std::cerr << "FAIL: " << e.what() << "\n";
        return 1;
    }
}
