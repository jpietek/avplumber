// Cost of a flattened graphics scene (a combo) on this GPU, at 1080p: the reference combo is one
// graphics scene of a ticker (1920x80), a lower third (1016x172) and two corner bugs (304x152),
// packed RGBA with soft edges, about 17 % of the canvas.
//   flatten     the scene composed into its alpha layer: one launch per content rectangle (what
//               the flatten node does), and one launch over the whole canvas for comparison;
//               also with an opaque YUV member mid-fade (the transformed path);
//   key         the flattened scene keyed over a program: whole, and as the keyer does it (a copy
//               of the program and a launch per content rectangle);
//   separate    the same four graphics as four packed keys over the program, today's way;
//   uses        inline (N x separate) against flattened (one flatten + N x key), N = 1..4.
// NV12 SDR and P010 PQ (a packed layer's transfer maths per sample).
//   nvcc -std=c++17 -O2 -gencode arch=compute_89,code=compute_89 -I/usr/local/include \
//        tests/cuda/bench_flatten.cu -lcuda -o /tmp/bench_flatten
//   /tmp/bench_flatten            the table (about half a minute); exit 2 when the flatten pass missed its limit
//   /tmp/bench_flatten --load     no table: loads the GPU until killed (tests/mixer/check_flatten_latency.py)
#include <cuda.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <functional>
#include <iostream>
#include <memory>
#include <random>
#include <string>
#include <thread>
#include <utility>
#include <vector>
#include "../../src/nodes/hwaccel/cuda_rect_scale.cu"
#include "../../src/nodes/hwaccel/cuda_rect_sampler.h"
#include "../../src/mixer/primitives/compositor_affine.hpp"
#include "rect_test_harness.cuh"

static constexpr int kW = 1920, kH = 1080;
struct Graphic { const char *name; Box box; };
static const Graphic kCombo[] = {{"ticker", {0, 968, 1920, 80}}, {"lower third", {32, 764, 1016, 172}},
                                 {"bug left", {32, 32, 304, 152}}, {"bug right", {1584, 32, 304, 152}}};

// A row's frames are timed on the device from the first launch to the last. On a GPU that other
// processes use, a frame that meets a foreign time slice takes that much longer, whatever it draws:
// measured back to back, a row's few hundred frames last a few ticks of the other process, and its
// p95 says only whether one slice fell into them. So the rows are measured together: one frame of
// every row per round, a round every kPaceMs (about a tick: the launches then start on an idle
// device, as a compositor's do), in kRuns runs of kFrames rounds. A row's cost is its median over
// all of them; its p95 is the best of the runs', printed beside the worst, and the controls (the
// rows of code the flatten pass did not touch) show what the device added to every row.
static constexpr int kRuns = 5, kFrames = 200, kPaceMs = 8;
struct Row {
    std::string what;
    std::function<void()> frame;
    std::vector<std::vector<float>> runs;   // per run, its frames' ms
    float median() const {
        std::vector<float> all;
        for (const auto &run : runs) all.insert(all.end(), run.begin(), run.end());
        std::sort(all.begin(), all.end());
        return all[all.size() / 2];
    }
    // (best, worst) of the runs' p95.
    std::pair<float, float> p95() const {
        float best = INFINITY, worst = 0;
        for (auto run : runs) {
            std::sort(run.begin(), run.end());
            const float p = run[run.size() * 95 / 100];
            best = std::min(best, p);
            worst = std::max(worst, p);
        }
        return {best, worst};
    }
};

static void measure(std::vector<Row> &rows) {
    CUevent start, stop;
    check(cuEventCreate(&start, CU_EVENT_DEFAULT), "event");
    check(cuEventCreate(&stop, CU_EVENT_DEFAULT), "event");
    for (int i = 0; i < 20; ++i)
        for (Row &row : rows) row.frame();
    check(cuCtxSynchronize(), "warm up");
    for (int run = 0; run < kRuns; ++run) {
        for (Row &row : rows) row.runs.emplace_back();
        for (int i = 0; i < kFrames; ++i) {
            std::this_thread::sleep_for(std::chrono::milliseconds(kPaceMs));
            // Another row first each round: the first launch after the pause must not always be the same row's.
            for (size_t k = 0; k < rows.size(); ++k) {
                Row &row = rows[(k + size_t(i)) % rows.size()];
                check(cuEventRecord(start, nullptr), "record");
                row.frame();
                check(cuEventRecord(stop, nullptr), "record");
                check(cuEventSynchronize(stop), "wait");
                float elapsed = 0;
                check(cuEventElapsedTime(&elapsed, start, stop), "elapsed");
                row.runs.back().push_back(elapsed);
            }
        }
    }
    cuEventDestroy(start);
    cuEventDestroy(stop);
    for (const Row &row : rows)
        std::printf("  %-64s median %.3f ms  p95 best %.3f worst %.3f ms\n", row.what.c_str(), row.median(), row.p95().first, row.p95().second);
}

using Launches = std::vector<std::unique_ptr<Launch>>;
static void runAll(const Launches &launches) { for (const auto &l : launches) l->run(); }

// The program copied onto `out`, as CudaRectDraw::drawOver starts.
static void copyProgram(const Surface &program, Surface &out) {
    for (int p = 0; p < 2; ++p) check(cuMemcpyDtoDAsync(out.device[p], program.device[p], program.host[p].size(), nullptr), "copy");
}

// Whether the flatten pass met its limit: the median, and the p95 of the quietest run. With the
// control's p95 over the limit in every run the device was too busy to tell.
static bool verdict(const char *what, const Row &row, const Row &control, float limit_ms) {
    const bool met = row.median() <= limit_ms && row.p95().first <= limit_ms;
    std::printf("  %s: p95 limit %.2f ms: %s (median %.3f, p95 of the quietest run %.3f; control \"%s\" p95 %.3f to %.3f)\n", what,
                limit_ms, met ? "met" : control.p95().first > limit_ms ? "not measurable, the device is busy" : "MISSED",
                row.median(), row.p95().first, control.what.c_str(), control.p95().first, control.p95().second);
    return met;
}

static bool bench(const Format &format, int transfer, float limit_ms, std::mt19937 &rng) {
    std::printf("%s %s, 1080p\n", format.name, transfer == 1 ? "PQ" : "SDR");
    // `flat` is the frame the keys read; the timed flatten rows draw into `drawn`.
    Surface program(format, kW, kH, false), keyed(format, kW, kH, false), flat(format, kW, kH, true), drawn(format, kW, kH, true),
        camera(format, 480, 270, false);
    program.noise(rng);
    camera.noise(rng);
    std::vector<std::unique_ptr<Rgba>> graphics;
    std::vector<AvpRectLayer> combo;
    std::vector<RectViewport> rects;
    for (const Graphic &g : kCombo) {
        const int w = g.box.w, h = g.box.h;
        graphics.push_back(std::make_unique<Rgba>(w, h, false, [&](int x, int y, unsigned char *px) {
            for (int c = 0; c < 3; ++c) px[c] = static_cast<unsigned char>(rng());
            px[3] = static_cast<unsigned char>(std::min(255, std::min(std::min(x, w - 1 - x), std::min(y, h - 1 - y)) * 16));
        }));
        combo.push_back(rgbaEntry(*graphics.back(), {0, 0, w, h}, g.box, format, true));
        rects.push_back(avp::mixer::alignViewport(g.box.x, g.box.y, w, h, kW, kH));
    }
    for (Surface *surface : {&flat, &drawn}) Launch(composite_planes_flatten, *surface, {}, transfer).run();
    for (const RectViewport &r : rects) Launch(composite_planes_flatten, flat, combo, transfer, &r).run();

    // flatten
    Launches per_rect, with_member_rects;
    for (const RectViewport &r : rects) per_rect.push_back(std::make_unique<Launch>(composite_planes_flatten, drawn, combo, transfer, &r));
    Launch one(composite_planes_flatten, drawn, combo, transfer);
    {
        // An opaque member at half its fade: a faded layer that is not blended draws transformed.
        AvpRectLayer faded = surfaceEntry(camera, {0, 0, 480, 270}, {720, 300, 480, 270}, false);
        avp::mixer::LayerTransform t;
        t.crop = t.edges = {0, 0, 480, 270};
        t.box = {720, 300, 480, 270};
        t.pivot_x = 960; t.pivot_y = 435;
        t.clip = {0, 0, kW, kH};
        makeAffine(faded, t, format, format.sub_y);
        faded.transparency = 0.5f;
        std::vector<AvpRectLayer> with_member = combo;
        with_member.insert(with_member.begin(), faded);
        std::vector<RectViewport> views = rects;
        views.push_back(avp::mixer::alignViewport(720, 300, 480, 270, kW, kH));
        for (const RectViewport &r : views)
            with_member_rects.push_back(std::make_unique<Launch>(composite_planes_flatten, drawn, with_member, transfer, &r));
    }

    // key the flattened scene
    const AvpRectLayer base = surfaceEntry(program, {0, 0, kW, kH}, {0, 0, kW, kH}, false);
    Launch key_whole(composite_planes_yuva, keyed, {base, surfaceEntry(flat, {0, 0, kW, kH}, {0, 0, kW, kH}, true)}, transfer);
    std::vector<AvpRectLayer> parts{base};
    for (const RectViewport &r : rects) parts.push_back(surfaceEntry(flat, {r.x, r.y, r.w, r.h}, {r.x, r.y, r.w, r.h}, true));
    Launches key_rects;
    for (const RectViewport &r : rects) key_rects.push_back(std::make_unique<Launch>(composite_planes_yuva, keyed, parts, transfer, &r));

    // the same graphics as four packed keys
    std::vector<AvpRectLayer> keys{base};
    keys.insert(keys.end(), combo.begin(), combo.end());
    Launch keys_whole(composite_planes, keyed, keys, transfer);
    Launches keys_rects;
    for (const RectViewport &r : rects) keys_rects.push_back(std::make_unique<Launch>(composite_planes, keyed, keys, transfer, &r));

    enum { kFlatten, kFlattenWhole, kFlattenMember, kKeyWhole, kKey, kSeparateWhole, kSeparate, kCopy };
    std::vector<Row> rows{
        {"flatten, a launch per content rectangle (4)", [&] { runAll(per_rect); }, {}},
        {"flatten, one launch over the whole canvas", [&] { one.run(); }, {}},
        {"flatten per rectangle, with a 480x270 YUV member mid-fade", [&] { runAll(with_member_rects); }, {}},
        {"key the flattened scene, one launch over the whole canvas", [&] { key_whole.run(); }, {}},
        {"key the flattened scene, program copy + its 4 content rectangles", [&] { copyProgram(program, keyed); runAll(key_rects); }, {}},
        {"control: 4 separate packed keys, one launch over the whole canvas", [&] { keys_whole.run(); }, {}},
        {"control: 4 separate packed keys, program copy + 4 rectangles", [&] { copyProgram(program, keyed); runAll(keys_rects); }, {}},
        {"control: program copy alone", [&] { copyProgram(program, keyed); }, {}},
    };
    measure(rows);
    const bool met = verdict("flatten per rectangle", rows[kFlatten], rows[kSeparate], limit_ms);
    verdict("flatten with a member mid-fade", rows[kFlattenMember], rows[kSeparate], limit_ms);
    std::printf("  uses of the graphics per tick: inline (N x separate keys) vs flattened (1 flatten + N x key), median ms\n");
    for (int n = 1; n <= 4; ++n)
        std::printf("    N=%d  inline %.3f  flattened %.3f\n", n, n * rows[kSeparate].median(), rows[kFlatten].median() + n * rows[kKey].median());
    return met;
}

int main(int argc, char **argv) {
    CUcontext context = nullptr;
    try {
        check(cuInit(0), "initialize CUDA");
        check(cuDevicePrimaryCtxRetain(&context, 0), "retain primary context");
        check(cuCtxSetCurrent(context), "set context");
        std::mt19937 rng(20261127);
        if (argc > 1 && std::string(argv[1]) == "--load") {
            // Whole-canvas area-filtered draws of a 4K noise frame, back to back.
            Surface source(P010, 3840, 2160, false), canvas(P010, kW, kH, false);
            source.noise(rng);
            Launch load(composite_planes_yuv_wide_filter, canvas,
                        {surfaceEntry(source, {0, 0, 3840, 2160}, {0, 0, kW, kH}, false, 1.f, AVP_RECT_FILTER_AREA)});
            std::cout << "loading the GPU; kill to stop" << std::endl;
            for (;;) {
                for (int i = 0; i < 8; ++i) load.run();
                check(cuCtxSynchronize(), "load");
            }
        }
        // The flatten pass's limits on an RTX 5080: p95 0.1 ms on an SDR canvas, 0.25 ms on a PQ one.
        const bool sdr = bench(NV12, 2, 0.1f, rng), pq = bench(P010, 1, 0.25f, rng);
        return sdr && pq ? 0 : 2;
    } catch (const std::exception &e) {
        std::cerr << "FAIL: " << e.what() << "\n";
        return 1;
    }
}
