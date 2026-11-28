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
//   /tmp/bench_flatten            the table
//   /tmp/bench_flatten --load     no table: loads the GPU until killed (tests/mixer/check_flatten_latency.py)
#include <cuda.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <functional>
#include <iostream>
#include <memory>
#include <random>
#include <string>
#include <vector>
#include "../../src/nodes/hwaccel/cuda_rect_scale.cu"
#include "../../src/nodes/hwaccel/cuda_rect_sampler.h"
#include "../../src/mixer/primitives/compositor_affine.hpp"
#include "rect_test_harness.cuh"

static constexpr int kW = 1920, kH = 1080;
struct Graphic { const char *name; Box box; };
static const Graphic kCombo[] = {{"ticker", {0, 968, 1920, 80}}, {"lower third", {32, 764, 1016, 172}},
                                 {"bug left", {32, 32, 304, 152}}, {"bug right", {1584, 32, 304, 152}}};

struct Timing { float median = 0, p95 = 0; };

// One frame's launches, timed on the device from the first to the last.
static Timing timeFrame(const std::function<void()> &frame) {
    CUevent start, stop;
    check(cuEventCreate(&start, CU_EVENT_DEFAULT), "event");
    check(cuEventCreate(&stop, CU_EVENT_DEFAULT), "event");
    for (int i = 0; i < 20; ++i) frame();
    check(cuCtxSynchronize(), "warm up");
    std::vector<float> ms;
    for (int i = 0; i < 400; ++i) {
        check(cuEventRecord(start, nullptr), "record");
        frame();
        check(cuEventRecord(stop, nullptr), "record");
        check(cuEventSynchronize(stop), "wait");
        float elapsed = 0;
        check(cuEventElapsedTime(&elapsed, start, stop), "elapsed");
        ms.push_back(elapsed);
    }
    std::sort(ms.begin(), ms.end());
    cuEventDestroy(start);
    cuEventDestroy(stop);
    return {ms[ms.size() / 2], ms[ms.size() * 95 / 100]};
}

static void row(const std::string &what, const Timing &t) {
    std::printf("  %-62s median %.3f ms  p95 %.3f ms\n", what.c_str(), t.median, t.p95);
}

using Launches = std::vector<std::unique_ptr<Launch>>;
static void runAll(const Launches &launches) { for (const auto &l : launches) l->run(); }

// The program copied onto `out`, as CudaRectDraw::drawOver starts.
static void copyProgram(const Surface &program, Surface &out) {
    for (int p = 0; p < 2; ++p) check(cuMemcpyDtoDAsync(out.device[p], program.device[p], program.host[p].size(), nullptr), "copy");
}

static void bench(const Format &format, int transfer, std::mt19937 &rng) {
    std::printf("%s %s, 1080p\n", format.name, transfer == 1 ? "PQ" : "SDR");
    Surface program(format, kW, kH, false), keyed(format, kW, kH, false), flat(format, kW, kH, true), camera(format, 480, 270, false);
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
    const RectViewport whole{0, 0, kW, kH};

    // flatten
    Launches per_rect, clear;
    clear.push_back(std::make_unique<Launch>(composite_planes_flatten, flat, std::vector<AvpRectLayer>{}, transfer));
    runAll(clear);
    for (const RectViewport &r : rects) per_rect.push_back(std::make_unique<Launch>(composite_planes_flatten, flat, combo, transfer, &r));
    const Timing flatten_rects = timeFrame([&] { runAll(per_rect); });
    row("flatten, a launch per content rectangle (4)", flatten_rects);
    Launch one(composite_planes_flatten, flat, combo, transfer);
    row("flatten, one launch over the whole canvas", timeFrame([&] { one.run(); }));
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
        Launches launches;
        std::vector<RectViewport> views = rects;
        views.push_back(avp::mixer::alignViewport(720, 300, 480, 270, kW, kH));
        for (const RectViewport &r : views) launches.push_back(std::make_unique<Launch>(composite_planes_flatten, flat, with_member, transfer, &r));
        row("flatten per rectangle, with a 480x270 YUV member mid-fade", timeFrame([&] { runAll(launches); }));
    }
    runAll(clear);
    runAll(per_rect);   // the frame the keys below read

    // key the flattened scene
    const AvpRectLayer base = surfaceEntry(program, {0, 0, kW, kH}, {0, 0, kW, kH}, false);
    Launch key_whole(composite_planes_yuva, keyed, {base, surfaceEntry(flat, {0, 0, kW, kH}, {0, 0, kW, kH}, true)}, transfer);
    row("key the flattened scene, one launch over the whole canvas", timeFrame([&] { key_whole.run(); }));
    std::vector<AvpRectLayer> parts{base};
    for (const RectViewport &r : rects) parts.push_back(surfaceEntry(flat, {r.x, r.y, r.w, r.h}, {r.x, r.y, r.w, r.h}, true));
    Launches key_rects;
    for (const RectViewport &r : rects) key_rects.push_back(std::make_unique<Launch>(composite_planes_yuva, keyed, parts, transfer, &r));
    const Timing key = timeFrame([&] { copyProgram(program, keyed); runAll(key_rects); });
    row("key the flattened scene, program copy + its 4 content rectangles", key);

    // the same graphics as four packed keys
    std::vector<AvpRectLayer> keys{base};
    keys.insert(keys.end(), combo.begin(), combo.end());
    Launch keys_whole(composite_planes, keyed, keys, transfer);
    row("4 separate packed keys, one launch over the whole canvas", timeFrame([&] { keys_whole.run(); }));
    Launches keys_rects;
    for (const RectViewport &r : rects) keys_rects.push_back(std::make_unique<Launch>(composite_planes, keyed, keys, transfer, &r));
    const Timing separate = timeFrame([&] { copyProgram(program, keyed); runAll(keys_rects); });
    row("4 separate packed keys, program copy + 4 rectangles (bounded)", separate);
    row("program copy alone", timeFrame([&] { copyProgram(program, keyed); }));

    std::printf("  uses of the graphics per tick: inline (N x separate keys) vs flattened (1 flatten + N x key), median ms\n");
    for (int n = 1; n <= 4; ++n)
        std::printf("    N=%d  inline %.3f  flattened %.3f\n", n, n * separate.median, flatten_rects.median + n * key.median);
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
        bench(NV12, 2, rng);
        bench(P010, 1, rng);
        return 0;
    } catch (const std::exception &e) {
        std::cerr << "FAIL: " << e.what() << "\n";
        return 1;
    }
}
