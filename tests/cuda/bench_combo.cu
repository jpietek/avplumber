// Cost of a downstream key made of several alpha inputs that are not browser pages, each placed its
// own way, on this GPU: the reference combo of the DSK work.
//   lower third   a full-frame clip (ProRes 4444), cropped to its band and placed 1:1;
//   bug           a full-frame clip (QuickTime Animation) scaled 6:1 into a corner, area filter;
//   logo          a still (PNG) at half size, rotated 12 degrees;
//   ticker        a key and fill pair, cropped, moved and at 70 % opacity.
// Every member is premultiplied packed 8-bit, what `canvas.alpha_layer: bgra` makes of them.
//   direct      the four as four keys over the program, as mixer_keyer draws a transformed key
//               (one launch over the canvas), and within their rectangles over a program copy;
//   flatten     the scene composed into its alpha layer: a launch pair per rectangle with the
//               whole table (before); each rectangle by the entry its own layers need; and one
//               launch that leaves the tiles no layer reaches (CudaRectDraw::drawFlatten), also
//               with the unscaled layers in a lean launch of their own; then each member alone;
//   key         the flattened scene keyed over the program: a copy and a launch per content
//               rectangle (before), a copy and one launch that leaves the tiles only the program
//               reaches (CudaRectDraw::drawOver), the occupancy reduction a frame that names its
//               rectangles no longer pays, and one more use (an AUX bus drawing it over a camera);
//   total       flatten and key, before and now, and the key alone: what a tick costs when no
//               member frame changed and the flatten node hands its last frame on;
//   uses        N keys of the scene per tick: inline (N x direct) against flattened.
// NV12 SDR and P010 PQ, 1080p; `--4k` the same at 2160p.
//   nvcc -std=c++17 -O2 -gencode arch=compute_89,code=compute_89 -I/usr/local/include \
//        tests/cuda/bench_combo.cu -lcuda -o /tmp/bench_combo
//   /tmp/bench_combo [--4k]     the table (about a minute); exit 2 when one launch is not cheaper
//                               than a launch per rectangle
#include <cuda.h>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <random>
#include <string>
#include "../../src/nodes/hwaccel/cuda_rect_scale.cu"
#include "../../src/nodes/hwaccel/cuda_rect_sampler.h"
#include "../../src/mixer/primitives/compositor_affine.hpp"
#include "rect_test_harness.cuh"
#include "rect_bench.cuh"

// One member: its table entry, the entry that draws it in a flatten, and its rectangle.
struct Member {
    AvpRectLayer layer;
    bool lean;   // bilinear and untransformed: composite_planes_flatten_lean draws it
    RectViewport view;
};

static bool bench(const Format &format, int transfer, int s, std::mt19937 &rng) {
    const int W = 1920 * s, H = 1080 * s;
    std::printf("%s %s, %dx%d\n", format.name, transfer == 1 ? "PQ" : "SDR", W, H);
    Surface program(format, W, H, false), keyed(format, W, H, false), flat(format, W, H, true), drawn(format, W, H, true),
        camera(format, W, H, false);
    program.noise(rng);
    camera.noise(rng);
    const auto box = [s](int x, int y, int w, int h) { return Box{x * s, y * s, w * s, h * s}; };
    const auto view = [&](Box b) { return avp::mixer::alignViewport(b.x, b.y, b.w, b.h, W, H); };

    const Box third = box(0, 740, 1920, 220), corner = box(1568, 32, 320, 180), strip_from = box(0, 900, 1920, 100),
              strip_to = box(0, 968, 1920, 100), logo_box = box(64, 64, 256, 256);
    const auto lower = graphic(W, H, box(32, 764, 1016, 172), rng, true), shapes = graphic(W, H, {0, 0, W, H}, rng, true),
               logo = graphic(512 * s, 512 * s, {0, 0, 512 * s, 512 * s}, rng, true), pair = graphic(W, H, strip_from, rng, true);
    std::vector<Member> members;
    members.push_back({rgbaEntry(*lower, third, third, format, true), true, view(third)});
    members.push_back({rgbaEntry(*shapes, {0, 0, W, H}, corner, format, true, 1.f, AVP_RECT_FILTER_AREA), false, view(corner)});
    {
        AvpRectLayer rotated = rgbaEntry(*logo, {0, 0, 512 * s, 512 * s}, logo_box, format, true);
        avp::mixer::LayerTransform t;
        t.crop = t.edges = {0, 0, double(512 * s), double(512 * s)};
        t.box = {double(logo_box.x), double(logo_box.y), double(logo_box.w), double(logo_box.h)};
        t.rotation_deg = 12;
        t.pivot_x = logo_box.x + logo_box.w / 2;
        t.pivot_y = logo_box.y + logo_box.h / 2;
        t.clip = {0, 0, W, H};
        makeAffine(rotated, t, format, 0);
        members.push_back({rotated, false, avp::mixer::alignViewport(rotated.dx[0], rotated.dy[0], rotated.dw[0], rotated.dh[0], W, H)});
    }
    members.push_back({rgbaEntry(*pair, strip_from, strip_to, format, true, 0.7f), true, view(strip_to)});

    std::vector<AvpRectLayer> combo;
    std::vector<RectViewport> rects;
    for (const Member &m : members) {
        combo.push_back(m.layer);
        rects.push_back(m.view);
    }
    long long covered = 0;
    for (const RectViewport &r : rects) covered += (long long)r.w * r.h;
    std::printf("  content: %zu rectangles, %lld %% of the canvas\n", rects.size(), covered * 100 / ((long long)W * H));

    // direct: four keys over the program
    const AvpRectLayer base = surfaceEntry(program, {0, 0, W, H}, {0, 0, W, H}, false);
    std::vector<AvpRectLayer> keys{base};
    keys.insert(keys.end(), combo.begin(), combo.end());
    Launch direct_whole(composite_planes_affine, keyed, keys, transfer);
    Launches direct_rects;
    for (const RectViewport &r : rects) direct_rects.push_back(std::make_unique<Launch>(composite_planes_affine, keyed, keys, transfer, &r));

    // flatten
    for (Surface *surface : {&flat, &drawn}) Launch(composite_planes_flatten, *surface, {}, transfer).run();
    Launches before, after;
    for (const Member &m : members) {
        before.push_back(std::make_unique<Launch>(composite_planes_flatten, drawn, combo, transfer, &m.view));
        after.push_back(std::make_unique<Launch>(m.lean ? Kernel(composite_planes_flatten_lean) : Kernel(composite_planes_flatten), drawn,
                                                 std::vector<AvpRectLayer>{m.layer}, transfer, &m.view));
        Launch(composite_planes_flatten, flat, combo, transfer, &m.view).run();
    }
    Launch whole(composite_planes_flatten, drawn, combo, transfer);
    // One launch over the canvas that leaves the tiles no layer reaches (AvpRectAlphaOut::keep):
    // every layer by the full pair, and the lean layers by the lean entry beside it.
    Launch sparse(composite_planes_flatten, drawn, combo, transfer, nullptr, 1);
    std::vector<AvpRectLayer> lean_layers, full_layers;
    for (const Member &m : members) (m.lean ? lean_layers : full_layers).push_back(m.layer);
    Launch sparse_lean(composite_planes_flatten_lean, drawn, lean_layers, transfer, nullptr, 1);
    Launch sparse_full(composite_planes_flatten, drawn, full_layers, transfer, nullptr, 1);

    // key the flattened scene, and one more use
    std::vector<AvpRectLayer> parts{base};
    for (const RectViewport &r : rects) parts.push_back(surfaceEntry(flat, {r.x, r.y, r.w, r.h}, {r.x, r.y, r.w, r.h}, true));
    Launches key;
    for (size_t k = 0; k < rects.size(); ++k)
        key.push_back(std::make_unique<Launch>(composite_planes_yuva, keyed, std::vector<AvpRectLayer>{base, parts[k + 1]}, transfer, &rects[k]));
    Launch key_sparse(composite_planes_yuva, keyed, parts, transfer, nullptr, 2);
    Occupancy flat_occ(flat.device[2], flat.pitch, format.bytes, format.bytes == 2 ? 0xFFFFu : 0xFFu, W, H);
    std::vector<AvpRectLayer> aux_layers = parts;
    aux_layers[0] = surfaceEntry(camera, {0, 0, W, H}, {0, 0, W, H}, false);
    Launch aux(composite_planes_yuva, keyed, aux_layers, transfer);
    check(cuCtxSynchronize(), "prepare");

    enum { kCopy, kDirect, kDirectRects, kBefore, kWhole, kOwn, kSparse, kSplit, kKeyBefore, kKey, kReduce, kAux, kTotalBefore,
           kTotal, kUnchanged };
    std::vector<Row> rows{
        {"control: program copy", [&] { copyProgram(program, keyed); }, {}},
        {"direct: 4 keys, one launch over the canvas (a transformed key)", [&] { direct_whole.run(); }, {}},
        {"direct: 4 keys, program copy + 4 rectangles", [&] { copyProgram(program, keyed); runAll(direct_rects); }, {}},
        {"flatten: full pair, whole table, per rectangle (before)", [&] { runAll(before); }, {}},
        {"flatten: full pair, one launch over the canvas", [&] { whole.run(); }, {}},
        {"flatten: each rectangle by its own entry and layers", [&] { runAll(after); }, {}},
        {"flatten: one launch, tiles no layer reaches left (full pair)", [&] { sparse.run(); }, {}},
        {"flatten: the same, lean layers by the lean entry (3 launches)", [&] { sparse_lean.run(); sparse_full.run(); }, {}},
        {"key: program copy + 4 content rectangles (before)", [&] { copyProgram(program, keyed); runAll(key); }, {}},
        {"key: program copy + one launch, tiles no key reaches left", [&] { copyProgram(program, keyed); key_sparse.run(); }, {}},
        {"key: occupancy reduction of the flattened frame", [&] { flat_occ.reduce(); }, {}},
        {"aux: the flattened scene over a camera, whole canvas", [&] { aux.run(); }, {}},
        {"total before: flatten (before) + reduction + key", [&] { runAll(before); flat_occ.reduce(); copyProgram(program, keyed); runAll(key); }, {}},
        {"total: flatten + key, one launch each", [&] { sparse.run(); copyProgram(program, keyed); key_sparse.run(); }, {}},
        {"total, no member frame changed: key alone", [&] { copyProgram(program, keyed); key_sparse.run(); }, {}},
    };
    // Each member's rectangle alone, by its own entry: where the flatten pass's time goes.
    static const char *const kNames[] = {"lower third, cropped, 1:1 (lean)", "bug, 6:1, area (full pair)",
                                         "logo, 2:1, rotated (full pair)", "ticker, moved, 70 % (lean)"};
    for (size_t k = 0; k < after.size(); ++k)
        rows.push_back({std::string("flatten member: ") + kNames[k], [&after, k] { after[k]->run(); }, {}});
    measure(rows);
    std::printf("  keys of the scene per tick: inline (N x direct) vs flattened (1 flatten + N x key), median ms\n");
    for (int n = 1; n <= 4; ++n)
        std::printf("    N=%d  inline %.3f  flattened %.3f  flattened, unchanged %.3f\n", n, n * rows[kDirect].median(),
                    rows[kSparse].median() + n * rows[kKey].median(), n * rows[kKey].median());
    const bool cheaper = rows[kSparse].median() <= rows[kBefore].median() && rows[kKey].median() <= rows[kKeyBefore].median();
    std::printf("  one launch <= a launch per rectangle: %s (flatten %.3f against %.3f ms, key %.3f against %.3f ms)\n",
                cheaper ? "met" : "MISSED", rows[kSparse].median(), rows[kBefore].median(), rows[kKey].median(), rows[kKeyBefore].median());
    return cheaper;
}

int main(int argc, char **argv) {
    CUcontext context = nullptr;
    try {
        check(cuInit(0), "initialize CUDA");
        check(cuDevicePrimaryCtxRetain(&context, 0), "retain primary context");
        check(cuCtxSetCurrent(context), "set context");
        std::mt19937 rng(20261128);
        const int scale = argc > 1 && !std::strcmp(argv[1], "--4k") ? 2 : 1;
        const bool sdr = bench(NV12, 2, scale, rng), pq = bench(P010, 1, scale, rng);
        return sdr && pq ? 0 : 2;
    } catch (const std::exception &e) {
        std::cerr << "FAIL: " << e.what() << "\n";
        return 1;
    }
}
