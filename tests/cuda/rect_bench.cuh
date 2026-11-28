#pragma once
// Shared by the rect kernel's benches (bench_flatten.cu, bench_keyer.cu): rows of frames timed on
// the device, measured together and paced, and the launches a frame is made of. Include after
// rect_test_harness.cuh, in a translation unit that compiles the alpha entries.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <functional>
#include <random>
#include <memory>
#include <string>
#include <thread>
#include <utility>
#include <vector>

// A row's frames are timed on the device from the first launch to the last. On a GPU that other
// processes use, a frame that meets a foreign time slice takes that much longer, whatever it draws:
// measured back to back, a row's few hundred frames last a few ticks of the other process, and its
// p95 says only whether one slice fell into them. So the rows are measured together: one frame of
// every row per round, a round every kPaceMs (about a tick: the launches then start on an idle
// device, as a compositor's do), in kRuns runs of kFrames rounds. A row's cost is its median over
// all of them; its p95 is the best of the runs', printed beside the worst, and the controls (the
// rows of code a change did not touch) show what the device added to every row.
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

// Colour noise; alpha opaque inside `box` with an 8-pixel soft edge, 0 elsewhere. Stored straight,
// or premultiplied as an alpha input's upload makes it.
static std::unique_ptr<Rgba> graphic(int w, int h, Box box, std::mt19937 &rng, bool premultiplied = false) {
    return std::make_unique<Rgba>(w, h, premultiplied, [&](int x, int y, unsigned char *px) {
        for (int c = 0; c < 3; ++c) px[c] = static_cast<unsigned char>(rng());
        const int edge = std::min(std::min(x - box.x, box.x + box.w - 1 - x), std::min(y - box.y, box.y + box.h - 1 - y));
        px[3] = static_cast<unsigned char>(edge < 0 ? 0 : std::min(255, (edge + 1) * 32));
    });
}

// The occupancy of a width x height source frame, as CudaRectDraw::occupancy makes it.
struct Occupancy {
    int stride, rows;
    CUdeviceptr map = 0;
    unsigned long long src;
    int pitch, step;
    unsigned mask;
    int width, height;
    Occupancy(unsigned long long src_, int pitch_, int step_, unsigned mask_, int width_, int height_)
        : stride((width_ + AVP_OCC_W - 1) / AVP_OCC_W), rows((height_ + AVP_OCC_H - 1) / AVP_OCC_H), src(src_), pitch(pitch_),
          step(step_), mask(mask_), width(width_), height(height_) {
        check(cuMemAlloc(&map, size_t(stride) * rows), "allocate occupancy");
        reduce();
        check(cuCtxSynchronize(), "reduce");
    }
    ~Occupancy() { cuMemFree(map); }
    void reduce() const {
        alpha_occupancy<<<dim3(stride, rows), dim3(AVP_OCC_W, 8)>>>(src, 0, pitch, step, mask, width, height,
                                                                     reinterpret_cast<unsigned char *>(map), stride);
    }
    AvpRectLayer with(AvpRectLayer layer) const {
        layer.occ = map;
        layer.occ_stride = stride;
        layer.occ_rows = rows;
        return layer;
    }
};
