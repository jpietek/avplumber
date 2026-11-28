// What alpha keys cost per tick and how near the source they land, on every canvas format, at
// 1080p: nv12, nv16, p010le, p210le (SDR), each with both storages of canvas.alpha_layer (bgra:
// 8-bit premultiplied; yuva: the canvas's alpha layer). A tick is everything the GPU does for the
// keys of one frame: the conversion of each playing source (alpha_convert.cu), the occupancy
// reductions mixer_keyer makes of large keys, the flatten of a combo, the program copy where the
// keyer draws over one, and the launches, by the entries the host picks (cuda_rect_entries.h):
//   a  one key 1:1             a full-canvas clip (a lower third), culled by its occupancy
//   b  one key 3:1 under area  a full-canvas page drawn 640x360: bgra by composite_planes_rgb_filter
//                              (texture-unit taps on 8-bit canvases, exact on 10-bit), yuva by
//                              composite_planes_yuva_filter
//   c  a combo keyed as one    four full-canvas clips (lower third, ticker, two bugs) flattened
//                              (composite_planes_flatten_lean, each member culled by its occupancy
//                              in a launch that writes every tile: CudaRectDraw::drawFlatten) and
//                              keyed as one alpha layer with the occupancy of its A plane
//   d  8 keys on               eight full-canvas clips, one launch, each culled by its occupancy
// Beside each: the draw alone (the tick less its conversions), and for c what the same four cost
// keyed inline and what the flatten cost before its members were culled. Then the draw alone of a
// key beside other layers, which moves a table to another entry (cost only):
//   e  the lower third 1:1 over an area PiP (480x270)      bgra composite_planes_filter, yuva _yuva_filter
//   f  the lower third 1:1 over a quad split under area    the same
//   g  the lower third cut to its box, turned 5 degrees    bgra composite_planes_affine, yuva the flatten pair
//   h  the lower third 1:1 beside the PiP turned 5 degrees the same
// each beside the table without the key, by the entry it takes (_yuv_wide_filter, _yuv_affine).
// Sources are 8-bit straight RGBA (PNG, QuickTime Animation, NDI), noise-coloured with soft edges.
// Accuracy: the keyed canvas of each case against the float64 blend of the sources themselves
// (premultiplied means over a chroma block, and over 3x3 source pixels for case b; layers in draw
// order), in codes of the canvas depth over the samples a key covers; `stray` counts samples no key
// covers that differ from the program. Gated with yuva storage on every canvas and bgra on 8-bit
// ones (bgra on 10-bit is reported: its 8-bit colour is a step of 3.4 ten-bit codes), against the
// float64 reference R and its nearest code round(R), by the number n of soft layers (0 < alpha < 1,
// an opaque layer restarting the count) on the sample:
//   n <= 1  |out - round(R)| <= 1 (`over` counts the others), and for one key (a, b) also
//           |out - R| <= 1.45 luma, 1.25 chroma: a layer stored at canvas depth is rounded three
//           times, its colour (0.5), its alpha (0.5 / max, times the background's distance from
//           black: up to 0.43 luma, 0.22 chroma) and the canvas (0.5);
//   n >= 2  |out - round(R)| <= min(n, 3), and at most 1 % of these samples over 1 (`stacked`):
//           every stored layer is rounded once more (contracts C2.4, D-TOL).
//   nvcc -std=c++17 -O2 -gencode arch=compute_89,code=compute_89 -I<ffmpeg prefix>/include \
//        tests/cuda/bench_canvas_keys.cu -L<ffmpeg prefix>/lib -lavutil -lcuda -o bench_canvas_keys
//   bench_canvas_keys [markdown table path]
#define AVP_ALPHA_HOST 1
#include <cuda.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <random>
#include <sstream>
#include <string>
#include <vector>
#include "../../src/nodes/hwaccel/alpha_convert.cu"
#include "../../src/nodes/hwaccel/cuda_rect_scale.cu"
#include "../../src/nodes/hwaccel/cuda_rect_sampler.h"
#include "../../src/mixer/primitives/compositor_affine.hpp"
#include "rect_test_harness.cuh"
#include "rect_bench.cuh"

using avp::mixer::alphaGrid;
using avp::mixer::alphaReader;
using avp::mixer::alphaTarget;
using avp::mixer::kAlphaBlockX;
using avp::mixer::kAlphaBlockY;

static constexpr int kW = 1920, kH = 1080;
static const Box kWhole{0, 0, kW, kH};
// The combo's four, four more keys (the strap overlaps the lower third and the score), and the page of case b.
static const Box kGraphics[] = {{32, 764, 1016, 172}, {0, 968, 1920, 80},   {32, 32, 304, 152},    {1584, 32, 304, 152}, {808, 32, 304, 96},
                                {1200, 764, 688, 172}, {1584, 240, 304, 480}, {0, 700, 1920, 120}, {96, 54, 1728, 972}};
static constexpr int kClips = 9, kPage = 8;
static const Box kSmall{1216, 64, 640, 360};   // the page at 3:1

static AVPixelFormat avFormat(const Format &f) {
    return &f == &NV12 ? AV_PIX_FMT_NV12 : &f == &NV16 ? AV_PIX_FMT_NV16 : &f == &P010 ? AV_PIX_FMT_P010LE : AV_PIX_FMT_P210LE;
}

// A full-canvas source: straight RGBA, alpha 0 outside its graphic, whose left half is opaque and
// right half 60 %, with an 8-pixel soft edge.
struct Clip {
    Box box;
    std::vector<unsigned char> rgba;
    CUdeviceptr device = 0;
    AvpAlphaReader reader;
    Clip(Box b, std::mt19937 &rng) : box(b), rgba(size_t(kW) * kH * 4, 0) {
        for (int y = b.y; y < b.y + b.h; ++y)
            for (int x = b.x; x < b.x + b.w; ++x) {
                unsigned char *px = &rgba[(size_t(y) * kW + x) * 4];
                for (int c = 0; c < 3; ++c) px[c] = static_cast<unsigned char>(rng());
                const int edge = std::min(std::min(x - b.x, b.x + b.w - 1 - x), std::min(y - b.y, b.y + b.h - 1 - y));
                px[3] = static_cast<unsigned char>(std::min(x < b.x + b.w / 2 ? 255 : 153, (edge + 1) * 32));
            }
        check(cuMemAlloc(&device, rgba.size()), "allocate clip");
        check(cuMemcpyHtoD(device, rgba.data(), rgba.size()), "upload clip");
        reader = alphaReader(AV_PIX_FMT_RGBA, kW, kH, AVCOL_SPC_BT709, AVCOL_RANGE_MPEG, false);
        reader.plane[0] = device;
        reader.pitch[0] = kW * 4;
    }
    ~Clip() { cuMemFree(device); }
    Clip(const Clip &) = delete;
};

// One conversion launch, prepared: a clip into a bgra buffer or into an alpha layer.
struct Conversion {
    AvpAlphaReader reader;
    AvpAlphaTarget target;
    unsigned gx = 0, gy = 0;
    bool bgra = false;
    Conversion(const Clip &clip, const Rgba &out) : reader(clip.reader), target(alphaTarget(AV_PIX_FMT_BGRA, 2, 203.f, 1000.f, false)), bgra(true) {
        target.plane[0] = out.device, target.pitch[0] = out.pitch;
        alphaGrid(kW, kH, 0, gx, gy);
    }
    Conversion(const Clip &clip, const Surface &out) : reader(clip.reader), target(alphaTarget(avFormat(out.format), 2, 203.f, 1000.f, false)) {
        avp::mixer::alphaIdentity(reader, target);
        for (int p = 0; p < 4; ++p) target.plane[p] = out.device[p], target.pitch[p] = out.pitch;
        alphaGrid(kW, kH, target.log2_ch, gx, gy);
    }
    void run() const {
        if (bgra) alpha_to_bgra<<<dim3(gx, gy), dim3(kAlphaBlockX, kAlphaBlockY)>>>(reader, target);
        else alphaToYuva(dim3(gx, gy), dim3(kAlphaBlockX, kAlphaBlockY), reader, target);
    }
};

// ---- the float64 reference ----
struct Placed { const Clip *clip; Box dst; int ratio; };   // the whole frame drawn at 1:ratio into dst
struct Reference {
    std::vector<double> luma, chroma;   // chroma: two lanes per site
    std::vector<char> luma_drawn, chroma_drawn;
    std::vector<unsigned char> luma_soft, chroma_soft;   // soft layers since the last opaque one
};
static void countSoft(unsigned char &n, double a) {
    if (a >= 1) n = 0;
    else if (a > 0) ++n;
}
// A source pixel shaped: a, a (Y' - ky), a (Cb - kc), a (Cr - kc), at the canvas's code scale `s`.
static std::array<double, 4> source(const Clip &clip, int x, int y, double s) {
    const unsigned char *px = &clip.rgba[(size_t(y) * kW + x) * 4];
    const double a = px[3] / 255.0, R = px[0] / 255.0, G = px[1] / 255.0, B = px[2] / 255.0;
    const double yl = 0.2126 * R + 0.7152 * G + 0.0722 * B;
    return {a, a * 219 * yl * s, a * 224 * (B - yl) / 1.8556 * s, a * 224 * (R - yl) / 1.5748 * s};
}

// The area filter's taps along one axis at an integer shrink r (AreaFilter in cuda_rect_scale.cu:
// ceil(r / 2) bilinear taps r / n apart about the centre of the r source samples), as the weight
// of each of those samples. A box at even r; at 3:1, 3/8, 1/4, 3/8: the approved look, so the reference.
static std::vector<double> areaWeights(int r) {
    std::vector<double> w(size_t(r), 0.0);
    const int n = (r + 1) / 2;
    for (int i = 0; i < n; ++i) {
        const double at = 0.5 * (r - 1) + (i - 0.5 * (n - 1)) * double(r) / n;
        const int left = std::min(int(std::floor(at)), r - 1), right = std::min(left + 1, r - 1);
        w[size_t(left)] += (1 - (at - left)) / n, w[size_t(right)] += (at - left) / n;
    }
    return w;
}

// `chroma_first`: a scaled layer's chroma is the filter of its stored chroma plane (an alpha layer:
// each stored pair the mean of its block), not the block mean of the filtered picture (a packed
// layer). The same at 1:1 and under a box; different weights at 3:1.
static Reference reference(const Surface &program, const std::vector<Placed> &layers, bool chroma_first = false) {
    const Format &f = program.format;
    const double s = double(1 << (f.depth - 8)), ky = 16 * s, kc = 128 * s;
    const int rows = 1 << f.sub_y, cw = kW / 2, ch = kH >> f.sub_y;
    Reference ref;
    ref.luma.resize(size_t(kW) * kH), ref.chroma.resize(size_t(cw) * ch * 2);
    ref.luma_drawn.assign(ref.luma.size(), 0), ref.chroma_drawn.assign(size_t(cw) * ch, 0);
    ref.luma_soft.assign(ref.luma.size(), 0), ref.chroma_soft.assign(size_t(cw) * ch, 0);
    for (int y = 0; y < kH; ++y)
        for (int x = 0; x < kW; ++x) ref.luma[size_t(y) * kW + x] = program.code(0, x, y);
    for (int y = 0; y < ch; ++y)
        for (int x = 0; x < cw; ++x)
            for (int c = 0; c < 2; ++c) ref.chroma[(size_t(y) * cw + x) * 2 + c] = program.code(1, x, y, c);
    std::vector<double> shaped;   // per canvas sample of the layer's footprint: a, a (Y' - ky), a (Cb - kc), a (Cr - kc)
    for (const Placed &L : layers) {
        const int r = L.ratio;
        // The canvas samples the graphic reaches, widened to whole chroma blocks.
        const Box &b = L.clip->box;
        int x0 = L.dst.x + b.x / r, y0 = L.dst.y + b.y / r, x1 = L.dst.x + (b.x + b.w + r - 1) / r, y1 = L.dst.y + (b.y + b.h + r - 1) / r;
        x0 &= ~1, y0 &= ~(rows - 1), x1 = (x1 + 1) & ~1, y1 = (y1 + rows - 1) & ~(rows - 1);
        const int w = x1 - x0, h = y1 - y0;
        const std::vector<double> weights = areaWeights(r);
        shaped.assign(size_t(w) * h * 4, 0.0);
        for (int y = 0; y < h; ++y)
            for (int x = 0; x < w; ++x) {
                double *out = &shaped[(size_t(y) * w + x) * 4];
                for (int j = 0; j < r; ++j)
                    for (int i = 0; i < r; ++i) {
                        const std::array<double, 4> v = source(*L.clip, (x0 - L.dst.x + x) * r + i, (y0 - L.dst.y + y) * r + j, s);
                        for (int k = 0; k < 4; ++k) out[k] += weights[size_t(i)] * weights[size_t(j)] * v[size_t(k)];
                    }
                double &acc = ref.luma[size_t(y0 + y) * kW + x0 + x];
                acc = ky + out[1] + (1 - out[0]) * (acc - ky);
                if (out[0] > 0) ref.luma_drawn[size_t(y0 + y) * kW + x0 + x] = 1;
                countSoft(ref.luma_soft[size_t(y0 + y) * kW + x0 + x], out[0]);
            }
        for (int cy = 0; cy < h / rows; ++cy)
            for (int cx = 0; cx < w / 2; ++cx) {
                double a = 0, c[2] = {};
                for (int j = 0; j < rows; ++j)
                    for (int i = 0; i < 2; ++i) {
                        const double *in = &shaped[(size_t(cy * rows + j) * w + cx * 2 + i) * 4];
                        a += in[0], c[0] += in[2], c[1] += in[3];
                    }
                double n = 2.0 * rows;
                if (chroma_first && r > 1) {
                    // The r x r stored pairs under this site, each the mean of its block of source pixels.
                    a = c[0] = c[1] = 0, n = 1;
                    const int sx = ((x0 - L.dst.x) / 2 + cx) * r, sy = ((y0 - L.dst.y) / rows + cy) * r;
                    for (int j = 0; j < r; ++j)
                        for (int i = 0; i < r; ++i)
                            for (int v = 0; v < rows; ++v)
                                for (int u = 0; u < 2; ++u) {
                                    const std::array<double, 4> px = source(*L.clip, (sx + i) * 2 + u, (sy + j) * rows + v, s);
                                    const double weight = weights[size_t(i)] * weights[size_t(j)] / (2.0 * rows);
                                    a += weight * px[0], c[0] += weight * px[2], c[1] += weight * px[3];
                                }
                }
                const size_t site = size_t((y0 >> f.sub_y) + cy) * cw + (x0 >> 1) + cx;
                for (int k = 0; k < 2; ++k) {
                    double &acc = ref.chroma[site * 2 + k];
                    acc = kc + c[k] / n + (1 - a / n) * (acc - kc);
                }
                if (a > 0) ref.chroma_drawn[site] = 1;
                countSoft(ref.chroma_soft[site], a / n);
            }
    }
    return ref;
}

struct Tally {
    double worst = 0, sum = 0, single_worst = 0;   // single_worst: |out - R| where n <= 1
    long samples = 0, over = 0, stray = 0;
    long stacked_samples = 0, stacked = 0, beyond = 0;   // n >= 2: all, over 1, over min(n, 3)
    void add(double got, double want, int n) {
        const double off = std::fabs(got - want), code_off = std::fabs(got - std::floor(want + 0.5));
        worst = std::max(worst, off), sum += off, ++samples;
        if (n <= 1) {
            single_worst = std::max(single_worst, off);
            if (code_off > 1) ++over;
            return;
        }
        ++stacked_samples;
        if (code_off > 1) ++stacked;
        if (code_off > std::min(n, 3)) ++beyond;
    }
    double mean() const { return samples ? sum / samples : 0; }
    // The gate in the header; `bound`: the |out - R| of a sample under one layer, or 0 for none.
    bool met(double bound) const {
        return !over && !beyond && stacked * 100 <= stacked_samples && (bound <= 0 || single_worst <= bound);
    }
};
static constexpr double kSingleLumaBound = 1.45, kSingleChromaBound = 1.25;
// tally[0] luma, tally[1] chroma.
static std::array<Tally, 2> compare(Surface &out, const Surface &program, const Reference &ref) {
    out.download();
    std::array<Tally, 2> t;
    const int cw = kW / 2, ch = kH >> out.format.sub_y;
    for (int y = 0; y < kH; ++y)
        for (int x = 0; x < kW; ++x) {
            const size_t i = size_t(y) * kW + x;
            if (ref.luma_drawn[i]) t[0].add(out.code(0, x, y), ref.luma[i], ref.luma_soft[i]);
            else if (out.code(0, x, y) != program.code(0, x, y)) ++t[0].stray;
        }
    for (int y = 0; y < ch; ++y)
        for (int x = 0; x < cw; ++x) {
            const size_t i = size_t(y) * cw + x;
            for (int c = 0; c < 2; ++c) {
                if (ref.chroma_drawn[i]) t[1].add(out.code(1, x, y, c), ref.chroma[i * 2 + c], ref.chroma_soft[i]);
                else if (out.code(1, x, y, c) != program.code(1, x, y, c)) ++t[1].stray;
            }
        }
    return t;
}

static float pooledP95(const Row &row) {
    std::vector<float> all;
    for (const auto &run : row.runs) all.insert(all.end(), run.begin(), run.end());
    std::sort(all.begin(), all.end());
    return all[all.size() * 95 / 100];
}

static AvpRectLayer bgraEntry(const Rgba &store, Box dst, const Format &canvas, int filter = AVP_RECT_FILTER_BILINEAR, Box crop = kWhole) {
    AvpRectLayer key = rgbaEntry(store, crop, dst, canvas, true, 1.f, filter);
    key.r_off = 2, key.g_off = 1, key.b_off = 0, key.a_off = 3;   // alpha_to_bgra's byte order
    return key;
}

static bool bench(const Format &format, std::mt19937 &rng, const std::vector<std::unique_ptr<Clip>> &clips, std::ostream &table) {
    std::printf("%s SDR, %dx%d\n", format.name, kW, kH);
    Surface program(format, kW, kH, false), keyed(format, kW, kH, false);
    const int scale = 1 << (format.depth - 8);
    program.fill([&](int p, int, int, int) { return 16 * scale + int(rng() % ((p ? 224 : 219) * scale + 1)); });
    const AvpRectLayer base = surfaceEntry(program, kWhole, kWhole, false);
    const unsigned alpha_mask = format.bytes == 2 ? 0xFFFFu : 0xFFu;

    // Each clip as both storages, their conversions and occupancies.
    std::vector<std::unique_ptr<Rgba>> bgra;
    std::vector<std::unique_ptr<Surface>> yuva;
    std::vector<Conversion> convert[2];
    std::vector<std::unique_ptr<Occupancy>> occ[2];
    for (int k = 0; k < kClips; ++k) {
        bgra.push_back(std::make_unique<Rgba>(kW, kH, true, [](int, int, unsigned char *px) { px[0] = px[1] = px[2] = px[3] = 0; }));
        yuva.push_back(std::make_unique<Surface>(format, kW, kH, true));
        convert[0].emplace_back(*clips[k], *bgra.back());
        convert[1].emplace_back(*clips[k], *yuva.back());
        for (int s = 0; s < 2; ++s) convert[s].back().run();
        check(cuCtxSynchronize(), "convert");
        // Premultiplied colour is drawn even where alpha is 0: every byte counts (CudaRectDraw::occupancy).
        occ[0].push_back(std::make_unique<Occupancy>(bgra.back()->device, bgra.back()->pitch, 4, ~0u, kW, kH));
        occ[1].push_back(std::make_unique<Occupancy>(yuva.back()->device[2], yuva.back()->pitch, format.bytes, alpha_mask, kW, kH));
    }
    // What the conversions stored, as one number: the same before and after a change that must not move a code.
    unsigned long long stored = 1469598103934665603ull;
    const auto mix = [&](const std::vector<unsigned char> &bytes) { for (unsigned char b : bytes) stored = (stored ^ b) * 1099511628211ull; };
    for (int k = 0; k < kClips; ++k) {
        yuva[k]->download();
        for (int p = 0; p < 4; ++p) mix(yuva[k]->host[p]);
        check(cuMemcpyDtoH(bgra[k]->host.data(), bgra[k]->device, bgra[k]->host.size()), "download bgra");
        mix(bgra[k]->host);
    }
    std::printf("  stored layers %016llx\n", stored);
    const auto key = [&](int s, int k) {
        return occ[s][k]->with(s ? surfaceEntry(*yuva[k], kWhole, kWhole, true) : bgraEntry(*bgra[k], kWhole, format));
    };
    const auto keys = [&](int s, int count) {
        std::vector<AvpRectLayer> layers{base};
        for (int k = 0; k < count; ++k) layers.push_back(key(s, k));
        return layers;
    };
    const Kernel plain[2] = {composite_planes, composite_planes_yuva};

    // b: the page at 3:1 under area. A premultiplied packed layer takes its taps from the texture
    // unit where unitTapsAllowed holds (8-bit SDR canvases), through a texture over its buffer.
    CUtexObject pitched = 0;
    AvpRectLayer small_bgra = bgraEntry(*bgra[kPage], kSmall, format, AVP_RECT_FILTER_AREA);
    const bool unit = unitTapsFor(format, kW, kH, kSmall.w, kSmall.h);
    if (unit) {
        CUDA_RESOURCE_DESC resource;
        CUDA_TEXTURE_DESC sampler;
        avp::mixer::rectFilteredPitchDesc(bgra[kPage]->device, kW, kH, bgra[kPage]->pitch, resource, sampler);
        check(cuTexObjectCreate(&pitched, &resource, &sampler, nullptr), "texture over the bgra buffer");
        small_bgra.src[1] = pitched;
    }
    const RectViewport small_view = avp::mixer::alignViewport(kSmall.x, kSmall.y, kSmall.w, kSmall.h, kW, kH);
    Launch small0(composite_planes_rgb_filter, keyed, {base, small_bgra}, 2, &small_view);
    Launch small1(composite_planes_yuva_filter, keyed, {base, surfaceEntry(*yuva[kPage], kWhole, kSmall, true, 1.f, AVP_RECT_FILTER_AREA)},
                  2, nullptr, 2);
    const Launch *small[2] = {&small0, &small1};

    // c: the combo flattened from each storage, then keyed with the occupancy of its A plane.
    std::unique_ptr<Surface> flat[2];
    std::unique_ptr<Occupancy> flat_occ[2];
    std::unique_ptr<Launch> one[2], eight[2], four[2], flatten[2], flatten_culled[2], flat_key[2];
    for (int s = 0; s < 2; ++s) {
        one[s] = std::make_unique<Launch>(plain[s], keyed, keys(s, 1));
        four[s] = std::make_unique<Launch>(plain[s], keyed, keys(s, 4));
        eight[s] = std::make_unique<Launch>(plain[s], keyed, keys(s, 8));
        flat[s] = std::make_unique<Surface>(format, kW, kH, true);
        std::vector<AvpRectLayer> members, culled;
        for (int k = 0; k < 4; ++k) {
            culled.push_back(key(s, k));
            members.push_back(culled.back());
            members.back().occ = 0;   // as before the members were culled
        }
        flatten[s] = std::make_unique<Launch>(composite_planes_flatten_lean, *flat[s], members, 2, nullptr, 1);
        flatten_culled[s] = std::make_unique<Launch>(composite_planes_flatten_lean, *flat[s], culled, 2, nullptr, 0);
        // Culled and writing every tile, the flatten is the one that drew every member's tiles.
        flatten[s]->run();
        flat[s]->download();
        const auto whole = flat[s]->host;
        flatten_culled[s]->run();
        flat[s]->download();
        if (whole != flat[s]->host) throw std::runtime_error("the culled flatten differs from the whole one");
        flat_occ[s] = std::make_unique<Occupancy>(flat[s]->device[2], flat[s]->pitch, format.bytes, alpha_mask, kW, kH);
        flat_key[s] = std::make_unique<Launch>(composite_planes_yuva, keyed,
                                               std::vector<AvpRectLayer>{base, flat_occ[s]->with(surfaceEntry(*flat[s], kWhole, kWhole, true))});
    }
    // e to h: the lower third (clip 0) beside a filtered or turned picture, by the entries the host
    // picks with each storage (cuda_rect_entries.h), and the same tables without it.
    Surface camera(format, kW, kH, false);
    camera.noise(rng);
    const Box pip{1360, 60, 480, 270}, &third = kGraphics[0];
    const auto turned = [&](AvpRectLayer layer, Box crop, Box at, int source_sub_y) {
        avp::mixer::LayerTransform t;
        t.crop = t.edges = {double(crop.x), double(crop.y), double(crop.w), double(crop.h)};
        t.box = {double(at.x), double(at.y), double(at.w), double(at.h)};
        t.rotation_deg = 5;
        t.pivot_x = at.x + at.w / 2.0, t.pivot_y = at.y + at.h / 2.0;
        t.clip = {0, 0, kW, kH};
        makeAffine(layer, t, format, source_sub_y);
        return layer;
    };
    const AvpRectLayer small_pip = surfaceEntry(camera, kWhole, pip, false, 1.f, AVP_RECT_FILTER_AREA);
    const AvpRectLayer turned_pip = turned(surfaceEntry(camera, kWhole, pip, false, 1.f, AVP_RECT_FILTER_AREA), kWhole, pip, format.sub_y);
    std::vector<AvpRectLayer> quad;
    for (int i = 0; i < 4; ++i)
        quad.push_back(surfaceEntry(camera, kWhole, {(i & 1) * (kW / 2), (i >> 1) * (kH / 2), kW / 2, kH / 2}, false, 1.f, AVP_RECT_FILTER_AREA));
    const auto plus = [](std::vector<AvpRectLayer> v, const AvpRectLayer &layer) { v.push_back(layer); return v; };
    const AvpRectLayer turned_key[2] = {turned(bgraEntry(*bgra[0], third, format, AVP_RECT_FILTER_BILINEAR, third), third, third, 0),
                                        turned(surfaceEntry(*yuva[0], third, third, true), third, third, format.sub_y)};
    const Kernel over_filtered[2] = {composite_planes_filter, composite_planes_yuva_filter},
                 over_turned[2] = {composite_planes_affine, composite_planes_flatten};
    std::unique_ptr<Launch> beside[4][2];
    for (int s = 0; s < 2; ++s) {
        beside[0][s] = std::make_unique<Launch>(over_filtered[s], keyed, std::vector<AvpRectLayer>{base, small_pip, key(s, 0)});
        beside[1][s] = std::make_unique<Launch>(over_filtered[s], keyed, plus(quad, key(s, 0)));
        beside[2][s] = std::make_unique<Launch>(over_turned[s], keyed, std::vector<AvpRectLayer>{base, turned_key[s]});
        beside[3][s] = std::make_unique<Launch>(over_turned[s], keyed, std::vector<AvpRectLayer>{base, turned_pip, key(s, 0)});
    }
    Launch pip_alone(composite_planes_yuv_wide_filter, keyed, {base, small_pip}), quad_alone(composite_planes_yuv_wide_filter, keyed, quad),
        turned_alone(composite_planes_yuv_affine, keyed, {base, turned_pip});
    check(cuCtxSynchronize(), "prepare");

    const auto convertSome = [&](int s, int first, int count) { for (int k = first; k < first + count; ++k) convert[s][k].run(); };
    const auto reduceSome = [&](int s, int count) { for (int k = 0; k < count; ++k) occ[s][k]->reduce(); };
    // The draw of each case, without its conversions.
    const std::function<void(int)> draw[4] = {
        [&](int s) { reduceSome(s, 1); one[s]->run(); },
        [&](int s) { copyProgram(program, keyed); small[s]->run(); },
        [&](int s) { reduceSome(s, 4); flatten_culled[s]->run(); flat_occ[s]->reduce(); flat_key[s]->run(); },
        [&](int s) { reduceSome(s, 8); eight[s]->run(); },
    };
    const std::function<void(int)> conversions[4] = {
        [&](int s) { convertSome(s, 0, 1); }, [&](int s) { convertSome(s, kPage, 1); }, [&](int s) { convertSome(s, 0, 4); },
        [&](int s) { convertSome(s, 0, 8); }};
    const char *names[4] = {"a one key 1:1", "b one key 3:1 area", "c combo of 4 keyed as one", "d 8 keys on"};
    const char *storage[2] = {"bgra", "yuva"};

    // Accuracy first: one tick of each case, against the sources.
    std::vector<Placed> placed[4];
    placed[0] = {{clips[0].get(), kWhole, 1}};
    placed[1] = {{clips[kPage].get(), kSmall, 3}};
    for (int k = 0; k < 4; ++k) placed[2].push_back({clips[k].get(), kWhole, 1});
    for (int k = 0; k < 8; ++k) placed[3].push_back({clips[k].get(), kWhole, 1});
    std::array<Tally, 2> tally[4][2];
    bool ok = true;
    for (int c = 0; c < 4; ++c) {
        for (int s = 0; s < 2; ++s) {
            const Reference ref = reference(program, placed[c], s == 1);
            conversions[c](s);
            draw[c](s);
            tally[c][s] = compare(keyed, program, ref);
            const auto &t = tally[c][s];
            const bool gated = s == 1 || format.depth == 8, one_key = c < 2;
            const bool met = t[0].met(one_key ? kSingleLumaBound : 0) && t[1].met(one_key ? kSingleChromaBound : 0);
            std::printf("  accuracy %-26s %s%s: luma max %.3f (n<=1 %.3f) mean %.3f over %ld, stacked %ld of %ld, beyond %ld; "
                        "chroma max %.3f (n<=1 %.3f) mean %.3f over %ld, stacked %ld of %ld, beyond %ld; stray %ld; %s\n",
                        names[c], storage[s], c == 1 && s == 0 ? (unit ? " (unit taps)" : " (exact taps)") : "", t[0].worst,
                        t[0].single_worst, t[0].mean(), t[0].over, t[0].stacked, t[0].stacked_samples, t[0].beyond, t[1].worst,
                        t[1].single_worst, t[1].mean(), t[1].over, t[1].stacked, t[1].stacked_samples, t[1].beyond,
                        t[0].stray + t[1].stray, !gated ? "reported" : met ? "ok" : "FAILED");
            ok = ok && !(t[0].stray + t[1].stray) && (!gated || met);
        }
    }

    std::vector<Row> rows;
    for (int c = 0; c < 4; ++c)
        for (int s = 0; s < 2; ++s) {
            rows.push_back({std::string(names[c]) + ", " + storage[s] + ": tick", [&, c, s] { conversions[c](s); draw[c](s); }, {}});
            rows.push_back({std::string(names[c]) + ", " + storage[s] + ": draw alone", [&, c, s] { draw[c](s); }, {}});
        }
    for (int s = 0; s < 2; ++s) {
        rows.push_back({std::string("one conversion, rgba to ") + storage[s], [&, s] { convertSome(s, 0, 1); }, {}});
        rows.push_back({std::string("one occupancy reduction, ") + storage[s], [&, s] { reduceSome(s, 1); }, {}});
        rows.push_back({std::string("c inline: the 4 as separate keys, tick, ") + storage[s], [&, s] { convertSome(s, 0, 4); reduceSome(s, 4); four[s]->run(); }, {}});
        rows.push_back({std::string("c flatten alone, members not culled (before), ") + storage[s], [&, s] { flatten[s]->run(); }, {}});
        rows.push_back({std::string("c flatten alone, 4 reductions + culled members, ") + storage[s],
                        [&, s] { reduceSome(s, 4); flatten_culled[s]->run(); }, {}});
        rows.push_back({std::string("c key of the flat alone (+ its reduction), ") + storage[s], [&, s] { flat_occ[s]->reduce(); flat_key[s]->run(); }, {}});
    }
    rows.push_back({"control: program copy", [&] { copyProgram(program, keyed); }, {}});
    const char *beside_names[4] = {"e key over an area PiP", "f key over a quad split under area", "g key turned 5 degrees",
                                   "h key beside a turned PiP"};
    const size_t beside_first = rows.size();
    for (int c = 0; c < 4; ++c)
        for (int s = 0; s < 2; ++s)
            rows.push_back({std::string(beside_names[c]) + ", " + storage[s] + ": draw alone",
                            [&, c, s] { if (c != 2) reduceSome(s, 1); beside[c][s]->run(); }, {}});
    rows.push_back({"e/h without the key: area PiP (yuv_wide_filter)", [&] { pip_alone.run(); }, {}});
    rows.push_back({"f without the key: quad split (yuv_wide_filter)", [&] { quad_alone.run(); }, {}});
    rows.push_back({"h without the key: turned PiP (yuv_affine)", [&] { turned_alone.run(); }, {}});
    measure(rows);
    for (int c = 0; c < 4; ++c)
        for (int s = 0; s < 2; ++s) {
            const Row &tick = rows[size_t(c * 2 + s) * 2], &alone = rows[size_t(c * 2 + s) * 2 + 1];
            const auto &t = tally[c][s];
            char line[512];
            std::snprintf(line, sizeof line, "| %s | %s | %s | %.3f / %.3f | %.3f / %.3f | %.2f / %.3f | %.2f / %.3f | %ld / %ld |\n", format.name,
                          names[c], storage[s], tick.median(), pooledP95(tick), alone.median(), pooledP95(alone), t[0].worst, t[0].mean(),
                          t[1].worst, t[1].mean(), t[0].over + t[1].over, t[0].stacked + t[1].stacked);
            table << line;
        }
    for (int c = 0; c < 4; ++c)
        for (int s = 0; s < 2; ++s) {
            const Row &alone = rows[beside_first + size_t(c * 2 + s)];
            char line[512];
            std::snprintf(line, sizeof line, "| %s | %s | %s | - | %.3f / %.3f | - | - | - |\n", format.name, beside_names[c], storage[s],
                          alone.median(), pooledP95(alone));
            table << line;
        }
    if (pitched) { check(cuCtxSynchronize(), "finish"); cuTexObjectDestroy(pitched); }
    return ok;
}

int main(int argc, char **argv) {
    CUcontext context = nullptr;
    try {
        check(cuInit(0), "initialize CUDA");
        check(cuDevicePrimaryCtxRetain(&context, 0), "retain primary context");
        check(cuCtxSetCurrent(context), "set context");
        std::mt19937 rng(20261128);
        std::vector<std::unique_ptr<Clip>> clips;
        for (const Box &box : kGraphics) clips.push_back(std::make_unique<Clip>(box, rng));
        std::ostringstream table;
        table << "| canvas | case | storage | tick ms p50 / p95 | draw alone ms p50 / p95 | luma max / mean codes | chroma max / mean codes | "
                 "samples over 1 code: n <= 1 / stacked |\n"
                 "|---|---|---|---|---|---|---|---|\n";
        bool ok = true;
        for (const Format *format : {&NV12, &NV16, &P010, &P210}) ok = bench(*format, rng, clips, table) && ok;
        std::cout << table.str();
        if (argc > 1) std::ofstream(argv[1]) << table.str();
        std::cout << (ok ? "PASS" : "FAIL") << " bench_canvas_keys\n";
        return ok ? 0 : 1;
    } catch (const std::exception &e) {
        std::cerr << "FAIL: " << e.what() << "\n";
        return 1;
    }
}
