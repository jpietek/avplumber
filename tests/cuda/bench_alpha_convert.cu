// Cost of the alpha conversion kernels (src/nodes/hwaccel/alpha_convert.cu) per picture: each
// reader family's usual formats into premultiplied bgra and into the canvas alpha layer, at 1080p
// and 2160p. Device time only (the pinned upload before it is a copy the uploader's stats report).
//
//   nvcc -std=c++17 -O2 -arch=sm_89 -I<ffmpeg prefix>/include tests/cuda/bench_alpha_convert.cu \
//        -L<ffmpeg prefix>/lib -lavutil -o bench_alpha_convert && ./bench_alpha_convert
//
// Prints the median and 95th percentile of 300 launches in microseconds. Other load on the GPU
// shows in the percentile first; note it with the numbers. Pictures with alpha are converted as
// three kinds of content, whose costs differ (alpha_convert.cu skips the arithmetic of transparent
// pixels): random bytes, opaque everywhere, and a graphic (the bottom fifth opaque, the rest
// transparent). An alpha layer is converted by both entries of alpha_to_yuva; `*` marks the one
// the converter launches for that canvas (alphaYuvaHdr).
#define AVP_ALPHA_HOST 1
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <random>
#include <stdexcept>
#include <vector>
#include "../../src/nodes/hwaccel/alpha_convert.cu"
#include "../../src/nodes/hwaccel/raw_frame_index.hpp"

using namespace avp::mixer;

static void check(cudaError_t result) {
    if (result != cudaSuccess) throw std::runtime_error(cudaGetErrorString(result));
}

struct Canvas { AVPixelFormat storage; int transfer; const char *name; };

enum class Content { Random, Opaque, Graphic };
static const char *const kContentNames[] = {"random", "opaque", "graphic"};

static void bench(AVPixelFormat format, int width, int height, const Canvas &canvas, Content content) {
    const RawPictureLayout layout(format, width, height);
    std::vector<uint8_t> picture(size_t(layout.frame_size));
    std::mt19937 rng(1);
    for (auto &byte : picture) byte = uint8_t(rng());   // the kernels do not branch on a sample's value but for alpha 0
    AvpAlphaReader reader = alphaReader(format, width, height, AVCOL_SPC_BT709, AVCOL_RANGE_MPEG, false);
    if (content != Content::Random)
        for (int y = 0; y < height; ++y)
            for (int x = 0; x < width; ++x) {
                uint8_t *at = picture.data() + layout.plane_offset[reader.c_plane[3]] + size_t(y) * layout.row_bytes[reader.c_plane[3]] +
                              size_t(x) * reader.c_step[3] + reader.c_offset[3];
                const uint8_t value = content == Content::Opaque || y >= height * 4 / 5 ? 0xff : 0;
                for (int b = 0; b < reader.bytes; ++b) at[b] = value;   // a word of all ones is opaque at any depth and shift
            }
    uint8_t *staged = nullptr, *out = nullptr;
    check(cudaMalloc(&staged, picture.size()));
    check(cudaMemcpy(staged, picture.data(), picture.size(), cudaMemcpyHostToDevice));
    for (int p = 0; p < 4; ++p) {
        reader.plane[p] = reinterpret_cast<unsigned long long>(staged + layout.plane_offset[p]);
        reader.pitch[p] = layout.row_bytes[p];
    }
    const bool bgra = canvas.storage == AV_PIX_FMT_BGRA;
    AvpAlphaTarget target = alphaTarget(canvas.storage, canvas.transfer, 203.f, 1000.f, false);
    if (!bgra) alphaIdentity(reader, target);
    const int bytes = bgra ? 4 : target.bytes, pitch = (width * bytes + 255) / 256 * 256;
    check(cudaMalloc(&out, size_t(pitch) * height * 4));
    for (int p = 0; p < 4; ++p) {
        target.plane[p] = reinterpret_cast<unsigned long long>(out + size_t(pitch) * height * p);
        target.pitch[p] = pitch;
    }
    unsigned gx, gy;
    alphaGrid(width, height, bgra ? 0 : target.log2_ch, gx, gy);
    // Median and 95th percentile of one entry: alpha_to_bgra, or alpha_to_yuva's (`other`: the one
    // the converter does not launch). The two entries' launches interleave.
    std::vector<double> us[2];
    for (int i = 0; i < 320; ++i)
        for (const bool other : {false, true}) {
            if (bgra && other) continue;
            const auto start = std::chrono::steady_clock::now();
            if (bgra) alpha_to_bgra<<<dim3(gx, gy), dim3(kAlphaBlockX, kAlphaBlockY)>>>(reader, target);
            else alphaToYuva(dim3(gx, gy), dim3(kAlphaBlockX, kAlphaBlockY), reader, target, other);
            check(cudaDeviceSynchronize());
            if (i >= 20) us[other].push_back(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count());
        }
    for (auto &v : us) std::sort(v.begin(), v.end());
    const auto median = [](const std::vector<double> &v) { return v[v.size() / 2]; };
    const auto p95 = [](const std::vector<double> &v) { return v[v.size() * 95 / 100]; };
    std::printf("%-14s %-7s %4dp -> %-9s %s  median %7.1f us  p95 %7.1f us", av_get_pix_fmt_name(format),
                reader.has_alpha ? kContentNames[int(content)] : "-", height, canvas.name,
                !bgra && target.identity ? "(codes)" : "(rgb)  ", median(us[0]), p95(us[0]));
    if (!bgra) {
        const bool hdr = alphaYuvaHdr(target);
        const std::vector<double> &buffered = hdr ? us[1] : us[0], &fused = hdr ? us[0] : us[1];
        std::printf("  |  buffered%s %7.1f  fused%s %7.1f", hdr ? " " : "*", median(buffered), hdr ? "*" : " ", median(fused));
    }
    std::printf("\n");
    cudaFree(staged);
    cudaFree(out);
}

int main() try {
    const Canvas canvases[] = {{AV_PIX_FMT_BGRA, 2, "bgra"}, {AV_PIX_FMT_NV12, 2, "nv12"}, {AV_PIX_FMT_NV16, 2, "nv16"},
                               {AV_PIX_FMT_P010LE, 2, "p010"}, {AV_PIX_FMT_P210LE, 2, "p210"}, {AV_PIX_FMT_P010LE, 1, "p010 pq"},
                               {AV_PIX_FMT_P210LE, 0, "p210 hlg"}};
    for (const int height : {1080, 2160})
        for (const AVPixelFormat format : {AV_PIX_FMT_YUVA444P12LE, AV_PIX_FMT_YUVA444P10LE, AV_PIX_FMT_YUVA420P,
                                           AV_PIX_FMT_ARGB, AV_PIX_FMT_BGRA, AV_PIX_FMT_UYVY422})
            for (const Content content : {Content::Random, Content::Opaque, Content::Graphic}) {
                if (content != Content::Random && !(av_pix_fmt_desc_get(format)->flags & AV_PIX_FMT_FLAG_ALPHA)) continue;
                for (const Canvas &canvas : canvases) bench(format, height * 16 / 9, height, canvas, content);
            }
    return 0;
} catch (const std::exception &e) {
    std::fprintf(stderr, "FAIL: %s\n", e.what());
    return 1;
}
