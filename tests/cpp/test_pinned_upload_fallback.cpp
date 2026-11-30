// A staged CudaPinnedUploader (host_to_cuda's) whose block the device refuses page-locked memory
// for (cuMemHostAlloc fails, as when decoders' page-locked frames hold it all) still makes the frame,
// from the picture's own pageable planes, and asks for the block again kBlockRetry later, not on
// every picture. Needs a CUDA device; exits 77 without one.
#include "cuda.hpp"
#include "nodes/hwaccel/CudaPinnedUploader.hpp"

#include <cassert>
#include <cstdio>
#include <cstring>
#include <thread>
#include <vector>

namespace {

constexpr int kWidth = 64, kHeight = 16;

// The staged picture is the frame: plane by plane, device to device.
struct CopyConvert: DeviceConvert {
    void launch(CUstream stream, CUdeviceptr staged, const RawPictureLayout &layout, AVFrame *frame, CUdeviceptr) override {
        for (int i = 0; i < 4 && layout.row_bytes[i]; ++i) {
            CUDA_MEMCPY2D copy{};
            copy.srcMemoryType = CU_MEMORYTYPE_DEVICE;
            copy.srcDevice = staged + CUdeviceptr(layout.plane_offset[i]);
            copy.srcPitch = size_t(layout.row_bytes[i]);
            copy.dstMemoryType = CU_MEMORYTYPE_DEVICE;
            copy.dstDevice = reinterpret_cast<CUdeviceptr>(frame->data[i]);
            copy.dstPitch = size_t(frame->linesize[i]);
            copy.WidthInBytes = size_t(layout.row_bytes[i]);
            copy.Height = size_t(layout.rows[i]);
            if (cuMemcpy2DAsync(&copy, stream) != CUDA_SUCCESS) throw Error("test conversion: cuMemcpy2DAsync");
        }
    }
};

tcuMemHostAlloc *real_alloc = nullptr;
bool refusing = false;
int asked = 0;
CUresult CUDAAPI hostAlloc(void **block, size_t bytes, unsigned int flags) {
    ++asked;
    return refusing ? CUDA_ERROR_OUT_OF_MEMORY : real_alloc(block, bytes, flags);
}

// A picture in libavcodec's own (pageable) buffers, every byte set from `seed`.
av::VideoFrame picture(uint8_t seed) {
    av::VideoFrame frame;
    AVFrame *raw = frame.raw();
    raw->format = AV_PIX_FMT_BGRA;
    raw->width = kWidth;
    raw->height = kHeight;
    if (av_frame_get_buffer(raw, 0) < 0) throw Error("av_frame_get_buffer");
    for (int y = 0; y < kHeight; ++y)
        for (int x = 0; x < kWidth * 4; ++x) raw->data[0][y * raw->linesize[0] + x] = uint8_t(seed + y * 7 + x);
    return frame;
}

void assertSame(CUcontext context, const av::VideoFrame &device, const av::VideoFrame &host) {
    std::vector<uint8_t> back(size_t(kWidth) * 4 * kHeight);
    assert(cuCtxPushCurrent(context) == CUDA_SUCCESS);
    CUDA_MEMCPY2D copy{};
    copy.srcMemoryType = CU_MEMORYTYPE_DEVICE;
    copy.srcDevice = reinterpret_cast<CUdeviceptr>(device.raw()->data[0]);
    copy.srcPitch = size_t(device.raw()->linesize[0]);
    copy.dstMemoryType = CU_MEMORYTYPE_HOST;
    copy.dstHost = back.data();
    copy.dstPitch = size_t(kWidth) * 4;
    copy.WidthInBytes = size_t(kWidth) * 4;
    copy.Height = kHeight;
    assert(cuMemcpy2D(&copy) == CUDA_SUCCESS);
    CUcontext previous;
    cuCtxPopCurrent(&previous);
    for (int y = 0; y < kHeight; ++y)
        assert(!std::memcmp(back.data() + y * kWidth * 4, host.raw()->data[0] + y * host.raw()->linesize[0], kWidth * 4));
}

}   // namespace

int main() {
    AVBufferRef *context_ref = nullptr;
    if (global_cuda.has_errors || av_hwdevice_ctx_create(&context_ref, AV_HWDEVICE_TYPE_CUDA, nullptr, nullptr, 0) < 0) {
        std::puts("no CUDA device");
        return 77;
    }
    auto device = std::make_shared<HWAccelDevice>(context_ref);
    const CUcontext context = static_cast<AVCUDADeviceContext *>(
        reinterpret_cast<AVHWDeviceContext *>(device->deviceContext()->data)->hwctx)->cuda_ctx;
    CopyConvert convert;
    CudaPinnedUploader uploader(device, AV_PIX_FMT_BGRA, kWidth, kHeight, AV_PIX_FMT_BGRA, &convert);

    real_alloc = cuMemHostAlloc;
    cuMemHostAlloc = &hostAlloc;
    const auto upload = [&](uint8_t seed) {
        const av::VideoFrame in = picture(seed);
        assertSame(context, uploader.uploadPicture(in.raw(), false), in);
    };

    // Refused: the frame is made from the picture's own planes, whole and right.
    refusing = true;
    upload(1);
    assert(asked == 1);
    // Page-locked memory there again: not asked for until kBlockRetry has passed, then the block is
    // made, once, and used from then on.
    refusing = false;
    upload(2);
    assert(asked == 1);
    std::this_thread::sleep_for(CudaPinnedUploader::kBlockRetry + std::chrono::milliseconds(50));
    upload(3);
    upload(4);
    assert(asked == 2);
    // A picture page-locked where it is never asks for the block (pageable here: the driver copies it).
    CudaPinnedUploader direct(device, AV_PIX_FMT_BGRA, kWidth, kHeight, AV_PIX_FMT_BGRA, &convert);
    const av::VideoFrame in = picture(5);
    assertSame(context, direct.uploadPicture(in.raw(), true), in);
    assert(asked == 2 && direct.copyUs() == 0);
    cuMemHostAlloc = real_alloc;
    std::puts("ok");
    return 0;
}
