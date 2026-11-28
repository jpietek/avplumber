#pragma once
// A software decoder's pictures in page-locked host memory of a CUDA device, so the device reads
// them where the decoder wrote them (host_to_cuda) and no CPU copies a picture to get it there.
//
// Why the decoder allocates them, instead of the uploader page-locking whatever buffers arrive
// (cuMemHostRegister, cached by address): a registration outlives the pages it locked. Once
// libavcodec frees a pool buffer and the allocator unmaps it, a new buffer at the same address is
// still "registered", and the device silently reads the old pages (measured on driver 620.70:
// munmap, MADV_DONTNEED and malloc_trim all end so, with CUDA_SUCCESS). Nothing tells a consumer
// when an AVBuffer it does not own goes away, so only the allocator can pair lock and unlock.
// Registering each frame for its one transfer is safe but costs more CPU than the copy it saves.
//
// The memory is ordinary (not write-combined): decoders read their own pictures back.
#include "cuda.hpp"
#include "hwaccel.hpp"
#include "util.hpp"

#include <cstring>
#include <memory>
#include <mutex>
#include <unordered_set>

extern "C" {
#include <libavcodec/avcodec.h>
#include <libavutil/buffer.h>
#include <libavutil/frame.h>
#include <libavutil/hwcontext.h>
#include <libavutil/hwcontext_cuda.h>
#include <libavutil/imgutils.h>
#include <libavutil/pixdesc.h>
}

namespace avp {

/// The page-locked blocks of one CUDA device that decoders' frames live in: an instance-shared
/// object under the device's hwaccel name. A consumer asks it whether a frame may be read by the
/// device directly.
class PinnedFrameMemory {
    mutable std::mutex mutex_;
    std::unordered_set<const uint8_t *> blocks_;
    size_t bytes_ = 0;

public:
    void add(const uint8_t *block, size_t bytes) {
        std::lock_guard<std::mutex> lock(mutex_);
        blocks_.insert(block);
        bytes_ += bytes;
    }
    void remove(const uint8_t *block, size_t bytes) {
        std::lock_guard<std::mutex> lock(mutex_);
        blocks_.erase(block);
        bytes_ -= bytes;
    }
    /// Whether every buffer of `frame` is a block of this memory, alive for as long as the frame is.
    bool holds(const AVFrame *frame) const {
        std::lock_guard<std::mutex> lock(mutex_);
        if (!frame->buf[0]) return false;
        for (int i = 0; i < AV_NUM_DATA_POINTERS && frame->buf[i]; ++i)
            if (!blocks_.count(frame->buf[i]->data)) return false;
        return true;
    }
    /// Host memory page-locked now, in bytes.
    size_t bytes() const {
        std::lock_guard<std::mutex> lock(mutex_);
        return bytes_;
    }
};

/// One decoder's frames in a PinnedFrameMemory: what its AVCodecContext::get_buffer2 calls. Each
/// frame is one block from a pool, which keeps as many blocks as were ever out at once, as
/// libavcodec's own pool does. Frames still out keep their memory after this object has gone.
class PinnedFramePool {
    // What a pool's blocks need to be freed; lives as long as FFmpeg's pool, which outlives this
    // object with its frames.
    struct Owner {
        std::shared_ptr<PinnedFrameMemory> memory;
        std::shared_ptr<HWAccelDevice> device;   // keeps the context alive
        CUcontext context;
        size_t block_bytes;
    };
    std::shared_ptr<PinnedFrameMemory> memory_;
    std::shared_ptr<HWAccelDevice> device_;
    CUcontext context_ = nullptr;
    std::mutex mutex_;   // frame threads ask for buffers at the same time
    AVBufferPool *pool_ = nullptr;
    // What pool_ was laid out for, and the layout.
    int format_ = AV_PIX_FMT_NONE, width_ = 0, height_ = 0;
    int linesize_[4] = {};
    size_t offset_[4] = {};

    static void forget(void *opaque) { delete static_cast<Owner *>(opaque); }
    static AVBufferRef *allocate(void *opaque, size_t size) {
        auto *owner = static_cast<Owner *>(opaque);
        void *block = nullptr;
        if (cuCtxPushCurrent(owner->context) != CUDA_SUCCESS) return nullptr;
        const bool ok = cuMemHostAlloc(&block, size, 0) == CUDA_SUCCESS;
        CUcontext previous;
        cuCtxPopCurrent(&previous);
        if (!ok) return nullptr;
        // Zeroed once, as the blocks of libavcodec's own pool are (av_buffer_allocz).
        std::memset(block, 0, size);
        owner->memory->add(static_cast<uint8_t *>(block), size);
        AVBufferRef *buffer = av_buffer_create(static_cast<uint8_t *>(block), size, &PinnedFramePool::free, owner, 0);
        if (!buffer) free(owner, static_cast<uint8_t *>(block));
        return buffer;
    }
    static void free(void *opaque, uint8_t *data) {
        auto *owner = static_cast<Owner *>(opaque);
        owner->memory->remove(data, owner->block_bytes);
        if (cuCtxPushCurrent(owner->context) == CUDA_SUCCESS) {
            cuMemFreeHost(data);
            CUcontext previous;
            cuCtxPopCurrent(&previous);
        }
    }

    // Lays the pool out for `frame`. What avcodec_default_get_buffer2 does before it allocates
    // (libavcodec/get_buffer.c, update_frame_pool): libavcodec has no call that tells a decoder's
    // frame layout without also allocating the frame from its own pool. One block a frame here,
    // each plane with the slack libavcodec gives it.
    int layOut(AVCodecContext *codec, const AVFrame *frame) {
        const auto format = static_cast<AVPixelFormat>(frame->format);
        int width = frame->width, height = frame->height, align[AV_NUM_DATA_POINTERS], linesize[4], unaligned;
        avcodec_align_dimensions2(codec, &width, &height, align);
        do {
            // Each plane's stride is to be a multiple of its alignment: widen until all are.
            if (const int r = av_image_fill_linesizes(linesize, format, width); r < 0) return r;
            width += width & ~(width - 1);
            unaligned = 0;
            for (int i = 0; i < 4; ++i) unaligned |= linesize[i] % align[i];
        } while (unaligned);
        ptrdiff_t strides[4];
        size_t sizes[4], total = 0;
        for (int i = 0; i < 4; ++i) strides[i] = linesize[i];
        if (const int r = av_image_fill_plane_sizes(sizes, format, height, strides); r < 0) return r;
        const size_t slack = 16 + kAlign - 1;   // get_buffer.c: decoders read a little past a plane
        for (int i = 0; i < 4; ++i) {
            offset_[i] = total;
            linesize_[i] = linesize[i];
            if (sizes[i]) total += (sizes[i] + slack + kAlign - 1) / kAlign * kAlign;
        }
        av_buffer_pool_uninit(&pool_);   // its blocks go as their frames come back
        auto *owner = new Owner{memory_, device_, context_, total};
        pool_ = av_buffer_pool_init2(total, owner, &PinnedFramePool::allocate, &PinnedFramePool::forget);
        if (!pool_) {
            delete owner;
            format_ = AV_PIX_FMT_NONE;
            return AVERROR(ENOMEM);
        }
        format_ = frame->format;
        width_ = frame->width;
        height_ = frame->height;
        return 0;
    }

public:
    static constexpr size_t kAlign = 64;   // of every plane: libavcodec's widest SIMD (its STRIDE_ALIGN)

    PinnedFramePool(std::shared_ptr<PinnedFrameMemory> memory, std::shared_ptr<HWAccelDevice> device):
        memory_(std::move(memory)), device_(std::move(device)) {
        if (!memory_ || !device_ || device_->hardwarePixelFormat() != AV_PIX_FMT_CUDA)
            throw Error("page-locked decoder frames need a CUDA hwaccel");
        context_ = static_cast<AVCUDADeviceContext *>(
            reinterpret_cast<AVHWDeviceContext *>(device_->deviceContext()->data)->hwctx)->cuda_ctx;
    }
    PinnedFramePool(const PinnedFramePool &) = delete;
    PinnedFramePool &operator=(const PinnedFramePool &) = delete;
    ~PinnedFramePool() { av_buffer_pool_uninit(&pool_); }

    /// AVCodecContext::get_buffer2. Libavcodec's own buffers for what cannot live here: a decoder
    /// that does not take a caller's buffers, a hardware or paletted frame, anything but video, or
    /// when the device has no more page-locked memory to give (the frame is then uploaded through
    /// a copy, as without this pool).
    int getBuffer(AVCodecContext *codec, AVFrame *frame, int flags) {
        const AVPixFmtDescriptor *layout = av_pix_fmt_desc_get(static_cast<AVPixelFormat>(frame->format));
        if (codec->codec_type != AVMEDIA_TYPE_VIDEO || !(codec->codec->capabilities & AV_CODEC_CAP_DR1) || !layout ||
            (layout->flags & (AV_PIX_FMT_FLAG_HWACCEL | AV_PIX_FMT_FLAG_PAL)))
            return avcodec_default_get_buffer2(codec, frame, flags);
        AVBufferRef *block = nullptr;
        {
            std::lock_guard<std::mutex> lock(mutex_);
            if (!pool_ || frame->format != format_ || frame->width != width_ || frame->height != height_)
                if (const int r = layOut(codec, frame); r < 0) return r;
            if ((block = av_buffer_pool_get(pool_))) {
                for (int i = 0; i < 4; ++i) {
                    frame->linesize[i] = linesize_[i];
                    frame->data[i] = linesize_[i] ? block->data + offset_[i] : nullptr;
                }
            }
        }
        if (!block) return avcodec_default_get_buffer2(codec, frame, flags);
        frame->buf[0] = block;
        frame->extended_data = frame->data;
        return 0;
    }
};

}   // namespace avp
