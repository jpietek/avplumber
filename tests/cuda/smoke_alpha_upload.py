"""Verify the mixer's alpha inputs end to end: real files with alpha, decoded by libavcodec in the
decoder's own layout, uploaded by host_to_cuda (one pinned copy, no CPU conversion) and converted
and premultiplied on the device.

    python3 demos/mixer/alpha_test_media.py <media> --seconds 1 --patterns trap,lower3rd,ramp
    PYTHONPATH=. python3 tests/cuda/smoke_alpha_upload.py <media> [--ffmpeg <the ffmpeg avplumber's libraries are of>]

Per format (ProRes 4444 and 4444 XQ: yuva444p12le; FFV1: yuva444p10le; QuickTime Animation: argb; PNG in MOV:
rgba; WebM VP9 with alpha through libvpx: yuva420p; a PNG still; raw bgra as an NDI receiver delivers it), each frame read back from the GPU is
within one code of a reference made here in float64 from the same decoder's native output (ffmpeg
-f rawvideo with no conversion), and within the lossless formats also of the pattern itself. A
pixel of alpha 0 is exactly zero, whatever colour its file keeps there (the trap pattern keeps
magenta). The frames are tagged premultiplied, a still is uploaded exactly once while its frames
keep coming, and a layout no reader covers stops the node by name. PNG and TGA sequences play
through three wraps of their loop, every picture the pattern's and the timestamps evenly spaced.
The files the node refuses (a paletted and a 16-bit PNG, CineForm) play through the mixer's
fallback chain, as straight RGBA within one code of swscale's own conversion, and the mixer's
choice between the chains (pyplumber.mixer.alpha.is_native_layout) is held against the node for every file here.
GPU readback is solely for verification.
"""
import argparse
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

from _harness import drain, finish, make_avp
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))   # the repository, for demos.mixer
from demos.mixer import alpha_test_media   # noqa: E402
from pyplumber import node as api
from pyplumber.mixer import alpha as alpha_inputs
from pyplumber.mixer.application import ALPHA_UPLOAD

FRAMES = 4
GPU = "alpha_gpu"
MATRICES = {"bt709": (0.2126, 0.0722), "smpte170m": (0.299, 0.114), "bt470bg": (0.299, 0.114)}
PLANAR = re.compile(r"yuva(420|422|444)p(?:(\d+)le)?")   # planar Y'CbCr with alpha: subsampling, bits
PACKED = {"rgba": (0, 1, 2, 3), "bgra": (2, 1, 0, 3), "argb": (1, 2, 3, 0), "abgr": (3, 2, 1, 0)}   # byte of R, G, B, A


def probe(ffmpeg, path, extra=()):
    ffprobe = str(Path(ffmpeg).with_name("ffprobe"))
    out = subprocess.run([ffprobe, "-v", "error", *extra, "-select_streams", "v:0", "-show_entries",
                          "stream=pix_fmt,width,height,color_space,color_range", "-of", "json", str(path)],
                         check=True, capture_output=True, text=True).stdout
    return json.loads(out)["streams"][0]


def native_frames(ffmpeg, path, stream, count, extra=()):
    """The first *count* decoded frames as the decoder made them: (R, G, B or Y, Cb, Cr; A) float64 codes."""
    fmt, w, h = stream["pix_fmt"], stream["width"], stream["height"]
    raw = subprocess.run([ffmpeg, "-v", "error", *extra, "-i", str(path), "-frames:v", str(count), "-f", "rawvideo",
                          "-pix_fmt", fmt, "-"], check=True, capture_output=True).stdout
    if fmt in PACKED:
        pictures = np.frombuffer(raw, np.uint8).reshape(-1, h, w, 4).astype(np.float64)
        return [tuple(p[..., i] for i in PACKED[fmt]) for p in pictures]
    layout = PLANAR.fullmatch(fmt)
    assert layout, f"no reference for {fmt}"
    # Y, Cb, Cr, A planes; a pixel takes its block's chroma sample, as the conversion reads it.
    sx, sy = int(layout[1] != "444"), int(layout[1] == "420")
    cw, ch = (w + sx) >> sx, (h + sy) >> sy
    samples = np.frombuffer(raw, "<u2" if layout[2] else np.uint8).astype(np.float64).reshape(-1, 2 * w * h + 2 * cw * ch)
    frames = []
    for f in samples:
        y, cb, cr, a = np.split(f, [w * h, w * h + cw * ch, w * h + 2 * cw * ch])
        cb, cr = (np.repeat(np.repeat(c.reshape(ch, cw), 1 << sy, axis=0), 1 << sx, axis=1)[:h, :w] for c in (cb, cr))
        frames.append((y.reshape(h, w), cb, cr, a.reshape(h, w)))
    return frames


def depth_of(fmt):
    match = PLANAR.fullmatch(fmt)
    assert match, fmt
    return int(match[2] or 8)


def premultiplied_rgba(stream, planes, premultiplied=False):
    """(R', G', B' times alpha at 0..255, alpha at 0..1) of a native frame, unrounded: the definition
    of host_to_cuda's bgra storage."""
    fmt = stream["pix_fmt"]
    c0, c1, c2, a = planes
    if fmt in PACKED:
        r, g, b, alpha = c0, c1, c2, a / 255
    else:
        depth = depth_of(fmt)
        unit, top = 1 << (depth - 8), (1 << depth) - 1
        kr, kb = MATRICES.get(stream.get("color_space"), MATRICES["bt709" if stream["height"] >= 720 else "smpte170m"])
        full = stream.get("color_range") == "pc"
        y = c0 / top if full else (c0 - 16 * unit) / (219 * unit)
        cb, cr = ((c - 128 * unit) / (top if full else 224 * unit) for c in (c1, c2))
        r, b = y + 2 * (1 - kr) * cr, y + 2 * (1 - kb) * cb
        g = (y - kr * r - kb * b) / (1 - kr - kb)
        r, g, b, alpha = 255 * r, 255 * g, 255 * b, a / top
    shape = 1.0 if premultiplied else alpha
    return np.stack([np.where(alpha > 0, c * shape, 0) for c in (r, g, b)], axis=-1), alpha


def canvas_yuva(stream, planes):
    """(Y, Cb, Cr at 8-bit scale, premultiplied over video black) of a native BT.709 limited-range
    4:4:4 frame for an nv12 canvas: luma per pixel, chroma the mean of each 2x2 block."""
    depth = depth_of(stream["pix_fmt"])
    unit, top = 1 << (depth - 8), (1 << depth) - 1
    a = planes[3] / top
    y = 16 + a * (planes[0] / unit - 16)
    chroma = [128 + (a * (c / unit - 128)).reshape(c.shape[0] // 2, 2, -1, 2).mean(axis=(1, 3)) for c in planes[1:3]]
    return y, chroma[0], chroma[1]


def build(source, storage, extra_upload=None, still=False, decoder=None, clocked=False, pinned=True):
    """input -> demux -> decode (CPU) -> host_to_cuda -> [hold ->] readback. Returns (avp, errors, nodes, edge).
    *pinned*: the decoder writes its frames into page-locked memory the device reads itself, as
    the mixer's clips are decoded; without it host_to_cuda copies every frame there first.
    A clip loops, so its nodes are there to ask when the first frames have been read; a still is read once.
    *storage* "fallback": the mixer's fallback chain in host_to_cuda's place, read back as rgba.
    *clocked*: the source's decoder tells no frame rate (raw pictures), so the readback is given one."""
    avp, errors = make_avp(GPU, capacity=4)
    upload = {"name": "upload", "src": "decoded", "dst": "uploaded", "hwaccel": GPU}
    # input_rec is the mixer's reader of files, and the one that loops; `input` reads once.
    reader = api.InputRec if source.get("loop_continuous_ts") else api.Input
    nodes = [reader({"name": "in", "dst": "packets", "loop": not still, **source}),
             api.Demux({"name": "demux", "src": "packets", "routing": {"v:0": "video"}}),
             api.DecVideo({"name": "decode", "src": "video", "dst": "decoded", "hwaccel": GPU, "hwaccel_only_for_codecs": [],
                           "pinned_frames": pinned and not still,
                           "options": {"threads": 2, "thread_type": "frame+slice"}, **(decoder or {})}),
             api.FilterVideo({**upload, "graph": ALPHA_UPLOAD}) if storage == "fallback" else
             alpha_inputs._node("host_to_cuda", {**upload, "storage": storage,
                               "source": "smoke", **({"canvas_format": "nv12", "canvas_color": "sdr"} if storage == "yuva" else {}),
                               **(extra_upload or {})})]
    edge = "uploaded"
    if still:
        nodes += [api.AssumeVideoFormat({"name": "kept", "src": edge, "dst": "kept", "ignore_eof": True, "width": 1920,
                                         "height": 1080, "pixel_format": "cuda", "real_pixel_format": "bgra"}),
                  api.RepeatLastFrame({"name": "hold", "src": "kept", "dst": "held", "fps": "50"})]
        edge = "held"
    if still or clocked:
        # The readback filter asks upstream for a frame rate: a still's decoder is gone by then,
        # and a raw picture's never knew one.
        nodes.append(api.ForceFPS({"name": "rate", "src": edge, "dst": "clocked", "fps": "50"}))
        edge = "clocked"
    nodes.append(api.FilterVideo({"name": "verify", "src": edge, "dst": "result", "hwaccel": GPU, "threads": 1,
                                  "graph": "hwdownload,format=" + {"yuva": "nv12", "fallback": "rgba"}.get(storage, "bgra")}))
    for node in nodes:
        node.parameters.update({"group": "probe", "auto_restart": "off"})
        avp.addNode(node)
    return avp, errors, nodes, avp.getEdge("result", "VideoFrame")


def read_bgra(frame):
    return np.frombuffer(frame.data[0], np.uint8).reshape(frame.height, frame.linesize[0])[:, :frame.width * 4] \
        .reshape(frame.height, frame.width, 4).astype(np.float64)


def check_bgra(got, colour, alpha, where):
    """A read-back bgra picture against the unrounded reference: within one code, alpha exact
    where the file's is 8-bit, and exactly nothing under alpha 0."""
    worst = max(float(np.abs(got[..., 2 - c] - np.clip(colour[..., c], 0, 255)).max()) for c in range(3))
    alpha_off = float(np.abs(got[..., 3] - alpha * 255).max())
    assert worst <= 1.0 and alpha_off <= 0.5 + 1e-9, f"{where}: colour {worst:.2f}, alpha {alpha_off:.2f} codes from the reference"
    assert not got[alpha == 0].any(), f"{where}: colour under alpha 0"
    return worst


def clip(name, path, ffmpeg, storage="bgra", pattern=None, decoder=None):
    """*decoder*: the FFmpeg decoder to use by name (a show's alpha.decoder), for a codec whose default one drops alpha.
    The clip plays twice: decoded into page-locked memory and read from there by the device, as in
    the mixer, and copied there by host_to_cuda. Both ways give the same bytes."""
    chosen = ("-c:v", decoder) if decoder else ()
    stream = probe(ffmpeg, path, extra=chosen)
    assert alpha_inputs.is_native_layout(stream["pix_fmt"]), f"{name}: the mixer would send {stream['pix_fmt']} to the fallback chain"
    wanted = native_frames(ffmpeg, path, stream, FRAMES, extra=chosen)
    # FFmpeg's libvpx wrapper puts a picture with alpha in a buffer of its own, whatever allocator
    # the decoder is given: such frames are copied as before.
    own_buffers = bool(decoder) and decoder.startswith("libvpx")
    direct = _play(name, path, stream, wanted, storage, pattern, decoder, pinned=True, direct=not own_buffers)
    copied = _play(name, path, stream, wanted, storage, pattern, decoder, pinned=False, direct=False)
    assert direct == copied, f"{name}: frames read from page-locked decoder memory differ from the copied ones"
    print(f"PASS: {name}: {len(direct)} frames byte for byte the same read where they were decoded and copied", flush=True)


def _play(name, path, stream, wanted, storage, pattern, decoder, pinned, direct):
    """One pass of clip(); returns the read-back frames' bytes. *direct*: the device is to read
    every frame where it was decoded."""
    avp, errors, nodes, out = build({"url": str(path)}, storage, decoder={"codec": decoder} if decoder else None, pinned=pinned)
    pictures = []
    try:
        avp.group("probe").startNodes()
        worst, count = 0.0, 0
        for i, frame in enumerate(drain(out, errors, timeout=30, limit=FRAMES)):
            count += 1
            # The picture's own bytes, not the padding of its rows: bgra, or nv12's two planes.
            rows = ((frame.height, frame.width), (frame.height // 2, frame.width)) if storage == "yuva" else ((frame.height, 4 * frame.width),)
            pictures.append(tuple(np.frombuffer(data, np.uint8).reshape(-1, pitch)[:h, :w].tobytes()
                                  for data, pitch, (h, w) in zip(frame.data, frame.linesize, rows)))
            if storage == "yuva":
                y, cb, cr = canvas_yuva(stream, wanted[i])
                luma = np.frombuffer(frame.data[0], np.uint8).reshape(-1, frame.linesize[0])[:frame.height, :frame.width]
                pairs = np.frombuffer(frame.data[1], np.uint8).reshape(-1, frame.linesize[1])[:frame.height // 2, :frame.width]
                off = max(np.abs(luma - y).max(), np.abs(pairs[:, 0::2] - cb).max(), np.abs(pairs[:, 1::2] - cr).max())
                assert off <= 1.0, f"{name}: frame {i} is {off:.2f} codes from the reference"
                worst = max(worst, float(off))
                continue
            got = read_bgra(frame)
            colour, alpha = premultiplied_rgba(stream, wanted[i])
            worst = max(worst, check_bgra(got, colour, alpha, f"{name} frame {i}"))
            if pattern is not None:
                # Lossless: also the pattern itself, premultiplied, which no decoder stands between.
                source = pattern[i].astype(np.float64)
                colour = source[..., :3] * source[..., 3:] / 255
                assert np.abs(got[..., 2::-1] - colour).max() <= 1.0 and (got[..., 3] == source[..., 3]).all(), \
                    f"{name}: frame {i} is not the pattern"
        assert not errors, errors
        assert count == FRAMES, f"{name}: {count} of {FRAMES} frames"
        stats = avp.node("upload").getObject("stats")
        assert stats["pixel_format"] == stream["pix_fmt"] and stats["storage"] == storage, stats
        assert stats["frames"] >= FRAMES, stats
        # Every frame the device read where it was decoded, or none: a decoder that hands on
        # buffers of its own would be copied without anyone noticing.
        assert stats["direct_frames"] == (stats["frames"] if direct else 0), f"{name}: {stats}"
        print(f"PASS: {name}: {stream['pix_fmt']} to {storage}, {count} frames within {worst:.2f} codes"
              f"{', and of the pattern' if pattern is not None else ''}; "
              f"{'read where decoded' if direct else 'copied'}: copy {stats['copy_us']} us, "
              f"upload {stats['upload_us']} us, convert {stats['convert_us']} us", flush=True)
    finally:
        finish(avp, nodes)
    return pictures


def still(path, ffmpeg):
    stream = probe(ffmpeg, path)
    (wanted,) = native_frames(ffmpeg, path, stream, 1)
    colour, alpha = premultiplied_rgba(stream, wanted)
    avp, errors, nodes, out = build({"url": str(path)}, "bgra", still=True)
    try:
        avp.group("probe").startNodes()
        count = 0
        for frame in drain(out, errors, timeout=30, limit=12):
            check_bgra(read_bgra(frame), colour, alpha, f"still frame {count}")
            count += 1
        assert not errors, errors
        # The upload node ended with its file: what it put on its edge is the count (one picture and its EOF).
        uploads = avp.getEdge("uploaded", "VideoFrame").enqueued_total - 1
        assert count == 12 and uploads == 1, f"still: {count} frames out of {uploads} upload(s)"
        print(f"PASS: PNG still ({stream['pix_fmt']}): 12 frames out of one upload", flush=True)
    finally:
        finish(avp, nodes)


def ndi_like(directory):
    """Raw bgra as an NDI receiver delivers it: straight alpha premultiplied on the device; then
    declared premultiplied while frames flow (mixer.alpha's live switch), passed as it is."""
    width, height = 258, 37
    row, col = np.indices((height, width))
    codes = np.array([0, 1, 127, 128, 254, 255])
    picture = np.stack(((col * 7) % 256, (row * 13) % 256, (col + row * 3) % 256, codes[(col + row) % 6]), axis=-1).astype(np.uint8)
    path = Path(directory) / "ndi.bgra"
    # More pictures than are read: the file never ends under the node that is asked for its stats.
    path.write_bytes(picture.tobytes() * 128)
    stream = {"pix_fmt": "bgra", "width": width, "height": height}
    planes = tuple(picture[..., i].astype(np.float64) for i in PACKED["bgra"])
    source = {"url": str(path), "format": "rawvideo",
              "options": {"pixel_format": "bgra", "video_size": f"{width}x{height}", "framerate": "50"}}
    avp, errors, nodes, out = build(source, "bgra", decoder={"codec": "rawvideo", "pixel_format": "bgra"}, clocked=True)
    try:
        avp.group("probe").startNodes()
        for mode in ("auto", "premultiplied"):
            if mode != "auto":
                avp.executeCommandsFromString('node.object.set upload conversion {"alpha_mode": "%s"}' % mode)
                # Frames that had passed the upload when the switch came are still in the queues behind it.
                assert len(list(drain(out, errors, timeout=30, limit=32))) == 32, errors
            colour, alpha = premultiplied_rgba(stream, planes, premultiplied=mode == "premultiplied")
            frames = list(drain(out, errors, timeout=30, limit=FRAMES))
            assert not errors and len(frames) == FRAMES, (errors, len(frames))
            for frame in frames:
                got = read_bgra(frame)
                if mode == "auto":
                    check_bgra(got, colour, alpha, "NDI-like bgra")
                else:   # nothing is multiplied: the bytes pass, but for what lies under alpha 0
                    assert (got[alpha > 0] == picture[alpha > 0]).all() and not got[alpha == 0].any(), "premultiplied bgra changed"
            assert avp.node("upload").getObject("stats")["alpha_mode"] == mode
            print(f"PASS: NDI-like bgra {width}x{height}, alpha_mode {mode}", flush=True)
    finally:
        finish(avp, nodes)


def sequence(name, pattern_path, pattern, length, ffmpeg, wraps=3):
    """Numbered pictures through FFmpeg's image2, looped as the mixer loops a clip: every picture of
    *wraps* passes is the pattern's, in order, and the timestamps step evenly across each wrap."""
    stream = probe(ffmpeg, pattern_path, extra=("-f", "image2"))
    assert alpha_inputs.is_native_layout(stream["pix_fmt"]), f"{name}: {stream['pix_fmt']}"
    avp, errors, nodes, out = build({"url": str(pattern_path), "format": "image2", "options": {"framerate": "25"},
                                     "loop_continuous_ts": True}, "bgra")
    try:
        avp.group("probe").startNodes()
        stamps, worst = [], 0.0
        for i, frame in enumerate(drain(out, errors, timeout=90, limit=wraps * length)):
            stamps.append(frame.pts.timestamp)
            source = pattern[i % length].astype(np.float64)
            got = read_bgra(frame)
            worst = max(worst, check_bgra(got, source[..., :3] * source[..., 3:] / 255, source[..., 3] / 255,
                                          f"{name} frame {i}"))
            assert (got[..., 3] == source[..., 3]).all(), f"{name}: frame {i} is not picture {i % length}"
        assert not errors, errors
        steps = set(np.diff(stamps).tolist())
        assert len(stamps) == wraps * length and len(steps) == 1 and steps.pop() > 0, \
            f"{name}: {len(stamps)} frames, timestamp steps {sorted(set(np.diff(stamps).tolist()))}"
        print(f"PASS: {name}: {stream['pix_fmt']}, {len(stamps)} frames over {wraps} wraps of {length} pictures, "
              f"within {worst:.2f} codes of the pattern, timestamps evenly spaced", flush=True)
    finally:
        finish(avp, nodes)


def fallback(name, path, ffmpeg, pix_fmt):
    """A file whose layout has no reader plays through the mixer's fallback chain (swscale to RGBA
    and FFmpeg's upload): straight RGBA, within one code of the same conversion by ffmpeg itself."""
    stream = probe(ffmpeg, path)
    assert stream["pix_fmt"] == pix_fmt and not alpha_inputs.is_native_layout(pix_fmt), f"{name}: {stream['pix_fmt']}"
    w, h = stream["width"], stream["height"]
    wanted = np.frombuffer(subprocess.run([ffmpeg, "-v", "error", "-i", str(path), "-frames:v", "1", "-f", "rawvideo",
                                           "-pix_fmt", "rgba", "-"], check=True, capture_output=True).stdout,
                           np.uint8).reshape(h, w, 4).astype(np.float64)
    avp, errors, nodes, out = build({"url": str(path)}, "fallback")
    try:
        avp.group("probe").startNodes()
        frames = list(drain(out, errors, timeout=30, limit=1))
        assert not errors and len(frames) == 1, (name, errors)
        frame = frames[0]
        got = np.frombuffer(frame.data[0], np.uint8).reshape(frame.height, frame.linesize[0])[:, :w * 4].reshape(h, w, 4)
        off = float(np.abs(got - wanted).max())
        assert off <= 1.0 and wanted[..., 3].min() < 255, f"{name}: {off:.2f} codes from swscale's rgba"
        print(f"PASS: {name} ({pix_fmt}) plays through the fallback chain, straight rgba within {off:.2f} codes", flush=True)
    finally:
        finish(avp, nodes)


def refused(name, path, pix_fmt):
    """A layout outside the reader's families stops the node when it is created, naming the format."""
    assert not alpha_inputs.is_native_layout(pix_fmt), f"{name}: the mixer would hand {pix_fmt} to the node"
    avp, errors, nodes, _out = build({"url": str(path)}, "bgra")
    try:
        try:
            avp.group("probe").startNodes()
            for _ in drain(avp.getEdge("result", "VideoFrame"), errors, timeout=5, limit=1):
                raise AssertionError(f"{name}: a {pix_fmt} frame came through")
        except RuntimeError as error:
            errors.append((str(error),))
        text = " ".join(" ".join(e) for e in errors)
        assert f"alpha input smoke: pixel format {pix_fmt} has no alpha reader" in text, f"{name}: {text or 'no error'}"
        print(f"PASS: {name} ({pix_fmt}) is refused by name", flush=True)
    finally:
        finish(avp, nodes)


def pattern_frames(pattern, seconds_frames):
    return [alpha_test_media.frame(pattern, n, seconds_frames) for n in range(FRAMES)]


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    ap.add_argument("media", type=Path, help="alpha_test_media.py's output directory")
    ap.add_argument("--ffmpeg", default="ffmpeg", help="of the same build as avplumber's libraries: the reference decoder")
    ap.add_argument("--frames", type=int, default=25, help="frames of the media's loops (--seconds times 25)")
    args = ap.parse_args()
    repo = Path(__file__).resolve().parents[2]
    trap = pattern_frames("trap", args.frames)
    # FFmpeg's ProRes decoder yields 12 bits for both 4444 profiles; FFV1 is the 10-bit file here.
    for name, relative, pattern in (("ProRes 4444", "prores4444/trap.mov", None), ("ProRes 4444 XQ", "prores4444xq/trap.mov", None),
                                    ("ProRes 4444 XQ (ramp)", "prores4444xq/ramp.mov", None), ("FFV1", "ffv1/trap.mkv", None),
                                    ("QuickTime Animation", "qtrle/trap.mov", trap), ("PNG in MOV", "png_mov/trap.mov", trap)):
        clip(name, args.media / relative, args.ffmpeg, pattern=pattern)
    clip("ProRes 4444 XQ as an alpha layer", args.media / "prores4444xq/lower3rd.mov", args.ffmpeg, storage="yuva")
    with tempfile.TemporaryDirectory() as directory:
        from PIL import Image
        picture = Path(directory) / "trap.png"
        Image.fromarray(trap[0], "RGBA").save(picture)
        still(picture, args.ffmpeg)
        ndi_like(directory)
        paletted = Path(directory) / "paletted.png"
        Image.fromarray(trap[0], "RGBA").convert("P").save(paletted)
        refused("a paletted PNG", paletted, "pal8")
    deep = args.media / "png16_still" / "trap.png"
    refused("a 16-bit PNG", deep, "rgba64be")
    fallback("a 16-bit PNG", deep, args.ffmpeg, "rgba64be")
    fallback("CineForm", args.media / "cineform/trap.mov", args.ffmpeg, "gbrap12le")
    fallback("UT Video", args.media / "utvideo/trap.avi", args.ffmpeg, "gbrap")
    all_frames = [alpha_test_media.frame("trap", n, args.frames) for n in range(args.frames)]
    for name, relative in (("PNG sequence", "png_seq/trap_seq/%04d.png"), ("TGA sequence", "tga_seq/trap_seq/%04d.tga")):
        sequence(name, args.media / relative, all_frames, args.frames, args.ffmpeg)
    # Animated pictures decode to layouts of the same families: nothing of their own is needed.
    for name, relative in (("APNG", "apng/trap.apng"), ("animated WebP", "webp_anim/trap.webp"), ("GIF", "gif/trap.gif")):
        if not (args.media / relative).exists():   # alpha_test_media.py skips a format its ffmpeg cannot encode
            print(f"SKIP: {name}: not in the media (no encoder in the ffmpeg that made it)", flush=True)
            continue
        clip(name, args.media / relative, args.ffmpeg)
    # WebM with alpha: FFmpeg's own VP9 decoder drops the alpha stream, libvpx keeps it (a show's
    # alpha.decoder "libvpx-vp9"). Rendered here, where the ffmpeg at hand has libvpx.
    if "libvpx-vp9" in alpha_test_media.encoders(args.ffmpeg) and "libvpx-vp9" in subprocess.run(
            [args.ffmpeg, "-hide_banner", "-decoders"], capture_output=True, text=True).stdout:
        with tempfile.TemporaryDirectory() as directory:
            webm = Path(directory) / "trap.webm"
            alpha_test_media.render_one(args.ffmpeg, webm, "vp9_alpha", "trap", 1)
            clip("WebM VP9 with alpha (libvpx)", webm, args.ffmpeg, decoder="libvpx-vp9")
    else:
        print("SKIP: WebM VP9 with alpha: this ffmpeg has no libvpx-vp9", flush=True)
    print("PASS: alpha inputs", flush=True)
