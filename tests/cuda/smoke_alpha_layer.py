"""Verify a key and fill pair end to end: two H.264 files a GPU decodes, paced by one clock as the
mixer paces them (pyplumber.mixer.inputs.build_input, one realtime team), paired by timestamp and
made one alpha layer by cuda_alpha_layer (pyplumber.mixer.alpha.add_key_fill).

    PYTHONPATH=. python3 tests/cuda/smoke_alpha_layer.py [--ffmpeg <the ffmpeg avplumber's libraries are of>]

The pair is rendered here: every frame of the fill and of the key carries its own number as a row
of blocks, so a fill frame that left with a neighbour's key shows. Checked: no mismatched pair
across ten wraps of the loop; each frame read back from the GPU within one code of a reference made
here in float64 from the two files as ffmpeg decodes them (premultiplied bgra, and the luma and
chroma of the nv12 alpha layer); a limited-range key (16 clear, 235 opaque, its headroom clamped)
and a full-range one; nothing under alpha 0. GPU readback is solely for verification. Seeks are not
exercised: the mixer's file sources free-run.
"""
import argparse
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from _harness import drain, finish, make_avp
from pyplumber import node as api
from pyplumber.mixer import alpha as alpha_inputs
from pyplumber.mixer import config as mixer_config
from pyplumber.mixer.inputs import build_input
from smoke_alpha_upload import check_bgra, read_bgra

GPU = "pair_gpu"
WIDTH, HEIGHT, FPS, LENGTH = 640, 360, 25, 25
BLOCK, BITS = 64, 5             # the frame number: BITS blocks of BLOCK columns, 16 rows each
KR, KB = 0.2126, 0.0722         # BT.709, which the files are tagged with
ENCODERS = (["-c:v", "h264_nvenc", "-preset", "p4", "-rc", "constqp", "-qp", "14", "-bf", "0"],
            ["-c:v", "libx264", "-preset", "veryfast", "-crf", "12", "-bf", "0"])


def code_row(n, set_code, clear_code):
    """16 rows carrying frame number *n* in binary, least significant block first."""
    row = np.full(WIDTH, clear_code, np.uint8)
    for bit in range(BITS):
        if n >> bit & 1:
            row[bit * BLOCK:(bit + 1) * BLOCK] = set_code
    return np.tile(row, (16, 1))


def render(n):
    """yuv420p planes of fill and key frame *n*. Rows 0..15: the fill's number, under an opaque
    key. Rows 16..31: the key's number, over a white fill. Below: colour under a key that sweeps
    every luma code, the headroom below 16 and above 235 included."""
    row, col = np.indices((HEIGHT, WIDTH))
    fill_y = (16 + (col * 3 + row + n * 7) % 220).astype(np.uint8)
    key_y = ((col + row * 2 + n * 11) % 256).astype(np.uint8)
    fill_y[:16], key_y[:16] = code_row(n, 235, 16), 235
    fill_y[16:32], key_y[16:32] = 235, code_row(n, 235, 16)
    crow, ccol = np.indices((HEIGHT // 2, WIDTH // 2))
    cb = (64 + (ccol + n * 3) % 128).astype(np.uint8)
    cr = (64 + (crow * 2 + n * 5) % 128).astype(np.uint8)
    cb[:16], cr[:16] = 128, 128   # the number rows are black and white
    neutral = np.full_like(cb, 128)
    return (fill_y, cb, cr), (key_y, neutral, neutral)


def encode(ffmpeg, path, frames):
    raw, stderr = b"".join(plane.tobytes() for frame in frames for plane in frame), b""
    for codec in ENCODERS:
        done = subprocess.run([ffmpeg, "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "yuv420p", "-s", f"{WIDTH}x{HEIGHT}",
                               "-r", str(FPS), "-i", "-", *codec, "-g", str(LENGTH), "-pix_fmt", "yuv420p", "-colorspace", "bt709",
                               "-color_primaries", "bt709", "-color_trc", "bt709", "-color_range", "tv", str(path)],
                              input=raw, capture_output=True)
        if done.returncode == 0:
            return
        stderr = done.stderr
    raise RuntimeError(f"{ffmpeg} has neither h264_nvenc nor libx264: {stderr.decode()[-300:]}")


def decoded(ffmpeg, path):
    """The file's frames as its decoder makes them: [(Y, Cb, Cr)] in float64 codes."""
    raw = subprocess.run([ffmpeg, "-v", "error", "-i", str(path), "-f", "rawvideo", "-pix_fmt", "yuv420p", "-"],
                         check=True, capture_output=True).stdout
    size, chroma = WIDTH * HEIGHT, WIDTH * HEIGHT // 4
    frames = np.frombuffer(raw, np.uint8).reshape(-1, size + 2 * chroma).astype(np.float64)
    return [(f[:size].reshape(HEIGHT, WIDTH), f[size:size + chroma].reshape(HEIGHT // 2, WIDTH // 2),
             f[size + chroma:].reshape(HEIGHT // 2, WIDTH // 2)) for f in frames]


def alpha_of(key, full):
    return key[0] / 255 if full else np.clip((key[0] - 16) / 219, 0, 1)


def bgra_reference(fill, key, full):
    """(premultiplied R'G'B' at 0..255, alpha at 0..1), unrounded: a pixel takes its block's chroma sample."""
    y = (fill[0] - 16) * 255 / 219
    cb, cr = ((np.repeat(np.repeat(c, 2, axis=0), 2, axis=1) - 128) * 255 / 224 for c in fill[1:])
    r, b = y + 2 * (1 - KR) * cr, y + 2 * (1 - KB) * cb
    g = (y - KR * r - KB * b) / (1 - KR - KB)
    alpha = alpha_of(key, full)
    return np.stack([np.where(alpha > 0, c * alpha, 0) for c in (r, g, b)], axis=-1), alpha


def yuva_reference(fill, key, full):
    """(Y, Cb, Cr) of the nv12 alpha layer: premultiplied over video black, a chroma pair shaped by
    the mean alpha of its 2x2 pixels."""
    alpha = alpha_of(key, full)
    coverage = alpha.reshape(HEIGHT // 2, 2, WIDTH // 2, 2).mean(axis=(1, 3))
    return 16 + alpha * (fill[0] - 16), 128 + coverage * (fill[1] - 128), 128 + coverage * (fill[2] - 128)


def number(values):
    """The frame number a row of blocks carries: *values* above 128 where a bit is set."""
    return sum(1 << bit for bit in range(BITS) if values[bit * BLOCK + 8:(bit + 1) * BLOCK - 8].mean() > 128)


def pair(fill_path, key_path, fills, keys, storage, full, wraps):
    cfg = mixer_config.parse({
        "canvas": {"width": WIDTH, "height": HEIGHT, "fps": FPS, "alpha_layer": storage},
        "sources": [{"id": "pair", "kind": "video", "path": str(fill_path), "width": WIDTH, "height": HEIGHT,
                     "alpha": {"layout": "key_fill", "key": str(key_path), **({"key_range": "full"} if full else {})}}],
        "scenes": [{"id": "keyed", "items": [{"source": "pair", "dst": {"x": 0, "y": 0, "w": WIDTH, "h": HEIGHT}, "blend": True}]}],
        "renditions": [{"id": "record", "target": "program.ts"}]})
    source = cfg.source("pair")
    avp, errors = make_avp(GPU, capacity=4)
    team = alpha_inputs.pair_team(0)
    # As application.py builds the pair: two looped chains the GPU decodes, on one clock offset.
    chain: dict = dict(group="probe", fps=FPS, hwaccel=GPU, loop=True, continuous_loop=True, native_rate=True, sync_team=team,
                 auto_restart="off")
    fill_edge, _ = build_input(avp, api, "0", str(fill_path), **chain)
    key_edge, _ = build_input(avp, api, alpha_inputs.key_tag(0), str(key_path), realtime_params=alpha_inputs.KEY_REALTIME, **chain)
    edge = alpha_inputs.add_key_fill(avp, api, 0, source, cfg, fill_edge, key_edge, group="probe", hwaccel=GPU, fps=f"{FPS}/1")
    nodes = [api.FilterVideo({"name": "verify", "src": edge, "dst": "result", "hwaccel": GPU, "threads": 1, "group": "probe",
                              "auto_restart": "off", "graph": "hwdownload,format=" + ("nv12" if storage == "yuva" else "bgra")})]
    avp.addNode(nodes[0])
    out = avp.getEdge("result", "VideoFrame")

    def measured(frame):
        """The fill and key picture numbers *frame* carries, and how far it is from the reference of
        a picture: a function of the picture's number and a label for a failure."""
        if storage == "yuva":
            luma = np.frombuffer(frame.data[0], np.uint8).reshape(-1, frame.linesize[0])[:HEIGHT, :WIDTH].astype(np.float64)
            pairs = np.frombuffer(frame.data[1], np.uint8).reshape(-1, frame.linesize[1])[:HEIGHT // 2, :WIDTH].astype(np.float64)

            def yuva_off(n, label):
                y, cb, cr = yuva_reference(fills[n], keys[n], full)
                off = float(max(np.abs(luma - y).max(), np.abs(pairs[:, 0::2] - cb).max(), np.abs(pairs[:, 1::2] - cr).max()))
                assert off <= 1.0, f"{label} is {off:.2f} codes from the reference"
                return off
            return number(luma[8]), number(luma[24]), yuva_off
        got = read_bgra(frame)

        def bgra_off(n, label):
            colour, alpha = bgra_reference(fills[n], keys[n], full)
            return check_bgra(got, colour, alpha, label)
        return number(got[8, :, 0]), number(got[24, :, 3]), bgra_off

    try:
        avp.group("probe").startNodes()
        worst, count, seen_wraps, last, skipped = 0.0, 0, 0, None, 0
        for frame in drain(out, errors, timeout=30 + 2 * wraps, limit=wraps * LENGTH):
            fill_n, key_n, offset = measured(frame)
            assert fill_n == key_n, f"frame {count}: fill frame {fill_n} left with key frame {key_n}"
            assert fill_n < LENGTH, f"frame {count}: no frame number ({fill_n})"
            if last is not None:
                seen_wraps += fill_n < last
                skipped += (fill_n - last) % LENGTH != 1
            last = fill_n
            worst = max(worst, offset(fill_n, f"frame {count} (picture {fill_n})"))
            count += 1
        assert not errors, errors
        assert count == wraps * LENGTH, f"{count} of {wraps * LENGTH} frames"
        stats = avp.node(alpha_inputs.layer_node(0)).getObject("stats")
        pairing = stats["pairing"]
        assert pairing["paired"] >= count and stats["key_format"] == stats["pixel_format"] == "nv12", stats
        assert stats["storage"] == storage, stats
        print(f"PASS: key and fill to {storage}, {'full' if full else 'limited'} key range: {count} frames, {seen_wraps} wraps, "
              f"0 mismatched pairs, {skipped} out of order, within {worst:.2f} codes; convert {stats['convert_us']} us; "
              f"pairing {pairing}", flush=True)
    finally:
        finish(avp, nodes)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    ap.add_argument("--ffmpeg", default="ffmpeg", help="of the same build as avplumber's libraries: the encoder and the reference decoder")
    args = ap.parse_args()
    with tempfile.TemporaryDirectory() as directory:
        fill_path, key_path = Path(directory) / "fill.mp4", Path(directory) / "key.mp4"
        rendered = [render(n) for n in range(LENGTH)]
        encode(args.ffmpeg, fill_path, [fill for fill, _ in rendered])
        encode(args.ffmpeg, key_path, [key for _, key in rendered])
        fills, keys = decoded(args.ffmpeg, fill_path), decoded(args.ffmpeg, key_path)
        assert len(fills) == len(keys) == LENGTH, (len(fills), len(keys))
        pair(fill_path, key_path, fills, keys, "bgra", False, wraps=10)
        pair(fill_path, key_path, fills, keys, "bgra", True, wraps=1)
        pair(fill_path, key_path, fills, keys, "yuva", False, wraps=1)
    print("PASS: key and fill pairs", flush=True)
