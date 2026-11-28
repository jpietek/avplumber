"""NVIDIA host smoke, the transparent DSK acceptance: a combo of non-HTML alpha inputs keyed as one
downstream key, against the same items drawn inline, with more than four keys in the show.

The inputs are demos/mixer/alpha_test_media.py's formats mixer users bring: a ProRes 4444 lower
third, a QuickTime Animation (qtrle) bug, a PNG still and a TIFF still logo, and a key and fill
pair. Each is one picture repeated (a loop of identical frames), so the keyed and the inline
program can be compared although they are taken at different times.

 - scene `graphics` (no `flatten` in the show: naming it as a DSK source turns flattening on) holds
   the five items, each with another transform (scaled 3:1 under area, cropped and rotated,
   mirrored and faded, scaled into a box, placed 1:1); the key GFX draws it as ONE key;
 - `pgm` with GFX on equals `inline` (the camera under the same items) within one code on every
   sample (the items do not overlap), and is the camera, bit for bit, outside the flattened
   scene's content rectangles;
 - `mixer.item` turns one item off live: its place shows the camera, the other items stay;
 - a second combo, `pair`, holds a member that spans the canvas (the lower third's whole frame),
   which the flatten culls by its occupancy: keyed as GFX2 it equals `inline_pair` within one code
   too, shows the camera bit for bit where no graphic is, and again where an item was turned off;
 - the show has seven keys (GFX and one per input, and the second combo); all of them on at once each
   draw their own picture, and the keyer reports no error;
 - the program rendition's RTP packets arrive, and its SPS names a 4:2:0 profile: a 4:2:2 canvas
   is encoded 4:2:0 as every canvas is (rendition_format).

--canvas nv12|nv16|p010le|p210le (canvas.working_format; 10-bit canvases are encoded HEVC Main 10,
the canvas's default codec): every comparison is in the canvas's codes.

Generates its media in a temporary directory; private UDP and control ports; never touches a
running show. Run from the repository root with the CUDA Python module importable and an ffmpeg
with prores_ks, qtrle, png and tiff encoders on the PATH (or --ffmpeg).
"""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from _harness import RtpReceiver, wait_for
import smoke_flatten
from smoke_flatten import Probe, build, chroma_rows, control, idle, node_errors, rect_mask
from demos.mixer import alpha_test_media as media

smoke_flatten.CONTROL_PORT = 18797
W, H = smoke_flatten.W, smoke_flatten.H
JANUS_PORT = 15117

# The combo's items on the program canvas (1280x720), apart from each other: one layer per sample,
# so a flattened key and the items inline round alike within a code. The patterns are 1920x1080.
ITEMS = [
    # ProRes 4444: 3:1, which `auto` draws under area.
    {"id": "lt", "source": "lt", "dst": {"x": 0, "y": 360, "w": 640, "h": 360}},
    # qtrle: a crop of the upper left quarter, a quarter of its size, turned 12 degrees.
    {"id": "bug", "source": "bug", "crop": {"x": 0, "y": 0, "w": 960, "h": 540}, "position": [800, 430],
     "scale": 0.25, "rotation": 12},
    # PNG still: mirrored and at 70 %.
    {"id": "logo", "source": "logo", "dst": {"x": 40, "y": 40, "w": 288, "h": 162}, "flip_h": True, "opacity": 0.7},
    # Key and fill pair: into a box of another aspect (contain).
    {"id": "kf", "source": "kf", "dst": {"x": 900, "y": 40, "w": 320, "h": 240}, "fit": "contain"},
    # TIFF still: 1:1 from a crop (the shapes pattern's one-pixel lines).
    {"id": "tiff", "source": "tiff", "crop": {"x": 700, "y": 100, "w": 200, "h": 120}, "position": [400, 60]},
]
# The second combo: the lower third's whole frame over the canvas (its graphic lies in rows 546 to
# 654), a member the flatten culls by its occupancy, and the key and fill pair in a corner.
PAIR = [{"id": "lt", "source": "lt", "dst": {"x": 0, "y": 0, "w": W, "h": H}},
        {"id": "kf", "source": "kf", "dst": {"x": 0, "y": 0, "w": 480, "h": 270}}]
PAIR_EMPTY = (slice(280, 540), slice(0, W))   # luma rows no item of the pair reaches


def static_clip(ffmpeg: str, root: Path, pattern: str, frames: int) -> Path:
    """The middle of *pattern*'s loop (the lower third slid in) repeated *frames* times, kept
    losslessly as the patterns' masters are: a picture that does not move."""
    path = root / f"{pattern}_static.mkv"
    picture = media.frame(pattern, 1, 2).tobytes()
    proc = subprocess.Popen([ffmpeg, "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgba", "-s", f"{media.W}x{media.H}",
                             "-r", str(media.FPS), "-i", "-", "-c:v", "ffv1", "-pix_fmt", "bgra", str(path)], stdin=subprocess.PIPE)
    for _ in range(frames):
        proc.stdin.write(picture)
    proc.stdin.close()
    assert proc.wait() == 0, f"the static {pattern} clip"
    return path


def make_media(root: Path, fps: int, ffmpeg: str) -> list:
    """The camera (smoke_flatten's) and the alpha inputs in their formats; returns the sources."""
    sources = smoke_flatten.make_media(root, fps, ffmpeg)[:1]   # the camera only
    have = media.encoders(ffmpeg)
    clip = {"ramp": static_clip(ffmpeg, root, "ramp", 50), "shapes": static_clip(ffmpeg, root, "shapes", 50),
            "lower3rd": static_clip(ffmpeg, root, "lower3rd", 50)}

    def encode(name: str, src: Path, path: Path) -> Path:
        subprocess.run([ffmpeg, "-y", "-v", "error", "-i", str(src), *media.FORMATS[name][2], str(path)], check=True)
        return path

    alpha = lambda spec=True: {"alpha": spec, "color": "sdr", "width": media.W, "height": media.H}   # noqa: E731
    sources.append({"id": "lt", "kind": "video", "path": str(encode("prores4444", clip["lower3rd"], root / "lt.mov")), **alpha()})
    sources.append({"id": "bug", "kind": "video", "path": str(encode("qtrle", clip["shapes"], root / "bug.mov")), **alpha()})
    sources.append({"id": "logo", "kind": "video", "path": str(encode("png_still", clip["ramp"], root / "logo.png")), **alpha()})
    sources.append({"id": "tiff", "kind": "video", "path": str(encode("tiff_still", clip["shapes"], root / "logo.tiff")), **alpha()})
    suffix = media.key_fill_codec(have)[1]
    fill, key = root / f"kf_fill{suffix}", root / f"kf_key{suffix}"
    media.render_key_fill(ffmpeg, clip["ramp"], fill, "fill", have)
    media.render_key_fill(ffmpeg, clip["ramp"], key, "key", have)
    sources.append({"id": "kf", "kind": "video", "path": str(fill), **alpha({"layout": "key_fill", "key": str(key)})})
    return sources


def show(sources, fps: int, canvas_format: str = "nv12") -> dict:
    camera = {"source": "cam", "dst": {"x": 0, "y": 0, "w": W, "h": H}}
    keys = [{"id": "GFX", "source": "graphics"}, {"id": "GFX2", "source": "pair"},
            *({"id": item["id"].upper(), "source": item["source"], "dst": {"x": 40 + 240 * n, "y": 560, "w": 200, "h": 112}}
              for n, item in enumerate(ITEMS))]
    return {"canvas": {"width": W, "height": H, "fps": fps, "working_format": canvas_format}, "sources": sources,
            "initial_scene": "pgm",
            "scenes": [{"id": "pgm", "items": [camera]},
                       # No "flatten": the keys below make both combos flattened scenes.
                       {"id": "graphics", "items": ITEMS},
                       {"id": "pair", "items": PAIR},
                       {"id": "inline", "items": [camera, *ITEMS]},
                       {"id": "inline_pair", "items": [camera, *PAIR]}],
            "dsk": {"fade_seconds": 0, "keys": keys},
            "renditions": [{"id": "pgm", "target": "janus", "port": JANUS_PORT}]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fps", type=int, default=25)
    parser.add_argument("--ffmpeg", default=shutil.which("ffmpeg") or "ffmpeg")
    parser.add_argument("--canvas", choices=("nv12", "nv16", "p010le", "p210le"), default="nv12")
    args = parser.parse_args()
    from pyplumber.mixer.color import default_codec
    with tempfile.TemporaryDirectory(prefix="avp-dsk-acceptance-") as directory:
        root = Path(directory)
        document = show(make_media(root, args.fps, args.ffmpeg), args.fps, args.canvas)
        from pyplumber.mixer import config as mixer_config
        flattened = {s.id for s in mixer_config.parse(document).scenes if s.flatten}
        assert flattened == {"graphics", "pair"}, f"the DSK sources did not turn flattening on: {flattened}"
        rtp = RtpReceiver(JANUS_PORT, default_codec(args.canvas).split("_")[0])
        app = build(document, root)
        errors = node_errors(app)
        try:
            app.start()
            probe = Probe(app)
            status = lambda scene="graphics": next(f for f in control("mixer.flat_status") if f["id"] == scene)  # noqa: E731
            wait_for(lambda: status()["built"], "the flatten node of graphics", timeout=60)
            camera = probe.frame(settle=2.0)

            # The key and fill pair is two H.264 files with P frames: two frames of its still picture
            # taken apart in time may differ by a code (of 8 bits), whatever draws them.
            unit = 4 if args.canvas in ("p010le", "p210le") else 1

            def keyed_as_one(key: str, scene: str, inline_scene: str, bounded: bool, kf: tuple):
                """The program with *key* (the flattened *scene*) on, compared with *inline_scene*;
                *bounded*: the scene's content rectangles leave some of the canvas out; *kf*: the
                luma region (rows, columns) of the scene's key and fill pair."""
                renders = status(scene)["renders"]
                control("mixer.dsk " + json.dumps({"key": key, "on": True}))
                wait_for(lambda: status(scene)["renders"] > renders, f"the flatten node of {scene} to draw for its key", timeout=20)
                keyed = probe.frame(settle=1.0)
                flat = status(scene)
                origin = flat["origin"]
                control("mixer.dsk " + json.dumps({"key": key, "on": False}))
                app.mixer.cut(inline_scene)
                idle()
                inline = probe.frame(settle=1.0)
                app.mixer.cut("pgm")
                idle()
                on_program = ";".join(f"{x + origin[0]},{y + origin[1]},{w},{h}" for x, y, w, h in
                                      (map(int, r.split(",")) for r in flat["rects"].split(";")))
                for plane, (name, sub) in enumerate((("luma", 1), ("chroma", chroma_rows(app)))):
                    inside = rect_mask(on_program, keyed[plane].shape, sub)
                    assert inside.any() and inside.all() != bounded, f"{scene}: content rectangles {flat['rects']}"
                    assert np.array_equal(keyed[plane][~inside], camera[plane][~inside]), f"{name}: the key drew outside its rectangles"
                    covered = (inline[plane] != camera[plane]) | (keyed[plane] != camera[plane])
                    diff = np.abs(keyed[plane] - inline[plane])
                    print(f"{scene} {name}: covered {int(covered.sum())}, max {int(diff.max())}, apart {int((diff > 0).sum())}, "
                          f"mean over covered {float(diff[covered].mean()):.4f}", flush=True)
                    assert covered.sum() > 20000, f"{name}: the graphics of {scene} are not in the picture"
                    limit = np.ones(diff.shape, diff.dtype)
                    limit[kf[0].start // sub:-(-kf[0].stop // sub), kf[1]] = unit   # chroma: interleaved pairs, columns as luma
                    worst = np.unravel_index(np.argmax(diff - limit), diff.shape)
                    assert (diff <= limit).all(), (f"{name}: {scene} keyed as one differs from its items inline by {int(diff[worst])} "
                                                   f"at row {worst[0]}, column {worst[1]}")
                return keyed, flat

            # The member that spans the canvas is culled to its graphic: the camera shows, bit for
            # bit, where the pair has nothing, and where an item was before it was turned off.
            corner = (slice(0, 270), slice(0, 480))
            paired, _ = keyed_as_one("GFX2", "pair", "inline_pair", bounded=False, kf=corner)
            assert np.array_equal(paired[0][PAIR_EMPTY], camera[0][PAIR_EMPTY]), "the pair drew where it has no graphic"
            assert (paired[0][corner] != camera[0][corner]).sum() > 200, "the pair's key and fill is not in the keyed picture"
            control('mixer.dsk {"key": "GFX2", "on": true}')
            renders = status("pair")["renders"]
            control("mixer.item " + json.dumps({"scene": "pair", "item": "kf", "on": False, "fade_seconds": 0}))
            wait_for(lambda: status("pair")["renders"] > renders, "the pair to be drawn without an item")
            without = probe.frame(settle=1.0)
            assert np.array_equal(without[0][corner], camera[0][corner]), "the pair's item turned off is still drawn"
            assert np.array_equal(without[0][540:], paired[0][540:]), "turning the pair's kf off changed its lower third"
            control("mixer.item " + json.dumps({"scene": "pair", "item": "kf", "on": True, "fade_seconds": 0}))
            control('mixer.dsk {"key": "GFX2", "on": false}')
            idle()

            keyed, flat = keyed_as_one("GFX", "graphics", "inline", bounded=True, kf=(slice(40, 280), slice(900, 1220)))
            # Each item drew: its rectangle differs from the camera.
            regions = {"lt": (slice(380, 700), slice(0, 640)), "bug": (slice(430, 600), slice(800, 1060)),
                       "logo": (slice(40, 202), slice(40, 328)), "kf": (slice(40, 280), slice(900, 1220)),
                       "tiff": (slice(60, 180), slice(400, 600))}
            for item, region in regions.items():
                assert (keyed[0][region] != camera[0][region]).sum() > 200, f"item {item} is not in the keyed picture"
            # One item off, live: its place is the camera again, the others stay as they were.
            control('mixer.dsk {"key": "GFX", "on": true}')
            renders = status()["renders"]
            reply = control("mixer.item " + json.dumps({"scene": "graphics", "item": "logo", "on": False, "fade_seconds": 0}))
            assert reply["on"] is False, reply
            wait_for(lambda: status()["renders"] > renders, "the combo to be drawn without the item")
            without = probe.frame(settle=1.0)
            assert np.array_equal(without[0][regions["logo"]], camera[0][regions["logo"]]), "the item turned off is still drawn"
            for item in ("lt", "tiff"):
                assert np.array_equal(without[0][regions[item]], keyed[0][regions[item]]), f"turning logo off changed {item}"
            moved = int(np.abs(without[0][regions["kf"]] - keyed[0][regions["kf"]]).max())
            assert moved <= unit, f"turning logo off changed kf by {moved} codes"
            control("mixer.item " + json.dumps({"scene": "graphics", "item": "logo", "on": True, "fade_seconds": 0}))
            # Every key on at once: seven keys, each drawing its own picture.
            for key in control("mixer.dsk_status"):
                control("mixer.dsk " + json.dumps({"key": key["id"], "on": True}))
            wait_for(lambda: all(k.get("on_air") for k in control("mixer.dsk_status")), "every key on air", timeout=20)
            rows = control("mixer.dsk_status")
            all_on = probe.frame(settle=1.0)
            for n, item in enumerate(ITEMS):
                box = (slice(560, 672), slice(40 + 240 * n, 240 + 240 * n))
                assert (all_on[0][box] != camera[0][box]).sum() > 100, f"key {item['id'].upper()} drew nothing"
            assert len(rows) == 7 and not [r for r in rows if r.get("error")], rows
            profile = rtp.chroma_420()
            assert rtp.packets > 100, f"{rtp.packets} RTP packets from the program rendition"
            print(f"program rendition: {rtp.packets} RTP packets, {profile}", flush=True)
            print(f"PASS ({args.canvas}): {len(ITEMS)} non-HTML alpha inputs keyed as one flattened key equal them inline within 1 code; "
                  f"a combo with a member that spans the canvas too; an item turns off live; {len(rows)} keys on air at once; "
                  f"flattened scenes {sorted(flattened)}; "
                  f"flatten draw p95 {status()['draw_p95_ms']:.3f} ms, rectangles {flat['rects']}", flush=True)
            assert not errors, errors
        finally:
            app.stop()
            rtp.close()


if __name__ == "__main__":
    main()
