"""NVIDIA host smoke: a combo (a flattened scene of three alpha clips, each with its own transform)
as a downstream key, against the same items drawn inline in the program scene.

One show, built from a document as an operator's is: scene `pgm` (a camera), scene `graphics`
(flattened: ticker, lower third, a rotated half-size bug, a mirrored bug at 80 %), scene `inline`
(the camera under the same four items) and the key GFX on `graphics`. The program is tapped after
the keyer and downloaded (the download is the verification boundary only).

 - `pgm` with the key on equals `inline` with it off within the rounding bounds of a flattened
   key (at most 3 codes, at most 1 % of the covered samples over 1, mean at most 0.35), and is
   the camera, bit for bit, outside the flattened scene's content rectangles;
 - the flatten node draws only while its key shows: before the key is on and after it is off its
   ticks pass with no draw and no buffer;
 - a flattened scene of a still is drawn once and its frame handed on while nothing changes;
 - `mixer.item` turns one item of the combo off and fades another, with no node rebuilt: the
   flatten node keeps its composition and its frame count keeps growing;
 - the flatten node missed no deadline and never ran out of frames.

Generates its media in a temporary directory; private UDP and control ports; never touches a
running show. Run from the repository root with the CUDA Python module importable.
"""
import argparse
import asyncio
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from _harness import CHROMA_ROW_STEP, semiplanar_planes, wait_for

CONTROL_PORT = 18791
W, H = 1280, 720
# The combo's items on the program canvas; `inline` repeats them under other ids' scene.
ITEMS = [
    {"id": "ticker", "source": "ticker", "dst": {"x": 0, "y": 640, "w": 1280, "h": 60}},
    {"id": "lt", "source": "lt", "position": [40, 500], "scale": 1},
    {"id": "bug_left", "source": "bug", "position": [40, 40], "scale": 0.5, "rotation": 8, "pivot": [90, 65]},
    {"id": "bug_right", "source": "bug", "dst": {"x": 1040, "y": 40, "w": 200, "h": 100}, "flip_h": True, "opacity": 0.8},
]
CLIPS = {"ticker": (1280, 60), "lt": (600, 120), "bug": (200, 100)}
LOGO = (160, 160)
# The still's scene: rotated and scaled, so the full flatten entries draw it.
STILL_ITEMS = [{"id": "logo", "source": "logo", "position": [560, 300], "scale": 0.75, "rotation": 10}]


def make_media(root: Path, fps: int, ffmpeg: str = "ffmpeg") -> list:
    """A still camera picture (every frame coded alone, so each decodes alike) and soft-edged
    alpha clips whose frames differ only in their timestamps. Returns the show's sources."""
    camera = root / "camera.mp4"
    subprocess.run([ffmpeg, "-v", "error", "-f", "lavfi", "-i", f"smptehdbars=s={W}x{H}:r={fps}", "-t", "2", "-c:v", "h264_nvenc",
                    # One quantizer for every frame: under rate control the frames of a still picture decode a code apart.
                    "-preset", "p1", "-g", "1", "-rc", "constqp", "-qp", "20", "-pix_fmt", "yuv420p", "-color_trc", "bt709", "-color_primaries", "bt709",
                    "-colorspace", "bt709", str(camera)], check=True)
    sources = [{"id": "cam", "kind": "video", "path": str(camera), "color": "sdr", "width": W, "height": H}]
    for name, (w, h) in CLIPS.items():
        path = root / f"{name}.mov"
        edge = "255*min(1,min(min(X,W-1-X),min(Y,H-1-Y))/12)"
        subprocess.run([ffmpeg, "-v", "error", "-f", "lavfi", "-i",
                        f"color=c=white:s={w}x{h}:r={fps},format=rgba,geq=r='255*X/W':g='80+120*Y/H':b='255-255*X/W':a='{edge}'",
                        "-t", "2", "-c:v", "qtrle", "-pix_fmt", "argb", str(path)], check=True)
        sources.append({"id": name, "kind": "video", "path": str(path), "alpha": True, "color": "sdr", "width": w, "height": h})
    # A still: one picture, uploaded once and repeated, so a scene of it never changes.
    logo = root / "logo.png"
    subprocess.run([ffmpeg, "-v", "error", "-f", "lavfi", "-i", f"color=c=white:s={LOGO[0]}x{LOGO[1]},format=rgba,"
                    "geq=r='255*Y/H':g='200':b='255*X/W':a='255*min(1,min(min(X,W-1-X),min(Y,H-1-Y))/8)'",
                    "-frames:v", "1", str(logo)], check=True)
    sources.append({"id": "logo", "kind": "video", "path": str(logo), "alpha": True, "color": "sdr", "width": LOGO[0], "height": LOGO[1]})
    return sources


def show(sources, fps: int, port: int = 15104) -> dict:
    camera = {"source": "cam", "dst": {"x": 0, "y": 0, "w": W, "h": H}}
    return {"canvas": {"width": W, "height": H, "fps": fps}, "sources": sources, "initial_scene": "pgm",
            "scenes": [{"id": "pgm", "items": [camera]},
                       {"id": "graphics", "flatten": True, "items": ITEMS},
                       {"id": "inline", "items": [camera, *ITEMS]},
                       {"id": "still", "items": STILL_ITEMS},
                       {"id": "still_inline", "items": [camera, *STILL_ITEMS]}],
            "dsk": {"fade_seconds": 0, "keys": [{"id": "GFX", "source": "graphics"}, {"id": "LOGO", "source": "still"}]},
            "renditions": [{"id": "pgm", "target": "janus", "port": port}]}


def control(command: str):
    async def read():
        from pyplumber.mixer.control import AvpConnection
        connection = AvpConnection("127.0.0.1", CONTROL_PORT)
        await connection.connect()
        try:
            return json.loads(await connection.command(command) or "null")   # a reply without content is None
        finally:
            await connection.disconnect()
    return asyncio.run(read())


def build(document: dict, root: Path, *, taps: dict | None = None, api=None):
    """The show's application, not started. *taps* maps an edge to the name of a probe: the frames
    on that edge (the keyed program by default; a show without keys has `mixer_final_out`, an AUX
    bus `aux_<id>_out`) are also downloaded to the edge `<name>_cpu`, which never holds the edge's
    reader back, in the canvas's format (canvas.working_format, `app.canvas_format`). An empty *taps*
    adds nothing. *api*: the node classes, for a caller that changes what some node is made with."""
    from pyplumber.mixer import application
    from pyplumber.mixer.cli import GraphOptions, build_application, load_avp_api
    taps = {"program_dirty": "probe"} if taps is None else taps
    canvas_format = document["canvas"].get("working_format", "nv12")
    path = root / "show.json"
    path.write_text(json.dumps(document))
    api = api or load_avp_api()
    groups = {}

    def tapped(make):
        """Every tapped edge is read by a rate normalizer, or on a canvas the encoder does not take
        by a conversion (an AUX bus's off NV12): that reader reads the probe's pass-through instead."""
        def node(params):
            probe = taps.get(params["src"])
            if probe is None:
                return make(params)
            groups[probe] = params["group"]
            return make({**params, "src": f"{probe}_pass"})
        return node

    force_fps, filter_video = api.ForceFPS, api.FilterVideo
    api.ForceFPS, api.FilterVideo = tapped(force_fps), tapped(filter_video)
    with patch("pyplumber.mixer.cli.load_avp_api", return_value=api):
        app = build_application(GraphOptions(config=str(path), janus_output=True, remote_control_port=CONTROL_PORT))
    assert set(groups) == set(taps.values()), f"edges not found to tap: {set(taps.values()) - set(groups)}"
    for edge, probe in taps.items():
        app.avp.edges.planCapacity(f"{probe}_tap", 1)
        app.avp.edges.planCapacity(f"{probe}_cpu", 2)
        app.avp.addNode(api.Split({"name": f"{probe}_split", "src": edge, "dst": [f"{probe}_pass", f"{probe}_tap"],
                                   "drop": [f"{probe}_tap"], "group": groups[probe]}))
        app.avp.addNode(filter_video({"name": f"{probe}_download", "src": f"{probe}_tap", "dst": f"{probe}_cpu", "threads": 1,
                                         "hwaccel": application.HWACCEL, "graph": f"hwdownload,format={canvas_format}",
                                         # With no key on the keyer hands the program's own frames on, with one
                                         # its canvas's: frames of another pool, which hwdownload refuses until
                                         # its graph is made again.
                                         "auto_restart": "on", "group": groups[probe]}))
    setattr(app, "probe_downloads", {f"{probe}_download" for probe in taps.values()})   # node_errors leaves them out
    setattr(app, "canvas_format", canvas_format)
    return app


def node_errors(app) -> list:
    """The list the show's node errors are collected in from now on; a probe's download fails
    once per change of pool and starts again (build()), which is not the show's."""
    errors = []
    app.avp.on_exception = lambda *e: e[0] in app.probe_downloads or errors.append(e)
    return errors


class Probe:
    """A tapped edge (build()) as arrays, (luma, interleaved chroma) in canvas codes; by default the
    keyed program."""
    def __init__(self, app, name: str = "probe", planes=None):
        self.edge = app.avp.getEdge(f"{name}_cpu", "VideoFrame")
        self.planes = planes or semiplanar_planes(app.canvas_format)

    def frames(self, seconds: float):
        """Every frame downloaded within *seconds* (the tap drops what the download has no room for)."""
        deadline = time.monotonic() + seconds
        while time.monotonic() < deadline:
            frame = self.edge.tryGet(100)
            if frame is not None:
                yield tuple(plane.astype(int) for plane in self.planes(frame))

    def frame(self, settle: float = 0.5):
        """The frame that is on the edge once things have settled."""
        deadline, last = time.monotonic() + settle, None
        while time.monotonic() < deadline or last is None:
            frame = self.edge.tryGet(100)
            if frame is not None:
                last = frame
            assert time.monotonic() < deadline + 5, "no frames on the probed edge"
        return tuple(plane.astype(int) for plane in self.planes(last))


def idle():
    wait_for(lambda: control("mixer.status mixer")["transition"] == "idle", "transition")


def chroma_rows(app) -> int:
    """Luma rows per chroma row of the show's canvas: the `sub` of rect_mask for the chroma plane."""
    return CHROMA_ROW_STEP[app.canvas_format]


def rect_mask(rects: str, shape, sub: int):
    """True inside the content rectangles a flatten node reports ("x,y,w,h;..."); *sub*: luma rows
    per row of the plane."""
    mask = np.zeros(shape, bool)
    for x, y, w, h in (map(int, r.split(",")) for r in rects.split(";") if r):
        mask[y // sub:(y + h + sub - 1) // sub, x:x + w] = True   # chroma: interleaved pairs, so x spans as luma
    return mask


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fps", type=int, default=50)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="avp-flatten-") as directory:
        root = Path(directory)
        app = build(show(make_media(root, args.fps), args.fps), root)
        errors = node_errors(app)
        try:
            app.start()
            probe = Probe(app)
            status = lambda scene="graphics": next(f for f in control("mixer.flat_status") if f["id"] == scene)
            # No key shows it: its ticks pass without a draw, a frame or a buffer.
            wait_for(lambda: status().get("idle_ticks", 0) > 2 * args.fps, "the flatten node", timeout=60)
            flat = status()
            assert flat["built"] and flat["state"] == "idle" and flat["renders"] == 0 and flat["pool_frames"] == 0, flat
            camera = probe.frame()
            control('mixer.dsk {"key": "GFX", "on": true}')
            keyed = probe.frame()
            wait_for(lambda: status()["renders"] > 0, "the flatten node to draw for its key")
            flat = status()
            assert flat["state"] == "rendering" and flat["rects"], flat
            origin = flat["origin"]
            control('mixer.dsk {"key": "GFX", "on": false}')
            wait_for(lambda: status()["state"] == "idle", "the flatten node to stop with its key")
            stopped = status()["renders"]
            time.sleep(0.5)
            assert status()["renders"] == stopped, "a flattened scene no key shows is still drawn"
            app.mixer.cut("inline")
            idle()
            inline = probe.frame()
            app.mixer.cut("pgm")
            idle()
            # The content rectangles are on the flattened scene's own canvas: move them to the program's.
            on_program = ";".join(f"{x + origin[0]},{y + origin[1]},{w},{h}" for x, y, w, h in
                                  (map(int, r.split(",")) for r in flat["rects"].split(";")))
            for plane, (name, sub) in enumerate((("luma", 1), ("chroma", chroma_rows(app)))):
                inside = rect_mask(on_program, keyed[plane].shape, sub)
                assert inside.any() and not inside.all(), "the content rectangles do not test anything"
                assert np.array_equal(keyed[plane][~inside], camera[plane][~inside]), f"{name}: the key drew outside its rectangles"
                covered = (inline[plane] != camera[plane]) | (keyed[plane] != camera[plane])
                assert covered.sum() > 1000, f"{name}: the graphics are not in the picture"
                diff = np.abs(keyed[plane] - inline[plane])
                over_one, mean = float((diff[covered] > 1).mean()), float(diff[covered].mean())
                print(f"{name}: covered {int(covered.sum())}, max {int(diff.max())}, over 1 code {over_one:.4%}, mean {mean:.3f}",
                      flush=True)
                ys, xs = np.nonzero(diff > 1)
                if len(ys):   # where, for a failure's report
                    print(f"  more than 1 code apart within x {xs.min()}..{xs.max()}, y {ys.min()}..{ys.max()}; "
                          f"by size {np.bincount(diff[diff > 1]).tolist()}", flush=True)
                assert diff.max() <= 3 and over_one <= 0.01 and mean <= 0.35, f"{name}: a flattened key differs from its items drawn inline"
            # Items of the combo, live: one off at once, one faded out; nothing is rebuilt.
            control('mixer.dsk {"key": "GFX", "on": true}')
            before = status()
            nodes_before = control("mixer.item " + json.dumps({"scene": "graphics", "item": "bug_right", "on": False, "fade_seconds": 0}))
            assert nodes_before["on"] is False and nodes_before["nodes"] >= 3, nodes_before   # both slots and the flatten node
            without_bug = probe.frame()
            bug = (slice(40, 140), slice(1040, 1240))
            assert np.array_equal(without_bug[0][bug], camera[0][bug]), "the item turned off is still drawn"
            lt = (slice(500, 620), slice(40, 640))
            assert np.array_equal(without_bug[0][lt], keyed[0][lt]), "turning one item off changed another"
            control("mixer.item " + json.dumps({"scene": "graphics", "item": "lt", "on": False, "fade_seconds": 1.0, "curve": "linear"}))
            levels = []
            deadline = time.monotonic() + 1.6
            while time.monotonic() < deadline:
                frame = probe.frame(settle=0.05)
                levels.append(float(np.abs(frame[0][lt] - camera[0][lt]).mean()))
            assert levels[-1] == 0 and levels[0] > 0, levels
            assert any(0 < level < 0.8 * levels[0] for level in levels), f"the item cut instead of fading: {levels}"
            assert all(b <= a + 0.5 for a, b in zip(levels, levels[1:])), f"the fade is not monotonic: {levels}"
            after = status()
            assert after["renders"] > before["renders"] and after["pool_frames"] == before["pool_frames"], (before, after)
            assert [i["on"] for i in after["items"]] == [True, False, True, False], after["items"]
            assert after["missed_deadlines"] == 0 and after["pool_exhausted"] == 0, after
            # A scene of a still: drawn once, then the same frame handed on while nothing changes;
            # an item change draws it again, and the picture is the items' drawn inline.
            control('mixer.dsk {"key": "GFX", "on": false}')
            control('mixer.dsk {"key": "LOGO", "on": true}')
            wait_for(lambda: status("still")["reused"] > args.fps, "the still's scene to be handed on unchanged")
            still = status("still")
            wait_for(lambda: status("still")["reused"] > still["reused"], "more ticks of the unchanged scene")   # counters are published every 60 ticks
            later = status("still")
            assert later["renders"] == still["renders"], (still, later)
            assert later["renders"] <= 3, f"a scene of one still was drawn {later['renders']} times"
            logo_keyed = probe.frame()
            control("mixer.item " + json.dumps({"scene": "still", "item": "logo", "opacity": 0.5}))
            wait_for(lambda: status("still")["renders"] > later["renders"], "the changed item to be drawn")
            faded = probe.frame()
            assert not np.array_equal(faded[0], logo_keyed[0]), "the item's new opacity is not in the picture"
            control("mixer.item " + json.dumps({"scene": "still", "item": "logo", "reset": True}))
            control('mixer.dsk {"key": "LOGO", "on": false}')
            app.mixer.cut("still_inline")
            idle()
            logo_inline = probe.frame()
            for plane, name in enumerate(("luma", "chroma")):
                diff = np.abs(logo_keyed[plane] - logo_inline[plane])
                assert (logo_keyed[plane] != camera[plane]).sum() > 500, f"{name}: the still is not in the picture"
                assert diff.max() <= 1, f"{name}: the still keyed from an unchanged frame differs from it drawn inline by {int(diff.max())}"
            assert not errors, errors
            print(f"PASS: a combo of {len(ITEMS)} items keyed as one equals its items inline; items turn off and fade live; "
                  f"flatten draw mean {after['draw_mean_ms']:.3f} ms, p95 {after['draw_p95_ms']:.3f} ms, {after['pool_frames']} frames "
                  f"in its pool, rectangles {after['rects']}", flush=True)
        finally:
            app.stop()


if __name__ == "__main__":
    main()
