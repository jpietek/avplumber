"""NVIDIA host smoke: upstream keys, every alpha input kind as a layer of a scene, through the slot
compositors' cut, fade, dip, wipe and move, and switched live by bus.

Every kind is made from one picture with alpha whose colour under alpha 0 is magenta (the trap): a
QuickTime Animation clip (argb), a raw bgra clip, a ProRes 4444 clip (yuva444p), a PNG still, a PNG
sequence, a key and fill pair (two H.264 files) and a combo (a flattened scene of the clip and the
still). The bgra clip stands in for an NDI receiver's frame layout (the same packed upload), not
for NDI's receive chain, which needs an FFmpeg with NDI. Browser pages are not here. Each is
keyed over a camera at 1:1 and at half size; the program is tapped and downloaded (the download is
the verification boundary only).

  --alpha-layer auto|bgra|yuva (canvas.alpha_layer; auto, the default, is yuva on 10-bit canvases),
  --canvas sdr|nv16|p010le|p210le|pq (8-bit NV12, 8-bit 4:2:2 NV16, 10-bit SDR P010 or P210, or 10-bit
  P010 PQ):
  - the lossless kinds equal a reference computed here from the picture, the others are near it
    (SDR; on PQ the graphic's colour conversion is not modelled here); on a 10-bit SDR canvas with
    yuva storage the lossless sources are within one code of it, the combo within two;
    outside the key and where its alpha is 0 the camera is unchanged, bit for bit; no magenta;
  - a cut lands on the keyed picture; every frame of a fade and of a wipe into the keyed scene lies
    between the two scenes' pictures, and the wipe ends on the keyed picture; a dip through black
    darkens the key's box below both scenes, shows no magenta and ends on the keyed picture;
  - a key at the same place in both scenes of a move stays bit-identical where it is opaque while
    the background moves, and a key gliding between two places gives the same pictures whether the
    items have ids on both sides, on neither or on one;
  - --save / --compare: the 1:1 keys of one run against another's (YUVA against BGRA: within 1
    code on SDR, 2 on PQ).
  --bus: mixer.item {"bus": ...}: a Program key mixes on in 0.5 s with no missed deadline and the
    Preview kept, a Preview key shows within two AUX frames, the state stays with its scene through
    a take and a take back, and the AUX cells follow.

Generates its media in a temporary directory; private ports; never touches a running show.
    PYTHONPATH=.:tests/cuda python3 tests/cuda/smoke_scene_keys.py [--alpha-layer bgra|yuva] [--canvas nv16|p010le|p210le|pq] [--bus]
"""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import smoke_flatten
from _harness import wait_for
from demos.mixer.prepare_demo import render_wipe

smoke_flatten.CONTROL_PORT = 18797   # build() and control() read it when called
from smoke_flatten import Probe, build, chroma_rows, control, idle, node_errors

W, H, FPS = 1280, 720, 25
GW, GH = 320, 96                   # the graphic: a soft-edged box over magenta at alpha 0
AT = (480, 480)                    # where a 1:1 key sits (even: on the chroma grid)
HALF_AT = (100, 100)               # and a half-size one
LOSSLESS = ("qtrle", "bgra", "png", "seq", "combo")   # the combo: the clip and the still, flattened
KINDS = ("qtrle", "bgra", "prores", "png", "seq", "keyfill", "combo")
MAGENTA = 190                      # Cb and Cr above this (8-bit) are magenta's, which no scene here has otherwise


def graphic() -> np.ndarray:
    """The straight RGBA picture every kind is made of: a colour ramp with a 12-pixel soft edge
    and two holes, magenta under alpha 0."""
    y, x = np.mgrid[0:GH, 0:GW].astype(float)
    edge = np.minimum(np.minimum(x, GW - 1 - x), np.minimum(y, GH - 1 - y))
    alpha = np.clip(edge / 12, 0, 1)
    alpha[30:60, 40:80] = 0                                   # a hard hole
    alpha[30:60, 200:260] = np.clip((x[30:60, 200:260] - 200) / 60, 0, 1)   # a soft ramp
    rgba = np.zeros((GH, GW, 4), np.uint8)
    rgba[..., 0] = np.rint(255 * x / GW)
    rgba[..., 1] = np.rint(80 + 120 * y / GH)
    rgba[..., 2] = np.rint(255 - 255 * x / GW)
    rgba[..., 3] = np.rint(255 * alpha)
    rgba[rgba[..., 3] == 0, :3] = (255, 0, 255)
    return rgba


def ffmpeg(*args, raw: np.ndarray | None = None, pix_fmt="rgba", frames=FPS):
    """ffmpeg reading *raw* (one picture, repeated *frames* times) from its stdin, when given."""
    source = ["-f", "rawvideo", "-pix_fmt", pix_fmt, "-s", f"{raw.shape[1]}x{raw.shape[0]}", "-r", str(FPS), "-i", "-"] if raw is not None else []
    subprocess.run(["ffmpeg", "-v", "error", "-y", *source, *args], check=True,
                   input=raw.tobytes() * frames if raw is not None else None)


def make_media(root: Path) -> list:
    """The camera (a still luma ramp: nothing magenta) and the graphic in every kind."""
    camera = root / "camera.mp4"
    ffmpeg("-f", "lavfi", "-i", f"color=c=gray:s={W}x{H}:r={FPS},format=yuv420p,geq=lum='40+160*X/W':cb='110+30*Y/H':cr=128",
           "-t", "2", "-c:v", "h264_nvenc", "-preset", "p1", "-g", "1", "-rc", "constqp", "-qp", "20",
           "-color_trc", "bt709", "-color_primaries", "bt709", "-colorspace", "bt709", str(camera))
    rgba = graphic()
    (root / "seq").mkdir()
    ffmpeg("-c:v", "qtrle", "-pix_fmt", "argb", str(root / "g.mov"), raw=rgba)
    ffmpeg("-c:v", "rawvideo", "-pix_fmt", "bgra", str(root / "g_bgra.nut"), raw=rgba)   # NDI's byte order
    ffmpeg("-c:v", "prores_ks", "-profile:v", "4444", "-pix_fmt", "yuva444p10le", "-colorspace", "bt709",
           str(root / "g_prores.mov"), raw=rgba)
    ffmpeg("-frames:v", "1", str(root / "g.png"), raw=rgba, frames=1)
    ffmpeg(str(root / "seq" / "%04d.png"), raw=rgba)
    # Key and fill: the colour (magenta and all) and the alpha as a key signal's luma, nearly lossless.
    for name, raw, fmt in (("fill", np.ascontiguousarray(rgba[..., :3]), "rgb24"), ("key", np.ascontiguousarray(rgba[..., 3]), "gray")):
        # Every frame coded alone: frames of one picture then decode alike, so pictures taken apart in time compare.
        ffmpeg("-c:v", "h264_nvenc", "-preset", "p1", "-g", "1", "-rc", "constqp", "-qp", "4", "-pix_fmt", "yuv420p", "-color_range", "tv",
               "-colorspace", "bt709", str(root / f"{name}.mp4"), raw=raw, pix_fmt=fmt)
    size = {"width": GW, "height": GH, "color": "sdr"}
    return [{"id": "cam", "kind": "video", "path": str(camera), "color": "sdr", "width": W, "height": H},
            {"id": "qtrle", "kind": "video", "path": str(root / "g.mov"), "alpha": True, **size},
            {"id": "bgra", "kind": "video", "path": str(root / "g_bgra.nut"), "alpha": True, **size},
            {"id": "prores", "kind": "video", "path": str(root / "g_prores.mov"), "alpha": True, **size},
            {"id": "png", "kind": "video", "path": str(root / "g.png"), "alpha": True, **size},
            {"id": "seq", "kind": "video", "path": str(root / "seq" / "%04d.png"), "alpha": True, **size},
            {"id": "keyfill", "kind": "video", "path": str(root / "fill.mp4"), **size,
             "alpha": {"layout": "key_fill", "key": str(root / "key.mp4")}}]


CAMERA = {"source": "cam", "dst": {"x": 0, "y": 0, "w": W, "h": H}}
SMALL_CAMERA = {"source": "cam", "dst": {"x": 320, "y": 0, "w": W // 2, "h": H // 2}}


def show(sources: list, args, root: Path) -> dict:
    scenes = [{"id": "C", "items": [CAMERA]},
              # The combo: the clip and the still, the still at its own place, one key over the camera.
              {"id": "combo_gfx", "flatten": True, "size": [GW, 2 * GH], "items": [
                  {"id": "a", "source": "qtrle", "position": [0, 0]}, {"id": "b", "source": "png", "position": [0, GH]}]}]
    for kind in KINDS:
        source = "combo_gfx" if kind == "combo" else kind
        scenes += [{"id": f"{kind}_1", "items": [CAMERA, {"id": "key", "source": source, "position": list(AT)}]},
                   {"id": f"{kind}_h", "items": [CAMERA, {"id": "key", "source": source, "position": list(HALF_AT), "scale": 0.5}]},
                   # The same key at the same place over another background: a move keeps it still.
                   {"id": f"{kind}_m", "items": [SMALL_CAMERA, {"id": "key", "source": source, "position": list(AT)}]}]
    # A key gliding between two places, its items named on both sides, on neither, on one.
    for prefix, ids in (("MA", (True, True)), ("MB", (False, False)), ("MC", (True, False))):
        for n, (where, named) in enumerate(((AT, ids[0]), ((40, 40), ids[1])), 1):
            scenes.append({"id": f"{prefix}{n}", "items": [CAMERA, {**({"id": "key"} if named else {}), "source": "qtrle", "position": list(where)}]})
    canvas = {"width": W, "height": H, "fps": FPS, "alpha_layer": args.alpha_layer}
    if args.canvas == "pq":
        canvas.update(working_format="p010le", color="pq")
    elif args.canvas != "sdr":
        canvas.update(working_format=args.canvas)
    wipe = root / "wipe.mov"
    render_wipe(wipe, "640x360", FPS, "ffmpeg")
    document = {"canvas": canvas, "sources": sources, "initial_scene": "C", "scenes": scenes,
                "wipes": [{"id": "w", "path": str(wipe), "duration_seconds": 1}],
                "renditions": [{"id": "pgm", "target": "janus", "port": 15120,
                                **({"codec": "hevc_nvenc", "profile": "main10", "color": "pq"} if args.canvas == "pq" else {})}]}
    if args.bus:
        document["scenes"] += [{"id": "P", "items": [CAMERA, {"id": "lt", "source": "qtrle", "position": list(AT), "on": False}]},
                               {"id": "V", "items": [CAMERA, {"id": "lt", "source": "png", "position": list(AT)}]}]
        document["aux_buses"] = [{"id": "mv", "scenes": ["P", "V"] + [None] * 6, "renditions": [{"id": "monitor", "port": 15122}]}]
    return document


def reference(camera, rgba, at, depth: int, sub: int):
    """The 1:1 key over *camera* in the canvas's code space: premultiplied over, BT.709 limited range.
    Chroma where the chroma block's alpha (2 x *sub* samples) is one value only (elsewhere the
    kernel's block rule decides)."""
    scale, (gh, gw) = 1 << (depth - 8), rgba.shape[:2]
    a = rgba[..., 3] / 255.0
    r, g, b = (rgba[..., i] / 255.0 for i in range(3))
    yl = 0.2126 * r + 0.7152 * g + 0.0722 * b
    fg = {"y": (16 + 219 * yl) * scale, "cb": (128 + 224 * (b - yl) / 1.8556) * scale, "cr": (128 + 224 * (r - yl) / 1.5748) * scale}
    x0, y0 = at
    luma = camera[0].astype(float).copy()
    region = (slice(y0, y0 + gh), slice(x0, x0 + gw))
    luma[region] = a * fg["y"] + (1 - a) * luma[region]
    chroma = camera[1].astype(float).copy()
    ab = a.reshape(gh // sub, sub, gw // 2, 2)
    uniform = (ab.min(axis=(1, 3)) == ab.max(axis=(1, 3)))
    am = ab.mean(axis=(1, 3))
    for i, name in enumerate(("cb", "cr")):
        c = fg[name].reshape(gh // sub, sub, gw // 2, 2).mean(axis=(1, 3))
        block = chroma[y0 // sub:(y0 + gh) // sub, x0 + i:x0 + gw:2]
        block[...] = np.where(uniform, am * c + (1 - am) * block, block)
    chroma_known = np.ones(camera[1].shape, bool)
    chroma_known[y0 // sub:(y0 + gh) // sub, x0:x0 + gw] = np.repeat(uniform, 2, axis=1)
    return np.rint(luma), np.rint(chroma), chroma_known


def magenta(frame, depth: int) -> int:
    """Chroma samples that are magenta's (high Cb and high Cr)."""
    cb, cr = frame[1][:, 0::2], frame[1][:, 1::2]
    limit = MAGENTA << (depth - 8)
    return int(((cb > limit) & (cr > limit)).sum())


def outside_range(frame, a, b) -> int:
    """How far *frame* goes outside the range of pictures *a* and *b*, at worst, in codes."""
    return max(int(np.maximum(np.minimum(x, y) - f, f - np.maximum(x, y)).max()) for f, x, y in zip(frame, a, b))


def keyed_checks(app, probe, args, depth: int, results: dict):
    rgba, slack, sub = graphic(), 1 << (depth - 8), chroma_rows(app)
    camera = probe.frame(1.0)
    opaque = np.zeros(camera[0].shape, bool)
    opaque[AT[1]:AT[1] + GH, AT[0]:AT[0] + GW] = rgba[..., 3] == 255
    # A chroma row covers `sub` luma rows: opaque where all of them are.
    opaque_c = opaque.reshape(H // sub, sub, W).all(axis=1)
    outside = np.ones(camera[0].shape, bool)
    outside[AT[1]:AT[1] + 2 * GH, AT[0]:AT[0] + GW] = False   # a combo is twice as high
    outside[HALF_AT[1]:HALF_AT[1] + GH, HALF_AT[0]:HALF_AT[0] + GW] = False

    def cut(scene):
        app.mixer.cut(scene)
        idle()
        wait_for(lambda: control("mixer.status mixer")["pgm_scene"] == scene, scene)
        return probe.frame()

    for kind in KINDS:
        one = cut(f"{kind}_1")
        results[kind] = one
        assert magenta(one, depth) == 0, f"{kind}: magenta from under alpha 0 at 1:1"
        assert np.array_equal(one[0][outside], camera[0][outside]), f"{kind}: the key changed the picture outside its box"
        # The combo is the clip with the still under it, on its own canvas placed at AT.
        picture = np.vstack([rgba, rgba]) if kind == "combo" else rgba
        ref_y, ref_c, known = reference(camera, picture, AT, depth, sub)
        box = (slice(AT[1], AT[1] + picture.shape[0]), slice(AT[0], AT[0] + GW))
        dy = np.abs(one[0][box] - ref_y[box])
        dc = np.abs(one[1] - ref_c)[known]
        tolerance = 2 * slack if kind in LOSSLESS else 6 * slack   # ProRes and H.264 are lossy
        # A key and fill pair's fill is 4:2:0 H.264 of the straight colour: where the key is 0 it is
        # magenta, and its chroma blocks at the graphic's edge carry some of it into the opaque samples
        # beside them. That is the file's, not the mixer's (the magenta checks hold).
        chroma_tolerance = 12 * slack if kind == "keyfill" else tolerance
        clear = (picture[..., 3] == 0)
        print(f"{kind} 1:1: luma max {int(dy.max())} mean {dy.mean():.3f}; chroma max {int(dc.max())} mean {dc.mean():.3f}; "
              f"clear samples equal to the camera: {bool(np.array_equal(one[0][box][clear], camera[0][box][clear]))}", flush=True)
        # On a PQ canvas the graphic's colour is converted to PQ and BT.2020 (graphic_color.h), which
        # this reference does not model: there the YUVA/BGRA comparison and the rest stand for it.
        assert args.canvas == "pq" or dy.max() <= tolerance and dc.max() <= chroma_tolerance, \
            f"{kind}: the 1:1 key is not the picture over the camera"
        # 10-bit SDR with the alpha layer: the owner's bound, one code of the canvas from the source
        # (a combo is rounded once more, into its flattened layer).
        if depth == 10 and args.canvas != "pq" and args.yuva and kind in LOSSLESS:
            limit = 2 if kind == "combo" else 1
            assert dy.max() <= limit and dc.max() <= limit, f"{kind}: more than {limit} code(s) from the picture on a 10-bit canvas"
        assert kind not in LOSSLESS or np.array_equal(one[0][box][clear], camera[0][box][clear]), \
            f"{kind}: where the key's alpha is 0 the camera changed"
        half = cut(f"{kind}_h")
        assert magenta(half, depth) == 0, f"{kind}: magenta from under alpha 0 at half size"
        hb = (slice(HALF_AT[1], HALF_AT[1] + GH // 2), slice(HALF_AT[0], HALF_AT[0] + GW // 2))
        assert np.abs(half[0][hb] - camera[0][hb]).mean() > 5, f"{kind}: the half-size key is not in the picture"
        # Fade and wipe into the keyed scene: every frame between the two pictures, the wipe ending on the key.
        cut("C")   # and the frames before it read off the probe: what comes next is the fade's
        app.mixer.fade(f"{kind}_1", 1.0)
        frames = list(probe.frames(1.3))
        idle()
        worst = max(outside_range(f, camera, one) for f in frames)
        assert worst <= slack, f"{kind}: a fade frame left the range of the two scenes by {worst} codes"
        assert any(not np.array_equal(f[0], camera[0]) and not np.array_equal(f[0], one[0]) for f in frames), f"{kind}: no frame mid-fade"
        # A dip through black: no frame lies between the two scenes, so instead the key's box goes
        # darker than in either, nothing magenta shows, and it ends on the keyed picture.
        cut("C")
        app.mixer.fade(f"{kind}_1", 1.0, color="#000000")
        dip = list(probe.frames(1.3))
        idle()
        assert not any(magenta(f, depth) for f in dip), f"{kind}: magenta during a dip"
        in_box = lambda f: float(f[0][opaque].mean())
        assert min(map(in_box, dip)) < min(in_box(camera), in_box(one)) - 10 * slack, f"{kind}: the dip did not show"
        assert all(np.array_equal(a, b) for a, b in zip(probe.frame(), one)), f"{kind}: the dip did not end on the keyed picture"
        app.mixer.cut("C")
        idle()
        app.avp.executeCommandsFromString("mixer.wipe " + json.dumps({"mixer": "mixer", "scene": f"{kind}_1", "wipe_file": args.wipe, "duration_sec": 1}))
        wait_for(lambda: control("mixer.status mixer")["pgm_scene"] == f"{kind}_1", f"wipe to {kind}_1", timeout=15)
        idle()
        assert all(np.array_equal(a, b) for a, b in zip(probe.frame(), one)), f"{kind}: the wipe did not end on the keyed picture"
        # Move to the same key over another background: where it is opaque, nothing of it changes.
        cut(f"{kind}_1")
        app.mixer.preview(f"{kind}_m")
        for position in (0.25, 0.5, 0.75):
            app.avp.executeCommandsFromString("mixer.lever " + json.dumps({"mixer": "mixer", "position": position, "move": True}))
            held = probe.frame()
            assert magenta(held, depth) == 0, f"{kind}: magenta during a move"
            # Bit for bit, but for a key and fill pair: its H.264 key leaves "opaque" a code short of
            # it here and there, where the moving background shows through by that much.
            moved = max(int(np.abs(held[0][opaque] - one[0][opaque]).max()), int(np.abs(held[1][opaque_c] - one[1][opaque_c]).max()))
            assert moved <= (slack if kind == "keyfill" else 0), \
                f"{kind}: the key both scenes have changed by {moved} codes during the move (at {position})"
        app.avp.executeCommandsFromString("mixer.lever " + json.dumps({"mixer": "mixer", "position": 0, "move": True}))
        idle()
        print(f"{kind}: 1:1, half size, cut, fade ({len(frames)} frames), dip ({len(dip)}), wipe and move correct", flush=True)

    def held_move(prefix):
        cut(prefix + "1")
        app.mixer.preview(prefix + "2")
        held = []
        for position in (0.25, 0.5, 0.75, 0):
            app.avp.executeCommandsFromString("mixer.lever " + json.dumps({"mixer": "mixer", "position": position, "move": True}))
            held.append(probe.frame())
        idle()
        return held[:-1]

    gliding = [held_move(p) for p in ("MA", "MB", "MC")]
    for variant, frames in zip(("no ids", "an id on one side"), gliding[1:]):
        for a, b in zip(gliding[0], frames):
            assert all(np.array_equal(x, y) for x, y in zip(a, b)), f"a gliding key with {variant} differs from one with ids"
    assert not np.array_equal(gliding[0][0][0], gliding[0][2][0]), "the key did not glide"
    print("a gliding key: bit-identical with ids on both sides, on neither and on one", flush=True)


def bus_checks(app, probe, depth: int):
    """mixer.item by bus: Program mixes on in its slot, Preview kept; the state stays with the scene."""
    aux = Probe(app, "aux_probe", planes=probe.planes)
    bus, = app.aux_buses
    cells = {c["slot"]: c for c in bus.cells() if c["role"] == "slot"}
    camera = probe.frame(1.0)
    region = (slice(AT[1] + 20, AT[1] + GH - 20), slice(AT[0] + 20, AT[0] + 100))   # opaque in the graphic

    def shown(frame):
        return float(np.abs(frame[0][region] - camera[0][region]).mean())

    def in_cell(frame, slot):
        c, sx, sy = cells[slot], cells[slot]["w"] / W, cells[slot]["h"] / H
        return frame[0][c["y"] + round(region[0].start * sy):c["y"] + round(region[0].stop * sy),
                        c["x"] + round(region[1].start * sx):c["x"] + round(region[1].stop * sx)]
    app.mixer.cut("P")
    idle()
    app.mixer.preview("V")
    wait_for(lambda: control("mixer.status mixer")["pvw_scene"] == "V", "V on preview")
    assert shown(probe.frame()) == 0, "P's key is described off"
    before = control("mixer.status mixer")["playout"]
    reply = control("mixer.item " + json.dumps({"bus": "pgm", "item": "lt", "on": True, "fade_seconds": 0.5, "curve": "linear"}))
    assert (reply["scene"], reply["on"]) == ("P", True), reply
    levels = [shown(f) for f in probe.frames(0.9)]
    full = levels[-1]
    assert full > 5 and levels[0] < full and any(0 < level < 0.9 * full for level in levels), f"no 0.5 s mix: {levels}"
    status = control("mixer.status mixer")
    assert status["pvw_scene"] == "V" and status["pgm_scene"] == "P", "the Program key took the Preview"
    missed = {slot: status["playout"][slot]["missed_deadlines"] - before[slot]["missed_deadlines"] for slot in before}
    assert not any(missed.values()), f"missed deadlines during the key mix: {missed}"
    # Preview: V's key off, then on; the AUX bus's V cell follows within two of its frames.
    aux.frame()
    shown_v = float(in_cell(aux.frame(), 1).astype(float).std())
    control("mixer.item " + json.dumps({"bus": "pvw", "item": "lt", "on": False, "fade_seconds": 0}))
    sent = time.monotonic()
    count = 0
    for frame in aux.frames(2.0):
        count += 1
        if float(in_cell(frame, 1).astype(float).std()) != shown_v:
            break
    took = time.monotonic() - sent
    assert count <= 3, f"the Preview key showed off only after {count} AUX frames"
    print(f"Preview key off in the AUX V cell after {count} AUX frame(s), {took * 1000:.0f} ms", flush=True)
    # A take and a take back: P's key stays on, V's off, whichever slot each lands in.
    for scene in ("V", "P"):
        app.mixer.cut(scene)
        idle()
    assert abs(shown(probe.frame()) - full) <= 0.5, "P's key lost its state over a take and back"
    app.mixer.cut("V")
    idle()
    assert shown(probe.frame()) == 0, "V's key came back on over the takes"
    status = control("mixer.scene_keys_status")
    assert [k["on"] for k in status["scenes"]["P"]] == [True] and [k["on"] for k in status["scenes"]["V"]] == [False], status
    print(f"PASS (bus): a Program key mixed on in 0.5 s over {len(levels)} frames with Preview kept and no missed deadline; "
          "the state stayed with each scene through takes", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--alpha-layer", choices=("auto", "bgra", "yuva"), default="auto")
    parser.add_argument("--canvas", choices=("sdr", "nv16", "p010le", "p210le", "pq"), default="sdr")
    parser.add_argument("--bus", action="store_true", help="the mixer.item bus checks instead of the kinds'")
    parser.add_argument("--save", help="write the 1:1 keys to this .npz")
    parser.add_argument("--compare", help="compare the 1:1 keys with this .npz of another run")
    args = parser.parse_args()
    depth = 10 if args.canvas in ("p010le", "p210le", "pq") else 8
    args.yuva = args.alpha_layer == "yuva" or args.alpha_layer == "auto" and depth == 10
    with tempfile.TemporaryDirectory(prefix="avp-scene-keys-") as directory:
        root = Path(directory)
        document = show(make_media(root), args, root)
        args.wipe = document["wipes"][0]["path"]
        taps = {"mixer_final_out": "probe", **({"aux_mv_out": "aux_probe"} if args.bus else {})}
        app = build(document, root, taps=taps)
        errors = node_errors(app)
        try:
            app.start()
            probe = Probe(app)
            wait_for(lambda: control("mixer.flat_status")[0].get("renders", 0) > FPS, "the combo", timeout=90)
            if args.bus:
                bus_checks(app, probe, depth)
            else:
                results = {}
                keyed_checks(app, probe, args, depth, results)
                if args.save:
                    np.savez(args.save, **{f"{k}_{i}": plane for k, planes in results.items() for i, plane in enumerate(planes)})
                if args.compare:
                    other, limit = np.load(args.compare), 2 if depth == 10 else 1
                    for kind, planes in results.items():
                        diffs = [np.abs(plane - other[f"{kind}_{i}"]) for i, plane in enumerate(planes)]
                        worst = max(int(d.max()) for d in diffs)
                        over = sum(int((d > limit).sum()) for d in diffs)
                        print(f"{kind}: {args.alpha_layer} against {Path(args.compare).name}: at most {worst} codes, "
                              f"{over} samples over {limit}", flush=True)
                        # A key and fill pair's fill is Y'CbCr: drawn as BGRA it goes through 8-bit RGB
                        # and back, a rounding the alpha layer does not have; a few samples land a code further.
                        assert worst <= limit + (kind == "keyfill") and (kind == "keyfill" or not over) and over <= 200, \
                            f"{kind}: the 1:1 key differs from the other run's by {worst} codes ({over} samples over {limit})"
                print(f"PASS: {len(KINDS)} kinds keyed in scenes ({args.alpha_layer}, {args.canvas}) at 1:1 and half size, "
                      "through cut, fade, dip, wipe and move", flush=True)
            assert not errors, errors
        finally:
            app.stop()


if __name__ == "__main__":
    main()
