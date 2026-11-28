"""NVIDIA host smoke: a scene as an item of another scene, drawn inline (its flatten off) and as its
flattened layer (on), with alpha clips only (QuickTime Animation and ProRes 4444, no browser page).

Scenes: `pkg`, a graphics package (ticker, lower third, a turned bug, a mirrored 80 % ProRes logo),
not flattened; `pkgf`, the same items flattened; `direct`, the camera under the same items authored
directly; `parent` and `parent_flat`, the camera under an item naming `pkg` or `pkgf`; `pip_*`, the
package scaled into a box. The program is tapped and downloaded (the verification boundary only).

 - `parent` equals `direct` bit for bit (inline re-entry adds nothing to the picture);
 - `parent_flat` equals `direct` within the rounding bounds of a flattened scene (at most 3 codes,
   at most 1 % of the covered samples over 1, mean at most 0.35), and is the camera, bit for bit,
   outside the flattened scene's content rectangles;
 - the scaled package inline and flattened are measured against each other (one resampling inline,
   two flattened) within a loose mean bound;
 - a fade, a move and a media wipe into `parent`, a cut out and back, each end on the `parent`
   picture;
 - `mixer.item` on the parent's item fades every layer of the inline package out and back with
   nothing rebuilt; on `parent_flat`'s item (the flattened form) it takes the flattened layer out
   and back, and on an item of `pkgf` it takes that item out of the flattened scene;
 - an AUX bus shows `parent` and `direct` cells, equal but for rounding ties of the turned bug
   (at most 16 samples one code apart: the cells are drawn at other canvas coordinates);
 - the flatten node missed no deadline and never ran out of frames; no node error.

--canvas nv12|nv16|p010le|p210le (canvas.working_format): every comparison is in the canvas's codes.
--alpha-layer auto|bgra|yuva (canvas.alpha_layer; auto, the default, is yuva on 10-bit canvases).

Generates its media in a temporary directory; private ports; never touches a running show. Run from
the repository root with the CUDA Python module importable.
"""
import argparse
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import json

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from _harness import wait_for
from smoke_flatten import H, W, Probe, build, chroma_rows, control, idle, make_media, node_errors, rect_mask
from smoke_layer_fades import in_cell
from demos.mixer.prepare_demo import render_wipe

FPS = 50
CAMERA = {"source": "cam", "dst": {"x": 0, "y": 0, "w": W, "h": H}}
PACKAGE = [
    {"id": "ticker", "source": "ticker", "dst": {"x": 0, "y": 640, "w": 1280, "h": 60}},
    {"id": "lt", "source": "lt", "position": [40, 500]},
    {"id": "bug", "source": "bug", "position": [1040, 40], "rotation": 8},
    {"id": "logo", "source": "logo", "dst": {"x": 40, "y": 40, "w": 200, "h": 100}, "flip_h": True, "opacity": 0.8},
]
LT = (slice(500, 620), slice(40, 640))
PIP = {"dst": {"x": 320, "y": 180, "w": 640, "h": 360}}
AUX_CELLS = ["parent", "direct", "pgm"]


def media(root: Path) -> list:
    """smoke_flatten's camera and QuickTime Animation clips, and a ProRes 4444 logo: still pictures
    with soft alpha edges, every frame alike."""
    # smoke_flatten's PNG still is called logo too: this show's logo is the ProRes one.
    sources = [s for s in make_media(root, FPS) if s["id"] != "logo"]
    logo = root / "logo.mov"
    edge = "1023*min(1,min(min(X,W-1-X),min(Y,H-1-Y))/10)"
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i",
                    f"color=c=white:s=200x100:r={FPS},format=yuva444p10le,geq=lum='300+400*X/W':cb='512+300*Y/H':cr='700-200*X/W':a='{edge}'",
                    "-t", "2", "-c:v", "prores_ks", "-profile:v", "4444", "-pix_fmt", "yuva444p10le", str(logo)], check=True)
    return sources + [{"id": "logo", "kind": "video", "path": str(logo), "alpha": True, "color": "sdr", "width": 200, "height": 100}]


def show(sources, wipe: Path, canvas_format: str = "nv12", alpha_layer: str = "auto") -> dict:
    return {"canvas": {"width": W, "height": H, "fps": FPS, "working_format": canvas_format, "alpha_layer": alpha_layer},
            "sources": sources,
            "initial_scene": "pgm",
            "wipes": [{"id": "w", "path": str(wipe), "duration_seconds": 1}],
            "scenes": [{"id": "pgm", "items": [CAMERA]},
                       {"id": "pkg", "items": PACKAGE},
                       {"id": "pkgf", "flatten": True, "items": PACKAGE},
                       {"id": "direct", "items": [CAMERA, *PACKAGE]},
                       {"id": "parent", "items": [CAMERA, {"id": "pk", "source": "pkg"}]},
                       {"id": "parent_flat", "items": [CAMERA, {"id": "pk", "source": "pkgf"}]},
                       {"id": "pip_inline", "items": [CAMERA, {"source": "pkg", **PIP}]},
                       {"id": "pip_flat", "items": [CAMERA, {"source": "pkgf", **PIP}]}],
            "renditions": [{"id": "pgm", "target": "janus", "port": 15120}],
            "aux_buses": [{"id": "mv", "scenes": AUX_CELLS + [None] * (8 - len(AUX_CELLS)),
                           "renditions": [{"id": "monitor", "port": 15122}]}]}


def compare(name: str, a, b, camera, *, max_code=None, over_one=None, mean=None):
    """Prints and checks how far frames *a* and *b* are apart where either differs from *camera*."""
    for plane, plane_name in enumerate(("luma", "chroma")):
        covered = (a[plane] != camera[plane]) | (b[plane] != camera[plane])
        assert covered.sum() > 1000, f"{name} {plane_name}: the graphics are not in the picture"
        diff = np.abs(a[plane] - b[plane])
        share, average = float((diff[covered] > 1).mean()), float(diff[covered].mean())
        print(f"{name} {plane_name}: covered {int(covered.sum())}, max {int(diff.max())}, over 1 code {share:.4%}, "
              f"mean {average:.3f}", flush=True)
        assert max_code is None or diff.max() <= max_code, f"{name} {plane_name}: max {diff.max()}"
        assert over_one is None or share <= over_one, f"{name} {plane_name}: {share:.4%} over 1 code"
        assert mean is None or average <= mean, f"{name} {plane_name}: mean {average:.3f}"


def take(probe, step):
    step()
    idle()
    return probe.frame()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--canvas", choices=("nv12", "nv16", "p010le", "p210le"), default="nv12")
    parser.add_argument("--alpha-layer", choices=("auto", "bgra", "yuva"), default="auto")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="avp-scene-reentry-") as directory:
        root = Path(directory)
        wipe = root / "wipe.mov"
        render_wipe(wipe, "640x360", FPS, "ffmpeg")
        app = build(show(media(root), wipe, args.canvas, args.alpha_layer), root, taps={"mixer_final_out": "probe", "aux_mv_out": "aux_probe"})
        errors = node_errors(app)
        try:
            app.start()
            probe, aux_probe = Probe(app), Probe(app, "aux_probe")
            status = lambda: control("mixer.flat_status")[0]
            wait_for(lambda: status().get("renders", 0) > 2 * FPS, "the flatten node", timeout=90)
            camera = probe.frame()
            direct = take(probe, lambda: app.mixer.cut("direct"))
            parent = take(probe, lambda: app.mixer.cut("parent"))
            for plane in range(2):
                assert np.array_equal(parent[plane], direct[plane]), "inline re-entry changed the picture"
            assert int((parent[0] != camera[0]).sum()) > 1000, "the package is not in the picture"
            print("parent (inline) equals direct, bit for bit", flush=True)

            flat = take(probe, lambda: app.mixer.cut("parent_flat"))
            compare("parent_flat vs direct", flat, direct, camera, max_code=3, over_one=0.01, mean=0.35)
            rects, origin = status()["rects"], status()["origin"]
            on_program = ";".join(f"{x + origin[0]},{y + origin[1]},{w},{h}" for x, y, w, h in
                                  (map(int, r.split(",")) for r in rects.split(";")))
            for plane, sub in enumerate((1, chroma_rows(app))):
                inside = rect_mask(on_program, flat[plane].shape, sub)
                assert np.array_equal(flat[plane][~inside], camera[plane][~inside]), "the flattened scene drew outside its rectangles"

            pip_inline = take(probe, lambda: app.mixer.cut("pip_inline"))
            pip_flat = take(probe, lambda: app.mixer.cut("pip_flat"))
            compare("pip inline vs flattened (one resampling against two)", pip_inline, pip_flat, camera, mean=2.0)

            # Takes into and out of the parent end on its picture.
            for label, step in (("fade in", lambda: app.mixer.fade("parent", 0.4)), ("cut out", lambda: app.mixer.cut("pgm")),
                                ("move in", lambda: app.mixer.move("parent", 0.4)), ("cut out", lambda: app.mixer.cut("pgm")),
                                ("wipe in", lambda: app.mixer.wipe("parent", str(wipe), 1)), ("cut out", lambda: app.mixer.cut("pgm")),
                                ("cut in", lambda: app.mixer.cut("parent"))):
                frame = take(probe, step)
                expected = camera if label == "cut out" else parent
                assert all(np.array_equal(frame[p], expected[p]) for p in range(2)), f"{label}: not the expected picture"
            print("fade, move, wipe and cut into and out of the parent end on its picture", flush=True)

            # The parent's item, live: every inline layer of the package fades, nothing is rebuilt.
            before = status()
            row = control("mixer.item " + json.dumps({"scene": "parent", "item": "pk", "on": False, "fade_seconds": 1.0, "curve": "linear"}))
            assert row["on"] is False and row["nodes"] >= 3, row
            levels = []
            deadline = time.monotonic() + 1.6
            while time.monotonic() < deadline:
                frame = probe.frame(settle=0.05)
                levels.append(float(np.abs(frame[0][LT] - camera[0][LT]).mean()))
            assert levels[-1] == 0 and levels[0] > 0, levels
            assert any(0 < level < 0.8 * levels[0] for level in levels), f"the item cut instead of fading: {levels}"
            assert all(b <= a + 0.5 for a, b in zip(levels, levels[1:])), f"the fade is not monotonic: {levels}"
            gone = probe.frame()
            assert all(np.array_equal(gone[p], camera[p]) for p in range(2)), "a layer of the package is still drawn"
            control("mixer.item " + json.dumps({"scene": "parent", "item": "pk", "on": True, "fade_seconds": 0}))
            back = probe.frame()
            assert all(np.array_equal(back[p], parent[p]) for p in range(2)), "the package did not come back as it was"
            print(f"mixer.item faded the inline package out and back; LT difference {levels[0]:.1f} -> 0", flush=True)

            # The flattened form: the parent's item is the flattened layer; an item of pkgf is a
            # member of the flatten node's own scene.
            take(probe, lambda: app.mixer.cut("parent_flat"))
            control("mixer.item " + json.dumps({"scene": "parent_flat", "item": "pk", "on": False, "fade_seconds": 0}))
            wait_for(lambda: all(np.array_equal(f, c) for f, c in zip(probe.frame(settle=0.1), camera)),
                     "the flattened layer to go with its item", timeout=5)
            control("mixer.item " + json.dumps({"scene": "parent_flat", "item": "pk", "on": True, "fade_seconds": 0}))
            wait_for(lambda: all(np.array_equal(f, g) for f, g in zip(probe.frame(settle=0.1), flat)),
                     "the flattened layer to come back as it was", timeout=5)
            renders = status()["renders"]
            control("mixer.item " + json.dumps({"scene": "pkgf", "item": "lt", "on": False, "fade_seconds": 0}))
            wait_for(lambda: np.array_equal(probe.frame(settle=0.1)[0][LT], camera[0][LT]), "the flattened item to go", timeout=5)
            without_lt = probe.frame()
            bug = (slice(40, 140), slice(1040, 1240))
            assert np.array_equal(without_lt[0][bug], flat[0][bug]), "taking one flattened item out changed another"
            control("mixer.item " + json.dumps({"scene": "pkgf", "item": "lt", "on": True, "fade_seconds": 0}))
            wait_for(lambda: all(np.array_equal(f, g) for f, g in zip(probe.frame(settle=0.1), flat)),
                     "the flattened item to come back", timeout=5)
            # Counters are published every 60 ticks.
            wait_for(lambda: status()["renders"] > renders, "the flatten node to count the item change", timeout=5)
            take(probe, lambda: app.mixer.cut("parent"))
            print("mixer.item on the flattened form: the layer and one of its items out and back", flush=True)

            # The AUX bus draws the parent's cell as it draws the direct one.
            assert app.aux_buses is not None
            bus, = app.aux_buses
            cells = dict(zip(AUX_CELLS, (c for c in bus.cells() if c["role"] == "slot")))
            aux = aux_probe.frame()
            region = (slice(0, H), slice(0, W))
            a, d = aux[0][in_cell(cells["parent"], region)], aux[0][in_cell(cells["direct"], region)]
            c = aux[0][in_cell(cells["pgm"], region)]
            apart = np.abs(a.astype(np.int64) - d.astype(np.int64))
            print(f"AUX cells parent and direct: {int((apart > 0).sum())} samples apart, max {int(apart.max())}", flush=True)
            # The two cells are 320 pixels apart. The turned bug's map then runs in other float
            # coordinates, and a sample whose blend lands on a rounding tie may go either way: one
            # sample by one code, seen on NV12 with yuva and on P010 with bgra or yuva.
            assert apart.max() <= 1 and (apart > 0).sum() <= 16 and not np.array_equal(a, c), \
                "the AUX cell of the parent differs from the direct one"
            print("AUX cells of parent and direct are equal but for rounding ties", flush=True)

            after = status()
            assert after["renders"] > before["renders"] and after["missed_deadlines"] == 0 and after["pool_exhausted"] == 0, after
            assert not errors, errors
            print(f"PASS ({args.canvas}): scenes inside scenes, inline and flattened; flatten draw mean {after['draw_mean_ms']:.3f} ms, "
                  f"p95 {after['draw_p95_ms']:.3f} ms", flush=True)
        finally:
            app.stop()


if __name__ == "__main__":
    main()
