"""NVIDIA host smoke: the alpha DSK demo (demos/mixer_alpha) as Setup builds it, in its short mode.

Prepares the demo's media under MEDIA_DIR (cached: a second run reuses it), builds the show with
private ports, and with every one of its seven keys on (the combo, a rotated TIFF still, WebM when
the FFmpeg at hand has libvpx...) cuts to each of its twelve scenes:

 - every scene shows a picture with the graphics over it (the keyed program is downloaded);
 - every alpha source decodes (mixer.alpha_status names the pixel format it got), the key and
   fill pair in the flattened combo included;
 - the flattened scenes it uses are built and miss no deadline (mixer.flat_status);
 - every key is on air (mixer.dsk_status); the stinger plays as a media wipe, and is no source
   (mixer.alpha_status does not list it); no node error.

The keyed program of each scene is written as a PNG under MEDIA_DIR/smoke/, for a look.

    python3 tests/cuda/smoke_alpha_demo.py MEDIA_DIR [--vpx-ffmpeg FFMPEG]

Run from the repository root with the CUDA Python module importable; never touches a running show.
"""
import argparse
import functools
import json
from pathlib import Path
import sys
import time

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from _harness import wait_for   # noqa: E402
from smoke_flatten import Probe, build, control, node_errors   # noqa: E402
from demos.mixer import prepare_demo as base   # noqa: E402
from demos.mixer_alpha import prepare_demo   # noqa: E402

RECIPE = Path(__file__).resolve().parents[2] / "demos" / "mixer_alpha" / "demo.alpha-dsk.json"


def rgb(luma, chroma):
    """NV12 planes (limited-range BT.709) as an 8-bit RGB picture, for the PNGs."""
    y = (luma.astype(np.float32) - 16) * 255 / 219
    uv = chroma.astype(np.float32).reshape(chroma.shape[0], -1, 2).repeat(2, 0).repeat(2, 1) - 128
    u, v = uv[..., 0] * 255 / 224, uv[..., 1] * 255 / 224
    out = np.stack([y + 1.5748 * v, y - 0.1873 * u - 0.4681 * v, y + 1.8556 * u], -1)
    return np.clip(out, 0, 255).astype(np.uint8)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("media_dir", type=Path)
    parser.add_argument("--vpx-ffmpeg")
    args = parser.parse_args()
    media = args.media_dir.resolve()
    recipe = json.loads(RECIPE.read_text())
    recipe["generation"]["short"] = True
    config = base.prepare(recipe, media, planner=functools.partial(prepare_demo.plan, vpx_ffmpeg=args.vpx_ffmpeg))
    doc = json.loads(config.read_text())
    # Private ports: a running show's Janus feeds are never written to.
    for i, rendition in enumerate(doc["renditions"]):
        rendition["port"] = 15140 + 2 * i
    # Keys off at start: with a key on, the keyer hands on frames of its own pool, which the probe's
    # download refuses until it restarts, and a node failing during startup fails the start.
    for key in doc["dsk"]["keys"]:
        key["on"] = False
    app = build(doc, media)
    errors = node_errors(app)
    shots = media / "smoke"
    shots.mkdir(exist_ok=True)
    try:
        app.start()
        probe = Probe(app)
        for key in doc["dsk"]["keys"]:
            control("mixer.dsk " + json.dumps({"key": key["id"], "on": True, "fade_seconds": 0}))
        wait_for(lambda: all(k.get("on_air") for k in control("mixer.dsk_status")), "every key on air", timeout=30)
        for scene in doc["scenes"]:
            app.mixer.cut(scene["id"])
            time.sleep(1.0)
            luma, chroma = probe.frame(settle=0.5)
            assert luma.std() > 10, f"{scene['id']}: a flat picture"
            Image.fromarray(rgb(luma, chroma)).save(shots / f"{scene['id']}.png")
            print(f"{scene['id']}: luma mean {luma.mean():.0f}, std {luma.std():.0f}", flush=True)
        # The stinger as a media wipe, which cuts at its midpoint.
        stinger = next(w for w in doc["wipes"] if w["id"] == "stinger")
        app.mixer.wipe("cam_full", stinger["path"], stinger["duration_seconds"])
        time.sleep(2 * stinger["duration_seconds"] + 1)
        assert control("mixer.status mixer")["pgm_scene"] == "cam_full"
        alpha = control("mixer.alpha_status")
        for row in alpha:
            print(row["source"], row.get("layout"), row.get("format", ""), row.get("frames", ""), row.get("pairing", ""))
        # A decoded source names the pixel format it got; a fallback source converts on the CPU first.
        bad = [a["source"] for a in alpha if a.get("layout") != "fallback" and "format" in a and not a["format"]]
        assert not bad, f"no frame decoded: {bad}"
        assert not any("stinger" in a["source"] for a in alpha), "the stinger is decoded as a source"
        flat = {f["id"]: f for f in control("mixer.flat_status")}
        for row in flat.values():
            print(row["id"], row["built"], row["state"], row.get("renders"), row.get("missed_deadlines"), row.get("draw_mean_ms"))
        assert flat["gfx_package"]["built"] and flat["studio_wide_flat"]["built"]
        assert not any(f.get("missed_deadlines") for f in flat.values()), flat
        assert errors == [], errors
        print(f"PASS: twelve scenes with seven keys on; previews in {shots}")
    finally:
        app.stop()


if __name__ == "__main__":
    main()
