"""NVIDIA host smoke: the Alpha DSK demo preset (six cameras and the graphics pack with its format
gallery, demos/mixer_alpha/demo.alpha-dsk.json) at a canvas rate, in its short mode by default.

Prepares the show's media under MEDIA_DIR (cached: a second run reuses it), builds the show with
private ports, and with every one of the pack's seven keys on (the combo, a rotated TIFF still, WebM
when the FFmpeg at hand has libvpx...) cuts to each scene:

 - every scene shows a picture with the graphics over it (the keyed program is downloaded);
 - every alpha source decodes (mixer.alpha_status names the pixel format it got), the key and fill
   pairs included, at the rate it was drawn at: the canvas rate, or half of a 50 or 60 fps canvas
   for the slow graphics (the frames each uploads over a measured stretch);
 - the flattened scenes it uses are built and miss no deadline (mixer.flat_status), nor does the
   program;
 - every wipe of the show is held whole in the mixer's wipe cache (the start fails otherwise; at
   59.94 and 60 fps the stinger takes the second generic wipe's place); every key is on air
   (mixer.dsk_status); the stinger plays as a media wipe and is no source; no node error.

It prints the CPU time of the mixer's threads by name and the process's GPU memory, with every key
on, and writes the keyed program of each scene as a PNG under MEDIA_DIR/smoke/<rate>/, for a look.

    python3 tests/cuda/smoke_alpha_demo.py MEDIA_DIR [--fps 60] [--full] [--vpx-ffmpeg FFMPEG]

Run from the repository root with the CUDA Python module importable; never touches a running show.
"""
import argparse
from collections import defaultdict
from fractions import Fraction
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from _harness import wait_for   # noqa: E402
from smoke_flatten import Probe, build, control, node_errors   # noqa: E402
from demos.mixer import prepare_demo   # noqa: E402
from demos.mixer.graphics_pack import catalog   # noqa: E402
from pyplumber.mixer.config import parse_rate, rate_number   # noqa: E402

RECIPE = Path(__file__).resolve().parents[2] / "demos" / "mixer_alpha" / "demo.alpha-dsk.json"
MEASURE_SECONDS = 10


def rgb(luma, chroma):
    """NV12 planes (limited-range BT.709) as an 8-bit RGB picture, for the PNGs."""
    y = (luma.astype(np.float32) - 16) * 255 / 219
    uv = chroma.astype(np.float32).reshape(chroma.shape[0], -1, 2).repeat(2, 0).repeat(2, 1) - 128
    u, v = uv[..., 0] * 255 / 224, uv[..., 1] * 255 / 224
    out = np.stack([y + 1.5748 * v, y - 0.1873 * u - 0.4681 * v, y + 1.8556 * u], -1)
    return np.clip(out, 0, 255).astype(np.uint8)


def thread_cpu():
    """CPU seconds of this process's threads, summed by name with digits dropped (decode_3 -> decode_N)."""
    ticks, total = os.sysconf("SC_CLK_TCK"), defaultdict(float)
    for task in Path("/proc/self/task").iterdir():
        try:
            name = (task / "comm").read_text().strip()
            fields = (task / "stat").read_text().rsplit(")", 1)[1].split()
        except OSError:
            continue
        total[re.sub(r"\d+", "N", name)] += (int(fields[11]) + int(fields[12])) / ticks
    return total


def gpu_memory_mib():
    out = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True).stdout
    return sum(int(mib) for pid, mib in (line.split(", ") for line in out.splitlines() if line) if int(pid) == os.getpid())


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("media_dir", type=Path)
    parser.add_argument("--fps", default="25", help="canvas rate: 25, 30000/1001, 30, 50, 60000/1001 or 60")
    parser.add_argument("--full", action="store_true", help="full-length loops (the show Setup builds), not quarter-length")
    parser.add_argument("--vpx-ffmpeg")
    args = parser.parse_args()
    media = args.media_dir.resolve()
    fps = parse_rate(args.fps)
    recipe = json.loads(RECIPE.read_text())
    recipe["canvas"]["fps"] = args.fps if "/" in args.fps else int(args.fps)
    recipe["generation"]["short"] = not args.full
    config = prepare_demo.prepare(recipe, media, vpx_ffmpeg=args.vpx_ffmpeg)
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
    shots = media / "smoke" / f"{rate_number(fps)}fps"
    shots.mkdir(parents=True, exist_ok=True)
    try:
        started = time.monotonic()
        app.start()   # fails unless every wipe is held whole in the wipe cache
        print(f"started in {time.monotonic() - started:.1f} s", flush=True)
        cache = control("mixer.status mixer")["wipe_cache"]
        held = {c["path"] for c in cache["clips"] if c["complete"]}
        assert held == {w["path"] for w in doc["wipes"]}, (held, doc["wipes"])
        print(f"wipe cache: {cache['bytes'] / 1048576:.0f} of {cache['budget_bytes'] / 1048576:.0f} MiB, "
              f"{', '.join(w['id'] for w in doc['wipes'])}", flush=True)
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
        # The pack's scenes with every key on: the CPU each thread kind takes, the frames each source
        # uploads (its drawing rate) and the program's missed deadlines over the same stretch.
        app.mixer.cut("gfx_formats")
        time.sleep(2)
        frames = lambda: {a["source"]: a.get("frames", 0) for a in control("mixer.alpha_status")}
        missed = lambda: {k: v.get("missed_deadlines", 0) for k, v in control("mixer.status mixer").get("playout", {}).items()}
        cpu0, frames0, missed0, t0 = thread_cpu(), frames(), missed(), time.monotonic()
        time.sleep(MEASURE_SECONDS)
        cpu1, frames1, missed1, seconds = thread_cpu(), frames(), missed(), time.monotonic() - t0
        busiest = sorted(((cpu1[k] - cpu0[k]) / seconds, k) for k in cpu1)[::-1][:12]
        print("CPU by thread kind (cores): " + ", ".join(f"{k} {c:.2f}" for c, k in busiest), flush=True)
        print(f"CPU in all: {sum(cpu1.values()) - sum(cpu0.values()):.1f} s over {seconds:.1f} s; GPU memory {gpu_memory_mib()} MiB",
              flush=True)
        assert missed1 == missed0, f"missed deadlines on air: {missed0} -> {missed1}"
        alpha = control("mixer.alpha_status")
        for row in alpha:
            print(row["source"], row.get("layout"), row.get("format", ""), row.get("frames", ""), row.get("pairing", ""))
        # A decoded source names the pixel format it got; a fallback source converts on the CPU first.
        bad = [a["source"] for a in alpha if a.get("layout") != "fallback" and "format" in a and not a["format"]]
        assert not bad, f"no frame decoded: {bad}"
        pack = [s["id"] for s in doc["sources"] if s["id"].startswith(("gfx_", "card_"))]
        assert set(pack) <= {a["source"] for a in alpha}, "a graphics pack source is missing from mixer.alpha_status"
        assert not any("stinger" in a["source"] for a in alpha), "the stinger is decoded as a source"
        # Each moving graphic uploads at the rate it was drawn at (a still uploads once).
        layouts = {a["source"]: a.get("layout") for a in alpha}
        for source in pack:
            spec = catalog.CARD if source.startswith("card_") else catalog.SPECS[source[len("gfx_"):]]
            if layouts.get(source) in ("still", "fallback"):   # uploaded once; converted on the CPU first
                continue
            rate = (frames1[source] - frames0[source]) / seconds
            expected = float(spec.clip_rate(fps))
            print(f"{source}: {rate:.2f} frames/s, drawn at {expected:.2f}", flush=True)
            assert abs(rate - expected) <= 0.05 * expected, f"{source} uploads {rate:.2f} frames/s, drawn at {expected:.2f}"
        flat = {f["id"]: f for f in control("mixer.flat_status")}
        for row in flat.values():
            print(row["id"], row["built"], row["state"], row.get("renders"), row.get("missed_deadlines"), row.get("draw_mean_ms"))
        assert flat["gfx_package"]["built"] and flat["gfx_studio_wide_flat"]["built"]
        assert not any(f.get("missed_deadlines") for f in flat.values()), flat
        # The stinger as a media wipe, which cuts at its midpoint.
        stinger = next(w for w in doc["wipes"] if w["id"] == "stinger")
        # A loop's length is whole pictures of 1/rate: its denominator divides the rate's numerator (60000 at most).
        assert Fraction(stinger["duration_seconds"]).limit_denominator(60000) == \
            catalog.SPECS["stinger"].loop_seconds(fps, 1.0 if args.full else catalog.SHORT)
        app.mixer.wipe("gfx_cam_full", stinger["path"], stinger["duration_seconds"])
        time.sleep(2 * stinger["duration_seconds"] + 1)
        assert control("mixer.status mixer")["pgm_scene"] == "gfx_cam_full"
        assert errors == [], errors
        print(f"PASS: {len(doc['scenes'])} scenes at {rate_number(fps)} fps with {len(doc['dsk']['keys'])} keys on; "
              f"previews in {shots}")
    finally:
        app.stop()


if __name__ == "__main__":
    main()
