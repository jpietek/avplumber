#!/usr/bin/env python3
"""Prepare the alpha DSK demo: six NVDEC camera clips from demos/mixer's generator, broadcast-style
graphics with alpha in every format users bring, and a show of labelled scenes and keys over them.

    python3 -m demos.mixer_alpha.prepare_demo demos/mixer_alpha/demo.alpha-dsk.json --media-dir <path> \\
        [--ffmpeg /usr/local/bin/ffmpeg] [--vpx-ffmpeg <an FFmpeg with libvpx>]

The WebM VP8/VP9 alpha variants need libvpx: in the mixer image built from this branch, the image's
FFmpeg writes them; on a host whose FFmpeg has none, --vpx-ffmpeg names one that does (any static
build with libvpx). The mixer that plays them must decode with libvpx too. Without either, those
variants are left out and the score and weather bugs use their fallback formats.

Setup's "Alpha DSK demo" button builds the same show (recipe "show": "alpha_dsk").
"""
from __future__ import annotations

import argparse
import copy
import functools
from pathlib import Path
import sys

from demos.mixer import prepare_demo as base
from . import media, show

SHOW = "alpha_dsk"
CAMERAS = 6


def background_recipe(recipe):
    """The generic planner's part of the show: the six NVDEC camera clips (the SDR 4:2:0 group
    only), one throwaway scene, no key pages (the demo's graphics are files, not HTML) and no clean
    feed (the generic planner wants a key for it; plan() adds it)."""
    group = next(spec for spec in recipe["inputs"] if spec.get("id") == "sdr420")
    return {**copy.deepcopy(recipe), "source_count": CAMERAS, "scene_count": 1, "layouts": {"fullscreen": 1},
            "inputs": [{**group, "weight": 1}], "dsk": [], "dsk_keys": [], "clean_feed": False, "scene_edits": {}}


def plan(recipe, media_dir, runtime_media_dir=None, ffmpeg="ffmpeg", *, vpx_ffmpeg=None):
    """base.plan's contract: (show, {asset: writer}, allocation)."""
    doc, jobs, allocation = base.plan(background_recipe(recipe), media_dir, runtime_media_dir, ffmpeg)
    runtime = Path(runtime_media_dir) if runtime_media_dir else media_dir

    def runtime_path(path):
        return str(runtime / path.relative_to(media_dir))

    short = recipe.get("generation", {}).get("short", False)
    if not isinstance(short, bool):
        raise ValueError("generation.short must be true or false")
    sources, gfx_jobs, info, skipped = media.plan(media_dir, runtime_path, short=short, ffmpeg=ffmpeg, vpx_ffmpeg=vpx_ffmpeg)
    cams = [s["id"] for s in doc["sources"]]
    doc["sources"] += sources
    jobs.update(gfx_jobs)
    gfx = {entry["graphic"]: {"id": sid, "label": entry["label"]} for sid, entry in info.items() if sid.startswith("gfx_")}
    cards = [(sid, entry["label"]) for sid, entry in info.items() if sid.startswith("card_")]
    canvas = doc["canvas"]
    doc["scenes"], doc["dsk"], doc["initial_scene"] = show.build(canvas["width"], canvas["height"], cams, gfx, cards)
    doc["renditions"] = base.with_clean_feed(recipe)
    # The stinger is also a media wipe: the cut happens at its midpoint, where it covers the frame.
    stinger = next(s for s in sources if s["id"] == gfx["stinger"]["id"])
    doc["wipes"].append({"id": "stinger", "name": f"Stinger ({gfx['stinger']['label']})", "path": stinger["path"],
                         "duration_seconds": info[stinger["id"]]["seconds"]})
    if skipped:
        print("Alpha formats left out: " + "; ".join(skipped), flush=True)
    base.apply_scene_edits(doc, recipe.get("scene_edits", {}))
    base.parse(doc)
    return doc, jobs, allocation


def main(argv=None):
    extra = argparse.ArgumentParser(add_help=False)
    extra.add_argument("--vpx-ffmpeg")
    args, rest = extra.parse_known_args(sys.argv[1:] if argv is None else argv)
    base.main(rest, planner=functools.partial(plan, vpx_ffmpeg=args.vpx_ffmpeg), description=__doc__)


if __name__ == "__main__":
    main()
