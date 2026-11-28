"""NVIDIA host smoke: live scene edits (mixer.scene_edit) on a show Setup builds, of the shape an
operator's has: an 8-bit 4:2:2 canvas (nv16), cameras, raw v210 and alpha clip sources, keyed scenes,
alpha key rows and a clean feed, the graphics pack with its flattened combo as a key, a program
preview and a multiviewer AUX bus, the source thumbnail bank and WebRTC renditions
(smoke_live_scenes.py checks the pictures on a show of its own).

With no take since the start (the scene on Program is the show's initial scene), on the scene on
Program, the scene on Preview and a scene on neither, in that order: a key added, flatten on, flatten
off, the key removed. Each edit:

 - is applied live: mixer.scene_edit_status says applied, nothing was taken (Program and Preview
   keep their scenes) and no compositor missed a deadline or dropped an output;
 - on Program, is drawn by Program: the program selector's recompose of the scene landed (it lands
   on the first program frame the slot drew with the edit's revision);
 - off Program, does not touch Program (no recompose).

Then a cut to the edited Preview scene lands, and no node failed. The DSK page combo of a Setup show
is a browser page combo; here the pack's combo is the flattened key, since the smoke starts no browser.

    python3 tests/cuda/smoke_live_scenes_setup.py MEDIA_DIR

Prepares the media under MEDIA_DIR (cached: a second run reuses it), builds the show on private
ports and never touches a running show. Run from the repository root with the CUDA Python module
importable.
"""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from _harness import wait_for   # noqa: E402
from smoke_flatten import Probe, build, control, node_errors   # noqa: E402
from smoke_live_scenes import APP, counters, scene_edit   # noqa: E402
from demos.mixer import gpu_spec, prepare_demo, setup_runtime   # noqa: E402
from demos.mixer.instance_profiles import geforce_profile   # noqa: E402
from pyplumber.mixer.thumbnail import encode_options, reserve_buses   # noqa: E402

SETTINGS = {**setup_runtime.DEFAULT_SETTINGS, "orientation": "landscape", "fps": 25, "bit_depth": 8, "chroma": "422",
            "source_count": 6, "scene_count": 16, "layout": "balanced",
            "keyed_scenes": {"share": "many", "keys": 2, "placement": "mixed", "sources": "all"},
            # SDR cameras, raw v210 4:2:2 and alpha clips (SOURCE_TYPES)
            "weights": [3, 0, 0, 1, 0, 0, 0, 0, 0, 2],
            "dsk_keys": [{"source": "alpha:0", "place": "lower_third", "on": False},
                         {"source": "alpha:1", "place": "bug_right", "on": False}],
            "clean_feed": True, "source_thumbnails": True, "graphics_pack": "on"}
# The instance's own AUX buses (Setup keeps them across an Apply), on private ports as every output.
OWN_AUX = [{"id": "mv", "label": "Program preview", "layout": {"preset": "pgm_pvw_grid"},
            "layouts": [{"preset": "pgm_pvw_grid"}, {"preset": "source_pages"}], "scenes": [None] * 8, "full_rate": True,
            "renditions": [{"id": "monitor", "port": 15168, "codec": "h264_nvenc", "preset": "p1", "bitrate_kbps": 4000,
                            "profile": "high", "color": "sdr", "width": 1920, "height": 1080, "fps": 25}]},
           {"id": "mv2", "label": "Multiviewer", "layout": {"preset": "source_pages"}, "layouts": [{"preset": "source_pages"}],
            "scenes": [], "full_rate": True,
            "renditions": [{"id": "monitor", "port": 15172, "codec": "h264_nvenc", "preset": "p1", "bitrate_kbps": 4000,
                            "profile": "high", "color": "sdr", "width": 1920, "height": 1080, "fps": 25}]}]
KEY = "live_key"


def setup_show(media: Path) -> dict:
    """The show Setup builds for SETTINGS on this GPU, with its own AUX buses and thumbnail bank."""
    recipe = setup_runtime.recipe_for(geforce_profile(gpu_spec.probe()), SETTINGS)
    show, _, _ = prepare_demo.plan(recipe, media)
    recipe["aux_buses"] = reserve_buses({**show, "aux_buses": OWN_AUX}, 0, encode_options(recipe["source_thumbnails"]))
    doc = json.loads(prepare_demo.prepare(recipe, media).read_text())
    for i, rendition in enumerate(doc["renditions"]):
        rendition["port"] = 15160 + 2 * i
    for i, bus in enumerate(b for b in doc["aux_buses"] if b["id"] not in ("mv", "mv2")):
        bus["renditions"][0]["port"] = 15180 + 4 * i
    return doc


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("media_dir", type=Path)
    media = parser.parse_args().media_dir.resolve()
    doc = setup_show(media)
    assert doc["canvas"]["working_format"] == "nv16" and any(r.get("feed") == "clean" for r in doc["renditions"])
    assert {"mv", "mv2", "thumbnails1"} <= {b["id"] for b in doc["aux_buses"]}
    assert any(s.get("flatten") for s in doc["scenes"]) and any(k["source"] == "gfx_package" for k in doc["dsk"]["keys"])
    alpha = next(s["id"] for s in doc["sources"] if s.get("alpha") and s["id"].startswith("alpha"))
    for key in doc["dsk"]["keys"]:   # the probe's download takes the keyer's own frames only after a restart
        key["on"] = False
    app = build(doc, media)
    errors = node_errors(app)
    APP.append(app)
    try:
        app.start()
        probe = Probe(app)
        probe.frame(settle=2.0)
        selector = app.avp.node("mixer_out_sel")
        status = lambda: control("mixer.status mixer")
        pgm = status()["pgm_scene"]
        assert pgm == doc["initial_scene"], "a take ran before the edits"
        # Camera scenes (a fullscreen one, then a grid), which have no pad of the alpha clip in use.
        pvw, off_air = [s["id"] for s in doc["scenes"] if s["id"] != pgm and s["id"].startswith(("fullscreen_", "grid_"))][:2]
        control("mixer.preview " + json.dumps({"mixer": "mixer", "scene": pvw}))
        wait_for(lambda: selector.getObject("scenes")["pvw_slot_scene"] == pvw, "the preview slot", timeout=10)
        control("mixer.dsk " + json.dumps({"key": "pack_combo", "on": True, "fade_seconds": 0}))
        before = counters(app)

        for bus, scene in (("Program", pgm), ("Preview", pvw), ("off air", off_air)):
            for request in ({"add": {"source": alpha, "place": "top_right", "id": KEY}},
                            {"flatten": True}, {"flatten": False}, {"remove": KEY}):
                recompose = selector.getObject("scenes")["recompose"]
                last = scene_edit(probe, {"scene": scene, **request})["last"]
                assert last["state"] == "applied", last
                now = status()
                assert (now["pgm_scene"], selector.getObject("scenes")["pvw_slot_scene"]) == (pgm, pvw), \
                    f"{bus}: the edit took a scene: {now}"
                after = selector.getObject("scenes")["recompose"]
                if scene == pgm and "flatten" not in request:   # its layers changed: Program draws the new ones
                    assert after["id"] > recompose["id"] and (after["scene"], after["state"]) == (pgm, "applied"), after
                elif scene != pgm:
                    assert after["id"] == recompose["id"], f"{bus}: an edit off Program recomposed it: {after}"
            print(f"{bus} ({scene}): key added, flattened, unflattened, removed live", flush=True)

        assert counters(app) == before, f"missed deadlines / output drops {before} -> {counters(app)}"
        app.mixer.cut(pvw)
        wait_for(lambda: status()["pgm_scene"] == pvw, "the cut to the edited preview scene", timeout=5)
        assert not errors, errors
        print("PASS", flush=True)
    finally:
        app.stop()


if __name__ == "__main__":
    main()
