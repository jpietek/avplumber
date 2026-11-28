"""NVIDIA host smoke: scene edits applied live on a running show (mixer.scene_edit,
pyplumber/mixer/live_scenes.py), with alpha clips only (QuickTime Animation, no browser page:
tests/mixer/test_live_scenes.py checks that an added browser page blends and is a scene key).

Scenes: `pgm` (a camera, on Program), `pkg` (a graphics package: ticker, lower third, bug; drawn
inline), `direct_pkg` and `direct_lt` (the camera under the same items authored directly: the
pictures the edits must reach), `gfx` (a combo flattened at start and keyed by GFX), `spare` (a
camera scene edited on Preview). canvas.flatten_spare 2.

 - add a key (lower third, at its authored box) to `pgm` on Program: Program reaches `direct_lt`
   bit for bit, every frame meanwhile is the old picture or the new one, no take ran;
 - add `pkg` inline to `pgm`: Program reaches `direct_pkg` bit for bit;
 - flatten `pkg` on while Program draws it: a node starts on a free slot and Program keeps the
   picture within a flattened scene's rounding bounds; flatten it off: back to `direct_pkg` bit for
   bit, the slot free again and its node gone;
 - remove both: Program is the camera again, bit for bit;
 - edit `spare` on Preview, then cut: Program shows the edit;
 - add the bug to the keyed combo `gfx`: the keyed program gains it, nothing else moves;
 - an AUX cell of `pgm` follows each edit;
 - a cut fired right after a flatten-on edit lands as quickly as one without;
 - no compositor missed a deadline or dropped an output during the edits; no node error.

Generates its media in a temporary directory; private ports; never touches a running show. Run from
the repository root with the CUDA Python module importable.
"""
import json
from pathlib import Path
import sys
import tempfile
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from _harness import wait_for
from smoke_flatten import H, W, Probe, build, control, make_media, node_errors
from smoke_layer_fades import in_cell
from smoke_scene_reentry import compare

FPS = 50
CAMERA = {"source": "cam", "dst": {"x": 0, "y": 0, "w": W, "h": H}}
LT_BOX = {"x": 40, "y": 500, "w": 600, "h": 120}
PACKAGE = [
    {"id": "ticker", "source": "ticker", "dst": {"x": 0, "y": 640, "w": 1280, "h": 60}},
    {"id": "lt", "source": "lt", "dst": LT_BOX},
    {"id": "bug", "source": "bug", "dst": {"x": 1040, "y": 40, "w": 200, "h": 100}},
]
BUG = {"x": 1040, "y": 40, "w": 200, "h": 100}
AUX_CELLS = ["pgm", "direct_pkg"]
APP = []   # the application, for scene_edit's diagnostics


def show(sources) -> dict:
    return {"canvas": {"width": W, "height": H, "fps": FPS, "flatten_spare": 2}, "sources": sources, "initial_scene": "pgm",
            "scenes": [{"id": "pgm", "items": [CAMERA]},
                       {"id": "pkg", "items": PACKAGE},
                       {"id": "direct_pkg", "items": [CAMERA, *PACKAGE]},
                       {"id": "direct_lt", "items": [CAMERA, {"id": "key_lt", "source": "lt", "dst": LT_BOX, "blend": True}]},
                       {"id": "gfx", "flatten": True, "size": [W, H], "items": [PACKAGE[0], PACKAGE[1]]},
                       {"id": "spare", "items": [CAMERA]}],
            "dsk": {"fade_seconds": 0, "keys": [{"id": "GFX", "source": "gfx"}]},
            "renditions": [{"id": "pgm", "target": "janus", "port": 15130}],
            "aux_buses": [{"id": "mv", "scenes": AUX_CELLS + [None] * (8 - len(AUX_CELLS)),
                           "renditions": [{"id": "monitor", "port": 15132}]}]}


def same(a, b) -> bool:
    return all(np.array_equal(x, y) for x, y in zip(a, b))


def counters(app) -> dict:
    out = {}
    for name in ("mixer_comp_a", "mixer_comp_b", "aux_mv_comp"):
        status = app.avp.node(name).getObject("status")
        out[name] = (status.get("playout", {}).get("missed_deadlines", 0), status.get("output_drops", 0))
    return out


def scene_edit(probe, request: dict, *, old=None, new=None, timeout: float = 5.0):
    """Sends the edit, gathers Program meanwhile and waits for it to land; every frame gathered
    must be *old* or *new* (when given). Returns the status."""
    reply = control("mixer.scene_edit " + json.dumps(request))
    assert reply["state"] in ("applying", "applied"), reply
    seen = []
    deadline = time.monotonic() + timeout
    while True:
        seen += list(probe.frames(0.2))
        status = control("mixer.scene_edit_status")
        if not status["busy"]:
            break
        assert time.monotonic() < deadline, f"the edit did not land: {status}"
    assert status["last"]["edit"] == reply["edit"] and status["last"]["state"] == "applied", status
    if old is not None and new is not None:
        strays = [i for i, frame in enumerate(seen) if not same(frame, old) and not same(frame, new)]
        for i in strays[:4]:
            d_old, d_new = (np.abs(seen[i][0] - old[0]), np.abs(seen[i][0] - new[0]))
            rows = lambda d: [int(r) for r in np.nonzero(d.max(axis=1))[0][[0, -1]]] if d.any() else []
            print(f"stray {i}: vs old max {d_old.max()} rows {rows(d_old)}; vs new max {d_new.max()} rows {rows(d_new)} "
                  f"cols {[int(c) for c in np.nonzero(d_new.max(axis=0))[0][[0, -1]]] if d_new.any() else []}", flush=True)
        assert not strays, f"{len(strays)} of {len(seen)} frames were neither the old picture nor the new one"
    print(f"edit {request}: applied, {len(seen)} frames gathered meanwhile, warnings {status['last']['warnings']}", flush=True)
    if APP:
        print("  counters", counters(APP[0]), flush=True)
    return status


def main():
    with tempfile.TemporaryDirectory(prefix="avp-live-scenes-") as directory:
        root = Path(directory)
        app = build(show(make_media(root, FPS)), root, taps={"program_dirty": "probe", "aux_mv_out": "aux_probe"})
        errors = node_errors(app)
        APP.append(app)
        try:
            app.start()
            probe, aux_probe = Probe(app), Probe(app, "aux_probe")
            # The references, then back to the camera. (The combo draws only while its key shows.)
            camera = probe.frame(settle=2.0)
            app.mixer.cut("direct_lt")
            lt_ref = probe.frame()
            app.mixer.cut("direct_pkg")
            pkg_ref = probe.frame()
            app.mixer.cut("pgm")
            assert same(probe.frame(), camera)
            before = counters(app)

            # A key added to the scene on Program, then the inline package.
            scene_edit(probe, {"scene": "pgm", "add": {"source": "lt", "place": "custom", "box": LT_BOX, "id": "key_lt"}},
                       old=camera, new=lt_ref)
            assert same(probe.frame(), lt_ref), "the key on Program differs from the scene authored with it"
            assert control("mixer.status mixer")["pgm_scene"] == "pgm"
            keys = control("mixer.scene_keys_status")["scenes"]["pgm"]
            assert [k["id"] for k in keys] == ["key_lt"] and keys[0]["on"] is True, keys
            scene_edit(probe, {"scene": "pgm", "remove": "key_lt"}, old=lt_ref, new=camera)
            assert same(probe.frame(), camera)
            scene_edit(probe, {"scene": "pgm", "add": {"source": "pkg", "place": "full", "id": "pk"}}, old=camera, new=pkg_ref)
            assert same(probe.frame(), pkg_ref), "the inline package on Program differs from the scene authored with it"
            print("a key and an inline scene added on Program reach the authored pictures bit for bit", flush=True)

            # Flatten the package on and off while Program draws it.
            scene_edit(probe, {"scene": "pkg", "flatten": True})
            flat = probe.frame()
            compare("pkg flattened live vs inline", flat, pkg_ref, camera, max_code=3, over_one=0.01, mean=0.35)
            rows = {row["id"]: row for row in control("mixer.flat_status")}
            assert rows["pkg"]["built"] and rows["pkg"]["renders"] >= 0, rows
            assert control("mixer.scene_edit_status")["slots"]["free"] == 1
            scene_edit(probe, {"scene": "pkg", "flatten": False})
            assert same(probe.frame(), pkg_ref), "flatten off did not bring the inline picture back"
            assert control("mixer.scene_edit_status")["slots"]["free"] == 2
            assert "pkg" not in {row["id"] for row in control("mixer.flat_status")}   # not flattened: no row
            print("flatten on and off while on Program: within the flattened bounds, then bit for bit", flush=True)

            # The AUX cell of pgm follows.
            bus, = app.aux_buses
            cells = dict(zip(AUX_CELLS, (c for c in bus.cells() if c["role"] == "slot")))
            region = (slice(0, H), slice(0, W))
            wait_for(lambda: np.array_equal(aux_probe.frame(0.2)[0][in_cell(cells["pgm"], region)],
                                            aux_probe.frame(0.2)[0][in_cell(cells["direct_pkg"], region)]),
                     "the AUX cell of the edited scene", timeout=5)
            scene_edit(probe, {"scene": "pgm", "remove": "pk"}, old=pkg_ref, new=camera)
            assert same(probe.frame(), camera)
            print("the AUX cell follows; removing the package brings the camera back", flush=True)

            # An edit of the scene on Preview, then a cut to it.
            control("mixer.preview " + json.dumps({"mixer": "mixer", "scene": "spare"}))
            scene_edit(probe, {"scene": "spare", "add": {"source": "lt", "place": "custom", "box": LT_BOX, "id": "key_lt"}})
            assert same(probe.frame(), camera), "an edit of the preview scene changed Program"
            app.mixer.cut("spare")
            assert same(probe.frame(), lt_ref), "the edited preview scene was not taken as edited"
            app.mixer.cut("pgm")

            # A key into the keyed combo: the keyed program gains the bug, nothing else moves.
            control("mixer.dsk " + json.dumps({"key": "GFX", "on": True, "fade_seconds": 0}))
            keyed = probe.frame()
            scene_edit(probe, {"scene": "gfx", "add": {"source": "bug", "place": "custom", "box": BUG, "id": "bug"}})
            with_bug = probe.frame()
            bug_area = (slice(BUG["y"], BUG["y"] + BUG["h"]), slice(BUG["x"], BUG["x"] + BUG["w"]))
            assert not np.array_equal(with_bug[0][bug_area], keyed[0][bug_area]), "the bug is not in the keyed combo"
            outside = np.ones(with_bug[0].shape, bool)
            outside[bug_area] = False
            assert np.array_equal(with_bug[0][outside], keyed[0][outside]), "adding the bug moved something else"
            control("mixer.dsk " + json.dumps({"key": "GFX", "on": False, "fade_seconds": 0}))
            print("a key added to the keyed combo shows in the keyed program", flush=True)

            # A cut right after a flatten-on edit lands as quickly as a cut alone.
            def cut_ms(scene, expected):
                start = time.monotonic()
                app.mixer.cut(scene)
                wait_for(lambda: same(probe.frame(0.0), expected), f"the cut to {scene}", timeout=5)
                return (time.monotonic() - start) * 1000
            print("  counters before cuts", counters(app), flush=True)
            alone = cut_ms("direct_pkg", pkg_ref)
            cut_ms("pgm", camera)
            scene_edit(probe, {"scene": "spare", "remove": "key_lt"})   # pkg draws lt too: one pad for it
            scene_edit(probe, {"scene": "spare", "add": {"source": "pkg", "place": "full", "id": "pk"}})
            control("mixer.scene_edit " + json.dumps({"scene": "pkg", "flatten": True}))
            during = cut_ms("direct_pkg", pkg_ref)
            wait_for(lambda: not control("mixer.scene_edit_status")["busy"], "the flatten-on edit", timeout=5)
            print(f"cut alone {alone:.0f} ms, cut during a flatten-on edit {during:.0f} ms", flush=True)
            print("  counters after cuts", counters(app), flush=True)
            assert during < max(2 * alone, alone + 120), "a cut during a flatten start was slow"
            app.mixer.cut("pgm")

            after = counters(app)
            for name in before:
                assert after[name] == before[name], f"{name}: missed deadlines / output drops {before[name]} -> {after[name]}"
            assert not errors, errors
            print("PASS", flush=True)
        finally:
            app.stop()


if __name__ == "__main__":
    main()
