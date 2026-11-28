"""NVIDIA host smoke: a scene item's on/off state belongs to the item, not to the node drawing it.

Scenes X and Y each have an item `lt` (different sources). With X on program, `mixer.item` fades
X/lt off. After takes that bring X back in the other scene slot, X/lt is still off; Y/lt was never
touched; and every compositor of the show (both slots and the AUX bus, whose cells draw the same
scenes) holds the same state for the key, through every composition change in between.

Generates its media in a temporary directory; private ports; never touches a running show.
"""
import json
from pathlib import Path
import sys
import tempfile

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from _harness import wait_for
from smoke_flatten import H, W, Probe, build, control, idle, make_media, node_errors

FPS = 50
LT = (slice(500, 620), slice(40, 640))   # where both scenes' `lt` is drawn


def main():
    with tempfile.TemporaryDirectory(prefix="avp-layer-fades-") as directory:
        root = Path(directory)
        camera = {"source": "cam", "dst": {"x": 0, "y": 0, "w": W, "h": H}}
        document = {
            "canvas": {"width": W, "height": H, "fps": FPS}, "sources": make_media(root, FPS), "initial_scene": "C",
            "scenes": [{"id": "C", "items": [camera]},
                       {"id": "X", "items": [camera, {"id": "lt", "source": "lt", "position": [40, 500]},
                                             {"id": "bug", "source": "bug", "position": [40, 40]}]},
                       {"id": "Y", "items": [camera, {"id": "lt", "source": "ticker", "blend": True, "dst": {"x": 40, "y": 500, "w": 600, "h": 120}},
                                             {"id": "bug", "source": "bug", "position": [40, 40]}]}],
            "renditions": [{"id": "pgm", "target": "janus", "port": 15110}],
            "aux_buses": [{"id": "mv", "scenes": ["X", "Y", None, None, None, None, None, None],
                           "renditions": [{"id": "monitor", "port": 15112}]}]}
        app = build(document, root, tap="mixer_final_out")
        errors = node_errors(app)
        try:
            app.start()
            probe = Probe(app)
            bus, = app.aux_buses
            # Every compositor the builder made: the slots, the bus, and the wipe overlay, which
            # draws no scene and holds the map like the rest.
            compositors = list(app.mixer.compositors)
            assert {"mixer_comp_a", "mixer_comp_b", bus.node_name} <= set(compositors), compositors

            def cut(scene):
                app.mixer.cut(scene)
                idle()
                wait_for(lambda: control("mixer.status mixer")["pgm_scene"] == scene, scene)

            def state(key):
                """The key's row on every compositor."""
                return [next((row for row in app.avp.node(node).getObject("layer_fades") if row["key"] == key), None)
                        for node in compositors]

            def lt_shown(frame):
                return float(np.abs(frame[0][LT] - camera_only[0][LT]).mean())

            camera_only = probe.frame(1.0)
            cut("X")
            assert lt_shown(probe.frame()) > 1, "X's lower third is not in the picture"
            slot_before = control("mixer.status mixer").get("pgm_slot")
            reply = control("mixer.item " + json.dumps({"scene": "X", "item": "lt", "on": False, "fade_seconds": 0.3}))
            assert reply["nodes"] == len(compositors) and reply["on"] is False, reply
            # On the program; a slot that draws nothing has the command and no level yet.
            wait_for(lambda: lt_shown(probe.frame(0.1)) == 0, "X/lt to fade out")
            cut("Y")   # another slot draws Y; its `lt` is another key
            assert lt_shown(probe.frame()) > 1, "turning X/lt off turned Y/lt off"
            assert not any(state("Y/lt"))
            cut("C")   # takes X's slot
            cut("X")   # so X comes back in the slot Y had
            slot_after = control("mixer.status mixer").get("pgm_slot")
            frame = probe.frame()
            assert lt_shown(frame) == 0, "X/lt came back on when X was loaded into the other slot"
            bug = (slice(40, 140), slice(40, 240))
            assert float(np.abs(frame[0][bug] - camera_only[0][bug]).mean()) > 1, "X's other item is gone"
            rows = state("X/lt")
            assert all(row is not None and row["target"] is False and row.get("level", 0) == 0 for row in rows), rows
            # Back on, cut: every compositor again.
            control("mixer.item " + json.dumps({"scene": "X", "item": "lt", "on": True, "fade_seconds": 0}))
            wait_for(lambda: lt_shown(probe.frame(0.1)) > 1, "X/lt back on")
            assert all(row["target"] is True for row in state("X/lt"))
            assert not errors, errors
            print(f"PASS: X/lt stayed off across takes (program slot {slot_before} -> {slot_after}), Y/lt was untouched, "
                  f"and {len(compositors)} compositors hold the same state", flush=True)
        finally:
            app.stop()


if __name__ == "__main__":
    main()
