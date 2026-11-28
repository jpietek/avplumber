"""NVIDIA host smoke: a scene item's on/off state belongs to the item, not to the node drawing it.

Scenes X and Y each have an item `lt` (different sources). With X on program, `mixer.item` fades
X/lt off. After takes that bring X back in the other scene slot, X/lt is still off; Y/lt was never
touched; and every compositor of the show (both slots and the AUX bus, whose cells draw the same
scenes) holds the same state for the key, through every composition change in between. The AUX
bus's picture shows it too: its X cell is without `lt` and with `bug`, its Y cell still has `lt`.

Naming items does not change a move: scenes M1 and M2 (items with ids) and N1 and N2 (the same
items without) give the same pictures, bit for bit, with the lever held at a quarter, half and
three quarters of a move between them.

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
BUG = (slice(40, 140), slice(40, 240))   # and their `bug`
SCENE_CELLS = ["X", "Y", "C"]            # the AUX bus's first scene cells; C is the camera alone


def in_cell(cell: dict, region) -> tuple:
    """*region* of the canvas where a scene cell of the AUX bus draws it, a few samples inside its
    edges (the cell is the canvas scaled down)."""
    sx, sy = cell["w"] / W, cell["h"] / H
    rows, columns = region
    return (slice(cell["y"] + round(rows.start * sy) + 3, cell["y"] + round(rows.stop * sy) - 3),
            slice(cell["x"] + round(columns.start * sx) + 3, cell["x"] + round(columns.stop * sx) - 3))


MOVE_POSITIONS = (0.25, 0.5, 0.75)


def move_scenes(prefix: str, camera: dict, *, ids: bool) -> list:
    """Two scenes a move between which glides `lt` (in both, placed differently), fades `bug` out
    and `ticker` in; their items named or not."""
    def items(*placed):
        return [camera, *({**({"id": source} if ids else {}), "source": source, **where} for source, where in placed)]
    return [{"id": prefix + "1", "items": items(("lt", {"position": [40, 500]}), ("bug", {"position": [40, 40]}))},
            {"id": prefix + "2", "items": items(("lt", {"position": [600, 300], "scale": 0.5}),
                                                ("ticker", {"dst": {"x": 0, "y": 640, "w": 1280, "h": 60}, "blend": True}))}]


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
                                             {"id": "bug", "source": "bug", "position": [40, 40]}]},
                       *move_scenes("M", camera, ids=True), *move_scenes("N", camera, ids=False)],
            "renditions": [{"id": "pgm", "target": "janus", "port": 15110}],
            "aux_buses": [{"id": "mv", "scenes": SCENE_CELLS + [None] * (8 - len(SCENE_CELLS)),
                           "renditions": [{"id": "monitor", "port": 15112}]}]}
        app = build(document, root, taps={"mixer_final_out": "probe", "aux_mv_out": "aux_probe"})
        errors = node_errors(app)
        try:
            app.start()
            probe, aux_probe = Probe(app), Probe(app, "aux_probe")
            assert app.aux_buses is not None
            bus, = app.aux_buses
            cells = dict(zip(SCENE_CELLS, (c for c in bus.cells() if c["role"] == "slot")))

            def in_aux(frame, scene, region):
                """How far *region* of *scene*'s cell is from the same region of the camera's cell."""
                return float(np.abs(frame[0][in_cell(cells[scene], region)] - frame[0][in_cell(cells["C"], region)]).mean())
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
            slot_before = control("mixer.status mixer")["pgm_slot"]
            aux = aux_probe.frame()
            assert in_aux(aux, "X", LT) > 1 and in_aux(aux, "Y", LT) > 1 and in_aux(aux, "X", BUG) > 1, \
                "the AUX bus's scene cells do not show the alpha items"
            reply = control("mixer.item " + json.dumps({"scene": "X", "item": "lt", "on": False, "fade_seconds": 0.3}))
            assert reply["nodes"] == len(compositors) and reply["on"] is False, reply
            # On the program; a slot that draws nothing has the command and no level yet.
            wait_for(lambda: lt_shown(probe.frame(0.1)) == 0, "X/lt to fade out")
            cut("Y")   # another slot draws Y; its `lt` is another key
            assert lt_shown(probe.frame()) > 1, "turning X/lt off turned Y/lt off"
            assert not any(state("Y/lt"))
            cut("C")   # takes X's slot
            cut("X")   # so X comes back in the slot Y had
            slot_after = control("mixer.status mixer")["pgm_slot"]
            assert slot_after != slot_before, f"X is in slot {slot_after} again: the reload was not tested"
            frame = probe.frame()
            assert lt_shown(frame) == 0, "X/lt came back on when X was loaded into the other slot"
            assert float(np.abs(frame[0][BUG] - camera_only[0][BUG]).mean()) > 1, "X's other item is gone"
            aux = aux_probe.frame()
            assert in_aux(aux, "X", LT) == 0, "the AUX cell showing X still draws X/lt"
            assert in_aux(aux, "X", BUG) > 1, "the AUX cell showing X lost X's other item"
            assert in_aux(aux, "Y", LT) > 1, "the AUX cell showing Y lost Y/lt"
            rows = state("X/lt")
            assert all(row is not None and row["target"] is False and row.get("level", 0) == 0 for row in rows), rows
            # Back on, cut: every compositor again.
            control("mixer.item " + json.dumps({"scene": "X", "item": "lt", "on": True, "fade_seconds": 0}))
            wait_for(lambda: lt_shown(probe.frame(0.1)) > 1, "X/lt back on")
            assert all(row is not None and row["target"] is True for row in state("X/lt"))
            wait_for(lambda: in_aux(aux_probe.frame(0.1), "X", LT) > 1, "X/lt back on in the AUX cell")

            def held_move(prefix):
                """The program with the lever held along a move from <prefix>1 to <prefix>2."""
                cut(prefix + "1")
                app.mixer.preview(prefix + "2")
                held = []
                for position in (*MOVE_POSITIONS, 0):   # back at its start the lever cancels the move
                    app.avp.executeCommandsFromString("mixer.lever " + json.dumps({"mixer": "mixer", "position": position, "move": True}))
                    held.append(probe.frame())
                idle()
                return [probe.frame(), *held[:-1]]

            named, plain = held_move("M"), held_move("N")
            assert all(np.array_equal(a, b) for a, b in zip(named[0], plain[0])), "M1 and N1 are not the same picture"
            for position, a, b, before in zip(MOVE_POSITIONS, named[1:], plain[1:], [named[0], *named[1:]]):
                assert not np.array_equal(a[0], before[0]), f"the move did not advance to {position}"
                for plane, name in enumerate(("luma", "chroma")):
                    assert np.array_equal(a[plane], b[plane]), \
                        f"{name} at {position} of a move differs between items with ids and without: " \
                        f"{int((a[plane] != b[plane]).sum())} samples, at most {int(np.abs(a[plane] - b[plane]).max())} codes"
            assert not errors, errors
            print(f"PASS: X/lt stayed off across takes (program slot {slot_before} -> {slot_after}) and in the AUX picture, "
                  f"Y/lt was untouched, {len(compositors)} compositors hold the same state, and a move held at "
                  f"{MOVE_POSITIONS} is bit-identical with item ids and without", flush=True)
        finally:
            app.stop()


if __name__ == "__main__":
    main()
