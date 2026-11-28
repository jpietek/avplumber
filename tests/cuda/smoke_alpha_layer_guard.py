"""NVIDIA host smoke: every mixer canvas draws an alpha layer, and a compositor whose canvas
cannot leaves it out.

A flattened scene's frame is an alpha layer in the mixer's canvas format (yuva_frame.hpp), and
the kernel blends one only onto a canvas of that format. An AUX bus shows a scene with the
flattened scene as an item over a packed RGB picture (scaled into its cell: the flatten entry
draws it), and beside it the scene without.

 - A show on each canvas format (nv12, nv16, p010le, p210le): every compositor has the show's
   format, the bus draws the layer and counts nothing, and no node fails.
 - Every compositor of a show has its format, so the negatives give the bus another one. On a
   semiplanar canvas of another depth (p010le under an nv12 show) the layer is not drawn and is
   counted (`yuva_unsupported`), no node fails, and the cell is, sample for sample, the cell
   without the layer: never an opaque box.
 - On a packed canvas (rgb0) the frame does not get as far as CudaRectDraw's guard: a compositor
   node refuses every YUV frame for a packed canvas where it takes it in, alpha layer or not, with
   "input hw sw_format mismatch". The show does not start, and that is what is checked.

Not covered: a frame tagged premultiplied that lost its alpha planes (the guard's other refusal).
No node of the mixer makes one; it takes a filter between the flatten node and its consumer.

Generates its media in a temporary directory; private ports; never touches a running show.
"""
from pathlib import Path
import sys
import tempfile

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from _harness import CHROMA_ROW_STEP, semiplanar_planes
from smoke_flatten import H, ITEMS, W, Probe, build, make_media, node_errors

FPS = 50
BUS = "guard"
SCENE_CELLS = ["over", "alone"]   # a picture under the flattened scene, and the picture alone


def cell_planes(frame, cell: dict, canvas_format: str) -> list:
    """The samples of both planes of *frame* (luma, interleaved chroma) inside an AUX cell."""
    sub, columns = CHROMA_ROW_STEP[canvas_format], slice(cell["x"], cell["x"] + cell["w"])
    return [frame[0][cell["y"]:cell["y"] + cell["h"], columns], frame[1][cell["y"] // sub:(cell["y"] + cell["h"]) // sub, columns]]


def check(show_format: str, canvas_format: str, outcome: str) -> None:
    """A show on *show_format* whose AUX bus composes on *canvas_format*. *outcome*: the bus's canvas
    "draws" the alpha layer, "skips" it, or its node "refuses" the frame."""
    from pyplumber.mixer import application
    from pyplumber.mixer.cli import load_avp_api
    with tempfile.TemporaryDirectory(prefix="avp-alpha-guard-") as directory:
        root = Path(directory)
        whole = {"dst": {"x": 0, "y": 0, "w": W, "h": H}}
        # Under the flattened scene a packed RGB picture, which every canvas takes: the flattened
        # scene's frame is then the only YUV frame the bus is given.
        under = {"source": "lt", **whole}
        document = {
            "canvas": {"width": W, "height": H, "fps": FPS, "working_format": show_format}, "sources": make_media(root, FPS),
            "initial_scene": "pgm",
            "scenes": [{"id": "pgm", "items": [{"source": "cam", **whole}]},
                       {"id": "graphics", "flatten": True, "size": [W, H], "items": ITEMS},
                       {"id": "over", "items": [under, {"source": "graphics", **whole, "blend": True}]},
                       {"id": "alone", "items": [under]}],
            "renditions": [{"id": "pgm", "target": "janus", "port": 15114}],
            "aux_buses": [{"id": BUS, "full_rate": True, "scenes": SCENE_CELLS + [None] * (8 - len(SCENE_CELLS)),
                           "renditions": [{"id": "monitor", "port": 15116}]}]}
        api = load_avp_api()
        compositor, force_fps, filter_video = api.MixerCompositor, api.ForceFPS, api.FilterVideo
        # The bus composes on a canvas of the format under test (the show's own, or another). Its
        # encoder (and, on a canvas other than nv12, the conversion before it) is told the show's
        # format and the show's start waits for its packets, so it encodes the program instead;
        # the bus's own edge is downloaded.
        retarget = {f"aux_{BUS}_out": "guard_encoded_instead", "mixer_final_out": "guard_program"}
        api.MixerCompositor = lambda params: compositor({**params, "sw_format": canvas_format} if params["name"] == f"aux_{BUS}_comp" else params)
        api.ForceFPS = lambda params: force_fps({**params, "src": retarget.get(params["src"], params["src"])})
        api.FilterVideo = lambda params: filter_video({**params, "src": retarget.get(params["src"], params["src"])})
        app = build(document, root, taps={}, api=api)
        app.avp.edges.planCapacity("guard_cpu", 2)
        app.avp.addNode(api.Split({"name": "guard_split", "src": "mixer_final_out", "dst": list(retarget.values()),
                                   "drop": ["guard_encoded_instead"], "group": application.OUTPUT_GROUP}))
        app.avp.addNode(filter_video({"name": "guard_download", "src": f"aux_{BUS}_out", "dst": "guard_cpu", "threads": 1,
                                         "hwaccel": application.HWACCEL, "graph": f"hwdownload,format={canvas_format}",
                                         "group": f"aux_{BUS}"}))
        errors = node_errors(app)
        try:
            try:
                app.start()
            except RuntimeError as error:
                assert outcome == "refuses" and f"aux_{BUS}_comp" in str(error) and "sw_format mismatch" in str(error), error
                print(f"PASS: {canvas_format} canvas in a {show_format} show: the bus's compositor refuses the flattened scene's frame where it takes "
                      f"it in ({error})", flush=True)
                return
            assert outcome != "refuses", f"{canvas_format}: the bus took a YUV frame for a packed canvas"
            assert app.aux_buses is not None
            bus, = app.aux_buses
            cells = dict(zip(SCENE_CELLS, (c for c in bus.cells() if c["role"] == "slot")))
            probe = Probe(app, "guard", semiplanar_planes(canvas_format))
            status = lambda: app.avp.node(bus.node_name).getObject("status")
            # The node publishes its counters every 60 frames, and composes a frame only when its
            # edge has room: the pictures are read all the while.
            pictures = sum(1 for _ in probe.frames(6))
            assert status()["playout"]["frames"] > 3 * 60, f"the bus composed too few frames ({pictures} read): {errors}"
            skipped, frames = status()["yuva_unsupported"], status()["playout"]["frames"]
            frame = probe.frame()
            over, alone = (cell_planes(frame, cells[scene], canvas_format) for scene in SCENE_CELLS)
            differing = sum(int((a != b).sum()) for a, b in zip(over, alone))
            assert all(plane.size and plane.shape == other.shape for plane, other in zip(over, alone)), "the cells are not compared"
            assert int(alone[0].max()) - int(alone[0].min()) > 50, "the picture under the layer is not in the bus's cells"
            if outcome == "draws":
                assert skipped == 0, f"{canvas_format}: {skipped} alpha layers left out on the show's own canvas format"
                assert differing > 1000, f"{canvas_format}: the flattened scene is not in the cell that shows it"
            else:
                assert skipped >= frames - 120 > 0, f"{canvas_format}: {skipped} alpha layers counted in {frames} frames"
                assert differing == 0, f"{canvas_format}: the layer left out changed {differing} samples of the canvas"
            assert not errors, errors
            print(f"PASS: {canvas_format} canvas in a {show_format} show: the alpha layer is {'drawn' if outcome == 'draws' else 'left out'}; "
                  f"yuva_unsupported {skipped} in {frames} frames, {differing} samples differ from the cell without it", flush=True)
        finally:
            app.stop()


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--canvas", nargs="+", choices=("nv12", "nv16", "p010le", "p210le"),
                        default=["nv12", "nv16", "p010le", "p210le"], help="the show formats that must draw the layer")
    for show_format in parser.parse_args().canvas:
        check(show_format, show_format, "draws")
    check("nv12", "p010le", "skips")
    check("nv12", "rgb0", "refuses")
