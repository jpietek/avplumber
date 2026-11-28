"""Downstream keys as slots over a pool of alpha sources (pyplumber/mixer/dsk.py, config.py): one
keyer input per pool source however many keys share it, a key of any alpha kind with every layer
option of a scene item, live source switches, geometry and labels, and the C++ slot state
(src/mixer/primitives/key_slots.hpp, tests/mixer/test_key_slots.cpp)."""
import json
import shutil
import subprocess
from pathlib import Path

import pytest

from pyplumber.mixer import config as mixer_config
from pyplumber.mixer.application import MixerOptions, build_application
from test_audio_routing import _api

ROOT = Path(__file__).resolve().parents[2]
CANVAS = {"width": 1920, "height": 1080, "fps": 50}
SOURCES = [
    {"id": "cam", "kind": "video", "path": "/media/cam.mp4", "width": 1920, "height": 1080},
    {"id": "page", "kind": "browser", "color": "sdr", "url": "https://example.org/lt", "width": 1920, "height": 1080},
    {"id": "ndi_gfx", "kind": "ndi", "name": "HOST (graphics)", "alpha": True, "color": "sdr", "width": 1920, "height": 1080},
    {"id": "prores", "kind": "video", "path": "/media/lower3rd.mov", "alpha": True, "color": "sdr", "width": 1920, "height": 1080},
    {"id": "logo", "kind": "video", "path": "/media/logo.png", "alpha": True, "color": "sdr", "width": 400, "height": 200},
    {"id": "bug", "kind": "video", "path": "/media/shapes.mov", "alpha": True, "color": "sdr", "width": 320, "height": 240},
]
# A combo built only from non-browser alpha inputs, each with its own transform.
COMBO = {"id": "graphics", "flatten": True, "items": [
    {"id": "lt", "source": "prores", "dst": {"x": 0, "y": 700, "w": 1920, "h": 380}, "crop": {"x": 0, "y": 700, "w": 1920, "h": 380}},
    {"id": "logo", "source": "logo", "position": [1600, 40], "scale": 0.5, "opacity": 0.8},
    {"id": "bug", "source": "bug", "dst": {"x": 40, "y": 40, "w": 160, "h": 120}, "rotation": 10, "flip_h": True}]}
FULL = {"id": "full", "items": [{"source": "cam", "dst": {"x": 0, "y": 0, "w": 1920, "h": 1080}}]}
KEYS = [
    {"id": "lower", "source": "page", "dst": {"x": 0, "y": 800, "w": 1920, "h": 280}, "crop": {"x": 0, "y": 800, "w": 1920, "h": 280}},
    {"id": "lower2", "source": "page", "dst": {"x": 0, "y": 0, "w": 960, "h": 540}, "label": "Page small"},   # shares the page
    {"id": "ndi", "source": "ndi_gfx", "on": True},
    {"id": "clip", "source": "prores", "dst": {"x": 100, "y": 100, "w": 960, "h": 540}, "fit": "contain", "filter": "area"},
    {"id": "still", "source": "logo", "position": [1500, 900], "opacity": 0.5},
    {"id": "bug", "source": "bug", "position": [20, 20], "scale": 0.5, "rotation": -5, "pad": 4},
    {"id": "combo", "source": "graphics"},
    {"id": "combo_small", "source": "graphics", "dst": {"x": 960, "y": 540, "w": 960, "h": 540}},   # shares the combo
]


def show(keys=KEYS, **dsk):
    return {"canvas": CANVAS, "sources": SOURCES, "scenes": [FULL, COMBO], "initial_scene": "full",
            "renditions": [{"id": "record", "target": "program.ts"}], "dsk": {"keys": keys, **dsk}}


def test_keys_of_every_alpha_kind_share_one_keyer_input_per_source():
    cfg = mixer_config.parse(show())
    assert [k.id for k in cfg.dsk_keys] == [k["id"] for k in KEYS]
    # The pool: every source with alpha, in source order, the flattened scene after the declared ones.
    assert cfg.dsk_sources == ("page", "ndi_gfx", "prores", "logo", "bug", "graphics")
    assert cfg.dsk_max_keys == 16
    lower, _, ndi, clip, still, bug, combo, small = cfg.dsk_keys
    # Every key is a layer of the shared model: crop, fit, filter, position and scale, rotation, pad, opacity.
    assert lower.item.crop == mixer_config.Rect(0, 800, 1920, 280) and lower.item.fit == "stretch" and lower.item.blend
    assert ndi.on and ndi.dst == mixer_config.Rect(0, 0, 1920, 1080)
    assert clip.item.fit == "contain" and clip.item.filter == "area"
    assert still.dst == mixer_config.Rect(1500, 900, 400, 200) and still.item.opacity == 0.5
    assert bug.item.rotation == -5 and bug.item.pad is not None and bug.item.pad.l == 4 and bug.dst.w == 160
    flat, = cfg.flattened
    assert combo.dst == mixer_config.Rect(*flat.origin, flat.width, flat.height)   # a combo sits where it was authored
    assert small.dst == mixer_config.Rect(960, 540, 960, 540)
    assert cfg.dsk_keys[1].label == "Page small"


@pytest.fixture
def built(native_boundary, tmp_path, monkeypatch):
    from pyplumber.mixer import dmabuf_inputs
    from test_graph import fake_browser_rest
    (tmp_path / "page.sock").touch()
    monkeypatch.setattr(dmabuf_inputs, "rest_request", fake_browser_rest)
    nodes, builder = native_boundary
    app = build_application(mixer_config.parse(show()), MixerOptions(dmabuf_socket_dir=str(tmp_path)), api=_api(nodes, builder))
    return app, app.avp.nodes


def test_the_keyer_has_one_input_per_pool_source_and_a_layer_per_key(built):
    app, nodes = built
    keyer = nodes["dsk_comp"]
    pool = ["page", "ndi_gfx", "prores", "logo", "bug", "graphics"]
    assert keyer["src"][1:-1] == [f"dsk_src_{p}" for p in range(len(pool))] and keyer["src"][-1] == "dsk_ftb"
    assert keyer["subscriptions"] == ["", *keyer["src"][1:-1], ""]
    # Slot -> input: the two page keys and the two combo keys draw one input each.
    assert keyer["key_sources"] == [1, 1, 2, 3, 4, 5, 6, 6]
    assert [layer.get("input") for layer in keyer["layers"][1:-1]] == keyer["key_sources"]
    assert keyer["ftb_input"] == len(pool) + 1 and keyer["ftb_layer"] == len(KEYS) + 1
    # The flattened scene renders into a small pool: the keyer queues two of its frames.
    assert keyer["key_queue"] == [6, 6, 6, 6, 6, 6, 2, 6]
    assert keyer["bounded_keys"] is True and keyer["max_viewports"] == 9
    assert keyer["max_layers"] == len(keyer["layers"]) + 16 * len(KEYS)
    # Each key's layer is the shared model's: crop, fit, filter, rotation all reach the keyer.
    lower, _, _, clip, still, bug = keyer["layers"][1:7]
    assert lower["crop"] == {"x": 0, "y": 800, "w": 1920, "h": 280} and lower["blend"] is True
    assert clip["fit"] == "contain" and clip["filter"] == "area"
    assert still["opacity"] == 0.5
    assert bug["rotation_deg"] == -5 and bug["dst_w"] == 152   # the 160-wide box less its 4-pixel pad
    # One subscription per pool source, never one per key.
    edges = [p for n in nodes.values() if n.get("type") == "one_to_many" for p in n.get("dst", []) if p.startswith("dsk_src_")]
    assert sorted(edges) == sorted(keyer["src"][1:-1])


@pytest.fixture
def keyer():
    """A DownstreamKeyer over the show, built against recording fakes."""
    from pyplumber.mixer.dsk import DownstreamKeyer

    class Avp:
        def __init__(self):
            self.commands, self.nodes, self.rows = [], [], []
            self.edges = type("Edges", (), {"planCapacity": lambda *_: None})()

        def executeCommandsFromString(self, text):
            self.commands.append(text)

        def addNode(self, node):
            self.nodes.append(node)

        def node(self, _name):
            rows = self.rows
            return type("Node", (), {"getObject": lambda _self, _key: rows})()

    class Mixer:
        name, fps_num, fps_den, keyframe_node = "mixer", 50, 1, ""

        def __init__(self):
            self.routes = []

        def add_aux_destination(self, source, edge):
            self.routes.append((source, edge))

        def flattened_on_demand(self, _source):
            return True

        def canvas_compositor(self, params, **_):
            return params

    cfg = mixer_config.parse(show())
    dsk = DownstreamKeyer(Avp(), None, Mixer(), cfg, group="out")
    dsk.build("program", clean=False)
    return dsk


def _sent(dsk, what):
    return [json.loads(c.split(" ", 3)[3]) for c in dsk.avp.commands if c.startswith(f"node.object.set dsk_comp {what} ")]


def test_a_key_switches_source_live_through_its_slot(keyer):
    assert keyer.mixer.routes == [(s, f"dsk_src_{p}") for p, s in enumerate(keyer.pool)]
    rows = keyer.set({"key": "ndi", "source": "prores"})
    assert _sent(keyer, "key_sources") == [{"slot": 3, "input": 3, "swap": "ready", "timeout_ms": 1000}]
    assert next(r for r in rows if r["id"] == "ndi")["source"] == "prores"
    keyer.set({"key": "lower", "source": "graphics", "swap": "cut", "timeout_ms": 0})
    assert _sent(keyer, "key_sources")[-1] == {"slot": 1, "input": 6, "swap": "cut", "timeout_ms": 0}
    # Sources of one size under a dst keep the key's row: nothing but the input is sent.
    assert "layer" not in _sent(keyer, "key_sources")[-1]
    # Switching to the source it already draws changes nothing on the wire.
    keyer.set({"key": "lower", "source": "graphics"})
    assert len(_sent(keyer, "key_sources")) == 2


def _row_rect(row):
    return row["dst_x"], row["dst_y"], row["dst_w"], row["dst_h"]


def test_a_source_switch_carries_the_layer_the_new_source_needs(keyer):
    """A row that depends on the source travels with the swap, so the keyer draws it from the frame
    the new source is drawn and never shows the old source in the new one's place."""
    # position/scale: the key takes the new source's size.
    keyer.set({"key": "still", "source": "bug"})
    swap, = _sent(keyer, "key_sources")
    assert {k: swap[k] for k in ("slot", "input", "swap", "timeout_ms")} == {"slot": 5, "input": 5, "swap": "ready", "timeout_ms": 1000}
    assert _row_rect(swap["layer"]) == (1500, 900, 320, 240) and swap["layer"]["opacity"] == 0.5
    assert swap["layer"] == keyer._layers()[5] and not _sent(keyer, "layers")
    # fit cover: the crop follows the new source's aspect (prores 16:9 and logo 2:1 into a 16:9 box).
    keyer.set({"key": "clip", "fit": "cover"})
    keyer.set({"key": "clip", "source": "logo"})
    swap = _sent(keyer, "key_sources")[-1]
    assert swap["layer"]["crop"] != _sent(keyer, "layers")[-1][4]["crop"] and swap["layer"] == keyer._layers()[4]


def test_a_flattened_source_is_placed_on_its_chroma_grid_by_the_switch():
    from pyplumber.mixer.dsk import DownstreamKeyer
    flat, = mixer_config.parse(show()).flattened
    odd = {"id": "odd", "source": "logo", "dst": {"x": 101, "y": 51, "w": flat.width, "h": flat.height}}
    cfg = mixer_config.parse(show(keys=[odd], sources=["graphics"]))
    sent = []
    avp = type("Avp", (), {"executeCommandsFromString": lambda _self, text: sent.append(text),
                           "node": lambda _self, _name: type("Node", (), {"getObject": lambda *_: []})()})()
    dsk = DownstreamKeyer(avp, None, type("Mixer", (), {"add_aux_destination": lambda *_: None})(), cfg, group="out")
    dsk.set({"key": "odd", "source": "graphics", "swap": "cut"})
    layer = json.loads(sent[-1].split(" ", 3)[3])["layer"]
    assert _row_rect(layer) == (100, 50, flat.width, flat.height)   # a 1:1 YUVA copy never sits at an odd place


@pytest.mark.parametrize("request_, message", [
    ({"key": "ndi", "source": "cam"}, "not one of the keyer's sources"),
    ({"key": "nope", "source": "page"}, "known key"),
    ({"key": "ndi", "source": "page", "swap": "dissolve"}, "swap must be"),
    ({"key": "ndi", "source": "page", "timeout_ms": 9000}, "timeout_ms"),
    ({"key": "ndi", "source": "page", "on": True}, "cannot be combined"),
    ({"key": "ndi", "label": 3}, "label must be a string"),
    ({"key": "ndi", "dst": {"x": 0, "y": 0, "w": 0, "h": 10}}, "positive w and h"),
])
def test_invalid_key_edits_are_refused_before_anything_is_sent(keyer, request_, message):
    with pytest.raises(mixer_config.ConfigError, match=message):
        keyer.set(request_)
    assert not _sent(keyer, "key_sources") and not _sent(keyer, "layers")


def test_a_switch_to_a_scene_that_is_not_built_names_why(keyer):
    with pytest.raises(mixer_config.ConfigError, match="scene 'full' is not flattened and used: turn its Flatten on"):
        keyer.set({"key": "ndi", "source": "full"})


def test_geometry_and_label_edits_resend_the_whole_layer_array(keyer):
    keyer.set({"key": "still", "dst": {"x": 10, "y": 20, "w": 200, "h": 100}, "fit": "contain", "label": "Logo"})
    layers, = _sent(keyer, "layers")
    assert len(layers) == len(KEYS) + 2
    assert {k: layers[5][k] for k in ("dst_x", "dst_y", "dst_w", "dst_h", "fit", "opacity")} == {
        "dst_x": 10, "dst_y": 20, "dst_w": 200, "dst_h": 100, "fit": "contain", "opacity": 0.5}
    # position replaces dst; null removes a crop.
    keyer.set({"key": "lower", "position": [0, 900], "crop": None})
    layer = _sent(keyer, "layers")[-1][1]
    assert (layer["dst_x"], layer["dst_y"], layer["dst_w"], layer["dst_h"]) == (0, 900, 1920, 1080) and "crop" not in layer
    rows = keyer.state()
    assert next(r for r in rows if r["id"] == "still")["label"] == "Logo"


def test_status_reports_the_slot_the_pending_source_and_the_error(keyer):
    keyer.avp.rows = [{"input": 3, "slot": 3, "on": True, "on_air": True, "phase": "on", "available": True,
                       "source_input": 2, "pending_input": 3, "error": None},
                      {"input": 9, "slot": 9, "on": False, "phase": "off", "available": True}]
    row = next(r for r in keyer.state() if r["id"] == "ndi")
    assert row["pending_source"] == "prores" and row["slot"] == 3 and "source_input" not in row
    # A live swap to prores that waits: the key still draws input 2 (ndi_gfx), and says so.
    assert keyer.inputs["ndi_gfx"] == 2 and keyer.inputs["prores"] == 3
    keyer.set({"key": "ndi", "source": "prores"})
    row = next(r for r in keyer.state() if r["id"] == "ndi")
    assert row["source"] == "ndi_gfx" and row["pending_source"] == "prores"
    keyer.avp.rows[0] = {**keyer.avp.rows[0], "source_input": 3, "pending_input": None}
    del keyer.avp.rows[0]["pending_input"]
    row = next(r for r in keyer.state() if r["id"] == "ndi")
    assert row["source"] == "prores" and "pending_source" not in row
    assert keyer.ftb_status() == {"on": False, "phase": "off", "available": True}


def test_four_configured_keys_keep_their_masks(keyer):
    """Mask bits are key layers: bit i + 1 per key in show order, the fade to black last."""
    keyer.set({"key": "lower", "on": True, "fade_seconds": 0})
    assert keyer.avp.commands[-1] == "node.object.set dsk_comp active_inputs " + json.dumps(1 | 1 << 1 | 1 << 3)
    keyer.set({"keys": ["clip", "still"], "prepare": True})
    assert _sent(keyer, "prepare_inputs")[-1] == {"inputs": 1 << 4 | 1 << 5}
    keyer.ftb({"on": True, "fade_seconds": 0})
    assert _sent(keyer, "key_changes")[-1]["inputs"] == 1 << 9


def test_settings_offer_the_pool_and_the_budget():
    settings = mixer_config.parse(show()).settings()
    assert [s["id"] for s in settings["dsk_sources"]] == ["page", "ndi_gfx", "prores", "logo", "bug", "graphics"]
    assert {s["id"]: s["kind"] for s in settings["dsk_sources"]}["graphics"] == "scene"
    assert settings["dsk_max_keys"] == 16
    assert set(settings["dsk_budget"]) == {"estimate_ms", "budget_ms", "gpu_factor", "over"}
    # Key-only sources by kind: every pool source no scene draws (the combo's members are drawn by it).
    assert settings["dsk_only_sources"] == {"browser": 1, "ndi": 1, "scene": 1}


def test_the_pool_may_be_named_and_a_key_source_joins_it():
    cfg = mixer_config.parse(show(keys=KEYS[:1], sources=["logo"]))
    assert cfg.dsk_sources == ("logo", "page")
    with pytest.raises(mixer_config.ConfigError, match="'cam' is not a source with alpha"):
        mixer_config.parse(show(sources=["cam"]))
    with pytest.raises(mixer_config.ConfigError, match="max_keys"):
        mixer_config.parse(show(max_keys=3))


def test_key_slots_engine_side(tmp_path):
    """tests/mixer/test_key_slots.cpp: no CUDA, no FFmpeg."""
    compiler = shutil.which("g++") or shutil.which("clang++")
    if not compiler:
        pytest.skip("needs a C++ compiler")
    binary = tmp_path / "test_key_slots"
    subprocess.run([compiler, "-std=c++17", "-Wall", "-Wextra", "-Werror", "-I", str(ROOT / "src"),
                    str(ROOT / "tests/mixer/test_key_slots.cpp"), "-o", str(binary)], check=True)
    subprocess.run([str(binary)], check=True, timeout=10)


def _setup_show(tmp_path, **changes):
    from demos.mixer.instance_profiles import INSTANCE_PROFILES, InstanceType
    import demos.mixer.prepare_demo as prepare_demo
    from demos.mixer.setup_runtime import DEFAULT_SETTINGS, recipe_for
    settings = {**DEFAULT_SETTINGS, "bit_depth": 8, "chroma": "420", "weights": [4, 0, 0, 0, 2, 0, 0, 0, 0, 2], **changes}
    show, _, _ = prepare_demo.plan(recipe_for(INSTANCE_PROFILES[InstanceType.TESLA_T4], settings), tmp_path)
    return mixer_config.parse(show)


def test_setup_keys_any_alpha_source_of_the_show_in_a_page_place(tmp_path):
    cfg = _setup_show(tmp_path, dsk=["ticker"], dsk_keys=[{"source": "alpha:0", "place": "bug_right", "on": True},
                                                          {"source": "browser:0", "place": "full", "on": False}])
    ticker, clip, page = cfg.dsk_keys
    assert ticker.source == "dsk_ticker"
    # The rows key sources the show has anyway: no source is added for them.
    assert clip.source == "alpha_000" and clip.on and clip.item.fit == "contain"
    assert page.source == "browser_000" and page.dst == mixer_config.Rect(0, 0, cfg.canvas_w, cfg.canvas_h) and not page.on
    assert [s.id for s in cfg.sources].count("alpha_000") == 1


def test_setup_combines_the_pages_into_one_graphics_combo(tmp_path):
    pages = ["lower_third", "ticker", "bug_left", "bug_right"]
    cfg = _setup_show(tmp_path, dsk=pages, dsk_keys=[{"source": "combo:pages", "place": "full", "on": True}], clean_feed=True)
    key, = cfg.dsk_keys
    flat, = cfg.flattened
    assert key.source == "graphics" == flat.id and key.on
    scene = next(s for s in cfg.scenes if s.id == "graphics")
    assert [item.id for item in scene.items] == pages and all(item.source == f"dsk_{item.id}" for item in scene.items)
    # A combo keyed whole costs what its pages cover.
    assert cfg.dsk_budget.keys[0].mpx < cfg.canvas_w * cfg.canvas_h / 1e6 / 2


def test_setup_combo_blends_its_pages(tmp_path):
    """A page is its graphic on a transparent window. The combo's flatten node must draw each page
    for its alpha, as the page's own key does: drawn opaque (a browser item's default), the window is
    a black box in the flattened scene and on air."""
    from pyplumber.mixer import flatten
    pages = ["lower_third", "ticker", "bug_left", "bug_right"]
    cfg = _setup_show(tmp_path, dsk=pages, dsk_keys=[{"source": "combo:pages", "place": "full", "on": True}])
    scene = next(s for s in cfg.scenes if s.id == "graphics")
    assert all(item.blend for item in scene.items)
    assert all(layer.get("blend") is True for layer in flatten.flat_layers(cfg, cfg.flattened[0]))


def test_setup_scenes_blend_a_page_that_lies_over_another_layer(tmp_path):
    """The show's pages (browser_alpha.html) are a panel on a transparent body. As a box of a pip or
    random scene such a page lies over other layers: drawn opaque (a browser item's default), its
    whole box is black around the panel, over the layers beneath."""
    cfg = _setup_show(tmp_path, layout="balanced")
    kinds = {s.id: s.kind for s in cfg.sources}
    over = [(scene.id, item) for scene in cfg.scenes for z, item in enumerate(scene.items)
            if z and kinds[item.source] == "browser" and scene.id.startswith(("pip_", "random_"))]
    assert over, "the show draws no page over another layer; the test checks nothing"
    assert not [scene for scene, item in over if not item.blend]


def test_setup_keys_the_combo_again_elsewhere_by_scene_ref(tmp_path):
    """scene:0 is the pages combo: a second key of it renders nothing more, it blends it once more."""
    pages = ["lower_third", "ticker"]
    cfg = _setup_show(tmp_path, dsk=pages, dsk_keys=[{"source": "combo:pages", "place": "full", "on": True},
                                                     {"source": "scene:0", "place": "bug_right", "on": False}])
    combo, again = cfg.dsk_keys
    flat, = cfg.flattened
    assert combo.source == again.source == flat.id and cfg.dsk_sources.count(flat.id) == 1
    assert again.item.fit == "contain" and not again.on and again.dst != combo.dst


@pytest.mark.parametrize("rows, message", [
    # Refused by the planner, with the Setup page's reason, before prepare looks for the sources.
    ([{"source": "alpha:9"}, {"source": "browser:99"}],
     "^A key uses Alpha clip 10, Browser 100, which this setup does not have: add the source or remove the key$"),
    ([{"source": "nope:0"}], "must be"),
    ([{"source": "alpha:0", "place": "middle"}], "must be"), ([{"source": "combo:pages"}], "with pages selected"),
    ([{"source": "alpha:0", "on": 1}], "must be"), ([{"source": "scene:0"}], "only one Setup makes is the pages combo")])
def test_setup_key_rows_are_validated(tmp_path, rows, message):
    with pytest.raises((ValueError, mixer_config.ConfigError), match=message):
        _setup_show(tmp_path, dsk_keys=rows)


def test_setup_names_a_scene_ref_past_the_show_s_flattened_scenes(tmp_path):
    with pytest.raises(ValueError, match=r"'scene:1' is not one of the show's 1 flattened scenes \(scene:0 to scene:0\)"):
        _setup_show(tmp_path, dsk=["ticker"], dsk_keys=[{"source": "combo:pages"}, {"source": "scene:1"}])
