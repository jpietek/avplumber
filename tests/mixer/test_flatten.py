"""Flattened scenes at the Python boundary (pyplumber/mixer/flatten.py, config.py, graph.py):
flattening is a scene's own setting, a flattened scene is named by its scene id wherever a source
is expected, it has its own size, and the graph renders it in a compositor of its own that the
slots, the keyer and the AUX buses read like any source."""
import json

import pytest

from pyplumber.mixer import config as mixer_config
from pyplumber.mixer import flatten
from pyplumber.mixer.application import MixerOptions, build_application
from pyplumber.mixer.control import source_mask_param
from test_audio_routing import _api

CANVAS = {"width": 1920, "height": 1080, "fps": 50}
SOURCES = [
    {"id": "cam", "kind": "video", "path": "/media/cam.mp4", "width": 1920, "height": 1080},
    {"id": "lt", "kind": "video", "path": "/media/lt.mov", "alpha": True, "color": "sdr", "width": 1016, "height": 172},
    {"id": "ticker", "kind": "video", "path": "/media/ticker.mov", "alpha": True, "color": "sdr", "width": 1920, "height": 80},
    {"id": "bug", "kind": "video", "path": "/media/bug.mov", "alpha": True, "color": "sdr", "width": 304, "height": 152},
]
GRAPHICS = {"id": "graphics", "flatten": True, "label": "Graphics", "items": [
    {"id": "ticker", "source": "ticker", "dst": {"x": 0, "y": 968, "w": 1920, "h": 80}},
    {"id": "lt", "source": "lt", "dst": {"x": 32, "y": 764, "w": 1016, "h": 172}},
    {"id": "bug_l", "source": "bug", "position": [32, 32], "scale": 0.5, "rotation": 8},
    {"id": "bug_r", "source": "bug", "dst": {"x": 1584, "y": 32, "w": 304, "h": 152}, "opacity": 0.8, "flip_h": True}]}
FULL = {"id": "full", "items": [{"source": "cam", "dst": {"x": 0, "y": 0, "w": 1920, "h": 1080}}]}


def doc(*scenes, **extra):
    return {"canvas": CANVAS, "sources": SOURCES, "scenes": [FULL, *scenes], "initial_scene": "full",
            "renditions": [{"id": "record", "target": "program.ts"}], **extra}


def test_a_flattened_scene_used_by_a_key_is_a_source_under_its_own_id():
    cfg = mixer_config.parse(doc(GRAPHICS, dsk={"keys": [{"id": "GFX", "source": "graphics"}]}))
    flat, = cfg.flattened
    source = cfg.source("graphics")
    assert (source.kind, source.has_alpha, source.width, source.height) == ("scene", True, flat.width, flat.height)
    assert cfg.sources[-1] is source   # after the declared sources: their pads keep their order
    assert flat.members == ("ticker", "lt", "bug") and flat.built and flat.label == "Graphics"
    # Its own size: the items' bounds, even, not the canvas. The rotated bug widens them a little.
    assert flat.origin == (0, 20) and flat.width == 1920 and flat.height == 1048 - 20
    key, = cfg.dsk_keys
    # Keyed where it was authored, 1:1 (the keyer composes every key within its rectangles).
    assert (key.dst.x, key.dst.y, key.dst.w, key.dst.h) == (0, 20, flat.width, flat.height)


def test_naming_a_scene_as_a_key_source_turns_its_flattening_on():
    plain = {**GRAPHICS}
    del plain["flatten"]
    cfg = mixer_config.parse(doc(plain, dsk={"keys": [{"id": "GFX", "source": "graphics"}]}))
    assert [f.id for f in cfg.flattened] == ["graphics"] and cfg.scenes[1].flatten


def test_a_flattened_scene_nothing_uses_is_described_and_not_built():
    cfg = mixer_config.parse(doc(GRAPHICS))
    flat, = cfg.flattened
    assert not flat.built and all(s.kind != "scene" for s in cfg.sources)


def test_a_declared_size_is_the_canvas_of_the_flattened_scene():
    third = {"id": "third", "flatten": True, "size": [1280, 200], "items": [
        {"source": "lt", "dst": {"x": 0, "y": 14, "w": 1016, "h": 172}}]}
    over = {"id": "over", "items": [*FULL["items"], {"source": "third", "dst": {"x": 320, "y": 800, "w": 1280, "h": 200}}]}
    cfg = mixer_config.parse(doc(third, over))
    flat, = cfg.flattened
    assert (flat.width, flat.height, flat.origin) == (1280, 200, (0, 0))
    item = cfg.scenes[2].items[1]
    assert item.blend   # a flattened scene is drawn for its alpha unless the item says otherwise
    layer = mixer_config.scene_layers(cfg, cfg.scenes[2])[cfg.pad_of("third")]
    assert layer["blend"] is True and (layer["dst_w"], layer["dst_h"]) == (1280, 200)


def test_an_item_of_a_flattened_scene_without_a_box_sits_where_the_scene_was_authored():
    over = {"id": "over", "items": [*FULL["items"], {"source": "graphics"}]}
    cfg = mixer_config.parse(doc(GRAPHICS, over))
    flat, = cfg.flattened
    dst = cfg.scenes[2].items[1].dst
    assert flat.built and (dst.x, dst.y, dst.w, dst.h) == (*flat.origin, flat.width, flat.height)
    with pytest.raises(mixer_config.ConfigError, match="dst, or position, required"):
        mixer_config.parse(doc({"id": "bare", "items": [{"source": "cam"}]}))


def test_a_copy_of_a_flattened_scene_sits_on_the_chroma_grid():
    third = {"id": "third", "flatten": True, "size": [1280, 200], "items": [
        {"source": "lt", "dst": {"x": 0, "y": 14, "w": 1016, "h": 172}}]}
    def placed(dst, **canvas):
        over = {"id": "over", "items": [{"source": "third", "dst": dst}]}
        cfg = mixer_config.parse({**doc(third, over), "canvas": {**CANVAS, **canvas}})
        return cfg.scenes[2].items[0].dst
    assert (placed({"x": 321, "y": 801, "w": 1280, "h": 200}).x, placed({"x": 321, "y": 801, "w": 1280, "h": 200}).y) == (320, 800)
    # 4:2:2 keeps every row; a scaled placement is resampled anyway and stays where it was put.
    assert placed({"x": 321, "y": 801, "w": 1280, "h": 200}, working_format="nv16").y == 801
    assert placed({"x": 321, "y": 801, "w": 640, "h": 100}).x == 321


def test_layers_of_the_flatten_node_are_on_its_own_canvas_and_name_their_members():
    cfg = mixer_config.parse(doc(GRAPHICS, dsk={"keys": [{"id": "GFX", "source": "graphics"}]}))
    layers = flatten.flat_layers(cfg, cfg.flattened[0])
    # A flatten node has an input per declared source (its slot's): the bug twice is one input.
    assert [layer["input"] for layer in layers] == [2, 1, 3, 3]
    assert (layers[0]["dst_x"], layers[0]["dst_y"]) == (0, 968 - 20)
    assert [layer["fade_key"] for layer in layers] == ["graphics/ticker", "graphics/lt", "graphics/bug_l", "graphics/bug_r"]
    assert layers[3]["opacity"] == 0.8 and layers[3]["flip_h"] is True and layers[2]["rotation_deg"] == 8
    assert all(layer["blend"] for layer in layers)


@pytest.mark.parametrize("scenes,message", [
    ([{"id": "a", "flatten": True, "items": [{"source": "a", "dst": {"x": 0, "y": 0, "w": 2, "h": 2}}]}],
     "a scene cannot contain itself: a -> a"),
    ([{"id": "a", "flatten": True, "items": [{"source": "b", "dst": {"x": 0, "y": 0, "w": 2, "h": 2}}]},
      {"id": "b", "flatten": True, "items": [{"source": "c", "dst": {"x": 0, "y": 0, "w": 2, "h": 2}}]},
      {"id": "c", "flatten": True, "items": [{"source": "a", "dst": {"x": 0, "y": 0, "w": 2, "h": 2}}]}],
     "a scene cannot contain itself: a -> b -> c -> a"),
    ([{"id": "a", "flatten": True, "items": [{"source": "b", "dst": {"x": 0, "y": 0, "w": 2, "h": 2}}]},
      {"id": "b", "flatten": True, "items": [{"source": "lt", "dst": {"x": 0, "y": 0, "w": 2, "h": 2}}]}],
     "flattened scene 'b' is used inside flattened scene 'a'"),
    ([{"id": "cam", "flatten": True, "items": [{"source": "lt", "dst": {"x": 0, "y": 0, "w": 2, "h": 2}}]}],
     "a source is called that already"),
    ([{"id": "a", "flatten": "yes", "items": [{"source": "lt", "dst": {"x": 0, "y": 0, "w": 2, "h": 2}}]}],
     "flatten must be a boolean"),
    ([{"id": "a", "flatten": True, "size": [1281, 200], "items": [{"source": "lt", "dst": {"x": 0, "y": 0, "w": 2, "h": 2}}]}],
     "size must be \\[width, height\\], both even"),
    ([{"id": "a", "flatten": True, "items": [{"source": "lt", "dst": {"x": 0, "y": 0, "w": 2, "h": 2}, "debug": True}]}],
     "an item with debug"),
    ([{"id": "a", "flatten": True, "pin": "always", "items": [{"source": "lt", "dst": {"x": 0, "y": 0, "w": 2, "h": 2}}]}],
     "pin must be one of"),
])
def test_scenes_that_cannot_be_flattened_are_refused(scenes, message):
    with pytest.raises(mixer_config.ConfigError, match=message):
        mixer_config.parse(doc(*scenes))


def test_check_nesting_levels_and_depth():
    uses = {"pgm": ["gfx", "inner"], "gfx": ["inner"], "inner": []}
    assert flatten.check_nesting(uses, {"gfx", "inner"}, max_depth=2) == {"gfx": 1, "inner": 2}
    with pytest.raises(mixer_config.ConfigError, match="nest 1 deep"):
        flatten.check_nesting(uses, {"gfx", "inner"})


def test_the_flattened_scene_draws_a_lead_ahead_and_the_buffer_must_hold_a_frame():
    # Half a frame, which leaves the members a frame or more of the default buffer.
    assert [round(flatten.lead_ms(fps), 2) for fps in (25, 30, 50, 60)] == [20.0, 16.67, 10.0, 8.33]
    # A shorter canvas.latency_ms gives what leaves one frame of buffer, down to a quarter frame.
    assert [flatten.lead_ms(25, latency) for latency in (80, 55, 50, 45)] == [20.0, 15.0, 10.0, 10.0]
    cfg = mixer_config.parse(doc(GRAPHICS, dsk={"keys": [{"id": "GFX", "source": "graphics"}]}))
    assert cfg.flattened[0].latency_ms == pytest.approx(mixer_config.default_latency_ms(50) - 10.0)
    short = mixer_config.parse({**doc(GRAPHICS), "canvas": {**CANVAS, "latency_ms": 25}})
    assert short.flattened[0].latency_ms == pytest.approx(20.0)   # as with the quarter-frame lead
    with pytest.raises(mixer_config.ConfigError, match="raise\\s+canvas.latency_ms"):
        mixer_config.parse({**doc(GRAPHICS), "canvas": {**CANVAS, "latency_ms": 22}})


def test_a_show_without_flattened_scenes_is_parsed_as_before():
    cfg = mixer_config.parse(doc())
    assert cfg.flattened == () and [s.id for s in cfg.sources] == [s["id"] for s in SOURCES]
    assert not cfg.scenes[0].flatten


def _built(native_boundary, document):
    nodes, builder = native_boundary
    app = build_application(mixer_config.parse(document), MixerOptions(), api=_api(nodes, builder))
    return app, app.avp.nodes


def test_graph_renders_the_flattened_scene_in_its_own_compositor(native_boundary):
    over = {"id": "over", "items": [*FULL["items"], {"source": "graphics", "dst": {"x": 0, "y": 20, "w": 1920, "h": 1028}}]}
    app, nodes = _built(native_boundary, doc(GRAPHICS, over, dsk={"keys": [{"id": "GFX", "source": "graphics"}]}))
    cfg = mixer_config.parse(doc(GRAPHICS, over, dsk={"keys": [{"id": "GFX", "source": "graphics"}]}))
    # The scene is flattened at start: it draws on flatten slot 0, whose node has an input per declared
    # source; every source with alpha and the scene's members feed it, the camera does not.
    assert cfg.flatten_slots == (mixer_config.FlattenSlot("graphics", ("lt", "ticker", "bug"), 1),)
    flat = nodes["mixer_flat0"]
    inputs = [f"mixer_flat0_in_{i}" for i in range(4)]
    assert flat["flatten"] is True and flat["src"] == inputs and flat["subscriptions"] == inputs
    assert (flat["width"], flat["height"]) == (1920, 1028) and flat["dst"] == "mixer_flat0_out"
    assert flat["latency_ms"] == pytest.approx(cfg.flattened[0].latency_ms) and flat["pool_frames"] == flatten.POOL_FRAMES
    assert "mixer" not in flat and "aux_mode" not in flat and flat["group"] == "mixer_flat0"
    assert [layer["input"] for layer in flat["layers"]] == [2, 1, 3, 3]
    assert flat["active_inputs"] == source_mask_param(0b1110)   # its members' inputs
    # Each fed source's fan-out feeds the flatten node through a subscription, beside the slots.
    for i, source in enumerate(("cam", "lt", "ticker", "bug")):
        fan_out = nodes[f"mixer_otm_{source}"]
        assert (inputs[i] in fan_out["dst"]) == (source != "cam")
    for source in ("lt", "ticker", "bug"):
        edge = inputs[[s["id"] for s in SOURCES].index(source)]
        assert nodes[f"mixer_otm_{source}"]["subscribed_outputs"][edge] == edge
    # The flattened scene's own fan-out: the two slots and the keyer, straight from the flatten
    # node: no colour stage, which would hand on frames without their alpha planes.
    fan_out = nodes["mixer_otm_~flat0"]
    assert fan_out["src"] == "mixer_flat0_out" and fan_out["group"] == "mixer_flat0"
    keyer = nodes["dsk_comp"]
    pool_edge = keyer["src"][keyer["key_sources"][0]]   # the keyer's input for the key's source
    assert fan_out["dst"][:2] == ["mixer_~flat0_a", "mixer_~flat0_b"] and pool_edge in fan_out["dst"]
    assert not any(n.get("src") == "mixer_flat0_out" and n["name"] != "mixer_otm_~flat0" for n in nodes.values())
    # A pad on both slots, after the declared sources, and a mixer.source like any other.
    assert nodes["mixer_comp_a"]["src"][-1] == "mixer_~flat0_a"
    # (pad 5: the scene shows the bug twice, so that source has two pads, as on any take of the scene)
    assert any(e.startswith("mixer.source mixer ~flat0 mixer_otm_~flat0 5") for e in app.avp.events)
    # The keyer draws it where it was authored and has room for its content rectangles.
    assert keyer["layers"][1] == {"input": keyer["key_sources"][0], "dst_x": 0, "dst_y": 20, "dst_w": 1920, "dst_h": 1028,
                                  "z": 1, "blend": True, "fit": "stretch"}
    assert keyer["bounded_keys"] is True and keyer["max_layers"] == len(keyer["layers"]) + 16
    # Its frames come from a small pool: the keyer queues two of them, not six.
    assert keyer["key_queue"][keyer["key_sources"][0]] == 2
    # The scene that shows it draws one blended layer.
    scene = next(json.loads(e.split(" ", 3)[3]) for e in app.avp.events if e.startswith("mixer.scene mixer over "))
    assert scene["sources"]["~flat0"]["blend"] is True


def test_spare_flatten_slots_are_pads_without_a_node(native_boundary):
    """canvas.flatten_spare builds free flatten slots: a pad on every compositor and a fan-out each, fed
    by the sources with alpha only (one subscription, off until a scene is flattened into it), and no
    node until a scene is flattened while the show runs."""
    show = doc(FULL, dsk={"keys": [{"id": "LT", "source": "lt"}]})
    show["scenes"] = show["scenes"][:1]
    show["canvas"] = {**CANVAS, "flatten_spare": 2}
    cfg = mixer_config.parse(show)
    assert cfg.flatten_slots == (mixer_config.FlattenSlot("", ("lt", "ticker", "bug")),) * 2
    assert cfg.pad_names() == ["cam", "lt", "ticker", "bug", "~flat0", "~flat1"]
    assert cfg.settings()["inputs"][-2:] == [["", "scene"], ["", "scene"]]
    _, nodes = _built(native_boundary, show)
    assert not any(name.startswith("mixer_flat") and nodes[name].get("flatten") for name in nodes)
    assert "mixer_flat0_in_0" not in nodes["mixer_otm_cam"]["dst"]
    assert {"mixer_flat0_in_1", "mixer_flat1_in_1"} <= set(nodes["mixer_otm_lt"]["dst"])
    assert nodes["mixer_comp_a"]["src"][-2:] == ["mixer_~flat0_a", "mixer_~flat1_a"]
    # The keyer may draw a scene flattened into either slot later: both pads are in its pool, on demand.
    keyer = nodes["dsk_comp"]
    assert keyer["key_queue"][-3:-1] == [2, 2] and keyer["demand_inputs"][-2:] == [len(keyer["src"]) - 3, len(keyer["src"]) - 2]
    with pytest.raises(mixer_config.ConfigError, match="must not start with '~'"):
        mixer_config.parse({**show, "scenes": [{**FULL, "id": "~x"}], "initial_scene": "~x"})


def test_a_flattened_scene_only_keys_use_is_rendered_on_demand(native_boundary):
    key = {"keys": [{"id": "GFX", "source": "graphics"}]}
    _, nodes = _built(native_boundary, doc(GRAPHICS, dsk=key))
    flat, keyer = nodes["mixer_flat0"], nodes["dsk_comp"]
    # It watches whoever may take its frames: the keyer's subscription and the slots' demand, which
    # the orchestrator switches with the scene routes (a scene defined later may still draw it).
    pool_edge = keyer["src"][keyer["key_sources"][0]]
    assert flat["consumers"] == [pool_edge, "mixer_otm_~flat0_slots"]
    assert nodes["mixer_otm_~flat0"]["subscribed_outputs"][pool_edge] == pool_edge
    # The keyer takes its frames only while a key of it shows.
    assert keyer["demand_inputs"] == [keyer["key_sources"][0]]
    assert flat["pool_frames"] == flatten.POOL_FRAMES == 9


def test_a_flattened_scene_drawn_every_tick_names_no_consumers(native_boundary):
    key = {"keys": [{"id": "GFX", "source": "graphics"}]}
    # Pinned hot: the operator pays for a key that shows from the very next frame.
    _, pinned = _built(native_boundary, doc({**GRAPHICS, "pin": "hot"}, dsk=key))
    assert "consumers" not in pinned["mixer_flat0"]
    # An item of a scene of this show: the first program scene's routes are set when the fan-outs
    # are built, before the orchestrator says which slot draws what.
    over = {"id": "over", "items": [*FULL["items"], {"source": "graphics", "dst": {"x": 0, "y": 20, "w": 1920, "h": 1028}}]}
    _, used = _built(native_boundary, doc(GRAPHICS, over, dsk=key))
    assert "consumers" not in used["mixer_flat0"]
    # The keyer keeps the frames of a scene drawn every tick while no key shows: letting go would
    # save no draw, and a key cut on would wait a program frame for the next one.
    assert used["dsk_comp"]["demand_inputs"] == pinned["dsk_comp"]["demand_inputs"] == []


def test_flat_status_tells_how_a_built_scene_spends_its_ticks(native_boundary, monkeypatch):
    nodes, builder = native_boundary
    registered = {}
    api = _api(nodes, builder)
    monkeypatch.setattr(api.AVPlumber, "registerControlCommand",
                        lambda self, name, handler, *rest: registered.__setitem__(name, handler))
    app = build_application(mixer_config.parse(doc(GRAPHICS, dsk={"keys": [{"id": "GFX", "source": "graphics"}]})),
                            MixerOptions(), api=api)
    drawn = {"rects": "0,0,8,8", "pool_frames": 2, "pool_cap": 9, "pool_exhausted": 0, "rendered": 7, "reused": 40,
             "idle_ticks": 300, "idle": False, "on_demand": True}

    class Node:
        def getObject(self, key):
            return {"status": {"playout": {"frames": 347}, "flatten": drawn}, "layer_fades": []}[key]

    monkeypatch.setattr(app.avp, "node", lambda name: Node(), raising=False)
    row, = json.loads(registered["mixer.flat_status"](""))
    # `renders` are the ticks it drew, not the ticks it answered.
    assert (row["state"], row["renders"], row["reused"], row["idle_ticks"]) == ("rendering", 7, 40, 300)
    drawn.update(idle=True)
    assert json.loads(registered["mixer.flat_status"](""))[0]["state"] == "idle"
    drawn.update(on_demand=False, idle=False)
    assert json.loads(registered["mixer.flat_status"](""))[0]["state"] == "always"


def test_an_unused_flattened_scene_adds_nothing_to_the_graph(native_boundary):
    _, with_unused = _built(native_boundary, doc(GRAPHICS))
    assert not any("flat" in name for name in with_unused)
    assert with_unused["mixer_comp_a"]["src"] == [*(f"mixer_{s['id']}_a" for s in SOURCES), "mixer_bug#2_a"]


def test_commands_are_registered_and_flat_status_describes_unbuilt_scenes(native_boundary, monkeypatch):
    nodes, builder = native_boundary
    registered = {}
    api = _api(nodes, builder)
    monkeypatch.setattr(api.AVPlumber, "registerControlCommand",
                        lambda self, name, handler, *rest: registered.__setitem__(name, handler))
    build_application(mixer_config.parse(doc(GRAPHICS)), MixerOptions(), api=api)
    assert {"mixer.flat_status", "mixer.item", "mixer.flatten"} <= set(registered)
    row, = json.loads(registered["mixer.flat_status"](""))
    assert (row["id"], row["built"], row["state"], row["width"]) == ("graphics", False, "off", 1920)
    assert [item["id"] for item in row["items"]] == ["ticker", "lt", "bug_l", "bug_r"]
    assert json.loads(registered["mixer.flatten"]('{"scene": "graphics"}')) == {"scene": "graphics", "flatten": True}
    # Switched while the show runs, as a scene edit (live_scenes.py): nothing draws it, so it applies at once.
    reply = json.loads(registered["mixer.flatten"]('{"scene": "graphics", "flatten": false}'))
    assert reply["flatten"] is False and reply["state"] == "applying"
    while (status := json.loads(registered["mixer.scene_edit_status"]("")))["busy"]:
        pass
    assert status["last"]["state"] == "applied"
    assert json.loads(registered["mixer.flatten"]('{"scene": "graphics"}')) == {"scene": "graphics", "flatten": False}
