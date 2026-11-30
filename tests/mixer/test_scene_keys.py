"""Upstream keys: a scene item that blends a source with alpha, drawn by the slot compositors with its
scene, so it cuts, fades, wipes and moves with it.

The blend default and the error for blend without alpha (pyplumber/mixer/layer_model.py), the
show's keys in the settings (config.scene_keys), mixer.item by bus and mixer.scene_keys_status
(items.py), the web bridge's passthrough, and Setup's keyed scenes (demos/mixer)."""
from __future__ import annotations

import copy
import json
from types import SimpleNamespace

import pytest

from demos.mixer import demo_recipe, prepare_demo
from demos.mixer.setup_runtime import DEFAULT_SETTINGS, current_settings, recipe_for
from demos.mixer.instance_profiles import INSTANCE_PROFILES, InstanceType
from pyplumber.mixer import config
from pyplumber.mixer.items import ItemStates, register_item_commands
from test_webui import FakeBridge

FULL = {"x": 0, "y": 0, "w": 1920, "h": 1080}
SOURCES = [{"id": "cam", "kind": "video", "path": "/media/cam.mp4", "width": 1920, "height": 1080},
           {"id": "lt", "kind": "video", "path": "/media/lt.mov", "alpha": True, "width": 600, "height": 120},
           {"id": "page", "kind": "browser", "url": "http://page.test/", "width": 1920, "height": 1080, "color": "sdr"},
           {"id": "gfx", "kind": "ndi", "name": "HOST (GFX)", "alpha": True, "width": 1920, "height": 1080}]


def show(*scenes, sources=SOURCES, **extra):
    return config.parse({"canvas": {"width": 1920, "height": 1080, "fps": 50}, "sources": copy.deepcopy(sources),
                         "scenes": list(scenes) or [{"id": "a", "items": [{"source": "cam", "dst": FULL}]}],
                         "renditions": [{"id": "record", "target": "program.ts"}], **extra})


def layers(cfg, scene="a"):
    return config.scene_layers(cfg, next(s for s in cfg.scenes if s.id == scene))


# ---------- the blend default (D-BLEND) and blend without alpha (D-BLENDERR) ----------

def test_a_source_declared_with_alpha_or_a_page_blends_by_default():
    cfg = show({"id": "a", "items": [{"source": "cam", "dst": FULL}, {"source": "lt", "position": [40, 900]},
                                     {"source": "gfx", "dst": FULL}, {"source": "page", "dst": FULL}]})
    drawn = layers(cfg)
    assert [drawn[name].get("blend", False) for name in ("cam", "lt", "gfx", "page")] == [False, True, True, True]
    # An item may still draw a page or an alpha source opaque, its fill over black.
    cfg = show({"id": "a", "items": [{"source": "page", "dst": FULL, "blend": False}, {"source": "lt", "position": [0, 0], "blend": False}]})
    assert "blend" not in layers(cfg)["page"] and "blend" not in layers(cfg)["lt"]


@pytest.mark.parametrize("item", [{"source": "cam", "dst": FULL, "blend": True}])
def test_blend_on_a_source_without_alpha_is_an_error(item):
    with pytest.raises(config.ConfigError, match=r"scenes\[0\].items\[0\]: blend needs a source with alpha, and 'cam' has none"):
        show({"id": "a", "items": [item]})


def test_items_without_the_new_fields_keep_their_layer_json():
    """Shows written before upstream keys: the same layers, except an item of a source declared with
    alpha or of a page, which now blends (it was drawn as its colour over black before)."""
    cfg = show({"id": "a", "items": [{"source": "cam", "dst": FULL}, {"source": "page", "dst": FULL},
                                     {"source": "lt", "dst": {"x": 0, "y": 900, "w": 600, "h": 120}}]})
    drawn = layers(cfg)
    assert drawn["cam"] == {"dst_x": 0, "dst_y": 0, "dst_w": 1920, "dst_h": 1080, "z": 0, "fit": "contain"}
    assert drawn["page"] == {"dst_x": 0, "dst_y": 0, "dst_w": 1920, "dst_h": 1080, "z": 1, "blend": True, "fit": "contain"}
    assert drawn["lt"] == {"dst_x": 0, "dst_y": 900, "dst_w": 600, "dst_h": 120, "z": 2, "blend": True, "fit": "contain"}
    assert "scene_keys" in cfg.settings()   # the alpha clip is a key now
    assert "scene_keys" not in show({"id": "a", "items": [{"source": "cam", "dst": FULL}]}).settings()


# ---------- settings.scene_keys ----------

def test_settings_list_each_scenes_keys_in_draw_order():
    cfg = show({"id": "news", "items": [{"source": "cam", "dst": FULL}, {"id": "lt", "source": "lt", "position": [40, 900], "on": False},
                                        {"source": "page", "dst": FULL, "blend": True},
                                        {"id": "gfx", "source": "gfx", "dst": FULL, "opacity": 0.5}]},
               {"id": "plain", "items": [{"source": "cam", "dst": FULL}]})
    assert cfg.settings()["scene_keys"] == {"news": [
        {"id": "lt", "source": "lt", "alpha_label": "clip", "on": False, "opacity": 1.0, "z": 1},
        {"id": "", "source": "page", "alpha_label": "web", "on": True, "opacity": 1.0, "z": 2},
        {"id": "gfx", "source": "gfx", "alpha_label": "ndi", "on": True, "opacity": 0.5, "z": 3}]}


def test_a_flattened_scene_used_in_a_scene_is_a_key_of_it():
    cfg = show({"id": "graphics", "flatten": True, "items": [{"id": "lt", "source": "lt", "position": [40, 900]}]},
               {"id": "a", "items": [{"source": "cam", "dst": FULL}, {"id": "gfx", "source": "graphics"}]})
    assert cfg.settings()["scene_keys"]["a"] == [{"id": "gfx", "source": "graphics", "alpha_label": "scene", "on": True,
                                                  "opacity": 1.0, "z": 1}]
    assert layers(cfg)[cfg.pad_of("graphics")]["blend"] is True


# ---------- mixer.item by bus, mixer.scene_keys_status ----------

TWO = ({"id": "x", "items": [{"source": "cam", "dst": FULL}, {"id": "lt", "source": "lt", "position": [40, 900]}]},
       {"id": "y", "items": [{"source": "cam", "dst": FULL}, {"id": "lt", "source": "gfx", "dst": FULL, "on": False}]})


class Mixer:
    """What ItemStates reads of the engine: the selector's scenes, the compositors' layer_fades."""
    def __init__(self, pgm="x", pvw="y"):
        self.scenes = {"pgm_scene": pgm, "pvw_scene": pvw, "pvw_slot_scene": pvw}
        self.sent, self.commands = [], {}
        self.compositors = ["mixer_comp_a", "mixer_comp_b", "aux_mv"]

    def _n(self, local):
        return f"mixer_{local}"

    def executeCommandsFromString(self, text):
        _, node, key, payload = text.split(" ", 3)
        self.sent.append((node, json.loads(payload)))

    def node(self, name):
        if name == "mixer_out_sel":
            return SimpleNamespace(getObject=lambda key: dict(self.scenes) if key == "scenes" else None)
        return SimpleNamespace(getObject=lambda key: [{"key": "y/lt", "level": 0.5}])

    def registerControlCommand(self, name, callback, *flags):
        self.commands[name] = (callback, flags)


def items_of(cfg, **scenes):
    engine = Mixer(**scenes)
    return ItemStates(engine, engine, cfg), engine


def test_a_bus_names_the_scene_on_it_and_the_state_stays_with_that_scene():
    items, engine = items_of(show(*TWO))
    row = items.set({"bus": "pgm", "item": "lt", "on": False, "fade_seconds": 0.5})
    assert (row["scene"], row["key"], row["bus"], row["on"]) == ("x", "x/lt", "pgm", False)
    assert {payload["key"] for _, payload in engine.sent} == {"x/lt"} and len(engine.sent) == 3   # every compositor
    # A take: y on Program, x on Preview. The bus now names y; x keeps the state it was given.
    engine.scenes.update(pgm_scene="y", pvw_scene="x")
    assert items.set({"bus": "pvw", "item": "lt", "opacity": 0.5})["key"] == "x/lt"
    row = items.set({"bus": "pgm", "item": "lt", "on": True, "fade_seconds": 0})
    assert (row["scene"], row["on"]) == ("y", True)
    status = items.scene_keys_status()
    assert status["revision"] == 0
    assert status["scenes"]["x"] == [{"id": "lt", "source": "lt", "alpha_label": "clip", "on": False, "opacity": 0.5, "z": 1,
                                      "level": 0.0}]
    assert status["scenes"]["y"] == [{"id": "lt", "source": "gfx", "alpha_label": "ndi", "on": True, "opacity": 1.0, "z": 1,
                                      "level": 0.5}]   # the level the compositors report, mid fade


@pytest.mark.parametrize("request_, message", [
    ({"bus": "aux", "item": "lt", "on": True}, "bus is pgm or pvw"),
    ({"bus": "pgm", "scene": "x", "item": "lt", "on": True}, "bus is pgm or pvw, in place of scene"),
    ({"bus": "pvw", "item": "bug", "on": True}, "scene 'y' has no item with id 'bug'"),
])
def test_bus_requests_that_cannot_be_resolved_are_refused(request_, message):
    items, _ = items_of(show(*TWO))
    with pytest.raises(config.ConfigError, match=message):
        items.set(request_)


def test_a_bus_without_a_scene_is_refused():
    items, engine = items_of(show(*TWO), pvw="")
    with pytest.raises(config.ConfigError, match="no scene is on PVW"):
        items.set({"bus": "pvw", "item": "lt", "on": True})
    assert not engine.sent


def test_item_and_its_status_are_registered_together():
    engine = Mixer()
    items = register_item_commands(engine, engine, show(*TWO))
    item, item_flags = engine.commands["mixer.item"]
    status, status_flags = engine.commands["mixer.scene_keys_status"]
    assert status_flags == (True, True) and item_flags == (True,)   # the status is polled: quiet
    assert json.loads(item(json.dumps({"bus": "pvw", "item": "lt", "on": True, "fade_seconds": 0})))["key"] == "y/lt"
    assert json.loads(status(""))["scenes"]["y"][0]["on"] is True and items.state == {"y/lt": {"on": True}}


# ---------- the web bridge ----------

def test_the_bridge_passes_item_commands_on_and_polls_scene_keys_only_for_a_show_with_keys():
    settings = {"scene_keys": {"x": [{"id": "lt", "source": "lt", "alpha_label": "clip", "on": True, "opacity": 1.0, "z": 1}]}}
    status = {"revision": 0, "scenes": {"x": [{"id": "lt", "on": False, "level": 0.0}]}}
    bridge = FakeBridge({"mixer.scenes": '["x"]', "mixer.settings": json.dumps(settings), "mixer.status": "{}",
                         "mixer.scene_keys_status": json.dumps(status), "mixer.item": '{"key": "x/lt", "on": false}'})
    assert bridge.state()["scene_keys"] == status
    reply = bridge.take({"command": "item", "bus": "pgm", "item": "lt", "on": False})
    assert reply == {"key": "x/lt", "on": False}
    assert json.loads(bridge.sent[-1].split(" ", 1)[1]) == {"bus": "pgm", "item": "lt", "on": False}
    plain = FakeBridge({"mixer.scenes": '["x"]', "mixer.settings": "{}", "mixer.status": "{}"})
    assert "scene_keys" not in plain.state() and not any(line.startswith("mixer.scene_keys_status") for line in plain.sent)


# ---------- Setup: keyed scenes ----------

T4 = INSTANCE_PROFILES[InstanceType.TESLA_T4]
VIDEO = [{"id": f"cam_{i}", "kind": "video"} for i in range(3)]
PAGES = [{"id": f"browser_{i:03d}", "kind": "browser"} for i in range(2)]
CLIPS = [{"id": f"alpha_{i:03d}", "kind": "video", "alpha": "prores4444"} for i in range(2)]


def keyed_scenes(keyed, sources=VIDEO + PAGES + CLIPS, count=4):
    return demo_recipe.scenes(sources, 1920, 1080, count, {"alpha_overlay": 1}, 7, keyed=keyed)


def test_keyed_scenes_by_default_are_todays_overlays_with_a_named_key():
    first, second = keyed_scenes(None)[:2]
    assert first["items"] == [{"source": "cam_0", "dst": FULL, "fit": "contain"},
                              {"id": "key1", "source": "browser_000", "dst": FULL, "fit": "contain", "blend": True}]
    assert second["items"][1]["source"] == "browser_001"


def test_two_keys_in_the_corners_from_the_alpha_clips():
    scene = keyed_scenes({"keys": 2, "placement": "corners", "sources": "alpha"})[1]
    background, key1, key2 = scene["items"]
    assert [key1["id"], key1["source"], key1["dst"], key1["blend"]] == ["key1", "alpha_000", FULL, True]
    assert [key2["id"], key2["source"], key2["dst"]] == ["key2", "alpha_001", {"x": 1392, "y": 26, "w": 480, "h": 270}]
    assert all(v % 2 == 0 for v in key2["dst"].values())   # on the chroma grid of a 4:2:0 canvas
    # Mixed: full canvas and corners, scene after scene.
    mixed = keyed_scenes({"keys": 3, "placement": "mixed"})
    assert [it["dst"] == FULL for it in mixed[0]["items"][1:]] == [True, True, True]
    assert [it["dst"] == FULL for it in mixed[1]["items"][1:]] == [True, False, False]


def test_keyed_scenes_name_their_sources_by_kind_and_index():
    scenes = keyed_scenes({"keys": 2, "sources": ["alpha:1", "browser:0"]})
    assert [[it["source"] for it in s["items"][1:]] for s in scenes[:2]] == [["alpha_001", "browser_000"]] * 2
    with pytest.raises(ValueError, match=r"'alpha:2' is not one of the show's 2 alpha clips \(alpha:0 to alpha:1\)"):
        keyed_scenes({"sources": ["alpha:2"]})
    with pytest.raises(ValueError, match="alpha_overlay requires"):
        keyed_scenes({"sources": "alpha"}, sources=VIDEO + PAGES)


@pytest.mark.parametrize("keyed, message", [
    ({"share": "lots"}, "share is one of"), ({"keys": 4}, "keys must be 1 to 3"), ({"keys": True}, "keys must be 1 to 3"),
    ({"placement": "left"}, "placement one of"), ({"sources": "ndi"}, "sources is one of"), ({"sources": ["scene:0"]}, "sources is one of"),
    ({"sources": []}, "sources is one of"), ({"extra": 1}, "keyed_scenes must have")])
def test_keyed_scene_settings_are_validated(keyed, message):
    with pytest.raises(ValueError, match=message):
        demo_recipe.validate_keyed({**demo_recipe.DEFAULT_KEYED, **keyed})


def test_setup_settings_saved_before_keyed_scenes_get_the_default():
    saved = {k: v for k, v in DEFAULT_SETTINGS.items() if k != "keyed_scenes"}
    assert current_settings(T4, saved)["keyed_scenes"] == demo_recipe.DEFAULT_KEYED
    assert recipe_for(T4, saved)["layouts"] == recipe_for(T4, DEFAULT_SETTINGS)["layouts"]


def balanced(**keyed):
    """A 1080p SDR show of the default mix with two pages and two alpha clips."""
    return {**DEFAULT_SETTINGS, "bit_depth": 8, "chroma": "420", "source_count": 12, "weights": [8, 0, 0, 0, 2, 0, 0, 0, 0, 2],
            "keyed_scenes": {**demo_recipe.DEFAULT_KEYED, **keyed}}


def test_setup_turns_keyed_scenes_into_the_recipes_layout_and_scenes(tmp_path):
    assert recipe_for(T4, balanced())["layouts"]["alpha_overlay"] == 2
    assert recipe_for(T4, balanced(share="many"))["layouts"]["alpha_overlay"] == 6
    assert "alpha_overlay" not in recipe_for(T4, balanced(share="none"))["layouts"]
    recipe = recipe_for(T4, balanced(keys=2, placement="corners", sources="alpha"))
    assert recipe["keyed_scenes"] == {"keys": 2, "placement": "corners", "sources": "alpha"}
    show_doc, _, _ = prepare_demo.plan(recipe, tmp_path)
    keyed = [s for s in show_doc["scenes"] if s["id"].startswith("alpha_overlay_")]
    assert keyed and all([it.get("id") for it in s["items"]] == [None, "key1", "key2"] for s in keyed)
    cfg = config.parse(show_doc)
    assert all(len(cfg.settings()["scene_keys"][s["id"]]) == 2 for s in keyed)
    assert {k["alpha_label"] for s in keyed for k in cfg.settings()["scene_keys"][s["id"]]} == {"clip"}


def test_every_key_of_a_generated_show_can_be_switched(tmp_path):
    """An alpha clip in a grid cell or a PiP box blends by default, so the page lists it as a key of
    its scene: it has an id for mixer.item, or its switch would be locked for no reason the operator sees."""
    show_doc, _, _ = prepare_demo.plan(recipe_for(T4, {**balanced(), "scene_count": 40}), tmp_path)
    keys = config.parse(show_doc).settings()["scene_keys"]
    assert any(not s.startswith("alpha_overlay_") for s in keys)
    unnamed = {s: [k["source"] for k in ks if not k.get("id")] for s, ks in keys.items()}
    assert not any(unnamed.values()), unnamed


def test_setup_refuses_keyed_scenes_of_a_kind_the_show_has_none_of():
    with pytest.raises(ValueError, match="Keyed scenes draw alpha:0, which the show does not have"):
        recipe_for(T4, {**balanced(sources="alpha"), "weights": [8, 0, 0, 0, 4, 0, 0, 0, 0, 0]})
    with pytest.raises(ValueError, match="Keyed scenes draw browser:2, which"):
        recipe_for(T4, balanced(sources=["alpha:0", "browser:2"]))
