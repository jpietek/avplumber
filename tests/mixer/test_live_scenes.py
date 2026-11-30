"""Scene edits while the show runs (pyplumber/mixer/live_scenes.py), at the Python boundary: the
commands an edit sends and their order, what is refused and that a refusal sends nothing, the undo
of a failed edit, and that a restart builds what the live edit left."""
import copy
import importlib
import json
from types import SimpleNamespace

import pytest

from pyplumber.mixer import config as mixer_config
from pyplumber.mixer import scene_edits, scene_refs
from pyplumber.mixer.application import MixerOptions, build_application
from test_audio_routing import _api
from test_prewarm import NativeEngine

FULL_BOX = {"x": 0, "y": 0, "w": 1920, "h": 1080}
SOURCES = [
    {"id": "cam", "kind": "video", "path": "/media/cam.mp4", "width": 1920, "height": 1080},
    {"id": "cam2", "kind": "video", "path": "/media/cam2.mp4", "width": 1920, "height": 1080},
    {"id": "lt", "kind": "video", "path": "/media/lt.mov", "alpha": True, "color": "sdr", "width": 1016, "height": 172},
    {"id": "bug", "kind": "video", "path": "/media/bug.mov", "alpha": True, "color": "sdr", "width": 304, "height": 152},
]
GFX = {"id": "gfx", "flatten": True, "size": [1920, 1080], "items": [
    {"id": "lt", "source": "lt", "dst": {"x": 32, "y": 764, "w": 1016, "h": 172}}]}


def show(**canvas):
    return {"canvas": {"width": 1920, "height": 1080, "fps": 50, "flatten_spare": 2, **canvas}, "sources": SOURCES,
            "scenes": [{"id": "wide", "items": [{"id": "cam", "source": "cam", "dst": FULL_BOX}]},
                       {"id": "two", "items": [{"source": "cam2", "dst": FULL_BOX},
                                               {"id": "gfx", "source": "gfx"}]},
                       GFX,
                       {"id": "pip", "items": [{"source": "cam2", "dst": {"x": 0, "y": 0, "w": 960, "h": 540}}]},
                       {"id": "pack", "items": [{"id": "bug", "source": "bug", "dst": {"x": 1584, "y": 32, "w": 304, "h": 152}}]}],
            "initial_scene": "wide", "renditions": [{"id": "record", "target": "program.ts"}]}


class LiveEngine(NativeEngine):
    """The native engine as an edit meets it: the program selector's recompose, a compositor's
    staged composition (its revision once drawn), node creation and deletion, and mixer.scene
    refused for the scene a take brings to Program (`taking`)."""

    def __init__(self):
        super().__init__()
        self.handlers = {}
        self.pgm = "wide"
        self.recompose = {"id": 0, "state": "none", "scene": "", "revision": "", "error": ""}
        self.recompose_outcome = "applied"
        self.refuse_recompose = 0
        self.revisions = {}
        self.deleted = []
        self.taking = ""
        self.definitions = {}

    def registerControlCommand(self, name, handler, *_):
        self.handlers[name] = handler

    def call(self, name, request):
        return json.loads(self.handlers[name](json.dumps(request)))

    def addNode(self, node, early_create=False, start=False):
        super().addNode(node)
        if start:
            self.events.append("node.started " + node.parameters["name"])

    def executeCommandsFromString(self, commands):
        for line in commands.splitlines():
            parts = line.split(" ", 3)
            if parts[:2] == ["node.object.set", "mixer_out_sel"] and parts[2] == "recompose":
                if self.refuse_recompose:   # as the engine: logged, never raised
                    self.refuse_recompose -= 1
                elif self.pgm in json.loads(parts[3])["scenes"]:
                    self.recompose = {**self.recompose, "id": self.recompose["id"] + 1, "scene": self.pgm,
                                      "state": self.recompose_outcome}
            elif parts[0] == "mixer.scene" and parts[2] != self.taking:   # the taken one: logged, never raised
                self.definitions[parts[2]] = self.definitions.get(parts[2], 0) + 1
            elif parts[:1] == ["node.object.set"] and parts[2] == "composition":
                self.revisions[parts[1]] = json.loads(parts[3]).get("revision", "")
            elif line.startswith("node.delete "):
                self.deleted.append(line.split()[1])
        super().executeCommandsFromString(commands)

    def node(self, name):
        def get(key):
            if key == "scenes":
                return {"pgm_scene": self.pgm, "pvw_scene": "", "pvw_slot_scene": "", "recompose": dict(self.recompose),
                        "taking": self.taking, "definitions": dict(self.definitions)}
            if key == "status":
                return {"composition_revision": self.revisions.get(name, ""), "composition_pending": False}
            if key == "layer_fades":
                return []
            raise KeyError(key)
        return SimpleNamespace(getObject=get, isWorking=True)


@pytest.fixture
def live(native_boundary, monkeypatch):
    nodes, builder = native_boundary
    api = _api(nodes, builder)
    api.AVPlumber = LiveEngine
    from pyplumber.mixer import live_scenes
    monkeypatch.setattr(live_scenes, "POLL_SEC", 0)

    def build(doc=None, **canvas):
        app = build_application(mixer_config.parse(doc or show(**canvas)), MixerOptions(), api=api)
        return app.avp
    return build


def wait(avp):
    while (status := avp.call("mixer.scene_edit_status", {}))["busy"]:
        pass
    return status


def edit(avp, **request):
    before = len(avp.events)
    reply = avp.call("mixer.scene_edit", request)
    status = wait(avp)
    assert status["last"]["edit"] == reply["edit"]
    return status, avp.events[before:]


def scene_command(events, scene):
    return next((json.loads(e.split(" ", 3)[3]) for e in events if e.startswith(f"mixer.scene mixer {scene} ")), None)


def test_adding_a_key_redefines_the_scene_and_recomposes_it_on_program(live):
    avp = live()
    status, events = edit(avp, scene="wide", add={"source": "lt", "place": "lower_third", "on": False})
    assert status["last"]["state"] == "applied" and status["revision"] == 1
    table = scene_command(events, "wide")
    assert list(table["sources"]) == ["cam", "lt"] and table["sources"]["lt"]["off"] is True
    assert table["sources"]["lt"]["fade_key"] == "wide/key_lt"
    # Redefined first, then recomposed on the slots that hold it; nothing else is sent to them.
    order = [e.split(" ", 3)[:3] for e in events if e.startswith(("mixer.scene ", "node.object.set mixer_out_sel"))]
    assert order == [["node.object.set", "mixer_out_sel", "scene_definitions"], ["mixer.scene", "mixer", "wide"],
                     ["node.object.set", "mixer_out_sel", "recompose"]]
    assert json.loads(next(e for e in events if " recompose " in e).split(" ", 3)[3]) == {"scenes": ["wide"], "timeout_ms": 1500}
    # The key is a key of the scene now, for mixer.item and the Scene keys controls.
    keys = avp.call("mixer.scene_keys_status", {})
    assert keys["revision"] == 1 and [k["id"] for k in keys["scenes"]["wide"]] == ["key_lt"]
    assert avp.call("mixer.item", {"scene": "wide", "item": "key_lt", "on": True})["on"] is True
    settings = json.loads(avp.handlers["mixer.settings"](""))
    assert settings["scene_keys"]["wide"][0]["id"] == "key_lt" and settings["live_scenes"]["revision"] == 1


def test_a_browser_page_added_is_a_blended_scene_key_even_when_added_off(live, monkeypatch):
    from pyplumber.mixer import application
    monkeypatch.setattr(application, "open_windows", lambda url, windows: None)
    monkeypatch.setattr(application, "wait_for_sockets", lambda paths, timeout: None)
    page = {"id": "page", "kind": "browser", "color": "sdr", "url": "https://example.org/lt", "width": 1920, "height": 1080}
    avp = live(doc={**show(), "sources": [*SOURCES, page]})
    status, events = edit(avp, scene="wide", add={"source": "page", "place": "lower_third", "on": False})
    assert status["last"]["state"] == "applied"
    # Drawn for its alpha (a browser page is opaque by default: black where it is transparent).
    layer = scene_command(events, "wide")["sources"]["page"]
    assert layer["blend"] is True and layer["fade_key"] == "wide/key_page" and layer["off"] is True
    # A key of the scene: the Scene keys controls list it, so it can be switched on.
    keys = avp.call("mixer.scene_keys_status", {})["scenes"]["wide"]
    assert [(k["id"], k["source"], k["on"]) for k in keys] == [("key_page", "page", False)]
    assert avp.call("mixer.item", {"scene": "wide", "item": "key_page", "on": True})["on"] is True


def test_removing_the_key_resets_its_state_everywhere(live):
    avp = live()
    edit(avp, scene="wide", add={"source": "lt", "place": "full"})
    avp.call("mixer.item", {"scene": "wide", "item": "key_lt", "on": False})
    status, events = edit(avp, scene="wide", remove="key_lt")
    assert status["last"]["state"] == "applied"
    assert list(scene_command(events, "wide")["sources"]) == ["cam"]
    assert any(e.startswith("node.object.set mixer_comp_a layer_fades ") and '"reset": true' in e for e in events)
    with pytest.raises(mixer_config.ConfigError, match="has no item with id 'key_lt'"):
        avp.call("mixer.item", {"scene": "wide", "item": "key_lt", "on": True})


def test_flatten_on_starts_a_node_on_a_free_slot_before_the_tables_that_read_it(live):
    avp = live()
    edit(avp, scene="two", add={"source": "pack", "place": "top_left"})   # pack drawn inline in two
    status, events = edit(avp, scene="pack", flatten=True)
    assert status["last"]["state"] == "applied"
    started = [i for i, e in enumerate(events) if e == "node.started mixer_flat1"]
    defined = [i for i, e in enumerate(events) if e.startswith("mixer.scene mixer two ")]
    assert started and defined and started[0] < defined[0]
    assert "~flat1" in scene_command(events, "two")["sources"] and "bug" not in scene_command(events, "two")["sources"]
    node = avp.nodes["mixer_flat1"]
    assert node["flatten"] is True and node["consumers"]   # on demand from the start
    assert avp.call("mixer.scene_edit_status", {})["slots"] == {"total": 3, "free": 1}
    # Off again: the parent goes back to inline layers first; the node goes only once that landed.
    status, events = edit(avp, scene="pack", flatten=False)
    assert status["last"]["state"] == "applied"
    assert "bug" in scene_command(events, "two")["sources"]
    assert events.index("node.delete mixer_flat1") > max(i for i, e in enumerate(events) if " recompose " in e)
    assert avp.call("mixer.scene_edit_status", {})["slots"]["free"] == 2


def test_a_started_flatten_node_alone_gets_the_commanded_item_states(live):
    avp = live()
    edit(avp, scene="two", add={"source": "pack", "place": "top_left"})
    avp.call("mixer.item", {"scene": "pack", "item": "bug", "on": False, "fade_seconds": 1})
    avp.call("mixer.item", {"scene": "gfx", "item": "lt", "on": False, "fade_seconds": 1})
    status, events = edit(avp, scene="pack", flatten=True)
    assert status["last"]["state"] == "applied"
    # Cuts (seconds 0) go to the new node only: a fade running on a scene slot or AUX bus goes on.
    cuts = [e.split(" ", 3)[1] for e in events if " layer_fades " in e and '"seconds": 0' in e]
    assert sorted(cuts) == ["mixer_flat1", "mixer_flat1"]
    started = events.index("node.started mixer_flat1")
    assert all(events.index(e) > started for e in events if e.startswith("node.object.set mixer_flat1 layer_fades "))


def test_a_scene_added_flattened_takes_a_slot_and_one_added_inline_takes_its_layers(live):
    avp = live()
    status, events = edit(avp, scene="wide", add={"source": "gfx", "place": "full"})
    assert status["last"]["state"] == "applied"
    assert list(scene_command(events, "wide")["sources"]) == ["cam", "~flat0"]   # gfx is flattened at start (slot 0)
    status, events = edit(avp, scene="wide", add={"source": "pack", "place": "bottom_right"})
    assert list(scene_command(events, "wide")["sources"]) == ["cam", "~flat0", "bug"]


def test_adding_to_a_flattened_scene_updates_its_node_only(live):
    avp = live()
    status, events = edit(avp, scene="gfx", add={"source": "bug", "place": "top_right"})
    assert status["last"]["state"] == "applied"
    layers = json.loads(next(e for e in events if e.startswith("node.object.set mixer_flat0 composition ")).split(" ", 3)[3])
    assert [l["input"] for l in layers["layers"]] == [2, 3] and layers["revision"].startswith("edit")
    # Its parent draws it as one layer, as before: not redefined.
    assert scene_command(events, "two") is None


@pytest.mark.parametrize("request_,message", [
    ({"scene": "pip", "add": {"source": "pip"}}, "cannot contain itself"),
    ({"scene": "gfx", "add": {"source": "two", "place": "full"}}, "cannot contain itself: two -> gfx -> two"),
    ({"scene": "wide", "add": {"source": "cam2", "place": "full"}}, "has no alpha"),
    ({"scene": "wide", "add": {"source": "nothing", "place": "full"}}, "not a source or scene"),
    ({"scene": "two", "add": {"source": "pip", "place": "full"}}, "draw 'cam2' 2 times; the show was built with 1 pad"),
    ({"scene": "gfx", "flatten": False}, None),
    ({"scene": "gfx", "add": {"source": "pip", "place": "full"}}, "'cam2'.*flatten slot does not take"),
    ({"scene": "wide", "remove": "cam"}, "last item"),
])
def test_refused_edits_change_and_send_nothing(live, request_, message):
    avp = live(**({} if message else {}))
    if message is None:   # a key on the flattened scene keeps it on
        avp = live(doc={**show(), "dsk": {"keys": [{"id": "GFX", "source": "gfx"}]}})
        message = "stays flattened: downstream key GFX draws it"
    before = len(avp.events)
    with pytest.raises(mixer_config.ConfigError, match=message):
        avp.call("mixer.scene_edit", request_)
    assert avp.events[before:] == [] and avp.call("mixer.scene_edit_status", {})["last"] is None


def test_no_free_flatten_slot_is_a_refusal(live):
    avp = live(flatten_spare=0)
    edit(avp, scene="two", add={"source": "pack", "place": "top_left"})
    with pytest.raises(mixer_config.ConfigError, match="needs a flatten slot and all 1 are taken"):
        avp.call("mixer.scene_edit", {"scene": "pack", "flatten": True})
    # A scene nothing draws flattens without a slot: it is only its setting until something draws it.
    status, events = edit(avp, scene="pip", flatten=True)
    assert status["last"]["state"] == "applied" and not [e for e in events if e.startswith("mixer.scene ")]


def test_a_failed_recompose_undoes_the_edit(live):
    avp = live()
    avp.recompose_outcome = "failed"
    status, events = edit(avp, scene="wide", add={"source": "lt", "place": "full"})
    assert status["last"]["state"] == "failed" and "program kept the scene" in status["last"]["error"]
    tables = [json.loads(e.split(" ", 3)[3]) for e in events if e.startswith("mixer.scene mixer wide ")]
    assert [list(t["sources"]) for t in tables] == [["cam", "lt"], ["cam"]]   # the edit, then the undo
    assert "wide" not in avp.call("mixer.scene_keys_status", {})["scenes"] and status["revision"] == 0


def test_a_take_involving_the_scene_is_waited_out(live):
    avp = live()
    avp.refuse_recompose = 3
    status, _ = edit(avp, scene="wide", add={"source": "lt", "place": "full"})
    assert status["last"]["state"] == "applied"


def test_a_refused_recompose_fails_the_edit_at_once(live, monkeypatch):
    avp = live()
    # The module the application imported (an earlier test's may still be the package's attribute).
    monkeypatch.setattr(importlib.import_module("pyplumber.mixer.live_scenes"), "TAKE_RETRY_SEC", 0)
    avp.refuse_recompose = 1
    status, events = edit(avp, scene="wide", add={"source": "lt", "place": "full"})
    assert status["last"]["state"] == "failed" and "refused" in status["last"]["error"], status
    tables = [json.loads(e.split(" ", 3)[3]) for e in events if e.startswith("mixer.scene mixer wide ")]
    assert [list(t["sources"]) for t in tables] == [["cam", "lt"], ["cam"]]   # the edit, then the undo


@pytest.mark.parametrize("taking,scene,message", [
    ("pip", "pip", "scene 'pip' is being taken; edit it again when the take lands"),
    ("two", "pack", "scene 'two' is being taken and draws 'pack'; edit it again when the take lands"),
])
def test_an_edit_of_a_scene_being_taken_is_refused(live, taking, scene, message):
    avp = live()
    edit(avp, scene="two", add={"source": "pack", "place": "top_left"})   # pack drawn inline in two
    avp.taking = taking   # an AUTO to it runs: the take loaded it as it was
    before = len(avp.events)
    with pytest.raises(mixer_config.ConfigError, match=message):
        avp.call("mixer.scene_edit", {"scene": scene, "add": {"source": "lt", "place": "full"}})
    assert avp.events[before:] == [] and avp.call("mixer.scene_edit_status", {})["revision"] == 1
    avp.taking = "wide"   # a take of a scene the edit leaves alone
    assert edit(avp, scene=scene, add={"source": "lt", "place": "full"})[0]["last"]["state"] == "applied"


def test_a_take_beginning_before_the_definition_fails_the_edit_and_changes_nothing(live, monkeypatch):
    avp = live()
    live_scenes = importlib.import_module("pyplumber.mixer.live_scenes")
    run = live_scenes.LiveScenes._run

    def take_then_run(self, *args):   # an AUTO to the scene starts after the edit was checked
        avp.taking = "pip"
        run(self, *args)
    monkeypatch.setattr(live_scenes.LiveScenes, "_run", take_then_run)
    status, events = edit(avp, scene="pip", add={"source": "lt", "place": "full", "on": False})
    assert status["last"]["state"] == "failed" and "'pip' is being taken" in status["last"]["error"], status
    # The refused definition is not sent back, nor recomposed; nothing describes the key.
    assert [e.split(" ", 3)[:3] for e in events if e.startswith("mixer.scene ")] == [["mixer.scene", "mixer", "pip"]]
    assert not [e for e in events if " recompose " in e]
    assert "pip" not in avp.call("mixer.scene_keys_status", {})["scenes"] and status["revision"] == 0
    with pytest.raises(mixer_config.ConfigError, match="has no item with id 'key_lt'"):
        avp.call("mixer.item", {"scene": "pip", "item": "key_lt", "on": True})


def test_one_edit_at_a_time(live, monkeypatch):
    avp = live()
    from pyplumber.mixer import live_scenes
    hold = __import__("threading").Event()
    monkeypatch.setattr(live_scenes.LiveScenes, "_converge", lambda *_: hold.wait(5) and [])
    avp.call("mixer.scene_edit", {"scene": "wide", "add": {"source": "lt", "place": "full"}})
    with pytest.raises(mixer_config.ConfigError, match="another scene edit is being applied"):
        avp.call("mixer.scene_edit", {"scene": "pip", "flatten": True})
    hold.set()
    assert wait(avp)["last"]["state"] == "applied"


def test_a_restart_builds_what_the_live_edits_left(live):
    avp = live()
    doc = show()
    edits = {}
    for scene, op in (("two", {"add": {"source": "pack", "place": "top_left"}}), ("pack", {"flatten": True}),
                      ("wide", {"add": {"source": "lt", "place": "ticker", "on": False}}), ("gfx", {"add": {"source": "bug", "place": "top_right"}})):
        current = scene_edits.apply(copy.deepcopy(doc), edits)
        edits = scene_edits.apply_op(edits, scene, op, current)
        status, _ = edit(avp, scene=scene, **op)
        assert status["last"]["state"] == "applied", status
    restarted = mixer_config.parse(scene_edits.apply(copy.deepcopy(doc), edits))
    live_settings = json.loads(avp.handlers["mixer.settings"](""))
    assert live_settings["scene_keys"] == restarted.settings()["scene_keys"]
    assert live_settings["scene_info"] == restarted.settings()["scene_info"]
    assert {f.id for f in restarted.flattened if f.built} == {"gfx", "pack"}
    # The same pictures: the same layers, but for which slot's pad a flattened scene arrives on.
    two = next(s for s in restarted.scenes if s.id == "two")
    assert list(scene_refs.scene_layers(scene_refs.of(restarted), two)) == ["cam2", "~flat0", "~flat1"]
    assert [restarted.pad_of(s) for s in ("gfx", "pack")] == ["~flat0", "~flat1"]


def test_options_say_what_the_card_may_offer_and_why_not(live):
    avp = live(flatten_spare=0)
    options = avp.call("mixer.scene_edit_options", {"scene": "two"})
    by = {c["source"]: c for c in options["candidates"]}
    assert by["pip"]["ok"] is False and "'cam2' 2 times" in by["pip"]["why"]
    assert by["lt"]["ok"] and by["bug"]["ok"] and by["pack"]["ok"] and by["wide"]["ok"]
    assert "cam" not in by   # no alpha: not a key
    # two draws gfx, flattened: flattening two would nest one flattened scene in another.
    assert options["flatten"]["ok"] is False and "nest 1 deep at most" in options["flatten"]["why"]
    gfx = avp.call("mixer.scene_edit_options", {"scene": "gfx"})
    two = next(c for c in gfx["candidates"] if c["source"] == "two")
    assert two["ok"] is False and "cannot contain itself" in two["why"]
    # A camera cannot join a flattened scene live: its slot is fed sources with alpha only.
    pip = next(c for c in gfx["candidates"] if c["source"] == "pip")
    assert pip["ok"] is False and "cannot take 'cam2'" in pip["why"]
    assert gfx["flatten"]["ok"] is True and gfx["items"] == [{"id": "lt", "source": "lt", "on": True, "blend": True, "ok": False,
                                                              "why": "a scene draws at least one item"}]
    assert [i["ok"] for i in options["items"]] == [False, True]   # two: cam2 has no id; gfx may go
