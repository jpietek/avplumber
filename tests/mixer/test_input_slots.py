"""mixer.input (pyplumber/mixer/input_slots.py): a declared source stopped, started and swapped while
the show runs, as tests/mixer/source_churn.py does by hand; the commands it gives the engine."""
import json

import pytest

from pyplumber.mixer import config as mixer_config
import subprocess

from pyplumber.mixer.input_slots import InputSlots, raw_frame_bytes, register_input_commands

BOX = {"x": 0, "y": 0, "w": 200, "h": 100}
GFX = {"color": "sdr", "width": 200, "height": 100}


def show(media):
    return {
        "canvas": {"width": 1920, "height": 1080, "fps": 50},
        "sources": [
            {"id": "cam", "kind": "video", "path": f"{media}/cam.mp4", "width": 1920, "height": 1080, "has_audio": True},
            {"id": "lt", "kind": "video", "path": f"{media}/lt.mov", "alpha": True, **GFX},
            {"id": "kf", "kind": "video", "path": f"{media}/fill.mp4", "alpha": {"layout": "key_fill", "key": f"{media}/key.mp4"}, **GFX},
            {"id": "seq", "kind": "video", "path": f"{media}/seq_%04d.png", "alpha": True, **GFX},
            {"id": "logo", "kind": "video", "path": f"{media}/logo.png", "alpha": True, **GFX},
            {"id": "web", "kind": "browser", "url": "http://127.0.0.1/", "width": 1920, "height": 1080, "color": "sdr"},
            {"id": "ndi", "kind": "ndi", "name": "HOST (cam)", "width": 1920, "height": 1080, "color": "sdr"},
            {"id": "raw", "kind": "nv12", "path": f"{media}/raw.yuv", "width": 64, "height": 32, "color": "sdr"},
        ],
        # cam twice in one scene: two inputs of the scene slots; g flattened: a source of kind scene.
        "scenes": [{"id": "x", "items": [{"source": "cam", "dst": BOX}, {"source": "cam", "dst": BOX}]},
                   {"id": "g", "flatten": True, "items": [{"source": "lt", "dst": BOX}]},
                   {"id": "y", "items": [{"source": "g", "dst": BOX}]}],
    }


class Engine:
    """As the engine: commands are run one by one, and one that fails is logged, never raised."""
    def __init__(self):
        self.commands, self.handlers = [], {}

    def executeCommandsFromString(self, text):
        self.commands += text.splitlines()

    def registerControlCommand(self, name, handler, *_):
        self.handlers[name] = handler

    def call(self, name, request=None):
        return json.loads(self.handlers[name]("" if request is None else json.dumps(request)))


FORMATS = {}   # path -> what the probe tells of it


@pytest.fixture
def media(tmp_path):
    for name in ("cam.mp4", "cam2.mp4", "wide.mp4", "mute.mp4", "hlg.mp4", "lt.mov", "lt2.mov", "logo.png", "logo2.png",
                 "fill.mp4"):
        (tmp_path / name).write_bytes(b"x")
    frame = raw_frame_bytes("nv12", 64, 32)
    (tmp_path / "raw.yuv").write_bytes(bytes(frame * 2))
    (tmp_path / "raw2.yuv").write_bytes(bytes(frame * 3))
    (tmp_path / "short.yuv").write_bytes(bytes(frame - 1))
    hd = {"codec": "h264", "width": 1920, "height": 1080, "pix_fmt": "nv12", "color_transfer": "bt709", "audio": True}
    FORMATS.clear()
    FORMATS.update({f"{tmp_path}/cam.mp4": hd, f"{tmp_path}/cam2.mp4": hd,
                    f"{tmp_path}/wide.mp4": {**hd, "width": 3840, "height": 2160},
                    f"{tmp_path}/mute.mp4": {**hd, "audio": False},
                    f"{tmp_path}/hlg.mp4": {**hd, "color_transfer": "arib-std-b67"},
                    f"{tmp_path}/lt.mov": {"codec": "prores", "width": 200, "height": 100, "pix_fmt": "yuva444p12le"},
                    f"{tmp_path}/lt2.mov": {"codec": "prores", "width": 200, "height": 100, "pix_fmt": "yuva444p12le"},
                    f"{tmp_path}/logo.png": {"codec": "png", "width": 200, "height": 100, "pix_fmt": "rgba"},
                    f"{tmp_path}/logo2.png": {"codec": "png", "width": 200, "height": 100, "pix_fmt": "rgba"}})
    return tmp_path


def input_slots(media, *, aux=("aux_bank_comp",), flatten=("mixer_flat0",), probe=lambda path: FORMATS.get(path, {})):
    cfg = mixer_config.parse(show(media))
    engine = Engine()
    # As application.py builds them: one scene slot input per alias, cam's two first.
    inputs = [(0, 1), *((i,) for i in range(2, 2 + len(cfg.declared_sources) - 1))]
    slots = InputSlots(engine, cfg, program=["mixer_comp_a", "mixer_comp_b"], program_inputs=inputs, aux=aux,
                       flatten_nodes=lambda: flatten, probe=probe, drain_sec=0)
    register_input_commands(engine, slots)
    return engine, slots


def slots(media, **kwargs):
    return input_slots(media, **kwargs)[0]


def test_stop_stops_the_group_then_every_compositor_waiting_for_it_lets_go(media):
    engine = slots(media)
    row = engine.call("mixer.input", {"source": "cam", "op": "stop"})
    assert row["state"] == "stopped"
    assert engine.commands == ["group.stop input_0",
                               *(f"node.object.set mixer_comp_{s} release_input {i}" for s in "ab" for i in (0, 1)),
                               "node.object.set aux_bank_comp release_input 0",
                               "node.object.set mixer_flat0 release_input 0"]
    engine.commands.clear()
    assert engine.call("mixer.input", {"source": "cam", "op": "stop"})["state"] == "stopped"
    assert engine.commands == []   # nothing to stop
    assert engine.call("mixer.input", {"source": "cam", "op": "start"})["state"] == "on"
    assert engine.commands == ["group.start input_0"]


def test_a_key_and_fill_pair_stops_and_starts_as_its_group(media):
    engine = slots(media, aux=(), flatten=())
    engine.call("mixer.input", {"source": "kf", "op": "stop"})
    assert engine.commands == ["group.stop input_2",
                               "node.object.set mixer_comp_a release_input 3", "node.object.set mixer_comp_b release_input 3"]
    engine.commands.clear()
    engine.call("mixer.input", {"source": "kf", "op": "start"})
    assert engine.commands == ["group.start input_2"]


def test_the_sources_the_show_went_on_air_without_are_let_go_and_one_that_did_not_start_starts(media):
    engine, input_slots_ = input_slots(media)
    input_slots_.release_absent(["input_0", "input_6"], failed=["input_6"])
    assert engine.commands == [*(f"node.object.set mixer_comp_{s} release_input {i}" for s in "ab" for i in (0, 1)),
                               "node.object.set aux_bank_comp release_input 0",
                               "node.object.set mixer_flat0 release_input 0",
                               *(f"node.object.set mixer_comp_{s} release_input 7" for s in "ab"),
                               "node.object.set aux_bank_comp release_input 6",
                               "node.object.set mixer_flat0 release_input 6"]
    rows = {r["source"]: r["state"] for r in engine.call("mixer.input_status")}
    assert (rows["cam"], rows["ndi"]) == ("on", "stopped")   # cam is silent, but running
    engine.commands.clear()
    assert engine.call("mixer.input", {"source": "ndi", "op": "start"})["state"] == "on"
    assert engine.commands == ["group.start input_6"]


def test_swap_sets_the_url_and_restarts_the_group(media):
    engine = slots(media)
    row = engine.call("mixer.input", {"source": "cam", "op": "swap", "url": f"{media}/cam2.mp4"})
    assert engine.commands == [f'node.param.set input_0 url "{media}/cam2.mp4"', "group.restart input_0"]
    assert (row["url"], row["state"]) == (f"{media}/cam2.mp4", "on")
    # A stopped slot keeps the file for its next start.
    engine.call("mixer.input", {"source": "raw", "op": "stop"})
    engine.commands.clear()
    engine.call("mixer.input", {"source": "raw", "op": "swap", "url": f"{media}/raw2.yuv"})
    assert engine.commands == [f'node.param.set input_7 url "{media}/raw2.yuv"']
    assert {r["source"]: r for r in engine.call("mixer.input_status")}["raw"]["url"] == f"{media}/raw2.yuv"


def test_alpha_clips_and_stills_swap_within_their_format(media):
    engine = slots(media)
    engine.call("mixer.input", {"source": "lt", "op": "swap", "url": f"{media}/lt2.mov"})
    engine.call("mixer.input", {"source": "logo", "op": "swap", "url": f"{media}/logo2.png"})
    assert engine.commands == [f'node.param.set input_1 url "{media}/lt2.mov"', "group.restart input_1",
                               f'node.param.set input_4 url "{media}/logo2.png"', "group.restart input_4"]


@pytest.mark.parametrize("source,url,reason", [
    ("cam", "relative.mp4", "absolute path of an existing file"),
    ("cam", "/nonexistent/cam.mp4", "absolute path of an existing file"),
    ("cam", "rtmp://example.org/live", "absolute path of an existing file"),
    ("cam", "{media}/wide.mp4", "a swap keeps the format"),
    ("cam", "{media}/fill.mp4", "a swap keeps the format"),   # nothing tells its format
    ("cam", "{media}/hlg.mp4", "a swap keeps the format"),    # an HLG file into an SDR slot
    ("cam", "{media}/mute.mp4", "no audio stream; the slot plays its audio"),
    ("cam", "{media}/logo.png", "a clip slot takes a clip"),
    ("logo", "{media}/lt.mov", "a still slot takes a still"),
    ("lt", "{media}/cam.mp4", "a swap keeps the format"),
    ("raw", "{media}/short.yuv", "not whole 64x32 nv12 pictures"),
    ("kf", "{media}/cam.mp4", "key and fill pair is two files"),
    ("seq", "{media}/cam.mp4", "image sequence"),
    ("ndi", "{media}/cam.mp4", "live feed"),
])
def test_a_swap_is_refused_outside_its_slots_files_and_kinds(media, source, url, reason):
    engine = slots(media)
    with pytest.raises(mixer_config.ConfigError, match=reason):
        engine.call("mixer.input", {"source": source, "op": "swap", "url": url.format(media=media)})
    assert engine.commands == []
    assert {r["source"]: r for r in engine.call("mixer.input_status")}[source]["url"] != url.format(media=media)


def test_a_swap_whose_probe_times_out_is_refused(media):
    def probe(path):
        raise subprocess.TimeoutExpired("ffprobe", 30)
    engine = slots(media, probe=probe)
    with pytest.raises(mixer_config.ConfigError, match="ffprobe did not read the format within 30 s"):
        engine.call("mixer.input", {"source": "cam", "op": "swap", "url": f"{media}/cam2.mp4"})
    assert engine.commands == []


def test_probes_run_outside_the_lock_and_a_swap_meanwhile_refuses_the_other(media):
    engine, input_slots_ = input_slots(media)
    other = [{"source": "cam", "op": "swap", "url": f"{media}/cam2.mp4"}]
    def probe(path):
        assert not input_slots_.lock.locked()   # mixer.input_status and the other ops go on
        if other:   # another swap lands while this one probes
            engine.call("mixer.input", other.pop())
        return FORMATS.get(path, {})
    input_slots_.probe = probe
    with pytest.raises(mixer_config.ConfigError, match="swapped to .* meanwhile"):
        engine.call("mixer.input", {"source": "cam", "op": "swap", "url": f"{media}/cam2.mp4"})


@pytest.mark.parametrize("source,reason", [("web", "capture service"), ("g", "flattened scene")])
def test_pages_and_flattened_scenes_are_no_input_slots(media, source, reason):
    engine = slots(media)
    for op in ("stop", "start", "swap"):
        with pytest.raises(mixer_config.ConfigError, match=reason):
            engine.call("mixer.input", {"source": source, "op": op})
    assert engine.commands == []


def test_requests_are_checked_before_anything_runs(media):
    engine = slots(media)
    for request, reason in [({"source": "nope", "op": "stop"}, "unknown source"),
                            ({"source": "cam", "op": "pause"}, "op must be one of"),
                            ({"source": "cam", "op": "stop", "url": "/x"}, "unknown field"),
                            ({"source": "cam", "op": "stop", "keep_decoder": True}, "unknown field")]:
        with pytest.raises(mixer_config.ConfigError, match=reason):
            engine.call("mixer.input", request)
    assert engine.commands == []


def test_status_names_each_slots_state_location_and_operations(media):
    engine = slots(media)
    engine.call("mixer.input", {"source": "ndi", "op": "stop"})
    rows = {r["source"]: r for r in engine.call("mixer.input_status")}
    assert list(rows) == ["cam", "lt", "kf", "seq", "logo", "web", "ndi", "raw", "g"]
    assert rows["ndi"] == {"source": "ndi", "kind": "ndi", "alpha_label": "", "state": "stopped",
                           "url": "HOST (cam)", "ops": ["stop", "start"]}
    assert rows["cam"]["ops"] == ["stop", "start", "swap"] and rows["cam"]["url"] == f"{media}/cam.mp4"
    assert rows["kf"]["alpha_label"] == "k+f" and rows["kf"]["ops"] == ["stop", "start"]
    assert rows["web"]["ops"] == rows["g"]["ops"] == []
