"""The alpha DSK demo (demos/mixer_alpha): the show it plans (more than four keys, a flattened combo
keyed and reused, an upstream key, scenes inside scenes inline and flattened, labels and
descriptions everywhere), the Setup path that builds it and edits its scenes, and, where FFmpeg
and NVENC are at hand, that every file it names exists and decodes with alpha.

ALPHA_DEMO_VPX_FFMPEG names an FFmpeg with libvpx to also write and check the WebM variants."""
import json
import os
from pathlib import Path
import shutil
import subprocess

import pytest

pytest.importorskip("PIL")

from demos.mixer import prepare_demo as base   # noqa: E402
from demos.mixer import setup_runtime as demo_setup   # noqa: E402
from demos.mixer_alpha import media, prepare_demo   # noqa: E402
from pyplumber.mixer import config as mixer_config   # noqa: E402
from pyplumber.mixer.gui.setup_runtime import SetupRuntime   # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
RECIPE = ROOT / "demos" / "mixer_alpha" / "demo.alpha-dsk.json"
NO_FFMPEG = "/nonexistent/ffmpeg"   # plans with the baseline formats (media.BASELINE)


def recipe(**changes):
    return {**json.loads(RECIPE.read_text()), **changes}


def planned(tmp_path, **changes):
    doc, jobs, _ = prepare_demo.plan(recipe(**changes), tmp_path, ffmpeg=NO_FFMPEG)
    return doc, jobs, mixer_config.parse(doc)


def scene(doc, scene_id):
    return next(s for s in doc["scenes"] if s["id"] == scene_id)


def test_the_show_keys_more_than_four_graphics_each_labelled_at_its_own_size(tmp_path):
    doc, _, cfg = planned(tmp_path)
    keys = doc["dsk"]["keys"]
    assert len(keys) > 4 and all(k.get("label") for k in keys)
    assert [k.id for k in cfg.dsk_keys if k.on] == ["package", "ticker"]
    # Graphics sit at their own size: a corner, not the whole frame. The stinger alone covers it,
    # from a half-size file, and the combo sits where it was authored.
    for key in keys:
        if key["id"] == "stinger":
            assert key["dst"] == {"x": 0, "y": 0, "w": 1920, "h": 1080} and key["fit"] == "cover"
        elif key["id"] != "package":
            assert "position" in key and "dst" not in key
    stinger = next(w for w in doc["wipes"] if w["id"] == "stinger")
    assert stinger["path"].endswith("stinger_prores4444.mov") and stinger["duration_seconds"] == 2
    sponsor = next(k for k in keys if k["id"] == "sponsor")
    assert sponsor["rotation"] == -6 and sponsor["scale"] == 0.75
    assert not cfg.dsk_budget.over


def test_the_graphics_package_is_one_flattened_combo_keyed_and_reused_as_a_scene_layer(tmp_path):
    doc, _, cfg = planned(tmp_path)
    package = scene(doc, "gfx_package")
    assert package["flatten"] and package["label"].startswith("Graphics package (combo")
    assert {i["id"] for i in package["items"]} == {"l3", "logo", "live", "clock"}
    assert next(k for k in doc["dsk"]["keys"] if k["id"] == "package")["source"] == "gfx_package"
    assert any(i["source"] == "gfx_package" for i in scene(doc, "cam_package")["items"])
    assert cfg.settings()["scene_info"]["gfx_package"]["keyed_by"] == ["package"]
    # One render for the key and the scene layer: a single flatten node.
    assert [f.id for f in cfg.flattened if f.built] == ["studio_wide_flat", "gfx_package"]


def test_upstream_keys_and_scenes_inside_scenes_inline_and_flattened(tmp_path):
    doc, _, cfg = planned(tmp_path)
    alpha = {s.id for s in cfg.sources if s.has_alpha}
    upstream = [i for i in scene(doc, "l3_upstream")["items"] if i["source"] in alpha]
    assert upstream and upstream[0]["id"] == "l3"
    info = cfg.settings()["scene_info"]
    assert info["pip_inline"]["uses"] == [{"scene": "studio_wide", "flattened": False}]
    assert info["pip_flat"]["uses"] == [{"scene": "studio_wide_flat", "flattened": True}]
    assert info["studio_wide"]["used_by"] == ["pip_inline", "two_box"]
    assert [i["source"] for i in scene(doc, "two_box")["items"]].count("studio_wide") == 2
    # The same items, one flattened: a use never changes a scene's flatten.
    assert scene(doc, "studio_wide")["items"] == scene(doc, "studio_wide_flat")["items"]
    assert not scene(doc, "studio_wide")["flatten"]


def test_every_scene_and_source_says_what_it_is(tmp_path):
    doc, _, cfg = planned(tmp_path)
    assert all(s.label and s.description for s in cfg.scenes)
    assert "scene re-entry, flattened" in scene(doc, "pip_flat")["label"]
    assert "studio_wide_flat" in scene(doc, "pip_flat")["description"]
    cards = [i for i in scene(doc, "formats")["items"] if i["source"].startswith("card_")]
    assert {i["source"] for i in cards} == {f"card_{f}" for f in media.GALLERY if f in media.BASELINE}
    assert "PNG sequence" in scene(doc, "formats")["description"]
    # The six cameras are the generic demo's NVDEC clips; every graphic is a file with alpha.
    assert [s.id for s in cfg.sources if s.kind == "video" and not s.has_alpha] == [f"sdr420_{i:03d}" for i in range(6)]


def test_formats_this_ffmpeg_cannot_write_are_left_out_never_mislabelled(tmp_path):
    _, _, info, skipped = media.plan(tmp_path, str, short=True, ffmpeg=NO_FFMPEG)
    assert {e["format"] for e in info.values()} <= media.BASELINE
    assert any(s.startswith("ProRes 4444 12-bit: ") for s in skipped)
    assert any(s.startswith("WebM VP9 alpha: ") for s in skipped)
    # The score and weather bugs fall back, and their labels follow the file.
    assert info["gfx_bug_score"]["label"] == "ProRes 4444 10-bit"
    assert info["gfx_bug_weather"]["label"] == "PNG sequence"


def test_a_portrait_canvas_is_refused(tmp_path):
    with pytest.raises(ValueError, match="landscape"):
        planned(tmp_path, canvas={"width": 1080, "height": 1920, "fps": 25, "working_format": "nv12", "color": "sdr"})


def test_scene_edits_flatten_add_and_remove_and_a_cycle_names_its_path(tmp_path):
    doc, _, cfg = planned(tmp_path, scene_edits={
        "studio_wide": {"flatten": True},
        "cam_full": {"nested": [{"id": "scene_gfx_package", "source": "gfx_package", "place": "pip_top_right"}]}})
    assert next(s for s in cfg.scenes if s.id == "studio_wide").flatten
    assert scene(doc, "cam_full")["items"][-1]["source"] == "gfx_package"
    with pytest.raises(mixer_config.ConfigError, match="cannot contain itself: studio_wide -> pip_inline -> studio_wide"):
        planned(tmp_path, scene_edits={"studio_wide": {"nested": [{"id": "x", "source": "pip_inline", "place": "full"}]}})


class _Runtime(SetupRuntime):
    def plan(self, recipe):
        return prepare_demo.plan(recipe, self.media_dir, ffmpeg=NO_FFMPEG)


def test_setup_stores_a_scene_edit_for_the_next_reload_and_refuses_a_cycle(tmp_path):
    (tmp_path / "recipe.json").write_text(json.dumps(recipe()))
    runtime = _Runtime(tmp_path / "media", tmp_path / "recipe.json", bridge=None, profile={})
    assert runtime.edit_scene("studio_wide", flatten=True) == {"flatten": True}
    assert runtime.edit_scene("cam_full", add={"source": "studio_wide", "place": "pip_bottom_left"}) == {
        "nested": [{"id": "scene_studio_wide", "source": "studio_wide", "place": "pip_bottom_left"}]}
    before = (tmp_path / "recipe.json").read_text()
    with pytest.raises(mixer_config.ConfigError, match="cannot contain itself"):
        runtime.edit_scene("studio_wide", add={"source": "pip_inline", "place": "full"})
    assert (tmp_path / "recipe.json").read_text() == before
    assert runtime.edit_scene("cam_full", remove="scene_studio_wide") == {}
    assert runtime.status()["scene_edits"] == {"studio_wide": {"flatten": True}, "cam_full": {}}


def test_setup_offers_the_demo_and_builds_it_from_the_preset():
    from demos.mixer.instance_profiles import INSTANCE_PROFILES
    profile = next(iter(INSTANCE_PROFILES.values()))
    built = demo_setup.recipe_for(profile, demo_setup.alpha_dsk_preset(profile))
    assert built["show"] == "alpha_dsk" and built["clean_feed"] and built["canvas"]["working_format"] == "nv12"
    assert demo_setup.planner(built) is prepare_demo.plan
    assert demo_setup.planner(demo_setup.recipe_for(profile, demo_setup.DEFAULT_SETTINGS)) is base.plan
    with pytest.raises(ValueError, match="landscape 8-bit 4:2:0"):
        demo_setup.recipe_for(profile, {**demo_setup.alpha_dsk_preset(profile), "orientation": "portrait"})


# ---------- generated files (short mode) ----------

ALPHA_PIX = ("yuva", "rgba", "bgra", "argb", "abgr", "gbrap", "ya8", "ya16", "pal8")


def probe(path):
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                          "stream=pix_fmt,width,height:stream_tags=alpha_mode", "-count_packets",
                          "-show_entries", "stream=nb_read_packets", "-of", "json", str(path)],
                         capture_output=True, text=True, check=True)
    return json.loads(out.stdout)["streams"][0]


def first_alpha(path, ffmpeg, size, decoder=()):
    raw = subprocess.run([ffmpeg, "-v", "error", *decoder, "-i", str(path), "-frames:v", "1", "-f", "rawvideo",
                          "-pix_fmt", "rgba", "-"], capture_output=True, check=True).stdout
    return memoryview(raw)[3::4].tobytes()[: size[0] * size[1]]


def test_generated_files_exist_and_decode_with_alpha(tmp_path, nvenc):
    vpx = os.environ.get("ALPHA_DEMO_VPX_FFMPEG")
    ffmpeg = shutil.which("ffmpeg")
    doc, jobs, _ = prepare_demo.plan(recipe(generation={"seconds": 2, "short": True}), tmp_path, ffmpeg=ffmpeg,
                                     vpx_ffmpeg=vpx)
    for path, writer in jobs.items():
        if "alpha_demo_" in str(path):   # the cameras are the generic demo's, tested there
            base.ensure_asset(path, writer)
    graphics = [s for s in doc["sources"] if s.get("alpha")]
    assert len(graphics) >= len(media.SHOW_FORMATS) + len(media.BASELINE)
    for source in graphics:
        path = Path(source["path"])
        if "%" in path.name:
            assert sorted(path.parent.iterdir()), source["id"]
            path = sorted(path.parent.iterdir())[0]
        assert path.is_file(), source["id"]
        stream = probe(path)
        if source["alpha"].get("layout") == "key_fill":
            key = probe(source["alpha"]["key"])
            assert (key["width"], key["height"], key["nb_read_packets"]) == \
                (stream["width"], stream["height"], stream["nb_read_packets"]), source["id"]
            continue
        webm = path.suffix == ".webm"
        assert stream.get("tags", {}).get("alpha_mode") == "1" if webm else stream["pix_fmt"].startswith(ALPHA_PIX), \
            (source["id"], stream)
        decoder = ["-c:v", "libvpx-vp9" if "vp9" in path.name else "libvpx"] if webm else []
        alpha = first_alpha(path, vpx if webm else ffmpeg, (source["width"], source["height"]), decoder)
        # Real transparency: clear, opaque, and soft edges and translucent plates in between.
        assert min(alpha) == 0 and max(alpha) >= 250 and any(16 < a < 240 for a in alpha), source["id"]
