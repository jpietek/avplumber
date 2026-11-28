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

import numpy as np
import pytest

pytest.importorskip("PIL")

from demos.mixer import prepare_demo as base   # noqa: E402
from demos.mixer import setup_runtime as demo_setup   # noqa: E402
from demos.mixer_alpha import graphics, media, prepare_demo   # noqa: E402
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
    assert len(keys) == 7 and all(k.get("label") for k in keys)
    assert [k.id for k in cfg.dsk_keys if k.on] == ["package", "ticker"]
    # Graphics sit at their own size: a corner, not the whole frame; the combo sits where it was authored.
    for key in keys:
        if key["id"] != "package":
            assert "position" in key and "dst" not in key
    sponsor = next(k for k in keys if k["id"] == "sponsor")
    assert sponsor["rotation"] == -6 and sponsor["scale"] == 0.75
    assert not cfg.dsk_budget.over


def test_the_stinger_is_a_media_wipe_only_selected_first_and_never_a_live_source(tmp_path):
    doc, _, cfg = planned(tmp_path)
    assert [w["id"] for w in doc["wipes"]] == ["stinger", "diagonal", "panels"]
    stinger = doc["wipes"][0]
    # A new file name for the new drawing: a media dir prepared before does not keep the old one.
    assert stinger["path"].endswith("/stinger_r2_prores4444.mov") and stinger["duration_seconds"] == 2
    assert stinger["name"] == "Stinger (ProRes 4444 10-bit)"
    assert cfg.default_wipe == "stinger" and cfg.transition == "cut"
    assert all(s["path"] != stinger["path"] and "stinger" not in s["id"] for s in doc["sources"])
    assert all(k["source"] != stinger["path"] and "stinger" not in k["id"] for k in doc["dsk"]["keys"])


def test_the_stinger_is_clear_at_both_ends_and_captioned_only_while_it_covers_the_frame():
    stinger = graphics.GRAPHICS["stinger"]
    covered = {}
    for frames in (stinger.frames(), stinger.frames(0.25)):   # full and short
        rendered = [stinger.render(n, frames, "ProRes 4444 10-bit - stinger") for n in range(frames)]
        assert not rendered[0][..., 3].any() and not rendered[-1][..., 3].any()
        assert rendered[frames // 2][..., 3].min() == 255   # the wipe's cut, under the cover
        covered[frames] = [n for n, frame in enumerate(rendered) if frame[..., 3].min() == 255]
        for n, frame in enumerate(rendered):
            assert (frame != np.asarray(stinger.draw(n / frames))).any() == (n in covered[frames]), n
    # Covered long enough to read the caption and to hide the cut: from 40 to 60 % of the clip.
    assert covered[50] == list(range(20, 31))


def test_the_ticker_moves_the_same_whole_pixels_every_frame_across_its_loop_seam_too():
    ticker = graphics.GRAPHICS["ticker"]
    text = slice(200, 1900)   # right of the NEWS label, clear of the shadow at the canvas's ends
    for scale in (1.0, graphics.SHORT):
        frames = ticker.frames(scale)
        step = round(graphics.ticker_step() / scale)
        assert frames * step == graphics.ticker_parts()[2].width   # one copy of the text per loop
        rendered = [np.asarray(ticker.draw(n / frames)) for n in range(frames)]
        for n in range(frames):
            moved, before = rendered[(n + 1) % frames], rendered[n]
            assert np.array_equal(moved[:, text.start:text.stop - step], before[:, text.start + step:text.stop]), (scale, n)
        assert (rendered[1] != rendered[0]).any()


def test_a_graphic_placed_between_pixels_is_resampled_and_keeps_its_colour():
    box = graphics.plate((8, 4), (200, 100, 50, 255), radius=0)
    whole, between = graphics.blank((16, 4)), graphics.blank((16, 4))
    graphics.put(whole, box, 3.0004, 0)   # a rounding error away from pixel 3: copied as it is
    graphics.put(between, box, 3.25, 0)
    assert np.array_equal(np.asarray(whole)[:, 3:11], np.asarray(box))
    row = np.asarray(between)[1]
    assert row[:, 3].tolist()[2:13] == [0, 191, 255, 255, 255, 255, 255, 255, 255, 63, 0]   # 3/4 and 1/4 of a pixel
    # No dark fringe on the soft edges: the colour is the box's, up to the rounding of a quarter-opaque pixel.
    assert np.abs(row[3:12, :3].astype(int) - (200, 100, 50)).max() <= 2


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


def alphas(path, ffmpeg, size, decoder=(), frames=None):
    """The alpha plane of each decoded frame, the first *frames* (None: all)."""
    count = ["-frames:v", str(frames)] if frames else []
    raw = subprocess.run([ffmpeg, "-v", "error", *decoder, "-i", str(path), *count, "-f", "rawvideo",
                          "-pix_fmt", "rgba", "-"], capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, size[1], size[0], 4)[..., 3]


def test_generated_files_exist_and_decode_with_alpha(tmp_path, nvenc):
    vpx = os.environ.get("ALPHA_DEMO_VPX_FFMPEG")
    ffmpeg = shutil.which("ffmpeg")
    doc, jobs, _ = prepare_demo.plan(recipe(generation={"seconds": 2, "short": True}), tmp_path, ffmpeg=ffmpeg,
                                     vpx_ffmpeg=vpx)
    for path, writer in jobs.items():
        if "alpha_demo_" in str(path):   # the cameras are the generic demo's, tested there
            base.ensure_asset(path, writer)
    with_alpha = [s for s in doc["sources"] if s.get("alpha")]
    assert len(with_alpha) >= len(media.SHOW_FORMATS) + len(media.BASELINE)
    for source in with_alpha:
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
        alpha = alphas(path, vpx if webm else ffmpeg, (source["width"], source["height"]), decoder, frames=1)[0]
        # Real transparency: clear, opaque, and soft edges and translucent plates in between.
        assert alpha.min() == 0 and alpha.max() >= 250 and ((alpha > 16) & (alpha < 240)).any(), source["id"]
    # The stinger wipe as written: clear first and last frames, opaque at its midpoint (the cut).
    stinger = alphas(doc["wipes"][0]["path"], ffmpeg, graphics.STINGER_SIZE)
    assert len(stinger) == graphics.GRAPHICS["stinger"].frames(0.25)
    assert not stinger[0].any() and not stinger[-1].any() and stinger[len(stinger) // 2].min() >= 250
