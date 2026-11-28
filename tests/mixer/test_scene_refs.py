"""Scenes drawn inline in other scenes (pyplumber/mixer/scene_refs.py): an item naming a scene whose
flatten is off becomes that scene's layers, mapped through the item's placement, so that the
picture is where the same scene flattened would put it."""
import math
import os
from pathlib import Path
import random
import shutil
import subprocess

import pytest

from pyplumber.mixer import config as mixer_config
from pyplumber.mixer import scene_refs

ROOT = Path(__file__).resolve().parents[2]
CANVAS = {"width": 1920, "height": 1080, "fps": 50}
SOURCES = [
    {"id": "cam", "kind": "video", "path": "/media/cam.mp4", "width": 1920, "height": 1080},
    {"id": "a", "kind": "video", "path": "/media/a.mov", "alpha": True, "color": "sdr", "width": 400, "height": 200},
    {"id": "b", "kind": "video", "path": "/media/b.mov", "alpha": True, "color": "sdr", "width": 300, "height": 300},
    {"id": "loose", "kind": "video", "path": "/media/loose.mov", "alpha": True, "color": "sdr"},
]
FULL = {"source": "cam", "dst": {"x": 0, "y": 0, "w": 1920, "h": 1080}}


def show(*scenes, **canvas):
    return mixer_config.parse({"canvas": {**CANVAS, **canvas}, "sources": SOURCES, "scenes": list(scenes),
                               "renditions": [{"id": "record", "target": "program.ts"}]})


def layers(cfg, scene_id):
    return mixer_config.scene_layers(cfg, next(s for s in cfg.scenes if s.id == scene_id))


def box(x, y, w, h):
    return {"x": x, "y": y, "w": w, "h": h}


# --- the compositor's placement, repeated in Python ----------------------------------------------

def _compiled(tmp_path, name: str, *, min_avutil: int):
    """tests/mixer/<name>.cpp built against the libavutil pkg-config names (PKG_CONFIG_PATH may
    name a private FFmpeg), and the environment to run it in; skips without a compiler or headers."""
    compiler = shutil.which("g++") or shutil.which("clang++")
    version = subprocess.run(["pkg-config", "--modversion", "libavutil"], capture_output=True, text=True)
    if not compiler or version.returncode or int(version.stdout.split(".")[0]) < min_avutil:
        pytest.skip(f"needs a C++ compiler and libavutil {min_avutil} or later development files")
    flags = subprocess.run(["pkg-config", "--cflags", "--libs", "libavutil"], capture_output=True, text=True, check=True).stdout.split()
    binary = tmp_path / name
    subprocess.run([compiler, "-std=c++17", "-D__STDC_CONSTANT_MACROS", "-O0", "-g", "-I", str(ROOT / "src"),
                    "-I", str(ROOT / "deps/avcpp/src"), "-I", str(ROOT / "deps/include"),
                    str(ROOT / f"tests/mixer/{name}.cpp"), "-o", str(binary), *flags], check=True)
    libdir = subprocess.run(["pkg-config", "--variable=libdir", "libavutil"], capture_output=True, text=True, check=True).stdout.strip()
    return binary, {**os.environ, "LD_LIBRARY_PATH": os.pathsep.join(filter(None, [libdir, os.environ.get("LD_LIBRARY_PATH", "")]))}


def test_place_is_the_compositors(tmp_path):
    binary, env = _compiled(tmp_path, "place_sweep", min_avutil=1)
    rng = random.Random(7)
    cases = []
    for _ in range(3000):
        w, h = rng.randint(1, 2000), rng.randint(1, 1200)
        crop = (rng.randint(-20, w), rng.randint(-20, h), rng.randint(0, w), rng.randint(0, h)) if rng.random() < 0.5 else (0, 0, 0, 0)
        dst = (rng.randint(-300, 1900), rng.randint(-300, 1000), rng.randint(0, 1920), rng.randint(0, 1080))
        cases.append((w, h, *crop, *dst, rng.randint(0, 1), *rng.choice([(1, 1), (2, 2), (2, 1)])))
    out = subprocess.run([str(binary)], input="\n".join(" ".join(map(str, c)) for c in cases), capture_output=True,
                         text=True, check=True, env=env, timeout=30).stdout.split("\n")
    for case, line in zip(cases, out):
        w, h, cx, cy, cw, ch, x, y, bw, bh, fit, ax, ay = case
        got = scene_refs.place(w, h, mixer_config.Rect(cx, cy, cw, ch), mixer_config.Rect(x, y, bw, bh), bool(fit), ax, ay)
        expected = None if line == "none" else tuple(map(int, line.split()))
        assert (None if got is None else (*got[0].__dict__.values(), *got[1].__dict__.values())) == expected, case


def test_fade_keys_engine_side(tmp_path):
    """tests/mixer/test_layer_fades_paths.cpp (FFmpeg 8 or later, as test_items.py's engine test)."""
    binary, env = _compiled(tmp_path, "test_layer_fades_paths", min_avutil=60)
    subprocess.run([str(binary)], check=True, timeout=10, env=env)


# --- where the child's layers land ----------------------------------------------------------------

def test_a_child_without_a_box_is_drawn_where_it_was_authored_and_equals_its_items_drawn_directly():
    items = [{"id": "lt", "source": "a", "dst": box(32, 764, 400, 200)},
             {"source": "b", "position": [1500, 40], "scale": 0.5, "rotation": 8, "flip_h": True, "opacity": 0.8}]
    cfg = show({"id": "pgm", "items": [FULL, {"source": "pack"}]}, {"id": "pack", "items": items},
               {"id": "direct", "items": [FULL, *items]})
    inline, direct = layers(cfg, "pgm"), layers(cfg, "direct")
    assert list(inline) == list(direct)
    for name in inline:
        expected = {k: v for k, v in direct[name].items() if k != "fade_key"}
        if "fade_key" in direct[name]:
            expected["fade_key"] = "pack/lt"
        assert inline[name] == expected


def test_the_natural_canvas_is_the_declared_size_or_the_items_bounds():
    cfg = show({"id": "pgm", "items": [FULL, {"source": "sized"}, {"source": "bounded"}]},
               {"id": "sized", "size": [800, 400], "items": [{"source": "a", "dst": box(10, 20, 400, 200)}]},
               {"id": "bounded", "items": [{"source": "a", "dst": box(301, 501, 400, 200)}]})
    show_ = scene_refs.of(cfg)
    assert show_.frame(show_.scenes["sized"]) == mixer_config.Rect(0, 0, 800, 400)
    assert show_.frame(show_.scenes["bounded"]) == mixer_config.Rect(300, 500, 402, 202)
    pgm = list(layers(cfg, "pgm").values())
    # A declared size sits at (0, 0) on the program unless placed; bounds where the items were.
    assert (pgm[1]["dst_x"], pgm[1]["dst_y"]) == (10, 20) and (pgm[2]["dst_x"], pgm[2]["dst_y"]) == (301, 501)


def _corners(layer):
    """Canvas position of each source corner (u, v) of a layer as the compositor draws it (a box
    the crop fills, mirrored in it, then turned about the pivot)."""
    x, y, w, h = layer["dst_x"], layer["dst_y"], layer["dst_w"], layer["dst_h"]
    px, py = layer.get("pivot_x", x + w / 2), layer.get("pivot_y", y + h / 2)
    out = []
    for u, v in ((0, 0), (1, 0), (0, 1), (1, 1)):
        cx = x + (1 - u if layer.get("flip_h") else u) * w
        cy = y + (1 - v if layer.get("flip_v") else v) * h
        out.append(scene_refs._rotate(cx, cy, px, py, layer.get("rotation_deg", 0.0)))
    return out


def _parent_map(item, frame, crop, dst):
    """The float map of child-canvas points the parent item draws (the flattened child's picture)."""
    sx, sy = dst.w / crop.w, dst.h / crop.h
    px, py = item.get("pivot", (dst.x + dst.w / 2, dst.y + dst.h / 2))

    def apply(p):
        x, y = dst.x + (p[0] - (crop.x + frame.x)) * sx, dst.y + (p[1] - (crop.y + frame.y)) * sy
        if item.get("flip_h"):
            x = 2 * dst.x + dst.w - x
        if item.get("flip_v"):
            y = 2 * dst.y + dst.h - y
        return scene_refs._rotate(x, y, px, py, item.get("rotation", 0.0))
    return apply


@pytest.mark.parametrize("seed", range(6))
def test_every_corner_lands_where_the_flattened_child_puts_it(seed):
    """Random parents (scale, fit, flips, rotation about a pivot) of random children (boxes, flips,
    rotations about pivots): each emitted layer's source corners within 0.75 px of the float
    composition of both transforms (edges are rounded once, half a pixel)."""
    rng = random.Random(seed)
    for _ in range(25):
        children = []
        for k in range(3):
            # Turned about a pivot near its centre, a box stays inside the child's 800x400 canvas.
            w, h = rng.randint(20, 110), rng.randint(20, 110)
            x, y = rng.randint(150, 650 - w), rng.randint(140, 260 - h)
            child = {"id": f"i{k}", "source": rng.choice(["a", "b"]), "fit": "stretch", "dst": box(x, y, w, h)}
            if rng.random() < 0.6:
                child["rotation"] = rng.uniform(-180, 180)
                if rng.random() < 0.5:
                    child["pivot"] = [x + w / 2 + rng.uniform(-30, 30), y + h / 2 + rng.uniform(-30, 30)]
            for flip in ("flip_h", "flip_v"):
                if rng.random() < 0.3:
                    child[flip] = True
            children.append(child)
        s = rng.uniform(0.3, 2.0)
        item = {"id": "use", "source": "child", "dst": box(rng.randint(-100, 900), rng.randint(-100, 500),
                                                            round(800 * s), round(400 * s)), "fit": "stretch"}
        if rng.random() < 0.4:   # contain into a box of another shape
            item.update(fit="contain", dst=box(rng.randint(0, 900), rng.randint(0, 500), rng.randint(100, 1000), rng.randint(100, 600)))
        if rng.random() < 0.6:
            item["rotation"] = rng.uniform(-180, 180)
            if rng.random() < 0.5:
                item["pivot"] = [rng.uniform(0, 1920), rng.uniform(0, 1080)]
        for flip in ("flip_h", "flip_v"):
            if rng.random() < 0.4:
                item[flip] = True
        cfg = show({"id": "pgm", "items": [FULL, item]}, {"id": "child", "size": [800, 400], "items": children})
        frame = mixer_config.Rect(0, 0, 800, 400)
        placed = scene_refs.place(800, 400, None, mixer_config.Rect(**item["dst"]), item["fit"] == "contain", 2, 2)
        assert placed is not None
        crop, dst = placed
        parent = _parent_map(item, frame, crop, dst)
        emitted = list(layers(cfg, "pgm").values())[1:]
        assert len(emitted) == 3
        skew = abs(dst.w / crop.w - dst.h / crop.h)   # whole-pixel boxes: never exactly even
        for child, layer in zip(children, emitted):
            expected = [parent(p) for p in _corners({"dst_x": child["dst"]["x"], "dst_y": child["dst"]["y"],
                                                      "dst_w": child["dst"]["w"], "dst_h": child["dst"]["h"],
                                                      **({"rotation_deg": child["rotation"]} if "rotation" in child else {}),
                                                      **({"pivot_x": child["pivot"][0], "pivot_y": child["pivot"][1]} if "pivot" in child else {}),
                                                      **{f: True for f in ("flip_h", "flip_v") if child.get(f)}})]
            # Half a pixel of rounding per edge, and what the parent's skew turns a corner by.
            tolerance = 0.75 + skew * math.hypot(child["dst"]["w"] + 60, child["dst"]["h"] + 60)
            for got, want in zip(_corners(layer), expected):
                assert math.dist(got, want) <= tolerance, (seed, item, child, layer)


@pytest.mark.parametrize("scale", [1 / 3, 0.5, 0.37])
def test_abutting_layers_still_abut_when_scaled(scale):
    halves = [{"source": "a", "fit": "stretch", "dst": box(0, 0, 400, 400)}, {"source": "b", "fit": "stretch", "dst": box(400, 0, 400, 400)}]
    item = {"source": "split", "fit": "stretch", "dst": box(101, 33, round(800 * scale), round(400 * scale))}
    cfg = show({"id": "pgm", "items": [FULL, item]}, {"id": "split", "size": [800, 400], "items": halves})
    placed = scene_refs.place(800, 400, None, mixer_config.Rect(**item["dst"]), False, 2, 2)
    assert placed is not None
    _, dst = placed
    left, right = list(layers(cfg, "pgm").values())[1:]
    assert left["dst_x"] + left["dst_w"] == right["dst_x"]
    assert (left["dst_x"], right["dst_x"] + right["dst_w"]) == (dst.x, dst.x + dst.w)


def test_what_hangs_off_the_childs_canvas_is_trimmed_as_its_flattened_frame_would_be():
    child = {"id": "small", "size": [400, 200], "items": [
        {"source": "a", "fit": "stretch", "dst": box(300, 50, 200, 100)},                    # half outside, right
        {"source": "a", "fit": "stretch", "dst": box(300, 120, 200, 100), "flip_h": True},   # mirrored, and below too
        {"source": "b", "fit": "stretch", "dst": box(500, 0, 50, 50)}]}                       # outside: not drawn
    cfg = show({"id": "pgm", "items": [FULL, {"source": "small"}]}, child)
    a, a2 = list(layers(cfg, "pgm").values())[1:]
    assert "b" not in layers(cfg, "pgm")
    assert (a["dst_x"], a["dst_w"], a["crop"]) == (300, 100, {"x": 0, "y": 0, "w": 200, "h": 200})
    # The mirrored layer shows its source's right half there; 80 of its 100 rows remain.
    assert (a2["dst_y"], a2["dst_h"], a2["crop"]) == (120, 80, {"x": 200, "y": 0, "w": 200, "h": 160})
    # A parent's crop trims the same way: the right half of the child, at 2:1.
    cfg = show({"id": "pgm", "items": [FULL, {"source": "small", "crop": box(200, 0, 200, 200), "fit": "stretch",
                                              "dst": box(0, 0, 400, 400)}]}, child)
    a, a2 = list(layers(cfg, "pgm").values())[1:]
    assert (a["dst_x"], a["dst_y"], a["dst_w"], a["dst_h"]) == (200, 100, 200, 200)


def test_a_contain_layer_under_an_uneven_stretch_is_drawn_as_its_fitted_box():
    child = {"id": "c", "size": [400, 400], "items": [{"source": "a", "dst": box(0, 0, 400, 400)}]}   # contain: 400x200 at y 100
    cfg = show({"id": "pgm", "items": [FULL, {"source": "c", "fit": "stretch", "dst": box(0, 0, 800, 400)}]}, child)
    layer = list(layers(cfg, "pgm").values())[1]
    assert (layer["fit"], layer["dst_x"], layer["dst_y"], layer["dst_w"], layer["dst_h"]) == ("stretch", 0, 100, 800, 200)
    with pytest.raises(mixer_config.ConfigError, match="its size, which is not declared"):
        cfg = show({"id": "pgm", "items": [FULL, {"source": "c", "fit": "stretch", "dst": box(0, 0, 800, 400)}]},
                   {"id": "c", "size": [400, 400], "items": [{"source": "loose", "dst": box(0, 0, 400, 400)}]})
        layers(cfg, "pgm")


@pytest.mark.parametrize("scenes,message", [
    ([{"id": "pgm", "items": [FULL, {"source": "c", "fit": "stretch", "dst": box(0, 0, 800, 200)}]},
      {"id": "c", "size": [400, 400], "items": [{"source": "a", "dst": box(100, 100, 200, 100), "rotation": 10}]}],
     r"scene pgm -> c: 'a' is turned inside a box stretched unevenly \(a shear\).*\"flatten\": true on 'c'"),
    ([{"id": "pgm", "items": [FULL, {"source": "c"}]},
      {"id": "c", "size": [400, 400], "items": [{"source": "a", "dst": box(300, 100, 200, 100), "rotation": 10}]}],
     r"scene pgm -> c: 'a' is turned and crosses the edge.*\"flatten\": true on 'c'"),
    ([{"id": "pgm", "items": [FULL, {"source": "c", "blend": False}]}, {"id": "c", "items": [{"source": "a", "dst": box(0, 0, 4, 4)}]}],
     r"scenes\[0\].items\[1\]: an item of scene 'c' blends and has no debug"),
    ([{"id": "pgm", "items": [FULL, {"source": "c", "debug": True}]}, {"id": "c", "items": [{"source": "a", "dst": box(0, 0, 4, 4)}]}],
     "an item of scene 'c' blends and has no debug"),
    ([{"id": "pgm", "items": [FULL, {"source": "c"}]}, {"id": "c", "size": [401, 400], "items": [{"source": "a", "dst": box(0, 0, 4, 4)}]}],
     r"scene 'c': size must be \[width, height\], both even"),
])
def test_what_layers_cannot_express_is_refused_naming_the_path_and_never_flattened(scenes, message):
    with pytest.raises(mixer_config.ConfigError, match=message):
        cfg = show(*scenes)
        for scene in cfg.scenes:
            mixer_config.scene_layers(cfg, scene)


# --- control, opacity, filter, aliases --------------------------------------------------------------

def test_named_items_on_the_way_down_each_keep_their_state():
    two = {"id": "two", "items": [{"id": "l", "source": "a", "dst": box(0, 0, 400, 200)},
                                  {"id": "r", "source": "b", "dst": box(400, 0, 300, 300), "on": False},
                                  {"source": "a", "dst": box(700, 0, 400, 200)},
                                  {"source": "b", "dst": box(0, 300, 300, 300), "on": False}]}   # unnamed and off: never drawn
    cfg = show({"id": "pgm", "items": [FULL, {"id": "mon", "source": "two", "on": False}, {"source": "two"}]}, two)
    pgm = layers(cfg, "pgm")
    assert list(pgm) == ["cam", "a", "b", "a#2", "a#3", "b#2", "a#4"]
    assert pgm["a"]["fade_keys"] == [{"key": "pgm/mon", "off": True}, {"key": "two/l"}]
    assert pgm["b"]["fade_keys"] == [{"key": "pgm/mon", "off": True}, {"key": "two/r", "off": True}]
    assert pgm["a#2"]["fade_key"] == "pgm/mon" and pgm["a#2"]["off"] is True and "fade_keys" not in pgm["a#2"]
    # Through an unnamed item: each layer keeps its own one key, in its plain form.
    assert pgm["a#3"]["fade_key"] == "two/l" and "off" not in pgm["a#3"]
    assert pgm["b#2"] == {**pgm["b#2"], "fade_key": "two/r", "off": True}
    assert "fade_key" not in pgm["a#4"] and "off" not in pgm["a#4"]
    assert [layer["z"] for layer in pgm.values()] == list(range(7))
    assert cfg.alias_counts["a"] == 4 and cfg.alias_counts["b"] == 2


def test_an_unnamed_item_off_draws_nothing_of_its_scene():
    cfg = show({"id": "pgm", "items": [FULL, {"source": "c", "on": False}]}, {"id": "c", "items": [{"source": "a", "dst": box(0, 0, 4, 4)}]})
    assert list(layers(cfg, "pgm")) == ["cam"]


def test_opacity_multiplies_and_the_parents_filter_wins():
    child = {"id": "c", "items": [{"source": "a", "dst": box(0, 0, 400, 200), "opacity": 0.5, "filter": "bicubic"},
                                  {"source": "b", "dst": box(400, 0, 300, 300)}]}
    cfg = show({"id": "pgm", "items": [FULL, {"source": "c", "opacity": 0.8, "filter": "area"}]},
               {"id": "plain", "items": [FULL, {"source": "c"}]}, child)
    a, b = list(layers(cfg, "pgm").values())[1:]
    assert a["opacity"] == pytest.approx(0.4) and b["opacity"] == pytest.approx(0.8)
    assert a["filter"] == b["filter"] == "area"
    a, b = list(layers(cfg, "plain").values())[1:]
    assert a["filter"] == "bicubic" and "filter" not in b and "opacity" not in b
