"""Which graphic is written in which alpha format, and the jobs that write them.

Each show graphic has a format on purpose, so the show plays one of each kind users bring; a
format this FFmpeg cannot write falls back to the next one in its row and the caption says what
was written. The gallery writes the format card once in every format that can be written.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
import tempfile

from demos.mixer import alpha_test_media as atm
from demos.mixer.prepare_demo import alpha_source
from . import graphics

# Caption and label words of each format (alpha_test_media.FORMATS names, and key_fill).
FORMAT_LABELS = {
    "prores4444": "ProRes 4444 10-bit", "prores4444xq": "ProRes 4444 XQ 10-bit",
    "prores4444_12": "ProRes 4444 12-bit", "prores4444xq_12": "ProRes 4444 XQ 12-bit",
    "qtrle": "qtrle ARGB", "png_mov": "PNG in MOV",
    "vp9_alpha": "WebM VP9 alpha", "vp8_alpha": "WebM VP8 alpha",
    "png_seq": "PNG sequence", "tga_seq": "TGA sequence", "png_still": "PNG still", "tiff_still": "TIFF still",
    "key_fill": "Key+fill H.264",
    # Planar GBRA: the mixer converts these on the CPU first (doc/mixer.md, "Alpha inputs").
    "cineform": "CineForm (CPU fallback)", "utvideo": "UT Video (CPU fallback)", "ffv1": "FFV1 YUVA 10-bit",
}
# What every FFmpeg build that can run the demo writes: assumed when the FFmpeg at hand cannot be
# asked (a plan without FFmpeg, in tests); preparing then fails on the missing FFmpeg anyway.
BASELINE = {"prores4444", "prores4444xq", "qtrle", "png_mov", "png_seq", "tga_seq", "png_still", "tiff_still", "key_fill"}

# Show graphics: their formats in order of preference, the first one this FFmpeg writes is used.
SHOW_FORMATS = {
    "l3_news": ("prores4444",),
    "l3_guest": ("prores4444xq",),
    "l3_breaking": ("tga_seq",),
    "bug_logo": ("png_seq",),
    "bug_clock": ("png_mov",),
    "bug_live": ("key_fill", "qtrle"),
    "bug_score": ("vp9_alpha", "prores4444"),
    "bug_weather": ("vp8_alpha", "png_seq"),
    "ticker": ("qtrle",),
    "sponsor": ("tiff_still",),
    "station": ("png_still",),
}
# Graphics that are media wipes, not sources: a file each (no sequence, no key and fill pair) that
# the mixer's wipe chain plays once per take, so nothing decodes them between takes.
WIPE_FORMATS = {"stinger": ("prores4444",)}
# A graphic drawn differently gets a new file name: prepare keeps any file it finds
# (prepare_demo.ensure_asset), so a media dir prepared before writes the new drawing.
REVISIONS = {"stinger": 2, "ticker": 2, "l3_guest": 2, "card": 2}
# The gallery: one format card per variant, in this order.
GALLERY = ("prores4444", "prores4444xq", "prores4444_12", "prores4444xq_12", "qtrle", "png_mov", "vp9_alpha",
           "vp8_alpha", "png_seq", "tga_seq", "png_still", "tiff_still", "key_fill", "cineform", "utvideo", "ffv1")
SEQUENCE_FPS = graphics.FPS   # numbered pictures carry no rate: the source plays them at the rate they were drawn


@lru_cache(maxsize=None)
def formats_of(ffmpeg: str) -> frozenset:
    """The formats *ffmpeg* writes, key_fill when it has an H.264 encoder (the pair must be GPU
    decodable); BASELINE when it cannot be run."""
    have = atm.encoders(ffmpeg)
    if not have:
        return frozenset(BASELINE)
    return frozenset(atm.writable(ffmpeg) | ({"key_fill"} if have & {"h264_nvenc", "libx264"} else set()))


def suffix(fmt: str) -> str:
    """The file suffix alpha_source takes: a sequence's "/%04d.png", a pair's ".mp4"."""
    if fmt == "key_fill":
        return ".mp4"   # formats_of offers it only with an H.264 encoder (key_fill_codec)
    name = atm.FORMATS[fmt][1]
    return "/" + Path(name).name if "%" in name else name


def writer(graphic: graphics.Graphic, caption: str, frames: int, ffmpeg: str):
    """render(out, name) for alpha_source: the graphic's lossless master with its caption, encoded."""
    def render(out: Path, name: str) -> None:
        with tempfile.TemporaryDirectory(dir=out.parent) as work:
            master = atm.master(ffmpeg, Path(work), "master", frames, size=graphic.size, fps=graphics.FPS,
                                draw=lambda n: graphic.render(n, frames, caption))
            atm.encode(ffmpeg, master, out, name)
    return render


def plan(media_dir: Path, runtime_path, *, short: bool, ffmpeg: str, vpx_ffmpeg: str | None = None):
    """(sources, jobs, info, skipped): the graphics' sources and asset jobs; info maps a source id,
    or "wipe_<graphic>" for a media wipe (no source), to {"graphic", "format", "label", "size",
    "seconds", "path"}; skipped lists formats not written and why. *vpx_ffmpeg*: an FFmpeg with
    libvpx that writes the WebM variants this one cannot."""
    main = formats_of(ffmpeg)
    extra = formats_of(vpx_ffmpeg) & {"vp8_alpha", "vp9_alpha"} if vpx_ffmpeg else frozenset()
    root = media_dir / "assets" / f"alpha_demo_v1_{'short' if short else 'full'}"
    sources, jobs, info = [], {}, {}

    def add(source_id: str, graphic_name: str, graphic: graphics.Graphic, fmt: str, *, wipe: bool = False):
        label = FORMAT_LABELS[fmt]
        frames = graphic.frames(graphics.SHORT if short else 1.0)
        encoder = ffmpeg if fmt in main else vpx_ffmpeg
        revision = f"_r{REVISIONS[graphic_name]}" if graphic_name in REVISIONS else ""
        fields, more = alpha_source(root / f"{graphic_name}{revision}_{fmt}", fmt, suffix(fmt), runtime_path,
                                    writer(graphic, f"{label} - {graphic.role}", frames, encoder))
        jobs.update(more)
        info[source_id] = {"graphic": graphic_name, "format": fmt, "label": label, "size": graphic.size,
                           "seconds": frames / graphics.FPS if graphic.seconds else 0, "path": fields["path"]}
        if wipe:
            return
        # One decoding thread: a small graphic does not need the default four. A pair's fields
        # bring its own alpha object (layout and key), decoded on the GPU.
        source = {"id": source_id, "kind": "video", "width": graphic.size[0], "height": graphic.size[1],
                  "alpha": {"decode_threads": 1}, **fields}
        if suffix(fmt).startswith("/"):
            source["fps"] = SEQUENCE_FPS
        sources.append(source)

    def pick(name: str, preference: tuple) -> str:
        fmt = next((f for f in preference if f in main | extra), None)
        if fmt is None:
            raise ValueError(f"{name}: this FFmpeg writes none of {', '.join(preference)}")
        return fmt

    for name, preference in SHOW_FORMATS.items():
        add(f"gfx_{name}", name, graphics.GRAPHICS[name], pick(name, preference))
    for name, preference in WIPE_FORMATS.items():
        add(f"wipe_{name}", name, graphics.GRAPHICS[name], pick(name, preference), wipe=True)
    skipped = []
    for fmt in GALLERY:
        if fmt in main | extra:
            add(f"card_{fmt}", "card", graphics.card(FORMAT_LABELS[fmt]), fmt)
        else:
            skipped.append(f"{FORMAT_LABELS[fmt]}: " + (
                "FFmpeg's prores_ks encodes 10-bit pictures only" if fmt.endswith("_12") else
                "this FFmpeg has no libvpx (prepare with --vpx-ffmpeg, or the mixer image built from this branch)"
                if fmt.startswith("vp") else "this FFmpeg has no encoder for it"))
    return sources, jobs, info, skipped
