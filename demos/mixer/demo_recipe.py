"""Expand weighted source and layout choices into reproducible demo scenes."""

import math
import random

from pyplumber.mixer.gui.storage import write_atomic as write_atomic


LAYOUTS = ("fullscreen", "grid_2", "grid_4", "grid_8", "grid_16", "grid_32", "grid_64",
           "pip", "random", "alpha_overlay")
# Browser window of each downstream-key page under dsk/, keyed over the finished program in
# this order. The browser service exports only allowlisted sizes (DMA_BROWSER_ALLOWED_DIMS),
# so these are fixed; keep that list in step.
DSK_WINDOWS = {"lower_third": (1016, 172), "ticker": (1920, 80), "bug_left": (152, 152), "bug_right": (304, 152)}
DSK_PAGES = tuple(DSK_WINDOWS)


# Where a Setup key row places its source: the page windows' places (dsk_rects in prepare_demo),
# or the whole canvas, the source fitted into it.
DSK_PLACES = ("full", *DSK_PAGES)
# What a key row may name: a generated browser source or alpha clip by its index among the show's
# sources of that kind ("browser:2", "alpha:0"), or "combo:pages", the selected pages keyed as one
# flattened scene (a combo) instead of one key each.
DSK_REF_KINDS = {"browser": "browser", "alpha": "alpha"}
COMBO_PAGES = "combo:pages"


def validate_dsk(pages, clean_feed, rows=()):
    """The recipe's keys: *pages*, the demo pages each keyed (or, with a combo row, keyed as one);
    *rows*, keys of other alpha sources ({"source": ref, "place": DSK_PLACES, "on": bool})."""
    if (not isinstance(pages, list) or len(set(pages)) != len(pages)
            or any(page not in DSK_PAGES for page in pages)):
        raise ValueError(f"dsk must list distinct pages from {', '.join(DSK_PAGES)}")
    if not isinstance(rows, (list, tuple)) or len(rows) > 16:
        raise ValueError("dsk_keys must be a list of at most 16 key rows")
    for i, row in enumerate(rows):
        kind, _, number = row.get("source", "").partition(":") if isinstance(row, dict) else ("", "", "")
        if (not isinstance(row, dict) or set(row) - {"source", "place", "on"} or not isinstance(row.get("on", False), bool)
                or row.get("place", "full") not in DSK_PLACES
                or not (row.get("source") == COMBO_PAGES or kind in DSK_REF_KINDS and number.isdecimal())):
            raise ValueError(f"dsk_keys[{i}] must be {{source: browser:<n> | alpha:<n> | {COMBO_PAGES}, place: "
                             f"{' | '.join(DSK_PLACES)}, on: bool}}")
    combos = sum(row["source"] == COMBO_PAGES for row in rows)
    if combos > 1 or combos and not pages:
        raise ValueError(f"{COMBO_PAGES} combines the selected dsk pages into one key: once, with pages selected")
    if not isinstance(clean_feed, bool) or clean_feed and not pages and not rows:
        raise ValueError("clean_feed must be a boolean and needs at least one key")


def dsk_ref_source(ref, source_ids):
    """The source id a key row's *ref* ("browser:<n>", "alpha:<n>") names among *source_ids*."""
    kind, _, number = ref.partition(":")
    ids = [sid for sid in source_ids if sid.startswith(f"{DSK_REF_KINDS.get(kind, '?')}_")]
    if not number.isdecimal() or int(number) >= len(ids):
        raise ValueError(f"{ref!r} is not one of the show's {len(ids)} {kind} sources")
    return ids[int(number)]



def allocate(total, weights):
    """Largest remainder allocation; ties follow recipe order."""
    if isinstance(total, bool) or not isinstance(total, int) or total < 1:
        raise ValueError("total must be a positive integer")
    if not weights or any(isinstance(w, bool) or not isinstance(w, (int, float)) or
                          not math.isfinite(w) or w < 0 for w in weights):
        raise ValueError("weights must be finite non-negative numbers")
    scale = max(weights)
    if not scale:
        raise ValueError("at least one weight must be positive")
    normalized = [w / scale for w in weights]
    quotas = [total * w / sum(normalized) for w in normalized]
    counts = [math.floor(q) for q in quotas]
    order = sorted(range(len(weights)), key=lambda i: -(quotas[i] - counts[i]))
    for i in order[:total - sum(counts)]:
        counts[i] += 1
    return counts


def scenes(sources, width, height, count, weights, seed, alpha_background=None):
    unknown = set(weights) - set(LAYOUTS)
    if unknown:
        raise ValueError(f"unknown layouts: {sorted(unknown)}")
    counts = allocate(count, list(weights.values()))
    rng = random.Random(seed)
    ids = [s["id"] for s in sources]
    # What an overlay can be: any source with alpha, a browser page or an alpha clip
    # (config.Source.has_alpha); what it lies over: a source without.
    def has_alpha(source):
        return source["kind"] == "browser" or bool(source.get("alpha"))
    overlays = [s["id"] for s in sources if has_alpha(s)]
    videos = [s["id"] for s in sources if not has_alpha(s)]
    if alpha_background is not None and alpha_background not in videos:
        raise ValueError("alpha_background must name an allocated video source")
    result = []

    def item(source, x=0, y=0, w=width, h=height, blend=False, scale_filter=""):
        return {"source": source, "dst": {"x": x, "y": y, "w": w, "h": h},
                "fit": "contain", **({"blend": True} if blend else {}),
                **({"filter": scale_filter} if scale_filter else {})}

    def random_box(source, minimum, maximum):
        fraction = rng.uniform(minimum, maximum)
        w, h = max(2, int(width * fraction) & ~1), max(2, int(height * fraction) & ~1)
        return item(source, rng.randrange((width - w) // 2 + 1) * 2,
                    rng.randrange((height - h) // 2 + 1) * 2, w, h)

    for layout, amount in zip(weights, counts):
        if amount and layout == "alpha_overlay" and not (overlays and videos):
            raise ValueError("alpha_overlay requires at least one allocated source with alpha (a browser page "
                             "or an alpha clip) and one video source")
        for _ in range(amount):
            # Rotation visits the whole source pool even with only small layouts.
            offset = len(result) % len(ids)
            selected = ids[offset:] + ids[:offset]
            if layout == "fullscreen":
                items = [item(selected[0])]
            elif layout.startswith("grid_"):
                capacity = int(layout.removeprefix("grid_"))
                columns = {2: 2, 4: 2, 8: 4, 16: 4, 32: 8, 64: 8}[capacity]
                rows = capacity // columns
                if height > width:
                    columns, rows = rows, columns
                xs = [(width * c // columns) & ~1 for c in range(columns + 1)]
                ys = [(height * r // rows) & ~1 for r in range(rows + 1)]
                # A grid shrinks each source up to 8:1, which aliases thin strokes and text under
                # bilinear. Area averages the whole footprint at any shrink (one bilinear tap at 2:1
                # or when enlarging); at 4:1 it is also cheaper than 8-sample multisample.
                items = [item(sid, xs[i % columns], ys[i // columns],
                              xs[i % columns + 1] - xs[i % columns],
                              ys[i // columns + 1] - ys[i // columns], scale_filter="area")
                         for i, sid in enumerate(selected[:capacity])]
            elif layout == "alpha_overlay":
                # Cycle backgrounds so a small test covers SDR and HDR inputs.
                index = len(result)
                background = alpha_background or videos[index % len(videos)]
                items = [item(background), item(overlays[index % len(overlays)], blend=True)]
            else:
                # The background is always present; later entries draw on top.
                rng.shuffle(selected)
                maximum = min(len(selected), 4 if layout == "pip" else 8)
                n = rng.randint(min(2, maximum), maximum)
                bounds = (0.22, 0.36) if layout == "pip" else (0.25, 0.70)
                items = [item(selected[0])] + [random_box(sid, *bounds) for sid in selected[1:n]]
            result.append({"id": f"{layout}_{len(result):03d}", "items": items})
    return result
