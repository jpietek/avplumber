# Alpha DSK demo

A show of the mixer's alpha features with broadcast-style graphics that are files, not HTML pages:
lower thirds, corner bugs, a clock, a ticker and a transition stinger, written in every alpha
format users bring, keyed downstream and used as upstream keys over six NVDEC camera clips. It is
built on [`demos/mixer`](../mixer): the same cameras, Setup page, Compose stack and web UI.

Every graphic burns in a caption of its file format and role (`ProRes 4444 10-bit - lower third`,
`Key+fill H.264 - LIVE bug`), every scene has a label and a description of its sources, and every
key's label says what it is, so what is on screen can be read off the screen.

## Run it

**Desktop (Docker):** run `./demos/mixer/desktop.sh` as usual, open **Setup** and press **Alpha DSK
demo**, then **Apply setup**. Setup draws the graphics (a few seconds) and starts the show. The
mixer image must be built from this branch: it has Pillow and a font to draw them, and FFmpeg with
libvpx to write and play the WebM variants.

**Command line (no Docker):**

```sh
python3 -m demos.mixer_alpha.prepare_demo demos/mixer_alpha/demo.alpha-dsk.json --media-dir <path> \
    --ffmpeg /usr/local/bin/ffmpeg [--vpx-ffmpeg <an FFmpeg with libvpx>]
python3 -m pyplumber.mixer.cli --config <path>/mixer.demo.json --remote-control-port 22422
```

`"generation": {"short": true}` in the recipe writes quarter-length loops, for a quick check.
`tests/cuda/smoke_alpha_demo.py <media dir>` runs that short show on an NVIDIA host with every key
on, cuts to each scene and plays the stinger wipe, and saves the keyed program of each scene as a PNG.

## What it shows

| scene (label) | what to look for |
| --- | --- |
| Camera 1 full screen | no graphics of its own: the keys go over it |
| Cameras 1-4, 2x2 grid | NVDEC video only |
| Studio wide: camera 2 + camera 3 inset | the scene the others reuse, not flattened |
| Studio wide, flattened | the same items in a flattened scene (a use never changes a scene's flatten) |
| L3 over camera 1 (upstream key) | a lower third that is an item of the scene: it cuts, fades and moves with it |
| L3 + LIVE over camera 4 (upstream keys) | take it from the scene above with a **move**: the shared lower third glides |
| PiP of "Studio wide" over camera 5 (inline) | a scene inside a scene, its two cameras drawn as layers of this one |
| PiP of "Studio wide" over camera 6 (flattened) | the same PiP from the flattened copy: rendered once, scaled as one picture |
| "Studio wide" twice, left and right | one scene used in two places |
| Graphics package (combo) | breaking lower third, logo, LIVE and clock, flattened: the **package** key |
| Camera 3 + Graphics package as a scene layer | the same render the package key shows, as an item |
| Every alpha format over camera 2 | one card per format this FFmpeg writes, each its own file |

The stinger is a media wipe, not a key: **Stinger** is the first of the wipes (beside the generic
demo's two), so it is the one **W** selects. Select it and **Auto** plays it once; a scene click
and **Cut** still cut. It is a 960x544 ProRes 4444 clip scaled 2:1 over the frame: its bands sweep
in, cover the whole frame from about 0.8 to 1.2 s of its 2 s, where the cut happens and its caption
shows, and clear again; its first and last frames are fully transparent. It is no source, so
nothing decodes it between takes.

Seven downstream keys, each at its own size and place: **package** (the combo) and **ticker** are
on at start; **score**, **weather** (90 % opacity), **guest** (a lower third that animates in and
out by itself), **sponsor** (a TIFF still turned 6 degrees at 75 % size) and **spare** wait for the
operator.

Formats in the show: ProRes 4444 and 4444 XQ (10-bit), QuickTime Animation (qtrle ARGB), PNG in
QuickTime, PNG and TGA sequences, PNG and TIFF stills, a key and fill pair of H.264 files (the LIVE
bug: GPU decoded, no CPU), WebM VP9 and VP8 alpha (score and weather bugs), CineForm, UT Video and
FFV1 in the gallery. Left out, and listed when the media is prepared:

- **ProRes 12-bit**: FFmpeg's `prores_ks` encodes 10-bit pictures only, so no 12-bit file is
  written rather than a 10-bit one under that name. The mixer plays 12-bit ProRes from other
  encoders; it stores alpha sources as 8-bit BGRA either way.
- **WebM** where the preparing FFmpeg has no libvpx (the host's `/usr/local/bin/ffmpeg`, an image
  built before this branch): the score bug becomes ProRes 4444 and the weather bug a PNG sequence,
  captioned as such. `--vpx-ffmpeg` names an FFmpeg with libvpx for the WebM files only; the mixer
  that plays them must decode with libvpx too, which the mixer image does.

The graphics are clips, so they loop: the clock counts its loop (its caption says it is not real
time), and a key that goes on does not restart its clip. Their motion is drawn for their frame
rate: the ticker moves a whole number of pixels every frame (4 at 25 fps: 100 px/s, the speed of
the HTML ticker in [`demos/mixer`](../mixer)), its loop's seam included, and what slides in or
out is placed between pixels, so nothing steps unevenly. How even motion looks on a monitor also
depends on the display's refresh rate ([demos/mixer](../mixer/README.md), Outputs). Each small graphic decodes on one CPU
thread; the seven keys cost about 0.5 ms of a 40 ms frame (`mixer.dsk_status`, the Keys panel).

## Driving it

- **Keys panel**: each key's button takes it on and off at its rate; **ALL** takes every key.
  The package key shows its items (L3, logo, LIVE, clock) as toggles: each goes in and out while
  the combo stays on air, and the change shows in the package scene layer too (one render).
- **Live swap**: a key's source picker lists every alpha source (and the flattened scenes).
  Pick another one and the key switches on the next frame that source has; the **spare** key is
  there for that. The clean feed (Program clean) shows the upstream keys but none of these.
- **Scene card** (**Scene** above the tiles, or **I**): a card at the selected scene's tile with
  its label and description, then **Flatten** (a switch: the scene rendered once into one
  transparent picture; locked on, naming the key, while a key uses it), **Used by** (the keys and
  scenes that use it), **Contains** (its items, each with a kind icon: camera or video, source with
  alpha, browser page, scene inline or flattened) and **Add scene as source** (a picker grouped by
  how each scene is drawn; one that would contain this scene is listed as refused, with the path,
  and an edit the server refuses shows its words). An added scene has a remove button. Flatten and a
  scene's items are fixed while the show runs: Setup saves the edit and it applies when you press
  **Reload show** (a restart of a few seconds). **?** on the card explains scene re-entry, the
  tile badges (INLINE, FLAT, KEY) and the icons; a tile's tooltip explains its badges too.

Landscape canvases only: the layout is authored for 16:9 and Setup refuses portrait for this show.
