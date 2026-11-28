"""NVIDIA host check: a flattened scene adds no frame of latency.

A flatten node draws tick N a lead (half a frame, 4 to 20 ms) before the slots draw tick N, so
its frame is in their queues in time; what it gives up is that much slack for its members' frames
to arrive. The show keys a flattened scene over a program scene that draws the same items inline.
Three things are checked on every output tick, at 50 and 60 fps, idle and with every CPU busy:

 - members: the slot and the flatten node picked the same frame of every member (AVP_SYNC_TRACE,
   by timestamp), and the flatten node missed no deadline;
 - the key: the keyer drew the flattened frame made for the program frame it drew it on, not an
   older one (mixer_keyer's sync_trace: both timestamps are equal). Idle, on every frame. With
   the CPUs busy the flatten node's thread can wake later than its lead; the keyer never waits
   for a key, so that tick repeats the flattened frame before. Such ticks are counted, must be
   few, and each must be one whose flattened frame had not been handed on in time;
 - the picture: one clip whose frames carry their number (frame_codes.py, with alpha) is an item
   of the program scene and, beside it, of the flattened scene. Both numbers are read from every
   downloaded program frame and must be the same: a key one frame late shows the number before.

What can make a flattened frame late is its host thread (the lead is host time), so the load is
on the CPUs, and the check fails when that load did not disturb the flatten node's ticks. It
starts five processes per CPU for a few seconds: other shows on the host will feel it. A
loaded GPU (--load-binary, `bench_flatten --load`) is a further run: the flatten node hands its
frame on before the GPU has drawn it and the keyer orders its draw after it, so the GPU's load
delays the program's output and cannot change which frame is keyed.

A fourth check is the cut-on (cut_on): the three above have the key on throughout. One command
cuts on a key of the flattened scene and a key of a still, which the keyer always holds a frame
of. With the scene pinned hot both must be drawn on the same first keyer frame, every time. On
demand the flattened key may come one frame later (the node has to start); that is only counted.

  python3 tests/mixer/check_flatten_latency.py [--load-binary /path/to/bench_flatten]
"""
import argparse
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

import numpy as np

os.environ["AVP_SYNC_TRACE"] = "1"   # read when the compositors are made
# The CUDA smokes are scripts, not a package: their directory is put on the path as they put it.
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tests/cuda"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from _harness import encode_pictures, wait_for  # pyright: ignore[reportMissingImports]  # tests/cuda, on the path above
from frame_codes import HEIGHT, WIDTH, frame_image, read_code
from smoke_flatten import Probe, build, control, idle, make_media, node_errors, show  # pyright: ignore[reportMissingImports]  # likewise

CODE_SCALE = 0.5
CODE_INLINE, CODE_FLAT = (300, 200), (660, 200)   # the numbered clip as the scene's item and in the key
WINDOW_S = 6
PROBE_QUEUE_NS = 200_000_000   # more than the frames the probe's edges hold (build())
# The CPU load counts as one when the flatten node's ticks were this much less regular than idle.
LOAD_JITTER_FACTOR = 2
WAKERS_PER_CPU = 4
# With the CPUs that busy, the share of keyed program frames that may repeat the flattened frame before.
LATE_SHARE_BUSY = 0.05
CUT_ON_CYCLES = 20


def make_coded_clip(root: Path, fps: int, ffmpeg: str = "ffmpeg") -> dict:
    """A looping alpha clip (qtrle, a transparent border) whose every frame carries its number."""
    path = root / "coded.mov"
    alpha = np.zeros((HEIGHT, WIDTH, 1), np.uint8)
    alpha[8:-8, 8:-8] = 255
    pictures = (np.concatenate((frame_image(1, frame), alpha), axis=2).tobytes() for frame in range(2 * fps))
    status = encode_pictures([ffmpeg, "-v", "error", "-nostdin", "-f", "rawvideo", "-pixel_format", "rgba",
                              "-video_size", f"{WIDTH}x{HEIGHT}", "-framerate", str(fps), "-i", "pipe:0",
                              "-c:v", "qtrle", "-pix_fmt", "argb", str(path)], pictures)
    assert status == 0, "encoding the numbered clip failed"
    return {"id": "coded", "kind": "video", "path": str(path), "alpha": True, "color": "sdr", "width": WIDTH, "height": HEIGHT}


def code_at(frame, position):
    """The number the clip shows at *position* of a program frame (its luma), or None."""
    x, y = position
    return read_code(frame[0][y:y + round(HEIGHT * CODE_SCALE), x:x + round(WIDTH * CODE_SCALE)])


def member_agreement(app, members: dict):
    """(ticks compared, ticks on which a member's frame differs, {member input: the differences
    seen, slot's timestamp less the flatten node's, in ms}) between the flatten node and the slot
    that has the program. *members*: flatten node input -> slot pad."""
    flat = {row[0]: row[2] for row in app.avp.node("mixer_flat_graphics").getObject("sync_trace")["ticks"]}
    best = (0, 0, {})
    for slot in ("mixer_comp_a", "mixer_comp_b"):
        shared = differing = 0
        apart = {}
        for index, _at, shown in app.avp.node(slot).getObject("sync_trace")["ticks"]:
            if index not in flat or any(shown[pad] < 0 for pad in members.values()):
                continue   # this slot does not have the members on air on that tick
            shared += 1
            deltas = {member: (shown[pad] - flat[index][member]) / 1e6 for member, pad in members.items()
                      if flat[index][member] != shown[pad]}
            differing += bool(deltas)
            for member, delta in deltas.items():
                apart.setdefault(member, set()).add(round(delta, 1))
        best = max(best, (shared, differing, apart), key=lambda row: row[:2])
    return best


def key_lag(app, since_ns: int, fps: int):
    """(program frames with a key drawn, those whose key frame is not the program frame's own,
    those of them whose own flattened frame had been handed on a millisecond or more before the
    keyer composed) of the keyer's frames composed since *since_ns*. A drawn input gives its
    frame's timestamp; the program's own input always gives the program's."""
    handed_on = {row[0]: row[1] for row in app.avp.node("mixer_flat_graphics").getObject("sync_trace")["ticks"]}
    keyed = late = unexplained = 0
    for pts, at, shown in app.avp.node("dsk_comp").getObject("sync_trace")["frames"]:
        drawn = [ns for ns in shown if ns >= 0]
        if at < since_ns or len(drawn) < 2:
            continue
        keyed += 1
        if any(ns != pts for ns in drawn):
            late += 1
            # A flattened frame is stamped with its tick: tick / fps.
            unexplained += handed_on.get(round(pts * fps / 1e9), at) < at - 1_000_000
    return keyed, late, unexplained


def tick_jitter_ms(app, since_ns: int, fps: int) -> float:
    """p95 of how far the flatten node's ticks since *since_ns* were from a frame apart."""
    at = np.array([row[1] for row in app.avp.node("mixer_flat_graphics").getObject("sync_trace")["ticks"] if row[1] >= since_ns])
    return float(np.percentile(np.abs(np.diff(at) - 1e9 / fps), 95)) / 1e6


# A process that wakes every fraction of a millisecond and works about as long, as the show's own
# threads do: the scheduler lets a thread that just woke run before one that only spins, so
# spinning processes alone hardly move the show's ticks.
WAKER = "import time\nwhile True:\n    time.sleep(0.0002)\n    end = time.perf_counter() + 0.0003\n    while time.perf_counter() < end: pass"


def busy_cpus():
    """Per CPU, processes that spin and more that keep waking: every host thread of the show wakes
    onto a CPU that is taken and has to share it."""
    return [subprocess.Popen([sys.executable, "-c", code]) for code in ("while True: pass", *[WAKER] * WAKERS_PER_CPU)
            for _ in range(os.cpu_count() or 1)]


def run(fps: int, load_binary: str) -> None:
    with tempfile.TemporaryDirectory(prefix="avp-flatten-latency-") as directory:
        root = Path(directory)
        document = show([*make_media(root, fps), make_coded_clip(root, fps)], fps, port=15106)
        scenes = {scene["id"]: scene for scene in document["scenes"]}
        for scene, position in (("graphics", CODE_FLAT), ("inline", CODE_INLINE)):
            scenes[scene]["items"] = [*scenes[scene]["items"],
                                      {"id": "code", "source": "coded", "position": list(position), "scale": CODE_SCALE}]
        app = build(document, root)
        # The flatten node's inputs are the scene's sources in item order, each once; a slot's pads
        # are the show's sources and their aliases (a source a scene draws twice).
        members = {member: app.mixer._source_index[source]
                   for member, source in enumerate(dict.fromkeys(item["source"] for item in scenes["graphics"]["items"]))}
        errors = node_errors(app)
        try:
            app.start()
            probe = Probe(app)
            status = lambda: control("mixer.flat_status")[0]
            # Its key is off: the node passes its ticks without drawing until the key below is on.
            wait_for(lambda: status().get("idle_ticks", 0) > 2 * fps, "the flatten node", timeout=60)
            app.mixer.cut("inline")
            idle()
            control('mixer.dsk {"key": "GFX", "on": true}')   # the combo is keyed over its own items: both paths draw
            probe.frame(1.0)
            for name in ("mixer_flat_graphics", "mixer_comp_a", "mixer_comp_b", "dsk_comp"):
                app.avp.executeCommandsFromString(f"node.object.set {name} reset_counters true")
            jitter = {}
            for label in ("idle", "CPUs busy", *(["GPU loaded"] if load_binary else [])):
                load = {"idle": lambda: [], "CPUs busy": busy_cpus,
                        "GPU loaded": lambda: [subprocess.Popen([load_binary, "--load"], stdout=subprocess.DEVNULL)]}[label]()
                try:
                    probe.frame(0.5)   # the load is up
                    since_ns = time.monotonic_ns()   # CLOCK_MONOTONIC, as the traces
                    codes = [(code_at(frame, CODE_INLINE), code_at(frame, CODE_FLAT)) for frame in probe.frames(WINDOW_S)]
                    shared, differing, members_apart = member_agreement(app, members)
                    # The first pictures read were composed before the window began: they waited in the probe.
                    keyed, late, unexplained = key_lag(app, since_ns - PROBE_QUEUE_NS, fps)
                    jitter[label] = tick_jitter_ms(app, since_ns, fps)
                    state = status()
                finally:
                    for process in load:
                        process.kill()
                        process.wait()
                unread = sum(None in pair for pair in codes)
                apart = [pair for pair in codes if None not in pair and pair[0] != pair[1]]
                print(f"{fps} fps, {label}: {shared} ticks compared, {differing} with another member frame; {keyed} keyed program "
                      f"frames, {late} with an older key frame ({unexplained} not for the host's lateness); {len(codes)} pictures, {len(set(codes))} different numbers, "
                      f"{len(apart)} with the key's number apart, {unread} unread; flatten tick jitter p95 {jitter[label]:.3f} ms, "
                      f"draw p95 {state['draw_p95_ms']:.3f} ms, missed deadlines {state['missed_deadlines']}, latency "
                      f"{state['latency_ms']:.1f} ms", flush=True)
                assert shared >= 2 * fps, "too few ticks to compare"
                assert differing == 0, f"the flattened scene showed another frame of a member than the slot did: {members_apart}"
                assert keyed >= 2 * fps, "too few keyed program frames to compare"
                assert unexplained == 0, "the keyer drew an older flattened frame although the program frame's own had arrived"
                # Idle, every program frame is keyed with its own flattened frame. A host this busy
                # can wake the flatten node later than its lead: that tick's key repeats the frame
                # before, once, which the picture shows too; it may not become the rule.
                assert late <= (LATE_SHARE_BUSY * keyed if label == "CPUs busy" else 0), \
                    "the keyer drew a flattened frame older than its program frame: a frame of latency"
                assert len(codes) >= 2 * fps and len(set(codes)) >= fps and unread == 0, "the numbered clip is not read from the program"
                assert len(apart) <= late, f"the key shows another frame of the clip than the scene does: {apart[:5]}"
                assert state["missed_deadlines"] == 0 and state["pool_exhausted"] == 0, state
            assert jitter["CPUs busy"] >= LOAD_JITTER_FACTOR * jitter["idle"], \
                f"load ineffective: flatten tick jitter {jitter['idle']:.3f} ms idle, {jitter['CPUs busy']:.3f} ms with the CPUs busy"
            assert not errors, errors
        finally:
            app.stop()


def cut_on(fps: int, pin: str) -> int:
    """The cut-ons, of CUT_ON_CYCLES, on whose first keyed program frame the flattened key GFX had
    no frame to draw while the still's key had. The command lands at a different phase of the
    frame each cycle: what can go wrong is the command against the flatten node's hand-on."""
    with tempfile.TemporaryDirectory(prefix="avp-flatten-cut-on-") as directory:
        root = Path(directory)
        document = show(make_media(root, fps), fps, port=15106)
        next(scene for scene in document["scenes"] if scene["id"] == "graphics")["pin"] = pin
        document["dsk"]["keys"].append({"id": "STILL", "source": "logo"})
        app = build(document, root, taps={})
        errors = node_errors(app)
        try:
            app.start()
            status = lambda: control("mixer.flat_status")[0]
            wait_for(lambda: status().get("renders", 0) + status().get("idle_ticks", 0) > 2 * fps, "the flatten node", timeout=60)
            assert status()["state"] == ("always" if pin == "hot" else "idle"), status()
            late = 0
            for cycle in range(CUT_ON_CYCLES):
                control('mixer.dsk {"keys": ["GFX", "STILL"], "on": false}')
                time.sleep(0.3 + cycle / (CUT_ON_CYCLES * fps))
                since_ns = time.monotonic_ns()
                control('mixer.dsk {"keys": ["GFX", "STILL"], "on": true}')
                time.sleep(0.3)
                frames = sorted((row for row in app.avp.node("dsk_comp").getObject("sync_trace")["frames"] if row[1] >= since_ns),
                                key=lambda row: row[1])
                # Input 0 is the program; the two pool sources are those drawn once both keys are up.
                keys = [index for index, ns in enumerate(frames[-1][2]) if index and ns >= 0]
                assert len(keys) == 2, f"both keys should be drawn after the cut-on: {frames[-1]}"
                first = next(row[2] for row in frames if any(row[2][index] >= 0 for index in keys))
                late += any(first[index] < 0 for index in keys)
            assert not errors, errors
            return late
        finally:
            app.stop()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--load-binary", default="", help="bench_flatten, for a further run with the GPU loaded")
    parser.add_argument("--fps", type=int, nargs="*", default=[50, 60])
    args = parser.parse_args()
    for fps in args.fps:
        run(fps, args.load_binary)
        late = {pin: cut_on(fps, pin) for pin in ("hot", "")}
        print(f"{fps} fps, cut-on: the flattened key came a frame after the still's key in {late['hot']} of {CUT_ON_CYCLES} "
              f"cut-ons pinned hot, {late['']} of {CUT_ON_CYCLES} on demand", flush=True)
        assert late["hot"] == 0, "a key of a scene pinned hot was cut on a program frame late"
    print("PASS: the flatten node draws the member frames the slots draw, the keyer keys each program frame with the "
          "flattened frame made for it, and the picture shows it, tick for tick; with the CPUs busy an older key frame "
          "is rare and only for the host's lateness; a key of a scene pinned hot cuts on with the next program frame", flush=True)


if __name__ == "__main__":
    main()
