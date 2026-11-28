"""NVIDIA host check: a flattened scene adds no frame of latency.

A flatten node draws tick N a lead (a quarter frame, 4 to 10 ms) before the slots draw tick N, so
its frame is in their queues in time; what it gives up is that much slack for its members' frames
to arrive. With the program showing the combo's items inline, the slot and the flatten node draw
the same members: for every output tick, both must have picked the same frame of every member
(AVP_SYNC_TRACE, by timestamp), and the flatten node must miss no deadline. At 50 and 60 fps,
idle and with the GPU loaded by `bench_flatten --load` (tests/cuda/bench_flatten.cu).

  python3 tests/mixer/check_flatten_latency.py [--load-binary /path/to/bench_flatten]
"""
import argparse
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

os.environ["AVP_SYNC_TRACE"] = "1"   # read when the compositors are made
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tests/cuda"))
from _harness import wait_for
from smoke_flatten import build, control, idle, make_media, node_errors, show

MEMBERS = {0: 1, 1: 2, 2: 3}   # flatten node input -> slot pad: ticker, lt, bug (the camera is pad 0)


def agreement(app):
    """(ticks compared, ticks on which a member's frame differs) between the flatten node and the
    slot that has the program."""
    flat = {row[0]: row[2] for row in app.avp.node("mixer_flat_graphics").getObject("sync_trace")["ticks"]}
    best = (0, 0)
    for slot in ("mixer_comp_a", "mixer_comp_b"):
        shared = differing = 0
        for index, _at, shown in app.avp.node(slot).getObject("sync_trace")["ticks"]:
            if index not in flat or any(shown[pad] < 0 for pad in MEMBERS.values()):
                continue   # this slot does not have the members on air on that tick
            shared += 1
            differing += any(flat[index][member] != shown[pad] for member, pad in MEMBERS.items())
        best = max(best, (shared, differing))
    return best


def run(fps: int, load_binary: str) -> None:
    with tempfile.TemporaryDirectory(prefix="avp-flatten-latency-") as directory:
        root = Path(directory)
        app = build(show(make_media(root, fps), fps, port=15106), root, tap="")
        errors = node_errors(app)
        try:
            app.start()
            status = lambda: control("mixer.flat_status")[0]
            wait_for(lambda: status().get("renders", 0) > 2 * fps, "the flatten node", timeout=60)
            app.mixer.cut("inline")
            idle()
            control('mixer.dsk {"key": "GFX", "on": true}')   # the combo is keyed over its own items: both paths draw
            for name in ("mixer_flat_graphics", "mixer_comp_a", "mixer_comp_b", "dsk_comp"):
                app.avp.executeCommandsFromString(f"node.object.set {name} reset_counters true")
            results = []
            for label, loaded in (("idle", False), ("GPU loaded", True)):
                if loaded and not load_binary:
                    continue
                load = subprocess.Popen([load_binary, "--load"], stdout=subprocess.DEVNULL) if loaded else None
                try:
                    time.sleep(6)
                    shared, differing = agreement(app)
                    state = status()
                finally:
                    if load:
                        load.terminate()
                        load.wait()
                results.append((label, state["draw_p95_ms"]))
                print(f"{fps} fps, {label}: {shared} ticks compared, {differing} with another member frame; flatten draw "
                      f"mean {state['draw_mean_ms']:.3f} ms p95 {state['draw_p95_ms']:.3f} ms, missed deadlines "
                      f"{state['missed_deadlines']}, latency {state['latency_ms']:.1f} ms", flush=True)
                assert shared >= 2 * fps, "too few ticks to compare"
                assert differing == 0, "the flattened scene showed another frame of a member than the slot did"
                assert state["missed_deadlines"] == 0 and state["pool_exhausted"] == 0, state
            if len(results) == 2 and results[1][1] < 3 * results[0][1]:
                print(f"note: the load raised the flatten draw p95 only {results[1][1] / max(results[0][1], 1e-6):.1f}x", flush=True)
            assert not errors, errors
        finally:
            app.stop()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--load-binary", default="", help="bench_flatten, for the run with the GPU loaded")
    parser.add_argument("--fps", type=int, nargs="*", default=[50, 60])
    args = parser.parse_args()
    for fps in args.fps:
        run(fps, args.load_binary)
    print("PASS: the flattened scene draws the frames the slots draw, tick for tick, and misses no deadline", flush=True)


if __name__ == "__main__":
    main()
