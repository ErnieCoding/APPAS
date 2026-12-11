"""Record every appas/ message of a run to disk, for the report.

    python recorder.py --trial ekf_dropouts_1 --condition "gate dropouts 3/10 s" --note "6 screws"

Writes data/runs/<trial>/:
  messages.jsonl   one line per message: {"t": arrival time, "key", "data"} for JSON messages,
                   {"t", "key", "meta", "file"?} for images and grids
  images/          overhead frames, one every --image-period seconds (JPEG), and every annotated
                   wrist frame from manipulation_node (manip_*.jpg: what each grasp aimed at)
  grids/           occupancy grids as PNG (cell values 0 / 50 / 100)
  trial.json       trial name, condition, note, start/end time, message counts
Other debug views (appas/viz/*) are not stored. Publishes appas/recorder/status every 5 s (the
dashboard shows it). Ctrl+C ends the recording. Analyse it with analyze_run.py (localization,
navigation) and analyze_cleanup.py (cleanup cycles, picks, timing).
"""
import argparse
import collections
import datetime
import json
import pathlib
import queue
import signal
import sys
import threading
import time

import cv2
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from common import bus  # noqa: E402

RUNS = ROOT / "data" / "runs"
IMAGE_KEYS = {bus.key("overhead/image")}
GRID_KEYS = {bus.key("map/grid")}
MANIP_VIEW = bus.key("viz/manipulation")
VIZ_PREFIX = bus.key("viz/")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--trial", default=datetime.datetime.now().strftime("run_%Y%m%d_%H%M%S"))
    p.add_argument("--condition", default="", help="e.g. 'full EKF', 'odometry only', 'dropouts 3/10 s'")
    p.add_argument("--note", default="")
    p.add_argument("--image-period", type=float, default=1.0, help="seconds between saved overhead frames")
    bus.add_zenoh_args(p)
    args = p.parse_args()

    out = RUNS / args.trial
    if out.exists():
        raise SystemExit(f"{out} already exists; pick another --trial name")
    (out / "images").mkdir(parents=True)
    (out / "grids").mkdir()
    start = time.time()
    (out / "trial.json").write_text(json.dumps({"trial": args.trial, "condition": args.condition,
                                                "note": args.note, "start": start}, indent=2) + "\n")

    # Zenoh callbacks only queue samples; one writer thread does the disk work
    samples = queue.Queue()
    session = bus.open_session(args)
    sub = session.declare_subscriber(f"{bus.PREFIX}/**", lambda s: samples.put(
        (time.time(), str(s.key_expr), bytes(s.payload.to_bytes()),
         None if s.attachment is None else bytes(s.attachment.to_bytes()))))
    counts = collections.Counter()
    stop = threading.Event()

    def writer():
        last_image, n_image, n_grid, n_manip = 0.0, 0, 0, 0
        with open(out / "messages.jsonl", "w") as f:
            while not (stop.is_set() and samples.empty()):
                try:
                    t, key, payload, attachment = samples.get(timeout=0.2)
                except queue.Empty:
                    continue
                counts[key] += 1
                line = {"t": t, "key": key}
                if key == MANIP_VIEW:
                    name = f"images/manip_{n_manip:05d}.jpg"
                    (out / name).write_bytes(payload)
                    line["meta"] = bus.loads(attachment) if attachment else {}
                    line["file"], n_manip = name, n_manip + 1
                elif key.startswith(VIZ_PREFIX):
                    continue
                elif key in IMAGE_KEYS:
                    line["meta"] = bus.loads(attachment) if attachment else {}
                    if t - last_image >= args.image_period:
                        name = f"images/overhead_{n_image:05d}.jpg"
                        (out / name).write_bytes(payload)            # already JPEG
                        line["file"], last_image, n_image = name, t, n_image + 1
                elif key in GRID_KEYS:
                    grid, meta = bus.decode_grid(payload, attachment)
                    name = f"grids/grid_{n_grid:05d}.png"
                    cv2.imwrite(str(out / name), np.asarray(grid))
                    line["meta"], line["file"], n_grid = meta, name, n_grid + 1
                else:
                    try:
                        line["data"] = bus.loads(payload)
                    except (UnicodeDecodeError, json.JSONDecodeError):
                        line["bytes"] = len(payload)
                f.write(json.dumps(line) + "\n")

    def on_terminate(*_):          # `kill` also ends the recording cleanly
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, on_terminate)

    thread = threading.Thread(target=writer)
    thread.start()
    pub_status = session.declare_publisher(bus.key("recorder/status"))
    print(f"recording to {out}; Ctrl+C to stop")
    try:
        while True:
            pub_status.put(bus.dumps({"stamp": time.time(), "trial": args.trial, "messages": sum(counts.values())}))
            time.sleep(5)
            print(f"  {sum(counts.values())} messages so far ({len(counts)} keys)")
    except KeyboardInterrupt:
        pass
    finally:
        sub.undeclare()
        stop.set()
        thread.join()
        session.close()
        info = json.loads((out / "trial.json").read_text())
        info.update(end=time.time(), counts=dict(sorted(counts.items())))
        (out / "trial.json").write_text(json.dumps(info, indent=2) + "\n")
        print(f"saved {sum(counts.values())} messages to {out}")


if __name__ == "__main__":
    main()
