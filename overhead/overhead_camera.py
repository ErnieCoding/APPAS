"""overhead_camera node: publishes the overhead camera's frames.

    python overhead_camera.py

Publishes appas/overhead/image: JPEG frames, attachment {stamp, seq, width, height}.
Every laptop node that needs the overhead view (tag_tracker, parts_mapper,
visualizer, recorder) subscribes to this instead of opening the camera itself.
"""
import argparse
import pathlib
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "calibration")]
from calibrate_camera import CAMERAS, find_device, open_camera  # noqa: E402
from common import bus  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--device", help="camera device (default: find the overhead camera by name)")
    p.add_argument("--quality", type=int, default=90, help="JPEG quality")
    bus.add_zenoh_args(p)
    args = p.parse_args()

    device = args.device or find_device(CAMERAS["overhead"]["match"])
    cap = open_camera(device, CAMERAS["overhead"]["size"])
    session = bus.open_session(args)
    pub = session.declare_publisher(bus.key("overhead/image"))
    print(f"overhead_camera: {device} -> {bus.key('overhead/image')}  (Ctrl+C to stop)")

    seq, t_report, n_report = 0, time.time(), 0
    try:
        while True:
            ok, frame = cap.read()
            stamp = time.time()
            if not ok:
                continue
            payload, attachment = bus.encode_jpeg(frame, args.quality, stamp=stamp, seq=seq)
            pub.put(payload, attachment=attachment)
            seq += 1
            n_report += 1
            if stamp - t_report >= 10:
                print(f"  {n_report / (stamp - t_report):.1f} fps")
                t_report, n_report = stamp, 0
    except KeyboardInterrupt:
        pass
    finally:
        cap.release()
        session.close()


if __name__ == "__main__":
    main()
