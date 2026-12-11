"""tag_tracker node: the robot's pose from its tag in the overhead camera.

    python tag_tracker.py [--view | --viz]

Subscribes  appas/overhead/image
Publishes   appas/loc/tag_pose  {"stamp" (frame capture time), "x", "y", "theta" (base pose),
                                 "tag_x", "tag_y", "k", "k_size", "seq"}
Uses calibration/floor_map.json and calibration/robot_geometry.json (see robot_tag.py).
Frames without the robot tag produce no message; the EKF bridges the gap.
"""
import argparse
import pathlib
import sys
import threading
import time

import cv2
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from common import bus  # noqa: E402
from robot_tag import ROBOT_ID, RobotTag, load_geometry  # noqa: E402

DRIFT_PERIOD_S = 1.0


def draw(frame, corners, pose):
    view = frame.copy()
    if corners is not None:
        cv2.polylines(view, [corners.astype(np.int32)], True, (0, 255, 255), 2)
        c = corners.mean(0)
        top = (corners[0] + corners[1]) / 2
        cv2.arrowedLine(view, tuple(c.astype(int)), tuple((c + 2.5 * (top - c)).astype(int)), (0, 255, 255), 3)
        cv2.putText(view, f"x {pose['x']:.3f}  y {pose['y']:.3f}  heading {np.degrees(pose['theta']):+.1f} deg",
                    (20, 45), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2, cv2.LINE_AA)
    else:
        cv2.putText(view, "robot tag not visible", (20, 45), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (80, 80, 255), 2)
    return cv2.resize(view, None, fx=2 / 3, fy=2 / 3, interpolation=cv2.INTER_AREA)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--view", action="store_true", help="show a window with the detected tag")
    p.add_argument("--viz", action="store_true", help="publish that view for the browser dashboard")
    bus.add_zenoh_args(p)
    args = p.parse_args()

    tracker = RobotTag()
    geometry = load_geometry()
    print(f"tag_tracker: camera nadir ({tracker.nadir[0]:.2f}, {tracker.nadir[1]:.2f}) m, "
          f"height {tracker.camera_height:.2f} m")
    if "tag_height_m" not in geometry and "tag_side_m" not in geometry:
        print("  WARNING: tag height and printed tag size not measured; assuming a 75 mm tag. "
              "Measure them (see calibrate_robot.py) or positions can be off by several cm.")
    if "tag_to_base_m" not in geometry:
        print("  WARNING: tag-to-base offset not calibrated; publishing the tag position as the robot position. "
              "Run calibrate_robot.py spin.")

    lock = threading.Lock()
    latest = {"image": None}

    def on_image(sample):
        with lock:
            latest["image"] = (bytes(sample.payload.to_bytes()), sample.attachment)

    session = bus.open_session(args)
    sub = session.declare_subscriber(bus.key("overhead/image"), on_image)
    pub = session.declare_publisher(bus.key("loc/tag_pose"))
    viz = bus.ViewPublisher(session, "tag_tracker") if args.viz else None

    last_drift, last_report, seen, frames = 0.0, time.time(), 0, 0
    try:
        while True:
            with lock:
                item, latest["image"] = latest["image"], None
            if item is None:
                time.sleep(0.003)
                continue
            frame, meta = bus.decode_jpeg(*item)
            stamp = meta.get("stamp", time.time())
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            tags = tracker.detect(gray)
            if stamp - last_drift >= DRIFT_PERIOD_S:
                tracker.update_drift(tags)
                last_drift = stamp
            frames += 1
            corners, pose = tags.get(ROBOT_ID), None
            if corners is not None:
                pose = tracker.pose(corners)
                pub.put(bus.dumps({"stamp": stamp, "seq": meta.get("seq"), **pose}))
                seen += 1
            if time.time() - last_report >= 10:
                print(f"  robot tag in {seen}/{frames} frames"
                      + (f" | last pose x {pose['x']:.3f} y {pose['y']:.3f} th {np.degrees(pose['theta']):+.1f} deg"
                         if pose else ""))
                last_report, seen, frames = time.time(), 0, 0
            if viz is not None and viz.due():
                viz.put(draw(frame, corners, pose))
            if args.view:
                cv2.imshow("tag_tracker", draw(frame, corners, pose))
                if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                    break
    except KeyboardInterrupt:
        pass
    finally:
        sub.undeclare()
        session.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
