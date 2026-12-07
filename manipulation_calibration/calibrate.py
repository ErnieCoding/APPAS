"""Unified manipulation calibration script (home pose + viewing pose & ArUco).

Runs:
  1. `home_calibration.calibrate_home` (resting pose + wrist_roll offset)
  2. `view_calibration.calibrate_view` (viewing pose + wrist camera ArUco check)
  3. `speed_calibration.calibrate_speed` (tune rapid_pose_transition_speed_deg_s)

Saves `manipulation_calibration/manipulation_calib.json`.

Usage:
    uv run python manipulation_calibration/calibrate.py --port /dev/ttyACM0 --wrist-camera /dev/video0
"""
import argparse
import datetime
import json
import pathlib
import sys

import cv2

ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig
from lerobot.utils.constants import HF_LEROBOT_CALIBRATION, ROBOTS
from manipulation_calibration.home_calibration import calibrate_home
from manipulation_calibration.speed_calibration import calibrate_speed
from manipulation_calibration.view_calibration import calibrate_view

OUT_PATH = pathlib.Path(__file__).resolve().parent / "manipulation_calib.json"


def _find_follower_id() -> str:
    folder = HF_LEROBOT_CALIBRATION / ROBOTS / "so_follower"
    ids = sorted(p.stem for p in folder.glob("*.json"))
    if len(ids) != 1:
        raise SystemExit(f"Pass --id: found calibrations {ids or 'none'} in {folder}")
    return ids[0]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--port", default="/dev/ttyACM0", help="SO-101 serial port")
    p.add_argument("--id", default=None, help="LeRobot calibration id (default: auto-detect)")
    p.add_argument("--wrist-camera", default="/dev/video0", help="wrist camera device")
    p.add_argument("--tag-id", type=int, default=42, help="ArUco DICT_4X4_50 tag ID")
    p.add_argument(
        "--tag-size",
        "--aruco-size",
        dest="tag_size",
        type=float,
        default=0.035,
        help="ArUco tag square side length in meters (default: 0.035 m / 35 mm)",
    )
    args = p.parse_args()

    robot_id = args.id or _find_follower_id()
    cfg = SO101FollowerConfig(port=args.port, id=robot_id, use_degrees=True)
    robot = SO101Follower(cfg)
    robot.connect(calibrate=False)
    robot.bus.disable_torque()

    try:
        home_data = calibrate_home(robot, cfg.num_read_retries, interactive=True)
        view_data, vis = calibrate_view(
            robot,
            cfg.num_read_retries,
            home_data["joint_offsets_degrees"],
            args.wrist_camera,
            tag_id=args.tag_id,
            tag_size_m=args.tag_size,
            interactive=True,
        )
        speed_data = calibrate_speed(
            robot,
            cfg.num_read_retries,
            home_data["home_joints"],
            view_data["view_joints"],
        )
    finally:
        robot.disconnect()

    tmp_dir = ROOT / "tmp"
    if tmp_dir.is_dir():
        cv2.imwrite(str(tmp_dir / "view_calib_check.jpg"), vis)

    data = {
        "date": datetime.datetime.now().isoformat(timespec="seconds"),
        **home_data,
        **view_data,
        **speed_data,
    }
    OUT_PATH.write_text(json.dumps(data, indent=2) + "\n")
    print(f"\nSaved {OUT_PATH}")


if __name__ == "__main__":
    main()
