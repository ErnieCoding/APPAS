"""Unified SO-101 calibration: intrinsics, home, viewing pose, speed, then hand-eye.

Reuses accepted SO-101 intrinsics unless --redo-intrinsics is passed. Use the
checkerboard for intrinsics, focus chart for the view pose, and fixed 6x4
GridBoard for hand-eye. Press Space for each hand-eye pose and S to solve.
Images and pose records are archived alongside manipulation_calib.json.

Usage:
    uv run python manipulation_calibration/calibrate.py --port /dev/ttyACM0 --wrist-camera /dev/video0

Afterward, tune & save `grasp_params` (`grasp_z_mm`, `hover_above_grasp_mm`, `left_bias_mm`, `gripper_open`) via:
    uv run python manipulation_calibration/grasp_calibration.py --standalone
"""
import argparse
import datetime
import json
import pathlib
import subprocess
import sys

import cv2

ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig
from lerobot.utils.constants import HF_LEROBOT_CALIBRATION, ROBOTS
from manipulation.kinematics import forward_kinematics
from manipulation_calibration.home_calibration import calibrate_home, read_joints
from manipulation_calibration.speed_calibration import calibrate_speed
from manipulation_calibration.view_calibration import calibrate_view

OUT_PATH = pathlib.Path(__file__).resolve().parent / "manipulation_calib.json"


def _prompt_skip(label: str, has_existing: bool) -> bool:
    hint = "ENTER to calibrate, or 's' + ENTER to skip (keep existing)" if has_existing else "ENTER to calibrate, or 's' + ENTER to skip"
    return input(f"\n[{label}] Press {hint}: ").strip().lower() == "s"


def _calibrate_named_pose(
    robot: SO101Follower,
    num_read_retries: int,
    key: str,
    label: str,
    offsets: dict[str, float],
) -> dict:
    print(f"\n=== {label} ===")
    print("Torque OFF. Move the arm over the", label.lower(), "pose.")
    input("Press ENTER to capture: ")
    joints = read_joints(robot, num_read_retries)
    fk = forward_kinematics(joints, joint_offsets_degrees=offsets)
    tip_xyz = [round(float(v), 4) for v in fk["gripper_tip"][:3, 3]]
    print("  joints:", joints)
    print("  gripper_tip xyz (m):", tip_xyz)
    return {
        f"{key}_joints": joints,
        f"{key}_gripper_tip_xyz_m": tip_xyz,
    }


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
    p.add_argument("--redo-intrinsics", action="store_true", help="capture a new checkerboard dataset")
    p.add_argument("--poses-only", action="store_true", help="only set poses (home, view, bolt bucket, nut bucket) with skip option")
    args = p.parse_args()

    robot_id = args.id or _find_follower_id()
    data = json.loads(OUT_PATH.read_text()) if OUT_PATH.exists() else {}
    intr = data.get("wrist_camera_intrinsics", {})
    if not args.poses_only and (args.redo_intrinsics or intr.get("verdict") != "OK to use"):
        subprocess.run([sys.executable, str(OUT_PATH.parent / "camera_intrinsics.py"),
                        "--wrist-camera", args.wrist_camera, "--auto", "--fresh"], check=True)
        data = json.loads(OUT_PATH.read_text()) if OUT_PATH.exists() else {}
        updated = data.get("wrist_camera_intrinsics", {})
        if updated == intr or updated.get("verdict") != "OK to use":
            raise SystemExit("No new accepted SO-101 intrinsics; stopping before arm calibration.")
    cfg = SO101FollowerConfig(port=args.port, id=robot_id, use_degrees=True)
    robot = SO101Follower(cfg)
    robot.connect(calibrate=False)
    robot.bus.disable_torque()

    vis = None
    try:
        if _prompt_skip("Home pose", "home_joints" in data):
            if "home_joints" not in data:
                raise SystemExit("Cannot skip Home pose: no existing home_joints saved.")
            home_data = {
                "home_joints": data["home_joints"],
                "joint_offsets_degrees": data.get("joint_offsets_degrees", {}),
            }
        else:
            home_data = calibrate_home(robot, cfg.num_read_retries, interactive=True)
            # Home only measures wrist_roll; keep the other joints' offsets (from refit_handeye.py)
            home_data["joint_offsets_degrees"] = {
                **data.get("joint_offsets_degrees", {}),
                **home_data["joint_offsets_degrees"],
            }

        offsets = home_data["joint_offsets_degrees"]
        if _prompt_skip("View pose", "view_joints" in data):
            if "view_joints" not in data:
                raise SystemExit("Cannot skip View pose: no existing view_joints saved.")
            view_data = {"view_joints": data["view_joints"]}
        else:
            view_data, vis = calibrate_view(
                robot,
                cfg.num_read_retries,
                offsets,
                args.wrist_camera,
                tag_id=args.tag_id,
                tag_size_m=args.tag_size,
                interactive=True,
            )

        bolt_data = (
            {}
            if _prompt_skip("Bolt bucket pose", "bolt_bucket_joints" in data)
            else _calibrate_named_pose(robot, cfg.num_read_retries, "bolt_bucket", "Bolt bucket", offsets)
        )
        nut_data = (
            {}
            if _prompt_skip("Nut bucket pose", "nut_bucket_joints" in data)
            else _calibrate_named_pose(robot, cfg.num_read_retries, "nut_bucket", "Nut bucket", offsets)
        )

        speed_data = (
            {}
            if args.poses_only
            else calibrate_speed(
                robot,
                cfg.num_read_retries,
                home_data["home_joints"],
                view_data["view_joints"],
            )
        )
    finally:
        robot.disconnect()

    tmp_dir = ROOT / "tmp"
    if vis is not None and tmp_dir.is_dir():
        cv2.imwrite(str(tmp_dir / "view_calib_check.jpg"), vis)

    data = {
        **data,
        "date": datetime.datetime.now().isoformat(timespec="seconds"),
        **home_data,
        **view_data,
        **bolt_data,
        **nut_data,
        **speed_data,
    }
    OUT_PATH.write_text(json.dumps(data, indent=2) + "\n")
    print(f"\nSaved {OUT_PATH}")
    if args.poses_only:
        return
    print("Place the fixed 6x4 GridBoard for hand-eye capture.", flush=True)
    subprocess.run([sys.executable, str(OUT_PATH.parent / "camera_extrinsics.py"),
                    "--id", robot_id, "--port", args.port, "--wrist-camera", args.wrist_camera,
                    "--min-tags", "6"], check=True)


if __name__ == "__main__":
    main()
