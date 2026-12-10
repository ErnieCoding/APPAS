"""Viewing pose + wrist camera ArUco calibration for the SO-101 arm.

Shows a live 640x480 wrist-camera preview with ArUco detection while you pose
the arm above `pdfs/focus_chart.pdf`, then runs `solvePnP` on DICT_4X4_50 ArUco tags
using the SO-101 intrinsics from `manipulation_calib.json`.
"""
import json
import pathlib
import threading
from datetime import datetime

import cv2
import numpy as np

from manipulation.kinematics import forward_kinematics
from manipulation_calibration.home_calibration import read_joints

ROOT = pathlib.Path(__file__).resolve().parent.parent
CALIB_PATH = pathlib.Path(__file__).with_name("manipulation_calib.json")


def _intrinsics() -> dict:
    return json.loads(CALIB_PATH.read_text())["wrist_camera_intrinsics"]


def _open_camera(camera_dev: str) -> cv2.VideoCapture:
    cap = cv2.VideoCapture(camera_dev, cv2.CAP_V4L2)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open wrist camera: {camera_dev}")
    return cap


def _preview_loop(
    camera_dev: str,
    tag_id: int,
    tag_size_m: float,
    stop_event: threading.Event,
) -> None:
    intr = _intrinsics()
    camera_matrix = np.array(intr["camera_matrix"], dtype=np.float64)
    dist_coeffs = np.array(intr["dist_coeffs"], dtype=np.float64)
    half = tag_size_m / 2.0
    obj_pts = np.array(
        [[-half, half, 0.0], [half, half, 0.0], [half, -half, 0.0], [-half, -half, 0.0]],
        dtype=np.float64,
    )

    aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    detector = cv2.aruco.ArucoDetector(aruco_dict, cv2.aruco.DetectorParameters())
    cap = _open_camera(camera_dev)
    win = "Viewing Pose Preview (press ENTER in terminal)"
    try:
        while not stop_event.is_set():
            ok, frame = cap.read()
            if not ok or frame is None:
                continue
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            corners, ids, _ = detector.detectMarkers(gray)
            found = False
            z_cm, dist_cm = None, None
            if ids is not None:
                cv2.aruco.drawDetectedMarkers(frame, corners, ids)
                for c, mid in zip(corners, ids.flatten().tolist()):
                    if mid != tag_id:
                        continue
                    found = True
                    img_pts = c.reshape(4, 2).astype(np.float64)
                    ok_pnp, _, tvec = cv2.solvePnP(
                        obj_pts, img_pts, camera_matrix, dist_coeffs, flags=cv2.SOLVEPNP_IPPE_SQUARE
                    )
                    if ok_pnp:
                        z_cm = float(tvec[2, 0]) * 100.0
                        dist_cm = float(np.linalg.norm(tvec)) * 100.0
                        break
            sharpness = cv2.Laplacian(gray, cv2.CV_64F).var()
            status = (
                f"ArUco {tag_id}: Z={z_cm:.1f}cm  Dist={dist_cm:.1f}cm  Sharp={sharpness:5.1f}"
                if found and z_cm is not None
                else f"ArUco {tag_id}: --  Sharp={sharpness:5.1f}"
            )
            cv2.putText(
                frame,
                status,
                (10, 28),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (0, 255, 0) if found else (0, 180, 255),
                2,
            )
            cv2.imshow(win, frame)
            cv2.waitKey(1)
    finally:
        cap.release()
        cv2.destroyWindow(win)
        cv2.waitKey(1)


def capture_and_detect_aruco(
    camera_dev: str,
    robot,
    num_retries: int,
    tag_id: int = 42,
    tag_size_m: float = 0.035,
) -> tuple[list[dict], np.ndarray, np.ndarray, dict]:
    """Capture 640x480 from `camera_dev` and estimate 3D pose of `tag_id`."""
    intr = _intrinsics()
    camera_matrix = np.array(intr["camera_matrix"], dtype=np.float64)
    dist_coeffs = np.array(intr["dist_coeffs"], dtype=np.float64)

    cap = _open_camera(camera_dev)
    try:
        for _ in range(10):
            cap.read()
        ok, frame = cap.read()
        if not ok or frame is None:
            raise RuntimeError(f"Failed to read frame from {camera_dev}")
        joints = read_joints(robot, num_retries)
    finally:
        cap.release()

    raw = frame.copy()
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    detector = cv2.aruco.ArucoDetector(aruco_dict, cv2.aruco.DetectorParameters())
    corners, ids, _ = detector.detectMarkers(gray)

    half = tag_size_m / 2.0
    obj_pts = np.array(
        [[-half, half, 0.0], [half, half, 0.0], [half, -half, 0.0], [-half, -half, 0.0]],
        dtype=np.float64,
    )

    detections: list[dict] = []
    if ids is not None:
        cv2.aruco.drawDetectedMarkers(frame, corners, ids)
        for c, mid in zip(corners, ids.flatten().tolist()):
            if mid != tag_id:
                continue
            img_pts = c.reshape(4, 2).astype(np.float64)
            px_side = float(np.linalg.norm(img_pts[0] - img_pts[1]))
            ok_pnp, rvec, tvec = cv2.solvePnP(
                obj_pts, img_pts, camera_matrix, dist_coeffs, flags=cv2.SOLVEPNP_IPPE_SQUARE
            )
            if ok_pnp:
                detections.append(
                    {
                        "id": int(mid),
                        "px_side": round(px_side, 1),
                        "tvec_m": [round(float(v), 4) for v in tvec.flatten()],
                        "rvec_rad": [round(float(v), 4) for v in rvec.flatten()],
                        "distance_m": round(float(np.linalg.norm(tvec)), 4),
                    }
                )
    return detections, frame, raw, joints


def calibrate_view(
    robot,
    num_retries: int,
    offsets: dict[str, float],
    camera_dev: str,
    tag_id: int = 42,
    tag_size_m: float = 0.035,
    interactive: bool = True,
) -> tuple[dict, np.ndarray]:
    """Show live camera preview while user poses arm, then record pose & ArUco PnP."""
    if interactive:
        stop_event = threading.Event()
        preview_thread = threading.Thread(
            target=_preview_loop, args=(camera_dev, tag_id, tag_size_m, stop_event), daemon=True
        )
        preview_thread.start()
        try:
            print(
                f"\n[Step 2/2] Move arm to VIEWING pose above calibration sheet "
                f"(ArUco ID {tag_id} in focus), then press ENTER..."
            )
            input()
        finally:
            stop_event.set()
            preview_thread.join(timeout=2.0)

    detections, vis, raw, view_joints = capture_and_detect_aruco(
        camera_dev, robot, num_retries, tag_id=tag_id, tag_size_m=tag_size_m
    )
    view_frames = forward_kinematics(view_joints, joint_offsets_degrees=offsets)
    session = CALIB_PATH.parent / "view_sessions" / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    session.mkdir(parents=True)
    if not cv2.imwrite(str(session / "view.png"), raw):
        raise OSError(f"Failed to save view image to {session}")
    (session / "pose.json").write_text(json.dumps({
        "image": "view.png", "joints": view_joints, "t_bw": view_frames["wrist_roll"].tolist(),
        "intrinsics": _intrinsics(), "detections": detections,
    }, indent=2) + "\n")

    if not detections:
        print(f"  WARNING: No ArUco ID {tag_id} detected in frame! Saving pose anyway.")
    else:
        for d in detections:
            print(
                f"  ArUco ID {d['id']}: px_side={d['px_side']}px, "
                f"z={d['tvec_m'][2]*100:.2f}cm, dist={d['distance_m']*100:.2f}cm"
            )

    return {
        "view_capture": str(session.relative_to(CALIB_PATH.parent) / "pose.json"),
        "view_joints": {k: round(v, 2) for k, v in view_joints.items()},
        "view_wrist_roll_xyz_m": [round(float(v), 4) for v in view_frames["wrist_roll"][:3, 3]],
        "view_gripper_tip_xyz_m": [round(float(v), 4) for v in view_frames["gripper_tip"][:3, 3]],
        "tag_id": tag_id,
        "tag_size_m": tag_size_m,
        "aruco_detections": detections,
    }, vis
