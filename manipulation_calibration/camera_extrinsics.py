"""Multi-pose eye-in-hand calibration for `T_wrist_roll_camera` using the 6x4 ArUco GridBoard.

Print `manipulation_calibration/pdfs/handeye_board.pdf` at 100% scale and keep it flat
and stationary. With torque OFF, move the arm to 12-20 varied poses (sweep
`wrist_roll`, then tilt/pan in multiple directions) where at least 2 board tags
are visible, pressing SPACE to capture each pose.
Every accepted pose is saved immediately as a raw PNG and matching JSON in a
new manipulation_calibration/handeye_sessions/ directory per run. Undo marks
the JSON as excluded without deleting the frame. Quitting keeps all saved poses.

Displays live AX=XB observability metrics (relative rotation axes, `sigma_min` of
stacked `R_rel - I`, and observed-centroid depth) as operator prompts, solves
`T_wrist_roll_camera` across multiple `cv2.calibrateHandEye` methods, refines via
2D corner reprojection, rejects outliers, and reports board-center drift in mm.

Usage:
    uv run python manipulation_calibration/camera_extrinsics.py --port /dev/ttyACM0 --wrist-camera /dev/video0
"""
import argparse
import json
import pathlib
import sys
from datetime import datetime

import cv2
import numpy as np
from scipy.optimize import least_squares

ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig
from lerobot.utils.constants import HF_LEROBOT_CALIBRATION, ROBOTS
from manipulation.kinematics import forward_kinematics
from manipulation_calibration.home_calibration import read_joints
from manipulation_calibration.make_handeye_board import COLS, GAP_MM, ROWS, TAG_MM, build_gridboard

CALIB_PATH = ROOT / "manipulation_calibration" / "manipulation_calib.json"


def _save_pose(session: pathlib.Path, number: int, frame: np.ndarray, capture: dict) -> pathlib.Path:
    image = session / f"pose_{number:04d}.png"
    if not cv2.imwrite(str(image), frame):
        raise OSError(f"Failed to save {image}")
    record = {k: v.tolist() if isinstance(v, np.ndarray) else v for k, v in capture.items()}
    record["image"] = image.name
    metadata = image.with_suffix(".json")
    pending = metadata.with_suffix(".json.part")
    pending.write_text(json.dumps(record) + "\n")
    pending.replace(metadata)
    return metadata


def _find_follower_id() -> str:
    folder = HF_LEROBOT_CALIBRATION / ROBOTS / "so_follower"
    ids = sorted(p.stem for p in folder.glob("*.json"))
    if len(ids) != 1:
        raise SystemExit(f"Pass --id: found calibrations {ids or 'none'} in {folder}")
    return ids[0]


def _rt_to_4x4(R: np.ndarray, t: np.ndarray) -> np.ndarray:
    m = np.eye(4, dtype=np.float64)
    m[:3, :3] = R
    m[:3, 3] = t.reshape(3)
    return m


def _observability_metrics(captures: list[dict]) -> dict:
    """Compute AX=XB rotation-axis diversity, sigma_min(R_rel - I), and depth spread."""
    if len(captures) < 2:
        depths = [c["centroid_z_cm"] for c in captures]
        return {
            "n_poses": len(captures),
            "max_turn_deg": 0.0,
            "axis_sep_deg": 0.0,
            "sigma_min": 0.0,
            "cond": float("inf"),
            "min_depth_cm": min(depths) if depths else 0.0,
            "max_depth_cm": max(depths) if depths else 0.0,
        }

    axes = []
    blocks = []
    max_turn = 0.0
    for i in range(len(captures)):
        for j in range(i + 1, len(captures)):
            r_rel = captures[i]["t_bw"][:3, :3].T @ captures[j]["t_bw"][:3, :3]
            rvec, _ = cv2.Rodrigues(r_rel)
            angle_rad = float(np.linalg.norm(rvec))
            angle_deg = float(np.degrees(angle_rad))
            max_turn = max(max_turn, angle_deg)
            blocks.append(r_rel - np.eye(3))
            if angle_deg >= 20.0 and angle_rad > 1e-6:
                axes.append((rvec.flatten() / angle_rad))

    axis_sep = 0.0
    for a_idx in range(len(axes)):
        for b_idx in range(a_idx + 1, len(axes)):
            dot = float(np.clip(abs(np.dot(axes[a_idx], axes[b_idx])), 0.0, 1.0))
            axis_sep = max(axis_sep, float(np.degrees(np.arccos(dot))))

    stacked = np.vstack(blocks)
    svals = np.linalg.svd(stacked, compute_uv=False)
    sigma_min = float(svals[-1])
    cond = float(svals[0] / max(sigma_min, 1e-9))
    depths = [c["centroid_z_cm"] for c in captures]
    return {
        "n_poses": len(captures),
        "max_turn_deg": max_turn,
        "axis_sep_deg": axis_sep,
        "sigma_min": sigma_min,
        "cond": cond,
        "min_depth_cm": min(depths),
        "max_depth_cm": max(depths),
    }


def _checklist_items(obs: dict) -> list[tuple[str, bool]]:
    return [
        (f">=12 poses ({obs['n_poses']}/12)", obs["n_poses"] >= 12),
        (f"Turn >=20d ({obs['max_turn_deg']:.0f}d)", obs["max_turn_deg"] >= 20.0),
        (f"2 axes >=30d ({obs['axis_sep_deg']:.0f}d)", obs["axis_sep_deg"] >= 30.0),
        (f"smin >=0.25 ({obs['sigma_min']:.2f})", obs["sigma_min"] >= 0.25),
        (f"Near <14cm ({obs['min_depth_cm']:.1f})", obs["n_poses"] > 0 and obs["min_depth_cm"] < 14.0),
        (f"Far >18cm ({obs['max_depth_cm']:.1f})", obs["n_poses"] > 0 and obs["max_depth_cm"] > 18.0),
    ]


def _solve_board_hand_eye(
    captures: list[dict],
    camera_matrix: np.ndarray,
    dist_coeffs: np.ndarray,
) -> tuple[np.ndarray, float, list[float], np.ndarray]:
    """Try multiple Hand-Eye initializations, pick best, and refine via 2D reprojection."""
    r_g2b = [c["t_bw"][:3, :3] for c in captures]
    t_g2b = [c["t_bw"][:3, 3] for c in captures]
    r_t2c = [c["t_cb"][:3, :3] for c in captures]
    t_t2c = [c["t_cb"][:3, 3] for c in captures]

    methods = (
        cv2.CALIB_HAND_EYE_PARK,
        cv2.CALIB_HAND_EYE_TSAI,
        cv2.CALIB_HAND_EYE_HORAUD,
        cv2.CALIB_HAND_EYE_DANIILIDIS,
    )

    def eval_reproj_rms(t_wc: np.ndarray, t_bb: np.ndarray) -> float:
        t_wc_inv = np.linalg.inv(t_wc)
        sq = []
        for c in captures:
            t_cb = t_wc_inv @ np.linalg.inv(c["t_bw"]) @ t_bb
            rvec, _ = cv2.Rodrigues(t_cb[:3, :3])
            proj, _ = cv2.projectPoints(c["obj_pts"], rvec, t_cb[:3, 3], camera_matrix, dist_coeffs)
            sq.append(((proj.reshape(-1, 2) - c["img_pts"]) ** 2).flatten())
        return float(np.sqrt(np.mean(np.concatenate(sq))))

    best_init = None
    best_rms = float("inf")
    for m in methods:
        try:
            r_cg, t_cg = cv2.calibrateHandEye(r_g2b, t_g2b, r_t2c, t_t2c, method=m)
            t_wc0 = _rt_to_4x4(r_cg, t_cg)
            board_poses = [c["t_bw"] @ t_wc0 @ c["t_cb"] for c in captures]
            t_bb0 = _rt_to_4x4(board_poses[0][:3, :3], np.mean([T[:3, 3] for T in board_poses], axis=0))
            rms0 = eval_reproj_rms(t_wc0, t_bb0)
            if np.isfinite(rms0) and rms0 < best_rms:
                best_rms = rms0
                best_init = (t_wc0, t_bb0)
        except Exception:
            continue

    if best_init is None:
        raise RuntimeError("All calibrateHandEye methods failed")

    t_wc0, t_bb0 = best_init
    r_wc0, _ = cv2.Rodrigues(t_wc0[:3, :3])
    r_bb0, _ = cv2.Rodrigues(t_bb0[:3, :3])
    x0 = np.concatenate([r_wc0.flatten(), t_wc0[:3, 3], r_bb0.flatten(), t_bb0[:3, 3]])

    def residuals(x: np.ndarray) -> np.ndarray:
        r_wc, _ = cv2.Rodrigues(x[0:3])
        t_wc_inv = np.linalg.inv(_rt_to_4x4(r_wc, x[3:6]))
        r_bb, _ = cv2.Rodrigues(x[6:9])
        t_bb = _rt_to_4x4(r_bb, x[9:12])
        errs = []
        for c in captures:
            t_cb = t_wc_inv @ np.linalg.inv(c["t_bw"]) @ t_bb
            rvec, _ = cv2.Rodrigues(t_cb[:3, :3])
            proj, _ = cv2.projectPoints(c["obj_pts"], rvec, t_cb[:3, 3], camera_matrix, dist_coeffs)
            errs.append((proj.reshape(-1, 2) - c["img_pts"]).flatten())
        return np.concatenate(errs)

    sol = least_squares(residuals, x0, method="lm")
    r_wc, _ = cv2.Rodrigues(sol.x[0:3])
    r_bb, _ = cv2.Rodrigues(sol.x[6:9])
    t_wc = _rt_to_4x4(r_wc, sol.x[3:6])
    t_bb = _rt_to_4x4(r_bb, sol.x[9:12])

    per_pose_rms = []
    offset = 0
    for c in captures:
        n = len(c["img_pts"]) * 2
        per_pose_rms.append(float(np.sqrt(np.mean(sol.fun[offset : offset + n] ** 2))))
        offset += n
    rms_px = float(np.sqrt(np.mean(sol.fun ** 2)))
    return t_wc, rms_px, per_pose_rms, t_bb


def _board_consistency(captures: list[dict], t_wc: np.ndarray, tag_size_m: float, gap_m: float) -> tuple[float, float, float]:
    """Return (center_rms_mm, center_max_mm, normal_max_deg) of inferred board poses in base."""
    bw = (COLS * tag_size_m + (COLS - 1) * gap_m) / 2.0
    bh = (ROWS * tag_size_m + (ROWS - 1) * gap_m) / 2.0
    center_local = np.array([bw, bh, 0.0, 1.0])

    centers = []
    normals = []
    for c in captures:
        t_bb = c["t_bw"] @ t_wc @ c["t_cb"]
        centers.append((t_bb @ center_local)[:3])
        normals.append(t_bb[:3, 2])

    centers_arr = np.array(centers)
    mean_c = centers_arr.mean(axis=0)
    dists_mm = np.linalg.norm(centers_arr - mean_c, axis=1) * 1000.0

    normals_arr = np.array(normals)
    mean_n = normals_arr.mean(axis=0)
    mean_n /= np.linalg.norm(mean_n)
    ang_deg = np.degrees(np.arccos(np.clip(normals_arr @ mean_n, -1.0, 1.0)))
    return float(np.sqrt(np.mean(dists_mm ** 2))), float(dists_mm.max()), float(ang_deg.max())


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--port", default="/dev/ttyACM0")
    p.add_argument("--id", default=None)
    p.add_argument("--wrist-camera", default="/dev/video0")
    p.add_argument("--tag-size", type=float, default=TAG_MM / 1000.0, help="GridBoard tag square side in meters")
    p.add_argument("--tag-gap", type=float, default=GAP_MM / 1000.0, help="GridBoard gap between tags in meters")
    p.add_argument("--min-tags", type=int, default=2, help="minimum visible board tags per capture")
    p.add_argument("--min-sharpness", type=float, default=20.0, help="reject blurry frames below this Laplacian var")
    p.add_argument("--max-reproj-px", type=float, default=7.0, help="maximum RMS to save a fit and floor for per-pose outlier rejection (default: 7 px)")
    args = p.parse_args()

    calib = json.loads(CALIB_PATH.read_text()) if CALIB_PATH.exists() else {}
    intr = calib.get("wrist_camera_intrinsics")
    if not intr:
        raise SystemExit("Run `uv run python manipulation_calibration/camera_intrinsics.py` first to calibrate wrist_camera_intrinsics.")
    camera_matrix = np.array(intr["camera_matrix"], dtype=np.float64)
    dist_coeffs = np.array(intr["dist_coeffs"], dtype=np.float64)

    board, aruco_dict = build_gridboard(tag_size_m=args.tag_size, gap_m=args.tag_gap)
    detector = cv2.aruco.ArucoDetector(aruco_dict, cv2.aruco.DetectorParameters())
    board_ids = set(board.getIds().flatten().tolist())

    session = CALIB_PATH.parent / "handeye_sessions" / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    session.mkdir(parents=True)
    (session / "intrinsics.json").write_text(json.dumps(intr, indent=2) + "\n")
    print(f"Saving accepted frames and pose records to {session}", flush=True)
    pose_files = []
    next_number = 1

    robot_id = args.id or _find_follower_id()
    cfg = SO101FollowerConfig(port=args.port, id=robot_id, use_degrees=True)
    robot = SO101Follower(cfg)
    robot.connect(calibrate=False)
    robot.bus.disable_torque()

    cap = cv2.VideoCapture(args.wrist_camera, cv2.CAP_V4L2)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    if not cap.isOpened():
        robot.disconnect()
        raise SystemExit(f"Cannot open camera {args.wrist_camera}")

    captures: list[dict] = []
    obs = _observability_metrics(captures)
    print("Torque OFF. Capture varied poses viewing the 6x4 GridBoard (SPACE=cap, u=undo, s/ENTER=solve, q/ESC=quit):")

    try:
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                continue
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
            corners, ids, _ = detector.detectMarkers(gray)

            n_board_tags = 0
            b_corners, b_ids = [], []
            if ids is not None:
                cv2.aruco.drawDetectedMarkers(frame, corners, ids)
                for c, mid in zip(corners, ids.flatten().tolist()):
                    if mid in board_ids:
                        b_corners.append(c)
                        b_ids.append(mid)
                n_board_tags = len(b_ids)

            sharp_ok = sharpness >= args.min_sharpness
            tags_ok = n_board_tags >= args.min_tags
            items = _checklist_items(obs)
            done_cnt = sum(1 for _, met in items if met)
            status = f"Poses:{len(captures)} ({done_cnt}/6) | Tags:{n_board_tags}/{len(board_ids)} S:{sharpness:.0f}"
            keys_hint = "SPACE=cap  u=undo  s/ENTER=solve  q/ESC=quit"
            col = (0, 255, 0) if (sharp_ok and tags_ok) else (0, 180, 255)
            cv2.putText(frame, status, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 2)
            cv2.putText(frame, keys_hint, (10, 44), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (220, 220, 220), 1)
            for idx_c, (label, met) in enumerate(items):
                mark = "[x]" if met else "[ ]"
                c_col = (0, 230, 0) if met else (190, 190, 190)
                cv2.putText(frame, f"{mark} {label}", (10, 68 + idx_c * 20), cv2.FONT_HERSHEY_SIMPLEX, 0.44, c_col, 1)
            cv2.imshow("Hand-Eye GridBoard", frame)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                raise SystemExit("Aborted.")
            if key in (ord("u"), 8):
                if captures:
                    metadata = pose_files[-1]
                    metadata.rename(metadata.with_suffix(".undone.json"))
                    pose_files.pop()
                    captures.pop()
                    obs = _observability_metrics(captures)
                    print(f"  Undid last capture (remaining: {len(captures)}, smin={obs['sigma_min']:.2f})")
                continue
            if key in (ord("s"), 13):
                if len(captures) < 4:
                    print("  Need at least 4 poses before solving!")
                    continue
                break
            if key == ord(" "):
                if not sharp_ok:
                    print(f"  Rejected blurry frame (sharpness={sharpness:.1f} < {args.min_sharpness})")
                    continue
                j_before = read_joints(robot, cfg.num_read_retries)
                for _ in range(2):
                    cap.read()
                ok_f, f_fresh = cap.read()
                j_after = read_joints(robot, cfg.num_read_retries)
                if not ok_f or f_fresh is None:
                    continue
                max_slip = max(abs(j_after[k] - j_before[k]) for k in j_before if k != "gripper")
                if max_slip > 0.5:
                    print(f"  Rejected: arm moved during capture (max_slip={max_slip:.2f} deg)")
                    continue
                g_fresh = cv2.cvtColor(f_fresh, cv2.COLOR_BGR2GRAY)
                c_fresh, i_fresh, _ = detector.detectMarkers(g_fresh)
                b_corners, b_ids = [], []
                if i_fresh is not None:
                    for c, mid in zip(c_fresh, i_fresh.flatten().tolist()):
                        if mid in board_ids:
                            b_corners.append(c)
                            b_ids.append(mid)
                n_board_tags = len(b_ids)
                if n_board_tags < args.min_tags:
                    print(f"  Rejected: saw {n_board_tags} board tags (need >= {args.min_tags})")
                    continue

                obj_pts, img_pts = board.matchImagePoints(b_corners, np.array(b_ids, dtype=np.int32))
                ok_pnp, rvec, tvec = cv2.solvePnP(obj_pts, img_pts, camera_matrix, dist_coeffs)
                if not ok_pnp:
                    print("  Rejected: solvePnP failed.")
                    continue
                pnp_proj, _ = cv2.projectPoints(obj_pts, rvec, tvec, camera_matrix, dist_coeffs)
                pnp_rms = float(np.sqrt(np.mean((pnp_proj.reshape(-1, 2) - img_pts.reshape(-1, 2)) ** 2)))

                joints = {k: 0.5 * (j_before[k] + j_after[k]) for k in j_before}
                t_bw = forward_kinematics(joints)["wrist_roll"]
                R_cb, _ = cv2.Rodrigues(rvec)
                obj_arr = obj_pts.reshape(-1, 3).astype(np.float64)
                centroid_cam = R_cb @ obj_arr.mean(axis=0) + tvec.flatten()
                centroid_z_cm = float(centroid_cam[2]) * 100.0

                captures.append(
                    {
                        "joints": joints,
                        "tag_ids": b_ids,
                        "t_bw": t_bw,
                        "t_cb": _rt_to_4x4(R_cb, tvec),
                        "obj_pts": obj_arr,
                        "img_pts": img_pts.reshape(-1, 2).astype(np.float64),
                        "centroid_z_cm": centroid_z_cm,
                    }
                )
                pose_files.append(_save_pose(session, next_number, f_fresh, captures[-1]))
                next_number += 1
                obs = _observability_metrics(captures)
                print(
                    f"  Captured #{len(captures)} ({n_board_tags} tags, pnp={pnp_rms:.2f}px, z={centroid_z_cm:.1f}cm, "
                    f"axes_sep={obs['axis_sep_deg']:.0f}d, smin={obs['sigma_min']:.2f})"
                )
    finally:
        cap.release()
        cv2.destroyAllWindows()
        robot.disconnect()

    replay_path = ROOT / "tmp" / "handeye_captures.json"
    replay_path.parent.mkdir(parents=True, exist_ok=True)
    replay_path.write_text(
        json.dumps(
            [
                {
                    "joints": c["joints"],
                    "tag_ids": c["tag_ids"],
                    "obj_pts": c["obj_pts"].tolist(),
                    "img_pts": c["img_pts"].tolist(),
                }
                for c in captures
            ]
        )
    )
    print(f"Saved {len(captures)} raw captures to {replay_path}")

    t_wc, rms, pose_rms, _ = _solve_board_hand_eye(captures, camera_matrix, dist_coeffs)
    if len(captures) > 6:
        med = float(np.median(pose_rms))
        thresh = max(2.2 * med, args.max_reproj_px)
        keep = [i for i, e in enumerate(pose_rms) if e <= thresh]
        if 4 <= len(keep) < len(captures):
            dropped = [i + 1 for i in range(len(pose_rms)) if i not in keep]
            print(f"Dropped {len(dropped)} outlier pose(s) {dropped} (RMS {rms:.2f} px -> re-solving)")
            captures = [captures[i] for i in keep]
            t_wc, rms, _, _ = _solve_board_hand_eye(captures, camera_matrix, dist_coeffs)

    obs_final = _observability_metrics(captures)
    c_rms_mm, c_max_mm, n_max_deg = _board_consistency(captures, t_wc, args.tag_size, args.tag_gap)

    print(f"\nSolved T_wrist_roll_camera ({len(captures)} retained poses, RMS = {rms:.2f} px):")
    print(f"  Observability: axis_sep={obs_final['axis_sep_deg']:.1f} deg, sigma_min={obs_final['sigma_min']:.3f}, cond={obs_final['cond']:.1f}")
    print(f"  Board consistency: center RMS={c_rms_mm:.2f} mm (max {c_max_mm:.2f} mm), normal max={n_max_deg:.2f} deg")
    print(np.round(t_wc, 4))

    if rms > args.max_reproj_px:
        print(f"NOT saved: RMS {rms:.2f} px exceeds --max-reproj-px {args.max_reproj_px:.2f} px.")
        return

    calib = json.loads(CALIB_PATH.read_text()) if CALIB_PATH.exists() else {}
    calib["wrist_camera_in_wrist_roll"] = [[round(float(v), 6) for v in row] for row in t_wc]
    calib["wrist_camera_reproj_rms_px"] = round(rms, 3)
    calib["wrist_camera_board_center_rms_mm"] = round(c_rms_mm, 2)
    CALIB_PATH.write_text(json.dumps(calib, indent=2) + "\n")
    print(f"Saved into {CALIB_PATH}")


if __name__ == "__main__":
    main()
