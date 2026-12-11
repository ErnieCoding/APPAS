"""Re-solve `wrist_camera_in_wrist_roll` from a saved camera_extrinsics.py session, fitting joint zero offsets.

camera_extrinsics.py fits only the camera mount, so an arm joint whose zero is a few degrees off
the URDF shows up as a large reprojection error (the board seems to wander between poses). This
refits the same captures with constant angle corrections for shoulder_lift, elbow_flex and
wrist_flex and saves them into `joint_offsets_degrees` together with the camera mount.
shoulder_pan can't be fitted (with one fixed board it only rotates the board estimate) and a
wrist_roll offset is absorbed by the camera mount, so both keep their saved values.

Needs only OpenCV + SciPy (no LeRobot, no robot), so it runs on the laptop. Once the offsets are
saved, camera_extrinsics.py uses them too.

Usage:
    python manipulation_calibration/refit_handeye.py                # newest session, save if RMS <= 7 px
    python manipulation_calibration/refit_handeye.py --session manipulation_calibration/handeye_sessions/<dir>
    python manipulation_calibration/refit_handeye.py --dry-run      # print only
    python manipulation_calibration/refit_handeye.py --joints       # camera mount only, like camera_extrinsics.py
"""
import argparse
import json
import pathlib
import sys

import cv2
import numpy as np
from scipy.optimize import least_squares

ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from manipulation.kinematics import forward_kinematics
from manipulation_calibration.make_handeye_board import COLS, GAP_MM, ROWS, TAG_MM

CALIB_PATH = ROOT / "manipulation_calibration" / "manipulation_calib.json"
SESSIONS = CALIB_PATH.parent / "handeye_sessions"
FIT_JOINTS = ("shoulder_lift", "elbow_flex", "wrist_flex")
BOARD_CENTER = np.array([(COLS * TAG_MM + (COLS - 1) * GAP_MM) / 2000.0, (ROWS * TAG_MM + (ROWS - 1) * GAP_MM) / 2000.0, 0.0, 1.0])
HAND_EYE_METHODS = (cv2.CALIB_HAND_EYE_PARK, cv2.CALIB_HAND_EYE_TSAI, cv2.CALIB_HAND_EYE_HORAUD, cv2.CALIB_HAND_EYE_DANIILIDIS)


def _rt_to_4x4(rvec: np.ndarray, t: np.ndarray) -> np.ndarray:
    m = np.eye(4, dtype=np.float64)
    m[:3, :3] = cv2.Rodrigues(np.asarray(rvec, dtype=np.float64))[0]
    m[:3, 3] = t
    return m


def _wrist(joints: dict, offsets: dict) -> np.ndarray:
    return forward_kinematics(joints, joint_offsets_degrees=offsets)["wrist_roll"]


def load_session(session: pathlib.Path) -> list[dict]:
    """Accepted captures of a camera_extrinsics.py session (undone ones skipped)."""
    captures = []
    for f in sorted(session.glob("pose_*.json")):
        if f.name.endswith(".undone.json"):
            continue
        d = json.loads(f.read_text())
        captures.append({
            "name": f.stem,
            "joints": d["joints"],
            "obj_pts": np.asarray(d["obj_pts"], dtype=np.float64).reshape(-1, 3),
            "img_pts": np.asarray(d["img_pts"], dtype=np.float64).reshape(-1, 2),
            "t_cb": np.asarray(d["t_cb"], dtype=np.float64),
        })
    return captures


def fit(captures: list[dict], camera_matrix: np.ndarray, dist_coeffs: np.ndarray,
        offsets: dict, joints_free: tuple[str, ...]) -> dict:
    """Camera mount, board pose and per-joint offset corrections minimising corner reprojection error."""
    def residuals(x: np.ndarray, full: bool = False):
        offs = {**offsets, **{k: offsets.get(k, 0.0) + x[12 + i] for i, k in enumerate(joints_free)}}
        t_wc_inv = np.linalg.inv(_rt_to_4x4(x[0:3], x[3:6]))
        t_bb = _rt_to_4x4(x[6:9], x[9:12])
        errs = []
        for c in captures:
            t_cb = t_wc_inv @ np.linalg.inv(_wrist(c["joints"], offs)) @ t_bb
            proj, _ = cv2.projectPoints(c["obj_pts"], cv2.Rodrigues(t_cb[:3, :3])[0], t_cb[:3, 3], camera_matrix, dist_coeffs)
            errs.append((proj.reshape(-1, 2) - c["img_pts"]).ravel())
        return errs if full else np.concatenate(errs)

    # Initial camera mount: best of OpenCV's closed-form hand-eye methods at the saved offsets
    t_bw = [_wrist(c["joints"], offsets) for c in captures]
    best = None
    for method in HAND_EYE_METHODS:
        try:
            r, t = cv2.calibrateHandEye([T[:3, :3] for T in t_bw], [T[:3, 3] for T in t_bw],
                                        [c["t_cb"][:3, :3] for c in captures], [c["t_cb"][:3, 3] for c in captures],
                                        method=method)
        except cv2.error:
            continue
        t_wc = np.eye(4)
        t_wc[:3, :3], t_wc[:3, 3] = r, t.ravel()
        boards = [T @ t_wc @ c["t_cb"] for T, c in zip(t_bw, captures)]
        x0 = np.concatenate([cv2.Rodrigues(r)[0].ravel(), t.ravel(), cv2.Rodrigues(boards[0][:3, :3])[0].ravel(),
                             np.mean([b[:3, 3] for b in boards], axis=0), np.zeros(len(joints_free))])
        rms = float(np.sqrt(np.mean(residuals(x0) ** 2)))
        if np.isfinite(rms) and (best is None or rms < best[0]):
            best = (rms, x0)
    if best is None:
        raise RuntimeError("All calibrateHandEye methods failed")

    sol = least_squares(residuals, best[1], method="lm", x_scale="jac")
    dof = max(1, len(sol.fun) - len(sol.x))
    std = np.sqrt(np.diag(np.linalg.pinv(sol.jac.T @ sol.jac) * float(sol.fun @ sol.fun) / dof))
    fitted = {k: offsets.get(k, 0.0) + float(sol.x[12 + i]) for i, k in enumerate(joints_free)}
    return {
        "t_wc": _rt_to_4x4(sol.x[0:3], sol.x[3:6]),
        "offsets": {**offsets, **fitted},
        "offset_std": {k: float(std[12 + i]) for i, k in enumerate(joints_free)},
        "rms": float(np.sqrt(np.mean(sol.fun ** 2))),
        "per_pose": [float(np.sqrt(np.mean(e ** 2))) for e in residuals(sol.x, full=True)],
    }


def board_consistency(captures: list[dict], t_wc: np.ndarray, offsets: dict) -> dict:
    """Spread of the board centre implied by each capture alone, plus where the board plane sits."""
    boards = [_wrist(c["joints"], offsets) @ t_wc @ c["t_cb"] for c in captures]
    centres = np.array([(b @ BOARD_CENTER)[:3] for b in boards])
    dists_mm = np.linalg.norm(centres - centres.mean(axis=0), axis=1) * 1000.0
    normal = np.mean([b[:3, 2] for b in boards], axis=0)
    normal /= np.linalg.norm(normal)
    return {
        "center_rms_mm": float(np.sqrt(np.mean(dists_mm ** 2))),
        "center_max_mm": float(dists_mm.max()),
        "center_m": centres.mean(axis=0),
        "tilt_deg": float(np.degrees(np.arccos(min(1.0, abs(normal[2]))))),
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--session", type=pathlib.Path, help="handeye_sessions/<dir> (default: the newest)")
    p.add_argument("--joints", nargs="*", default=list(FIT_JOINTS),
                   help=f"joints to fit offsets for (default: {' '.join(FIT_JOINTS)}; none = camera mount only)")
    p.add_argument("--max-reproj-px", type=float, default=7.0, help="save only below this RMS, as camera_extrinsics.py")
    p.add_argument("--dry-run", action="store_true", help="print the result without saving")
    args = p.parse_args()

    session = args.session or max(SESSIONS.iterdir(), key=lambda d: d.name)
    calib = json.loads(CALIB_PATH.read_text())
    intr_path = session / "intrinsics.json"
    intr = json.loads(intr_path.read_text()) if intr_path.exists() else calib["wrist_camera_intrinsics"]
    camera_matrix = np.array(intr["camera_matrix"], dtype=np.float64)
    dist_coeffs = np.array(intr["dist_coeffs"], dtype=np.float64)
    offsets = {k: float(v) for k, v in calib.get("joint_offsets_degrees", {}).items()}
    joints_free = tuple(args.joints)
    captures = load_session(session)
    print(f"{session.name}: {len(captures)} captures; saved offsets {offsets}; fitting {list(joints_free) or 'camera mount only'}")

    res = fit(captures, camera_matrix, dist_coeffs, offsets, joints_free)
    # Same outlier rule as camera_extrinsics.py
    if len(captures) > 6:
        thresh = max(2.2 * float(np.median(res["per_pose"])), args.max_reproj_px)
        keep = [i for i, e in enumerate(res["per_pose"]) if e <= thresh]
        if 4 <= len(keep) < len(captures):
            print(f"Dropped {[captures[i]['name'] for i in range(len(captures)) if i not in keep]} (RMS {res['rms']:.2f} px -> re-solving)")
            captures = [captures[i] for i in keep]
            res = fit(captures, camera_matrix, dist_coeffs, offsets, joints_free)

    board = board_consistency(captures, res["t_wc"], res["offsets"])
    print(f"\nRMS = {res['rms']:.2f} px over {len(captures)} poses")
    print("  per pose:", " ".join(f"{e:.1f}" for e in res["per_pose"]))
    print(f"  board centre spread: RMS {board['center_rms_mm']:.1f} mm (max {board['center_max_mm']:.1f} mm)")
    c = board["center_m"]
    print(f"  board centre in arm base frame: x={c[0]:.3f} y={c[1]:.3f} z={c[2]:.3f} m, plane tilted {board['tilt_deg']:.1f} deg from level")
    for k, std in res["offset_std"].items():
        print(f"  {k:14s} offset {res['offsets'][k]:+7.2f} deg (+/- {std:.2f}; was {offsets.get(k, 0.0):+.2f})")
    print("  T_wrist_roll_camera:")
    print(np.round(res["t_wc"], 4))

    if res["rms"] > args.max_reproj_px:
        print(f"NOT saved: RMS {res['rms']:.2f} px exceeds --max-reproj-px {args.max_reproj_px:.2f} px.")
        return
    if args.dry_run:
        print("Dry run: not saved.")
        return
    calib["joint_offsets_degrees"] = {k: round(v, 3) for k, v in res["offsets"].items()}
    calib["wrist_camera_in_wrist_roll"] = [[round(float(v), 6) for v in row] for row in res["t_wc"]]
    calib["wrist_camera_reproj_rms_px"] = round(res["rms"], 3)
    calib["wrist_camera_board_center_rms_mm"] = round(board["center_rms_mm"], 2)
    calib["wrist_camera_handeye_session"] = session.name
    CALIB_PATH.write_text(json.dumps(calib, indent=2) + "\n")
    print(f"Saved into {CALIB_PATH}")


if __name__ == "__main__":
    main()
