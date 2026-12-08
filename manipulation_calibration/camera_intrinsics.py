"""Wrist camera intrinsic calibration for SO-101 manipulation (`manipulation_calib.json`).

Uses the checkerboard calibration pipeline from `calibration/calibrate_camera.py`
on the SO-101 wrist camera (Innomaker U20CAM at 640x480 MJPG) and stores
`wrist_camera_intrinsics` in `manipulation_calibration/manipulation_calib.json`.

Usage:
    uv run python manipulation_calibration/camera_intrinsics.py
    uv run python manipulation_calibration/camera_intrinsics.py --wrist-camera /dev/video0 --fresh
"""
import argparse
import datetime
import json
import pathlib
import sys
import time

import cv2
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from calibration.calibrate_camera import (
    DEFAULT_SQUARE_M,
    PATTERN,
    WINDOW,
    coverage,
    diagnose,
    draw,
    find_board,
    find_board_fast,
    find_device,
    fit,
    open_camera,
    undistort,
)

CALIB_PATH = ROOT / "manipulation_calibration" / "manipulation_calib.json"
IMG_DIR = ROOT / "tmp" / "wrist_intrinsics_images"
SIZE = (640, 480)


def _board_quality_ok(gray: np.ndarray, corners: np.ndarray, min_sharpness: float = 25.0) -> tuple[bool, str]:
    """Check board-ROI sharpness and exposure clipping before saving."""
    pts = corners.reshape(-1, 2)
    x0 = max(0, int(np.floor(pts[:, 0].min())) - 5)
    y0 = max(0, int(np.floor(pts[:, 1].min())) - 5)
    x1 = min(gray.shape[1], int(np.ceil(pts[:, 0].max())) + 5)
    y1 = min(gray.shape[0], int(np.ceil(pts[:, 1].max())) + 5)
    roi = gray[y0:y1, x0:x1]
    if roi.size == 0:
        return False, "empty ROI"
    sharp = float(cv2.Laplacian(roi, cv2.CV_64F).var())
    if sharp < min_sharpness:
        return False, f"blurry ({sharp:.0f} < {min_sharpness:.0f})"
    clipped = float(np.mean((roi <= 3) | (roi >= 252)))
    if clipped >= 0.05:
        return False, f"glare/clipped ({clipped * 100:.0f}%)"
    return True, "ok"


def calibrate_from_images(img_dir: pathlib.Path, square: float, device: str) -> tuple[np.ndarray, np.ndarray] | None:
    """Fit intrinsics from saved PNGs and write `wrist_camera_intrinsics` to `manipulation_calib.json`."""
    files = sorted(img_dir.glob("*.png"))
    objp = np.zeros((PATTERN[0] * PATTERN[1], 3), np.float32)
    objp[:, :2] = np.mgrid[0:PATTERN[0], 0:PATTERN[1]].T.reshape(-1, 2) * square

    names, img = [], []
    for f in files:
        gray = cv2.imread(str(f), cv2.IMREAD_GRAYSCALE)
        c = find_board(gray) if gray is not None and gray.shape[::-1] == SIZE else None
        if c is None:
            print(f"  skipping {f.name}: board not found or wrong size")
            continue
        names.append(f.name)
        img.append(c)
    if len(img) < 10:
        print(f"Only {len(img)} usable frames; save at least 10 (20-30 is better).")
        return None

    res = fit([objp] * len(img), img, SIZE, fix_k3=True)
    alt = fit([objp] * len(img), img, SIZE, fix_k3=False)
    if alt["rms"] < 0.9 * res["rms"]:
        res = alt

    limit = max(3 * np.median(res["errs"]), 1.0)
    keep = res["errs"] <= limit
    rejected = [n for n, k in zip(names, keep) if not k]
    if rejected and keep.sum() >= 10:
        names = [n for n, k in zip(names, keep) if k]
        img = [c for c, k in zip(img, keep) if k]
        res = fit([objp] * len(img), img, SIZE, res["fix_k3"])
    else:
        rejected = []

    K, dist, rms, std = res["K"], res["dist"], res["rms"], res["std"]
    problems, notes, diag = diagnose([objp] * len(img), img, SIZE, res)
    cells = coverage(img, SIZE)
    if rms >= 1.0:
        problems.insert(0, f"RMS error {rms:.2f} px is too high (want < 1.0)")
    if not cells.all():
        problems.append(f"coverage {cells.sum()}/{cells.size}: no corners in some image areas")
    verdict = "RECAPTURE" if problems else "OK to use"

    w, h = SIZE
    fov = {
        "horizontal": 2 * np.degrees(np.arctan(w / (2 * K[0, 0]))),
        "vertical": 2 * np.degrees(np.arctan(h / (2 * K[1, 1]))),
        "diagonal": 2 * np.degrees(np.arctan(np.hypot(w, h) / (K[0, 0] + K[1, 1]))),
    }
    intr_entry = {
        "device": device,
        "date": datetime.datetime.now().isoformat(timespec="seconds"),
        "verdict": verdict,
        "problems": problems,
        "notes": notes,
        "diagnostics": diag,
        "image_size": [w, h],
        "camera_matrix": K.tolist(),
        "dist_coeffs": dist.ravel().tolist(),
        "rms_reprojection_px": round(float(rms), 4),
        "intrinsics_std_px": dict(zip(["fx", "fy", "cx", "cy"], (round(float(s), 3) for s in std[:4]))),
        "fov_deg": {k: round(float(v), 2) for k, v in fov.items()},
        "k3_fixed": res["fix_k3"],
        "n_frames": len(img),
        "rejected_frames": rejected,
        "coverage_cells": f"{int(cells.sum())}/{cells.size}",
        "checkerboard": {"inner_corners": list(PATTERN), "square_size_m": square},
    }

    calib = json.loads(CALIB_PATH.read_text()) if CALIB_PATH.exists() else {}
    calib["wrist_camera_intrinsics"] = intr_entry
    CALIB_PATH.write_text(json.dumps(calib, indent=2) + "\n")

    b = diag["bootstrap_std_px"]
    print(f"\n=== SO-101 wrist camera: {len(img)} frames"
          + (f" (dropped {len(rejected)}: {', '.join(rejected)})" if rejected else "") + " ===")
    print(f"RMS reprojection error: {rms:.3f} px")
    print(f"fx={K[0, 0]:.1f} fy={K[1, 1]:.1f} cx={K[0, 2]:.1f} cy={K[1, 2]:.1f}")
    print(f"  stability across frame subsets: +/- {b['fx']} {b['fy']} {b['cx']} {b['cy']} px")
    print("distortion k1 k2 p1 p2 k3:", np.round(dist.ravel(), 5))
    print(f"FOV {fov['horizontal']:.1f} x {fov['vertical']:.1f} deg (diagonal {fov['diagonal']:.1f})")
    print(f"coverage {cells.sum()}/{cells.size} cells; tilted: {diag['frames_tilted_left_right']} L/R, {diag['frames_tilted_toward_away']} F/B")
    print(f"VERDICT: {verdict}")
    for prob in problems:
        print(f"  problem: {prob}")
    for nt in notes:
        print(f"  note:    {nt}")
    print(f"Saved wrist_camera_intrinsics into {CALIB_PATH}")
    return K, dist


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--wrist-camera", default=None, help="camera device (default: auto-detect Innomaker)")
    p.add_argument("--square", type=float, default=DEFAULT_SQUARE_M, help="checkerboard square side in meters")
    p.add_argument("--fresh", action="store_true", help="move any previously saved frames aside first")
    p.add_argument("--calibrate-only", action="store_true", help="recompute from saved frames without opening camera")
    p.add_argument("--auto", action="store_true", help="auto-capture steady, novel checkerboard views (toggle with A)")
    args = p.parse_args()

    device = args.wrist_camera or find_device("Innomaker")
    if args.calibrate_only:
        if calibrate_from_images(IMG_DIR, args.square, device) is None:
            raise SystemExit(1)
        return

    if args.fresh and IMG_DIR.exists() and any(IMG_DIR.iterdir()):
        old = IMG_DIR.with_name(f"wrist_intrinsics_images_old_{datetime.datetime.now():%Y%m%d_%H%M%S}")
        IMG_DIR.rename(old)
        print(f"Moved previous frames to {old}")
    IMG_DIR.mkdir(parents=True, exist_ok=True)

    cv2.namedWindow(WINDOW, cv2.WINDOW_AUTOSIZE)
    clicks: list[int] = []
    cv2.setMouseCallback(
        WINDOW,
        lambda event, *_: clicks.append(event) if event in (cv2.EVENT_LBUTTONDOWN, cv2.EVENT_RBUTTONDOWN) else None,
    )

    files = sorted(IMG_DIR.glob("wrist_*.png"))
    saved: list[tuple[pathlib.Path, np.ndarray]] = []
    for f in files:
        c = find_board_fast(cv2.imread(str(f), cv2.IMREAD_GRAYSCALE))
        if c is not None:
            saved.append((f, c))
    next_idx = 1 + max([int(f.stem.split("_")[-1]) for f in files] or [0])

    cap = open_camera(device, SIZE)
    calib = json.loads(CALIB_PATH.read_text()) if CALIB_PATH.exists() else {}
    intr_d = calib.get("wrist_camera_intrinsics")
    intr = (np.array(intr_d["camera_matrix"]), np.array(intr_d["dist_coeffs"])) if intr_d else None
    scale = min(1280 / SIZE[0], 800 / SIZE[1])
    undistorted, dirty, auto_mode = False, False, args.auto
    message: tuple[str, tuple[int, int, int]] | None = None
    message_until = 0.0
    prev_corners: np.ndarray | None = None
    last_auto_time = 0.0
    print(f"SO-101 wrist camera: {device} at {SIZE[0]}x{SIZE[1]}; {len(saved)} frames in {IMG_DIR}")

    def say(text: str, color: tuple[int, int, int] = (255, 255, 255), seconds: float = 2.0) -> None:
        nonlocal message, message_until
        message, message_until = (text, color), time.time() + seconds
        print(text)

    def save_frame(frame: np.ndarray, gray: np.ndarray, prefix: str = "Saved") -> None:
        nonlocal next_idx, dirty, last_auto_time
        c = find_board(gray)
        if c is None:
            if prefix == "Saved":
                say("Board not found - frame not saved", (80, 80, 255))
            return
        path = IMG_DIR / f"wrist_{next_idx:03d}.png"
        cv2.imwrite(str(path), frame)
        saved.append((path, c))
        next_idx += 1
        dirty = True
        last_auto_time = time.time()
        say(f"{prefix} {path.name} ({len(saved)} total)", (120, 255, 120))

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                continue
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            corners = find_board_fast(gray)

            while clicks:
                event = clicks.pop(0)
                if event == cv2.EVENT_LBUTTONDOWN:
                    save_frame(frame, gray)
                elif event == cv2.EVENT_RBUTTONDOWN and saved:
                    path, _ = saved.pop()
                    path.unlink(missing_ok=True)
                    dirty = True
                    say(f"Deleted {path.name} ({len(saved)} left)", (80, 200, 255))

            if auto_mode and corners is not None and not undistorted:
                now = time.time()
                steady = (
                    prev_corners is not None
                    and float(np.median(np.linalg.norm(corners.reshape(-1, 2) - prev_corners.reshape(-1, 2), axis=1))) < 1.0
                )
                novel = not saved or min(
                    float(np.mean(np.linalg.norm(corners.reshape(-1, 2) - sc.reshape(-1, 2), axis=1)))
                    for _, sc in saved
                ) >= 28.0
                if steady and novel and (now - last_auto_time) >= 0.8:
                    q_ok, q_reason = _board_quality_ok(gray, corners)
                    if q_ok:
                        save_frame(frame, gray, prefix="Auto-saved")
                    else:
                        say(f"Skipped: {q_reason}", (0, 180, 255), 0.8)
            prev_corners = corners

            cells = coverage([c for _, c in saved], SIZE)
            shown = undistort(frame, *intr) if (undistorted and intr) else frame
            msg = message if time.time() < message_until else None
            vis = draw(shown, corners, cells, len(saved), msg, undistorted, scale)
            auto_txt = "AUTO: ON (A)" if auto_mode else "AUTO: OFF (A)"
            auto_col = (120, 255, 120) if auto_mode else (180, 180, 180)
            cv2.putText(vis, auto_txt, (vis.shape[1] - 150, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, auto_col, 2, cv2.LINE_AA)
            cv2.imshow(WINDOW, vis)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("a"), ord("A")):
                auto_mode = not auto_mode
                say(f"Auto-capture {'ON' if auto_mode else 'OFF'}", (120, 255, 120) if auto_mode else (180, 180, 180))
            elif key in (ord("c"), ord("C")):
                res = calibrate_from_images(IMG_DIR, args.square, device)
                if res is not None:
                    intr, dirty = res, False
                    say("Calibrated (press U for undistorted)", (120, 255, 120), 3.0)
                else:
                    say("Need at least 10 frames", (80, 80, 255))
            elif key in (ord("u"), ord("U")):
                if intr is not None:
                    undistorted = not undistorted
                else:
                    say("Calibrate first (C)", (80, 200, 255))
            elif key in (ord("q"), ord("Q"), 27):
                if dirty and len(saved) >= 10:
                    calibrate_from_images(IMG_DIR, args.square, device)
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
