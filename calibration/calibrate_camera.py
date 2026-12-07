"""Intrinsic camera calibration (Zhang's method) with the printed checkerboard.

Usage (needs opencv-python and numpy):
    python calibrate_camera.py --camera overhead
    python calibrate_camera.py --camera wrist

A live viewer opens. Hold the checkerboard in view and:
    left click    save the current frame (only if the board is detected)
    right click   delete the last saved frame
    C             calibrate with the saved frames
    U             toggle the undistorted view (after calibrating)
    Q / Esc       quit (calibrates first if frames were added)

Save 20-30 frames: move the board over the whole image, including the
corners, tilt it in different directions (up to ~45 deg) and vary the distance.

Optional:
    --square 0.0251     measured side of one printed square in metres (default 0.025)
    --device /dev/videoN  use this device instead of finding the camera by name
    --calibrate-only    recompute from saved frames without opening the camera
    --fresh             start over: move the saved frames to images_old_<time>/ first

Output: intrinsics/<camera>.json (camera matrix, distortion, errors), the saved
frames in intrinsics/<camera>/images/ and intrinsics/<camera>_undistort_check.jpg.
"""
import argparse
import datetime
import glob
import json
import pathlib
import time

import cv2
import numpy as np

# Each camera is found by a name fragment of its /dev/v4l/by-id entry and
# calibrated at the resolution it is used at. The wrist camera matches the
# LeKiwi capture mode (640x480; the robot software then rotates it 90 deg,
# so the intrinsics must be rotated to match when used on rotated frames).
CAMERAS = {
    "overhead": {"match": "Brio_100", "size": (1920, 1080)},
    "wrist": {"match": "USB2.0_CAM1", "size": (640, 480)},
}

HERE = pathlib.Path(__file__).resolve().parent
PATTERN = (9, 6)                 # inner corners of the printed board (cols, rows)
DEFAULT_SQUARE_M = 0.025
GRID = (6, 4)                    # coverage cells shown in the viewer (cols, rows)
SUBPIX = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 50, 1e-3)
WINDOW = "camera calibration"


# ---------------------------------------------------------------------------
# Camera
# ---------------------------------------------------------------------------
def find_device(match):
    hits = sorted(glob.glob(f"/dev/v4l/by-id/*{match}*-video-index0"))
    if not hits:
        found = "\n  ".join(sorted(glob.glob("/dev/v4l/by-id/*-video-index0"))) or "(none)"
        raise SystemExit(f"No camera matching '{match}'. Connected cameras:\n  {found}\n"
                         "Pass --device /dev/videoN to choose one.")
    return hits[0]


def open_camera(device, size):
    cap = cv2.VideoCapture(device, cv2.CAP_V4L2)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, size[0])
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, size[1])
    cap.set(cv2.CAP_PROP_FPS, 30)
    if not cap.isOpened():
        raise SystemExit(f"Could not open {device}")
    got = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    if got != tuple(size):
        raise SystemExit(f"{device} gave {got[0]}x{got[1]}, expected {size[0]}x{size[1]}")
    return cap


# ---------------------------------------------------------------------------
# Checkerboard detection
# ---------------------------------------------------------------------------
def refine(gray, corners):
    """Sub-pixel corners; the search window scales with the square size in pixels."""
    grid = corners.reshape(PATTERN[1], PATTERN[0], 2)
    square_px = np.median(np.linalg.norm(np.diff(grid, axis=1), axis=2))
    win = int(np.clip(0.3 * square_px, 3, 11))
    return cv2.cornerSubPix(gray, corners, (win, win), (-1, -1), SUBPIX)


def find_board_fast(gray):
    """Quick detection for the live view (on a downscaled copy of large frames)."""
    scale = min(1.0, 960 / gray.shape[1])
    small = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    flags = cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE | cv2.CALIB_CB_FAST_CHECK
    found, corners = cv2.findChessboardCorners(small, PATTERN, flags)
    return refine(gray, corners / scale) if found else None


def find_board(gray):
    """Accurate detection for saved frames and calibration."""
    found, corners = cv2.findChessboardCornersSB(
        gray, PATTERN, cv2.CALIB_CB_EXHAUSTIVE | cv2.CALIB_CB_ACCURACY)
    if found:
        return corners.astype(np.float32)
    found, corners = cv2.findChessboardCorners(
        gray, PATTERN, cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE)
    return refine(gray, corners) if found else None


def coverage(corner_sets, size):
    """Boolean (rows, cols) grid of image cells that contain at least one corner."""
    cells = np.zeros((GRID[1], GRID[0]), bool)
    for c in corner_sets:
        p = c.reshape(-1, 2)
        cx = np.clip((p[:, 0] / size[0] * GRID[0]).astype(int), 0, GRID[0] - 1)
        cy = np.clip((p[:, 1] / size[1] * GRID[1]).astype(int), 0, GRID[1] - 1)
        cells[cy, cx] = True
    return cells


# ---------------------------------------------------------------------------
# Calibration
# ---------------------------------------------------------------------------
def fit(obj, img, size, fix_k3):
    flags = cv2.CALIB_FIX_K3 if fix_k3 else 0
    rms, K, dist, rvecs, tvecs, std, _, errs = cv2.calibrateCameraExtended(
        obj, img, size, None, None, flags=flags)
    return dict(rms=rms, K=K, dist=dist, std=std.ravel(), errs=errs.ravel(), fix_k3=fix_k3,
                rvecs=rvecs)


def diagnose(obj, img, size, res, n_boot=20):
    """Checks a low RMS alone can hide: pose variety and how stable the result is.

    Returns (problems, notes, report). Problems mean the frames should be recaptured.
    """
    n = np.array([cv2.Rodrigues(r)[0][:, 2] for r in res["rvecs"]])    # board normals
    tilt = np.degrees(np.arccos(np.abs(n[:, 2])))
    tilt_lr = np.degrees(np.arctan2(np.abs(n[:, 0]), np.abs(n[:, 2])))  # about the image's vertical axis
    tilt_fb = np.degrees(np.arctan2(np.abs(n[:, 1]), np.abs(n[:, 2])))  # about the image's horizontal axis
    n_lr, n_fb, n_steep = int((tilt_lr > 15).sum()), int((tilt_fb > 15).sum()), int((tilt > 60).sum())

    # Refit on resampled frame sets: a well-posed calibration barely moves
    rng = np.random.default_rng(0)
    flags = cv2.CALIB_FIX_K3 if res["fix_k3"] else 0
    boot = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(img), len(img))
        _, K, *_ = cv2.calibrateCamera([obj[i] for i in idx], [img[i] for i in idx], size,
                                       None, None, flags=flags)
        boot.append([K[0, 0], K[1, 1], K[0, 2], K[1, 2]])
    spread = np.array(boot).std(axis=0)

    K = res["K"]
    problems, notes = [], []
    if spread[2] > 10 or spread[3] > 10:
        problems.append(f"image centre is unstable (cx +/- {spread[2]:.0f} px, cy +/- {spread[3]:.0f} px "
                        "between frame subsets)")
    if max(spread[0] / K[0, 0], spread[1] / K[1, 1]) > 0.01:
        problems.append(f"focal length is unstable (+/- {spread[0]:.0f} / {spread[1]:.0f} px)")
    if n_lr < 6:
        problems.append(f"only {n_lr} frames tilted left/right by more than 15 deg (want 6+)")
    if n_fb < 6:
        problems.append(f"only {n_fb} frames tilted toward/away (top edge nearer or farther) "
                        "by more than 15 deg (want 6+)")
    if n_steep:
        notes.append(f"{n_steep} frames tilted more than 60 deg; corners are less accurate there")
    off = (abs(K[0, 2] - size[0] / 2) / size[0], abs(K[1, 2] - size[1] / 2) / size[1])
    if max(off) > 0.1:
        notes.append(f"image centre is {100 * off[0]:.0f}% / {100 * off[1]:.0f}% of the image away from "
                     "the middle; unusual for a webcam")
    report = {"bootstrap_std_px": dict(zip(["fx", "fy", "cx", "cy"], (round(float(s), 1) for s in spread))),
              "frames_tilted_left_right": n_lr, "frames_tilted_toward_away": n_fb,
              "frames_tilted_over_60deg": n_steep,
              "median_tilt_deg": round(float(np.median(tilt)), 1)}
    return problems, notes, report


def calibrate(camera, square, size):
    """Calibrate from the saved frames, write the results, return (K, dist) or None."""
    img_dir = HERE / "intrinsics" / camera / "images"
    files = sorted(img_dir.glob("*.png"))
    objp = np.zeros((PATTERN[0] * PATTERN[1], 3), np.float32)
    objp[:, :2] = np.mgrid[0:PATTERN[0], 0:PATTERN[1]].T.reshape(-1, 2) * square

    names, img = [], []
    for f in files:
        gray = cv2.imread(str(f), cv2.IMREAD_GRAYSCALE)
        c = find_board(gray) if gray.shape[::-1] == tuple(size) else None
        if c is None:
            print(f"  skipping {f.name}: board not found or wrong size")
            continue
        names.append(f.name)
        img.append(c)
    if len(img) < 10:
        print(f"Only {len(img)} usable frames; save at least 10 (20-30 is better).")
        return None
    obj = [objp] * len(img)

    # Fit with k3 fixed; free k3 only if it clearly helps (strong lens distortion)
    res = fit(obj, img, size, fix_k3=True)
    alt = fit(obj, img, size, fix_k3=False)
    if alt["rms"] < 0.9 * res["rms"]:
        res = alt

    # Drop frames far worse than the rest (blur, bad detection) and refit once
    limit = max(3 * np.median(res["errs"]), 1.0)
    keep = res["errs"] <= limit
    rejected = [n for n, k in zip(names, keep) if not k]
    if rejected and keep.sum() >= 10:
        names = [n for n, k in zip(names, keep) if k]
        img = [c for c, k in zip(img, keep) if k]
        res = fit([objp] * len(img), img, size, res["fix_k3"])
    else:
        rejected = []

    K, dist, rms, std = res["K"], res["dist"], res["rms"], res["std"]
    problems, notes, diag = diagnose([objp] * len(img), img, size, res)
    cells = coverage(img, size)
    if rms >= 1.0:
        problems.insert(0, f"RMS error {rms:.2f} px is too high (want < 1.0)")
    if not cells.all():
        problems.append(f"coverage {cells.sum()}/{cells.size}: no corners in some image areas")
    verdict = "RECAPTURE" if problems else "OK to use"
    w, h = size
    fov = {"horizontal": 2 * np.degrees(np.arctan(w / (2 * K[0, 0]))),
           "vertical": 2 * np.degrees(np.arctan(h / (2 * K[1, 1]))),
           "diagonal": 2 * np.degrees(np.arctan(np.hypot(w, h) / (K[0, 0] + K[1, 1])))}
    out = {
        "camera": camera,
        "date": datetime.datetime.now().isoformat(timespec="seconds"),
        "verdict": verdict,
        "problems": problems,
        "notes": notes,
        "diagnostics": diag,
        "image_size": [w, h],
        "camera_matrix": K.tolist(),
        "dist_coeffs": dist.ravel().tolist(),            # k1, k2, p1, p2, k3
        "rms_reprojection_px": round(float(rms), 4),
        "intrinsics_std_px": dict(zip(["fx", "fy", "cx", "cy"], (round(float(s), 3) for s in std[:4]))),
        "fov_deg": {k: round(float(v), 2) for k, v in fov.items()},
        "k3_fixed": res["fix_k3"],
        "n_frames": len(img),
        "rejected_frames": rejected,
        "per_frame_rms_px": {n: round(float(e), 3) for n, e in zip(names, res["errs"])},
        "coverage_cells": f"{int(cells.sum())}/{cells.size}",
        "checkerboard": {"inner_corners": list(PATTERN), "square_size_m": square},
    }
    path = HERE / "intrinsics" / f"{camera}.json"
    path.write_text(json.dumps(out, indent=2) + "\n")

    sample = cv2.imread(str(img_dir / names[0]))
    und = undistort(sample, K, dist)
    check = np.hstack([sample, und])
    for x, label in ((20, "original"), (w + 20, "undistorted")):
        cv2.putText(check, label, (x, 40), cv2.FONT_HERSHEY_SIMPLEX, h / 900, (0, 0, 255), 2)
    cv2.imwrite(str(HERE / "intrinsics" / f"{camera}_undistort_check.jpg"), check)

    b = diag["bootstrap_std_px"]
    print(f"\n=== {camera}: {len(img)} frames"
          + (f" (dropped {len(rejected)}: {', '.join(rejected)})" if rejected else "") + " ===")
    print(f"RMS reprojection error: {rms:.3f} px")
    print(f"fx={K[0, 0]:.1f} fy={K[1, 1]:.1f} cx={K[0, 2]:.1f} cy={K[1, 2]:.1f}")
    print(f"  stability across frame subsets: +/- {b['fx']} {b['fy']} {b['cx']} {b['cy']} px")
    print("distortion k1 k2 p1 p2 k3:", np.round(dist.ravel(), 5))
    print(f"FOV {fov['horizontal']:.1f} x {fov['vertical']:.1f} deg (diagonal {fov['diagonal']:.1f})")
    print(f"coverage {cells.sum()}/{cells.size} cells; tilted frames: {diag['frames_tilted_left_right']} "
          f"left/right, {diag['frames_tilted_toward_away']} toward/away")
    print(f"\nVERDICT: {verdict}")
    for p in problems:
        print(f"  problem: {p}")
    for nt in notes:
        print(f"  note:    {nt}")
    if problems:
        print("  Recapture with --fresh: flat rigid board held by both sides, 0.8-1.5 m away,\n"
              "  tilts of 15-45 deg in all four directions, covering the whole image.")
    print(f"wrote {path}")
    return K, dist


def undistort(frame, K, dist):
    size = frame.shape[1::-1]
    newK, _ = cv2.getOptimalNewCameraMatrix(K, dist, size, 0)
    return cv2.undistort(frame, K, dist, None, newK)


def load_intrinsics(camera):
    path = HERE / "intrinsics" / f"{camera}.json"
    if not path.exists():
        return None
    d = json.loads(path.read_text())
    return np.array(d["camera_matrix"]), np.array(d["dist_coeffs"])


# ---------------------------------------------------------------------------
# Viewer
# ---------------------------------------------------------------------------
def draw(frame, corners, cells, n_saved, message, undistorted, scale):
    view = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    h, w = view.shape[:2]
    tint = view.copy()
    for r in range(GRID[1]):
        for c in range(GRID[0]):
            p0 = (c * w // GRID[0], r * h // GRID[1])
            p1 = ((c + 1) * w // GRID[0], (r + 1) * h // GRID[1])
            if cells[r, c]:
                cv2.rectangle(tint, p0, p1, (0, 200, 0), -1)
            cv2.rectangle(view, p0, p1, (190, 190, 190), 1)
    view = cv2.addWeighted(tint, 0.2, view, 0.8, 0)
    if corners is not None and not undistorted:
        cv2.drawChessboardCorners(view, PATTERN, corners * scale, True)

    board = "board: FOUND" if corners is not None else "board: not found"
    lines = [f"saved {n_saved}  |  {board}" + ("  |  UNDISTORTED" if undistorted else ""),
             "L-click save  R-click undo  C calibrate  U undistort  Q quit"]
    cv2.rectangle(view, (0, 0), (w, 50), (0, 0, 0), -1)
    for i, t in enumerate(lines):
        cv2.putText(view, t, (8, 20 + 22 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                    (255, 255, 255), 1, cv2.LINE_AA)
    if message:
        text, color = message
        cv2.rectangle(view, (0, h - 34), (w, h), (0, 0, 0), -1)
        cv2.putText(view, text, (8, h - 11), cv2.FONT_HERSHEY_SIMPLEX, 0.65, color, 2, cv2.LINE_AA)
    return view


def run_viewer(camera, device, size, square, fresh=False):
    try:
        cv2.namedWindow(WINDOW, cv2.WINDOW_AUTOSIZE)
    except cv2.error:
        raise SystemExit("This OpenCV has no GUI support. Install it with: pip install opencv-python\n"
                         "(and uninstall opencv-python-headless if it is in the same environment)")
    clicks = []
    cv2.setMouseCallback(WINDOW, lambda event, *_: clicks.append(event)
                         if event in (cv2.EVENT_LBUTTONDOWN, cv2.EVENT_RBUTTONDOWN) else None)

    img_dir = HERE / "intrinsics" / camera / "images"
    if fresh and img_dir.exists() and any(img_dir.iterdir()):
        old = img_dir.with_name(f"images_old_{datetime.datetime.now():%Y%m%d_%H%M%S}")
        img_dir.rename(old)
        print(f"Moved the previous frames to {old}")
    img_dir.mkdir(parents=True, exist_ok=True)
    files = sorted(img_dir.glob(f"{camera}_*.png"))
    saved = []                                    # (path, corners)
    for f in files:                               # resume a previous session
        c = find_board_fast(cv2.imread(str(f), cv2.IMREAD_GRAYSCALE))
        if c is not None:
            saved.append((f, c))
    next_idx = 1 + max([int(f.stem.split("_")[-1]) for f in files] or [0])

    cap = open_camera(device, size)
    intr = load_intrinsics(camera)
    scale = min(1280 / size[0], 800 / size[1])
    undistorted, dirty = False, False
    message, message_until = None, 0.0
    print(f"{camera}: {device} at {size[0]}x{size[1]}; {len(saved)} frames already saved in {img_dir}")

    def say(text, color=(255, 255, 255), seconds=2.0):
        nonlocal message, message_until
        message, message_until = (text, color), time.time() + seconds
        print(text)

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
                    c = find_board(gray)
                    if c is None:
                        say("Board not found - frame not saved", (80, 80, 255))
                    else:
                        path = img_dir / f"{camera}_{next_idx:03d}.png"
                        cv2.imwrite(str(path), frame)
                        saved.append((path, c))
                        next_idx += 1
                        dirty = True
                        say(f"Saved frame {len(saved)} ({path.name})", (120, 255, 120))
                elif saved:
                    path, _ = saved.pop()
                    path.unlink(missing_ok=True)
                    dirty = True
                    say(f"Deleted {path.name} ({len(saved)} left)", (80, 200, 255))

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27) or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                break
            if key == ord("c"):
                say("Calibrating...", seconds=0.5)
                result = calibrate(camera, square, size)
                if result:
                    intr, dirty = result, False
                    d = json.loads((HERE / "intrinsics" / f"{camera}.json").read_text())
                    good = d["verdict"] == "OK to use"
                    say(f"RMS {d['rms_reprojection_px']:.3f} px - {d['verdict']}"
                        + (" - press U to check" if good else " (see terminal)"),
                        (120, 255, 120) if good else (80, 80, 255), 5.0)
                else:
                    say("Need at least 10 frames to calibrate", (80, 80, 255))
            if key == ord("u"):
                if intr is None:
                    say("Calibrate first (C)", (80, 80, 255))
                else:
                    undistorted = not undistorted

            shown = undistort(frame, *intr) if undistorted and intr is not None else frame
            msg = message if time.time() < message_until else None
            cv2.imshow(WINDOW, draw(shown, corners, coverage([c for _, c in saved], size),
                                    len(saved), msg, undistorted, scale))
    finally:
        cap.release()
        cv2.destroyAllWindows()

    if dirty and len(saved) >= 10:
        print("Frames changed since the last calibration - calibrating now.")
        calibrate(camera, square, size)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--camera", required=True, choices=sorted(CAMERAS))
    p.add_argument("--square", type=float, default=DEFAULT_SQUARE_M,
                   help="measured side of one printed square, metres")
    p.add_argument("--device", help="camera device, e.g. /dev/video2 (default: find by name)")
    p.add_argument("--fresh", action="store_true",
                   help="move previously saved frames aside and start a new set")
    p.add_argument("--calibrate-only", action="store_true",
                   help="recompute from saved frames without opening the camera")
    args = p.parse_args()

    size = CAMERAS[args.camera]["size"]
    if args.calibrate_only:
        calibrate(args.camera, args.square, size)
    else:
        device = args.device or find_device(CAMERAS[args.camera]["match"])
        run_viewer(args.camera, device, size, args.square, args.fresh)


if __name__ == "__main__":
    main()
