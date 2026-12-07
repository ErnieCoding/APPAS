"""Pixel <-> floor mapping for the overhead camera.

Parts lie on the floor, so a single homography H maps an overhead-camera pixel
to floor coordinates (x, y) in metres (world frame of floor_frame.json).

H is fitted to two kinds of evidence at once:
  - the 4 floor tags: tape-measured positions (~1 cm accuracy, sets where the map is)
  - checkerboards lying on the floor: exact 25 mm spacing (sets the map's shape and scale)
No lens correction is applied: on the floor plane the Brio's distortion is below
the board-check noise, so the (unstable) overhead intrinsics are not needed here.

Build the map from captured frames (data/overhead/, see capture_overhead.py):
    python floor_map.py          (writes calibration/floor_map.json)

Use it elsewhere:
    from floor_map import load_floor_map, pixel_to_floor
    H = load_floor_map()
    xy = pixel_to_floor(H, [[960, 540]])
"""
import datetime
import json
import pathlib
import sys

import cv2
import numpy as np
from scipy.optimize import least_squares

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "calibration"))
from calibrate_camera import PATTERN, find_board  # noqa: E402

DATA = ROOT / "data" / "overhead"
OUT = ROOT / "calibration" / "floor_map.json"
TARGETS = json.loads((ROOT / "calibration" / "targets" / "targets.json").read_text())
FLOOR_IDS = TARGETS["floor_tags"]["ids"]
SQUARE_M = TARGETS["checkerboard"]["square_size_m"]
SIGMA_TAG_M = 0.010      # tape-measured tag positions
SIGMA_CORNER_M = 0.001   # checkerboard corners

DETECTOR = cv2.aruco.ArucoDetector(
    cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, TARGETS["aruco_dictionary"])),
    cv2.aruco.DetectorParameters())
CLAHE = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
GRID = (np.mgrid[0:PATTERN[0], 0:PATTERN[1]].T.reshape(-1, 2) * SQUARE_M).astype(float)


# ---------------------------------------------------------------------------
# Mapping helpers
# ---------------------------------------------------------------------------
def pixel_to_floor(H, pts):
    """(N, 2) pixels -> (N, 2) floor metres."""
    p = np.asarray(pts, np.float64).reshape(-1, 1, 2)
    return cv2.perspectiveTransform(p, np.asarray(H)).reshape(-1, 2)


def floor_to_pixel(H, pts):
    """(N, 2) floor metres -> (N, 2) pixels."""
    p = np.asarray(pts, np.float64).reshape(-1, 1, 2)
    return cv2.perspectiveTransform(p, np.linalg.inv(H)).reshape(-1, 2)


def load_floor_map(path=OUT):
    return np.array(json.loads(pathlib.Path(path).read_text())["H_pixel_to_floor"])


def tag_centre(corners):
    """Projected tag centre = intersection of the quad's diagonals (exact under perspective)."""
    p1, p2, p3, p4 = corners
    t = np.linalg.solve(np.array([p3 - p1, -(p4 - p2)]).T, p2 - p1)
    return p1 + t[0] * (p3 - p1)


def detect_floor_tags(gray):
    """{id: pixel centre} for the floor tags; retries at 2x size for tags missed at 1x."""
    found = {}
    for scale in (1.0, 2.0):
        img = gray if scale == 1.0 else cv2.resize(gray, None, fx=scale, fy=scale,
                                                    interpolation=cv2.INTER_CUBIC)
        corners, ids, _ = DETECTOR.detectMarkers(CLAHE.apply(img))
        for c, i in zip(corners, [] if ids is None else ids.ravel()):
            if int(i) in FLOOR_IDS and int(i) not in found:
                found[int(i)] = tag_centre(c.reshape(4, 2) / scale)
        if len(found) == len(FLOOR_IDS):
            break
    return found


# ---------------------------------------------------------------------------
# Fitting
# ---------------------------------------------------------------------------
def _h(params):
    return np.append(params[:8], 1.0).reshape(3, 3)


def _rot(theta, mirror):
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[c, -s], [s, c]]) @ np.diag([1.0, mirror])


def _board_start(H, px):
    """Initial board pose on the floor and whether its corner order is mirrored."""
    m = pixel_to_floor(H, px)
    mc, gc = m - m.mean(0), GRID - GRID.mean(0)
    u, _, vt = np.linalg.svd(gc.T @ mc)
    R = (u @ vt).T
    mirror = float(np.sign(np.linalg.det(R)))
    R0 = R @ np.diag([1.0, mirror])
    theta = np.arctan2(R0[1, 0], R0[0, 0])
    return [theta, *(m.mean(0) - GRID.mean(0) @ _rot(theta, mirror).T)], mirror


def fit_floor_map(tag_px, tag_world, boards):
    """Least-squares H from tag centres (absolute position) and board corners (exact shape)."""
    H0, _ = cv2.findHomography(tag_px, tag_world)
    H0 = H0 / H0[2, 2]
    starts = [_board_start(H0, px) for px in boards]
    x0 = np.r_[H0.ravel()[:8], [v for s, _ in starts for v in s]]
    mirrors = [m for _, m in starts]

    def residuals(x):
        H = _h(x)
        r = [(pixel_to_floor(H, tag_px) - tag_world).ravel() / SIGMA_TAG_M]
        for k, px in enumerate(boards):
            theta, tx, ty = x[8 + 3 * k: 11 + 3 * k]
            model = GRID @ _rot(theta, mirrors[k]).T + [tx, ty]
            r.append((pixel_to_floor(H, px) - model).ravel() / SIGMA_CORNER_M)
        return np.concatenate(r)

    sol = least_squares(residuals, x0, x_scale="jac")
    return _h(sol.x)


def board_check(H, px):
    """Shape error (mm) after the best rigid fit, and scale error (%) along rows and columns."""
    m = pixel_to_floor(H, px)
    mc, gc = m - m.mean(0), GRID - GRID.mean(0)
    u, _, vt = np.linalg.svd(gc.T @ mc)
    res = np.linalg.norm(mc - gc @ (u @ vt), axis=1)
    g = m.reshape(PATTERN[1], PATTERN[0], 2)
    rows = np.median(np.linalg.norm(np.diff(g, axis=1), axis=2)) / SQUARE_M - 1
    cols = np.median(np.linalg.norm(np.diff(g, axis=0), axis=2)) / SQUARE_M - 1
    return {"shape_rms_mm": round(1000 * float(np.sqrt((res ** 2).mean())), 2),
            "scale_rows_pct": round(100 * float(rows), 2),
            "scale_cols_pct": round(100 * float(cols), 2)}


# ---------------------------------------------------------------------------
# Build from captured frames
# ---------------------------------------------------------------------------
def main():
    frames = sorted(DATA.glob("*/*.png"))
    if not frames:
        raise SystemExit(f"No frames in {DATA}; capture some with capture_overhead.py first")

    seen = {i: [] for i in FLOOR_IDS}
    for f in frames:
        for i, c in detect_floor_tags(cv2.imread(str(f), cv2.IMREAD_GRAYSCALE)).items():
            seen[i].append(c)
    missing = [i for i, v in seen.items() if not v]
    if missing:
        raise SystemExit(f"Floor tags {missing} were never detected")
    tag_px = np.array([np.median(np.array(seen[i]), axis=0) for i in FLOOR_IDS])
    centres = json.loads((ROOT / "calibration" / "floor_frame.json").read_text())["floor_tag_centers_m"]
    tag_world = np.array([centres[str(i)] for i in FLOOR_IDS])

    boards, names = [], []
    for f in sorted((DATA / "board").glob("*.png")):
        c = find_board(cv2.imread(str(f), cv2.IMREAD_GRAYSCALE))
        if c is None:
            print(f"  {f.name}: board not found, skipped")
            continue
        boards.append(c.reshape(-1, 2).astype(float))
        names.append(f.name)

    if boards:
        H = fit_floor_map(tag_px, tag_world, boards)
    else:
        print("No board frames: using the 4 tags only (shape and scale unchecked)")
        H, _ = cv2.findHomography(tag_px, tag_world)
        H = H / H[2, 2]

    offsets = pixel_to_floor(H, tag_px) - tag_world
    checks = {n: board_check(H, px) for n, px in zip(names, boards)}
    held_out = {}
    if len(boards) >= 3:      # does the map hold on a board it was not fitted to?
        for k, n in enumerate(names):
            Hk = fit_floor_map(tag_px, tag_world, boards[:k] + boards[k + 1:])
            held_out[n] = board_check(Hk, boards[k])

    out = {
        "date": datetime.datetime.now().isoformat(timespec="seconds"),
        "H_pixel_to_floor": H.tolist(),
        "lens_correction": "none",
        "frames_used": len(frames),
        "tag_pixels": {str(i): [round(float(v), 2) for v in p] for i, p in zip(FLOOR_IDS, tag_px)},
        "tag_detections": {str(i): len(seen[i]) for i in FLOOR_IDS},
        "tag_offset_cm": {str(i): [round(100 * float(v), 2) for v in o] for i, o in zip(FLOOR_IDS, offsets)},
        "board_check": checks,
        "board_check_held_out": held_out,
    }
    OUT.write_text(json.dumps(out, indent=2) + "\n")

    print(f"Floor tags (detected in how many of {len(frames)} frames):")
    for i, o in zip(FLOOR_IDS, offsets):
        print(f"  tag {i}: {len(seen[i])} frames; map puts its centre {100 * np.linalg.norm(o):.1f} cm "
              f"from the tape-measured position")
    if checks:
        print("Boards on the floor (fitted | held out of the fit):")
        for n in names:
            c, h = checks[n], held_out.get(n)
            print(f"  {n}: shape {c['shape_rms_mm']:.1f} mm, scale {c['scale_rows_pct']:+.1f}/"
                  f"{c['scale_cols_pct']:+.1f}%" + (f"  |  held out: shape {h['shape_rms_mm']:.1f} mm, "
                  f"scale {h['scale_rows_pct']:+.1f}/{h['scale_cols_pct']:+.1f}%" if h else ""))
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
