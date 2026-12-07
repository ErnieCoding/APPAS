"""Find parts (and large obstacles) on the floor in overhead-camera frames.

How it works, per frame:
  1. Align the frame to a reference empty-floor frame: SIFT features on the floor
     texture + RANSAC affine. The camera drifts a few pixels over minutes, and
     even 1 px of misalignment turns every floor stain into a false detection.
  2. Local contrast: each pixel relative to its neighbourhood brightness, so
     auto-exposure and slow lighting gradients cancel out.
  3. Compare with the empty floor: a pixel is "changed" only if it lies outside
     the range the empty frames show in its 3x3 neighbourhood (tolerates the
     remaining sub-pixel misalignment).
  4. Group changed pixels into blobs, measure each blob's floor area (mm^2) and
     peak contrast, and classify: part, large obstacle (robot, person), or noise.

Run on the captured frames (data/overhead/, see capture_overhead.py):
    python parts_detector.py      (prints counts, writes overlays to data/overhead/detections/)
"""
import json
import pathlib

import cv2
import numpy as np

from floor_map import ROOT, floor_to_pixel, load_floor_map, pixel_to_floor

DATA = ROOT / "data" / "overhead"
SIZE = (1920, 1080)

# Thresholds (from the captured frames: screws 225-552 mm^2 at 56-107 sigma,
# dust and debris 8-157 mm^2 at 7-58 sigma)
SEED_SIGMA, GROW_SIGMA = 6.0, 3.0        # hysteresis on the change map
PART_AREA_MM2 = (60.0, 1500.0)           # blob floor area range for a part
STRONG_SIGMA = 60.0                      # small blobs must be this contrasted...
LARGE_PART_MM2, LARGE_PART_SIGMA = 180.0, 40.0   # ...large ones need less
OBSTACLE_MM2 = 1500.0                    # bigger blobs are obstacles (robot, people, boxes)
OBSTACLE_MARGIN_PX = 40                  # ignore part candidates this close to an obstacle
MERGE_M = 0.02                           # detections closer than this are one part
LIGHTING_BURST = 60                      # this many part-sized blobs at once = lighting change
TAG_CLEARANCE_M = 0.13                   # floor tags are masked out within this radius


def local_contrast(gray):
    g = gray.astype(np.float32)
    return g / (cv2.GaussianBlur(g, (0, 0), 25) + 1e-3) - 1


def arena_mask(H):
    """Inside the floor-tag quadrilateral, minus the tags themselves."""
    tags = json.loads((ROOT / "calibration" / "floor_frame.json").read_text())["floor_tag_centers_m"]
    quad = floor_to_pixel(H, [tags[k] for k in sorted(tags)])
    mask = np.zeros(SIZE[::-1], np.uint8)
    cv2.fillPoly(mask, [np.int32(cv2.convexHull(np.float32(quad)))], 255)
    ring = np.linspace(0, 2 * np.pi, 24)
    for x, y in tags.values():
        disc = floor_to_pixel(H, np.c_[x + TAG_CLEARANCE_M * np.cos(ring), y + TAG_CLEARANCE_M * np.sin(ring)])
        cv2.fillPoly(mask, [np.int32(disc)], 0)
    return mask


class PartsDetector:
    def __init__(self, empty_frames, H=None):
        """empty_frames: BGR frames of the floor with no parts, robot or people in view."""
        self.H = load_floor_map() if H is None else H
        self.arena = arena_mask(self.H)
        self.clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
        self.sift = cv2.SIFT_create(nfeatures=4000)
        self.matcher = cv2.BFMatcher(cv2.NORM_L2)

        grays = [cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) for f in empty_frames]
        self.ref_kp, self.ref_desc = self.sift.detectAndCompute(self.clahe.apply(grays[0]), self.arena)
        lcs = [local_contrast(self._warp(g, self.align(g))) for g in grays]
        k3 = np.ones((3, 3), np.uint8)
        self.bg_med = np.median(lcs, axis=0)
        self.bg_hi = cv2.dilate(np.max(lcs, axis=0), k3)
        self.bg_lo = cv2.erode(np.min(lcs, axis=0), k3)

        # floor area of one pixel (mm^2) across the image, from the floor map
        u, v = np.meshgrid(np.arange(0, SIZE[0], 16), np.arange(0, SIZE[1], 16))
        p = np.c_[u.ravel(), v.ravel()].astype(float)
        a, b, c = pixel_to_floor(self.H, p), pixel_to_floor(self.H, p + [1, 0]), pixel_to_floor(self.H, p + [0, 1])
        e1, e2 = b - a, c - a
        self.px_area_mm2 = cv2.resize(np.abs(e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]).reshape(u.shape) * 1e6,
                                      SIZE, interpolation=cv2.INTER_LINEAR).astype(np.float32)

    # -- alignment --------------------------------------------------------------
    def align(self, gray):
        """2x3 affine mapping reference pixels to this frame's pixels (identity if it fails)."""
        kp, desc = self.sift.detectAndCompute(self.clahe.apply(gray), self.arena)
        if desc is None or len(kp) < 20:
            return np.eye(2, 3)
        good = [m for m, n in self.matcher.knnMatch(desc, self.ref_desc, k=2) if m.distance < 0.75 * n.distance]
        if len(good) < 20:
            return np.eye(2, 3)
        src = np.float32([self.ref_kp[m.trainIdx].pt for m in good])
        dst = np.float32([kp[m.queryIdx].pt for m in good])
        A, _ = cv2.estimateAffine2D(src, dst, method=cv2.RANSAC, ransacReprojThreshold=1.5,
                                    maxIters=5000, confidence=0.999)
        return np.eye(2, 3) if A is None else A

    @staticmethod
    def _warp(gray, A):
        return cv2.warpAffine(gray, A, SIZE, flags=cv2.INTER_LINEAR + cv2.WARP_INVERSE_MAP)

    # -- detection --------------------------------------------------------------
    def detect(self, frame):
        """Returns a dict with parts (floor xy, frame pixel, area, contrast), obstacle
        outlines (frame pixels), the alignment and a lighting-change flag."""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        A = self.align(gray)
        lc = local_contrast(self._warp(gray, A))
        inside = self.arena > 0
        sigma = 1.4826 * float(np.median(np.abs(lc - self.bg_med)[inside]))
        change = (np.maximum(lc - self.bg_hi, 0) + np.maximum(self.bg_lo - lc, 0)) / max(sigma, 1e-6)

        grow = ((change > GROW_SIGMA) & inside).astype(np.uint8)
        n, lab, stats, cent = cv2.connectedComponentsWithStats(grow, connectivity=8)
        seeded = np.zeros(n, bool)
        seeded[np.unique(lab[(change > SEED_SIGMA) & inside])] = True
        seeded[0] = False
        area = np.bincount(lab.ravel(), weights=self.px_area_mm2.ravel(), minlength=n)
        peak = np.zeros(n)
        np.maximum.at(peak, lab.ravel(), change.ravel())

        obstacle_ids = [j for j in np.flatnonzero(seeded) if area[j] > OBSTACLE_MM2]
        obstacles = np.isin(lab, obstacle_ids).astype(np.uint8)
        outlines, _ = cv2.findContours(obstacles, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        solid = np.zeros_like(obstacles)
        cv2.drawContours(solid, outlines, -1, 1, cv2.FILLED)      # fill holes (e.g. a plain shirt)
        near = cv2.dilate(solid, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * OBSTACLE_MARGIN_PX + 1,) * 2))

        sized = [j for j in np.flatnonzero(seeded) if PART_AREA_MM2[0] <= area[j] <= PART_AREA_MM2[1]]
        lighting_change = len(sized) > LIGHTING_BURST
        parts = []
        for j in sized:
            u, v = cent[j]
            if near[int(v), int(u)]:
                continue
            if not (peak[j] >= STRONG_SIGMA or (area[j] >= LARGE_PART_MM2 and peak[j] >= LARGE_PART_SIGMA)):
                continue
            parts.append({"xy": pixel_to_floor(self.H, [[u, v]])[0], "px": A[:, :2] @ [u, v] + A[:, 2],
                          "area_mm2": float(area[j]), "contrast": float(peak[j])})

        merged = []                                   # one part split into blobs -> keep the largest
        for p in sorted(parts, key=lambda p: -p["area_mm2"]):
            if all(np.linalg.norm(p["xy"] - q["xy"]) > MERGE_M for q in merged):
                merged.append(p)
        self._last = {"lc": lc, "changed": grow > 0, "near": near > 0}
        floor = [pixel_to_floor(self.H, c.reshape(-1, 2)) for c in outlines]
        outlines = [cv2.transform(c.astype(np.float32), A).astype(np.int32) for c in outlines]
        return {"parts": [] if lighting_change else merged, "obstacles": outlines,
                "obstacles_floor": floor, "align": A, "noise_sigma": sigma,
                "lighting_change": lighting_change}

    # -- background upkeep (call after detect) -------------------------------------
    def _shift(self, mask, rate=1.0):
        """Move the empty-floor model toward the last frame inside mask."""
        delta = rate * (self._last["lc"] - self.bg_med) * mask
        self.bg_med += delta
        self.bg_hi += delta
        self.bg_lo += delta

    def adapt(self, rate=0.02):
        """Follow slow lighting drift where nothing is happening."""
        quiet = (self.arena > 0) & ~cv2.dilate(self._last["changed"].astype(np.uint8), np.ones((9, 9), np.uint8)
                                              ).astype(bool) & ~self._last["near"]
        self._shift(quiet, rate)

    def _discs(self, points, radius_m):
        mask = np.zeros(SIZE[::-1], np.uint8)
        for xy in points:
            u, v = floor_to_pixel(self.H, [xy])[0]
            r = np.linalg.norm(floor_to_pixel(self.H, [np.add(xy, [radius_m, 0])])[0] - [u, v])
            cv2.circle(mask, (int(u), int(v)), int(np.ceil(r)), 1, -1)
        return mask.astype(bool)

    def absorb(self, xy, radius_m=0.04):
        """Make a spot part of the floor (e.g. debris the robot found is not a part)."""
        self._shift(self._discs([xy], radius_m))

    def rebase(self, keep_xy=(), keep_radius_m=0.04):
        """After a lighting change: the last frame becomes the empty floor, except at
        known parts and obstacles, which keep their old model."""
        keep = self._discs(keep_xy, keep_radius_m) | self._last["near"]
        self._shift((self.arena > 0) & ~keep)


def draw(frame, result):
    view = frame.copy()
    cv2.drawContours(view, result["obstacles"], -1, (0, 0, 255), 2)
    for p in result["parts"]:
        u, v = np.int32(p["px"])
        cv2.circle(view, (u, v), 16, (0, 255, 0), 2)
        cv2.putText(view, f"({p['xy'][0]:.2f}, {p['xy'][1]:.2f})", (u + 18, v + 5), cv2.FONT_HERSHEY_SIMPLEX,
                    0.5, (0, 255, 0), 1, cv2.LINE_AA)
    status = "LIGHTING CHANGE: parts suppressed" if result["lighting_change"] else f"{len(result['parts'])} parts"
    cv2.putText(view, status, (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 3, cv2.LINE_AA)
    return view


def main():
    log = [json.loads(line) for line in (DATA / "captures.jsonl").read_text().splitlines() if line.strip()]
    frames = {e["file"]: cv2.imread(str(DATA / e["file"])) for e in log}
    empty = [k for k in frames if k.startswith("empty/")]
    if not empty:
        raise SystemExit("Need at least one 'empty' frame (no parts, robot or people) as the reference")
    out_dir = DATA / "detections"
    out_dir.mkdir(exist_ok=True)

    detector = PartsDetector([frames[k] for k in empty])
    for k, frame in frames.items():
        if k in empty and len(empty) > 1:    # test each empty frame against the others
            result = PartsDetector([frames[e] for e in empty if e != k], detector.H).detect(frame)
        else:
            result = detector.detect(frame)
        cv2.imwrite(str(out_dir / (pathlib.Path(k).stem + ".jpg")), draw(frame, result))
        flag = "  LIGHTING CHANGE" if result["lighting_change"] else ""
        print(f"{k:24s} parts {len(result['parts']):3d} | obstacles {len(result['obstacles'])}{flag}")
    print(f"overlays in {out_dir}")


if __name__ == "__main__":
    main()
