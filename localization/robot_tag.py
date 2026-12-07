"""Robot pose (x, y, theta) on the floor from the robot's ArUco tag in an overhead frame.

The floor map H (floor_map.py) is exact for points ON the floor. The robot tag sits at
some height above it, so H maps the tag's corners to where their camera rays hit the
floor: a copy of the tag enlarged by 1/k about the point under the camera (nadir), with
    k = (camera height - tag height) / camera height.
So   true corner = nadir + k * (floor hit - nadir).
k is measured from the tag itself (its true side is known), and the nadir only needs to
be roughly right: a 10 cm error there moves the pose by about 1 cm. Neither needs the
(unstable) overhead intrinsics; the heading needs neither at all.

k comes from, in order of preference (calibration/robot_geometry.json):
  tag_height_m    measured height of the tag above the floor: k = (H_cam - h) / H_cam
  tag_side_m      measured side of the printed black square: k = side / projected side,
                  measured in every frame (default: the nominal 0.075 m)
Other geometry (written by calibrate_robot.py):
  tag_to_base_m   [forward, left] from the tag centre to the base's centre of rotation
"""
import json
import pathlib
import sys

import cv2
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "mapping"))
from floor_map import floor_to_pixel, load_floor_map, pixel_to_floor  # noqa: E402

TARGETS = json.loads((ROOT / "calibration" / "targets" / "targets.json").read_text())
ROBOT_ID = TARGETS["robot_tag"]["id"]
TAG_SIDE_M = TARGETS["robot_tag"]["marker_size_m"]
FLOOR_IDS = TARGETS["floor_tags"]["ids"]
GEOMETRY = ROOT / "calibration" / "robot_geometry.json"
DEFAULT_F_PX = 1987.0          # Brio 100 at 1920x1080 (58 deg diagonal), if no calibration


def load_geometry():
    return json.loads(GEOMETRY.read_text()) if GEOMETRY.exists() else {}


def save_geometry(updates):
    geometry = load_geometry()
    geometry.update(updates)
    GEOMETRY.write_text(json.dumps(geometry, indent=2) + "\n")
    return geometry


def camera_nadir(H, size=(1920, 1080)):
    """(nadir xy, camera height) from the floor map and an approximate focal length."""
    calib = ROOT / "calibration" / "intrinsics" / "overhead.json"
    f = DEFAULT_F_PX
    if calib.exists():
        K = json.loads(calib.read_text())["camera_matrix"]
        f = (K[0][0] + K[1][1]) / 2         # focal length only; its image centre is unreliable
    K = np.array([[f, 0, (size[0] - 1) / 2], [0, f, (size[1] - 1) / 2], [0, 0, 1]])
    centres = np.array(list(json.loads((ROOT / "calibration" / "floor_frame.json").read_text())
                            ["floor_tag_centers_m"].values()))
    lo, hi = centres.min(0), centres.max(0)
    floor = np.stack(np.meshgrid(np.linspace(lo[0], hi[0], 8), np.linspace(lo[1], hi[1], 8)), -1).reshape(-1, 2)
    _, rvec, tvec = cv2.solvePnP(np.c_[floor, np.zeros(len(floor))], floor_to_pixel(H, floor), K, None)
    cam = (-cv2.Rodrigues(rvec)[0].T @ tvec).ravel()
    return cam[:2], abs(cam[2])


class RobotTag:
    def __init__(self, H=None):
        self.H = load_floor_map() if H is None else H
        self.nadir, self.camera_height = camera_nadir(self.H)
        geometry = load_geometry()
        self.tag_side = geometry.get("tag_side_m", TAG_SIDE_M)
        h = geometry.get("tag_height_m")
        self.k = None if h is None else (self.camera_height - h) / self.camera_height
        self.offset = np.array(geometry.get("tag_to_base_m", [0.0, 0.0]), float)
        params = cv2.aruco.DetectorParameters()
        params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX     # ~55 px tag: corners matter
        self.detector = cv2.aruco.ArucoDetector(
            cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, TARGETS["aruco_dictionary"])), params)
        self.clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
        ref = json.loads((ROOT / "calibration" / "floor_map.json").read_text())["tag_pixels"]
        self.ref_tag_px = {int(i): np.array(p) for i, p in ref.items()}
        self.drift = np.eye(2, 3)        # maps this camera's current pixels -> floor-map pixels

    def detect(self, gray):
        """{tag id: (4, 2) corners in frame pixels}."""
        corners, ids, _ = self.detector.detectMarkers(self.clahe.apply(gray))
        return {} if ids is None else {int(i): c.reshape(4, 2) for c, i in zip(corners, ids.ravel())}

    def update_drift(self, tags, smoothing=0.3):
        """Follow slow camera drift using the floor tags seen in this frame (needs 3+)."""
        seen = [i for i in FLOOR_IDS if i in tags]
        if len(seen) < 3:
            return
        now = np.array([tags[i].mean(0) for i in seen], np.float32)
        ref = np.array([self.ref_tag_px[i] for i in seen], np.float32)
        A, _ = cv2.estimateAffine2D(now, ref) if len(seen) >= 4 else (cv2.getAffineTransform(now, ref), None)
        if A is not None:
            self.drift = (1 - smoothing) * self.drift + smoothing * A

    def measure_k(self, corners):
        """k from this frame: true tag side / side of its floor projection."""
        F = pixel_to_floor(self.H, cv2.transform(corners.reshape(-1, 1, 2), self.drift).reshape(-1, 2))
        side = np.mean(np.linalg.norm(F - np.roll(F, 1, axis=0), axis=1))
        return self.tag_side / side

    def pose(self, corners, k=None):
        """Base pose {x, y, theta} plus the tag's own position, from the robot tag's corners."""
        k_size = self.measure_k(corners)
        k = k if k is not None else (self.k if self.k is not None else k_size)
        F = pixel_to_floor(self.H, cv2.transform(corners.reshape(-1, 1, 2), self.drift).reshape(-1, 2))
        T = self.nadir + k * (F - self.nadir)                     # corners at tag height
        tag_xy = T.mean(0)
        forward = (T[0] + T[1]) / 2 - (T[2] + T[3]) / 2          # tag's top edge = robot front
        theta = float(np.arctan2(forward[1], forward[0]))
        c, s = np.cos(theta), np.sin(theta)
        base = tag_xy + np.array([[c, -s], [s, c]]) @ self.offset
        return {"x": float(base[0]), "y": float(base[1]), "theta": theta,
                "tag_x": float(tag_xy[0]), "tag_y": float(tag_xy[1]), "k": float(k), "k_size": float(k_size)}
