"""parts_mapper node: parts on the floor and an occupancy grid, from the overhead camera.

    python parts_mapper.py [--view | --viz]

Subscribes
  appas/overhead/image   frames from overhead_camera.py
  appas/loc/pose         {"x", "y", "theta"} robot pose (optional; tells which obstacle is the robot)
  appas/map/remove       {"id": <part id>, "reason": "picked" | "not_a_part"}
Publishes
  appas/map/parts        {"stamp", "parts": [{"id", "x", "y", "area_mm2", "first_seen",
                          "last_seen", "occluded"}], "tentative": n}
  appas/map/grid         uint8 cells, 0 = free, 50 = part, 100 = obstacle or outside the arena;
                         attachment {"stamp", "origin": [x0, y0], "resolution", "rows", "cols",
                         "robot_excluded"}. Cell [r, c] is centred at
                         x = x0 + (r + 0.5) * resolution, y = y0 + (c + 0.5) * resolution.
                         Obstacles are not inflated: the planner adds the robot's radius.

The empty-floor reference is read from --background: frames captured with
capture_overhead.py under the label "empty" (no parts, robot or people in view).
"""
import argparse
import collections
import json
import pathlib
import sys
import threading
import time

import cv2
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from common import bus  # noqa: E402
from floor_map import floor_to_pixel  # noqa: E402
from parts_detector import PartsDetector  # noqa: E402
from parts_tracker import PartsTracker  # noqa: E402

GRID_RES_M, GRID_MARGIN_M = 0.02, 0.10
GRID_PERIOD_S = 1.0
PART_RADIUS_M = 0.03          # soft-cost disc drawn around each part in the grid
HIDE_MARGIN_M = 0.06          # a part this close to an obstacle outline counts as hidden
ROBOT_RADIUS_M = 0.25         # obstacle within this of the robot pose = the robot itself
POSE_MAX_AGE_S = 0.5


class Grid:
    """Occupancy grid over the arena, rows along world +x, columns along world +y."""

    def __init__(self):
        tags = json.loads((ROOT / "calibration" / "floor_frame.json").read_text())["floor_tag_centers_m"]
        pts = np.array(list(tags.values()), float)
        (self.x0, self.y0), (x1, y1) = pts.min(0) - GRID_MARGIN_M, pts.max(0) + GRID_MARGIN_M
        self.rows = int(np.ceil((x1 - self.x0) / GRID_RES_M))
        self.cols = int(np.ceil((y1 - self.y0) / GRID_RES_M))
        self.base = np.full((self.rows, self.cols), 100, np.uint8)
        cv2.fillPoly(self.base, [self._cells(cv2.convexHull(np.float32(pts)).reshape(-1, 2))], 0)

    def _cells(self, xy):
        xy = np.asarray(xy, float).reshape(-1, 2)
        return np.int32(np.round(np.c_[(xy[:, 1] - self.y0) / GRID_RES_M, (xy[:, 0] - self.x0) / GRID_RES_M]))

    def render(self, obstacles, parts_xy):
        grid = self.base.copy()
        for poly in obstacles:
            cv2.fillPoly(grid, [self._cells(poly)], 100)
        soft = np.zeros_like(grid)
        r = int(np.ceil(PART_RADIUS_M / GRID_RES_M))
        for xy in parts_xy:
            cv2.circle(soft, tuple(int(v) for v in self._cells(xy)[0]), r, 50, -1)
        return np.where(grid == 100, grid, np.maximum(grid, soft))

    def meta(self):
        return {"origin": [self.x0, self.y0], "resolution": GRID_RES_M}


def inside_or_near(poly, xy, margin):
    return cv2.pointPolygonTest(np.float32(poly).reshape(-1, 1, 2), tuple(map(float, xy)), True) >= -margin


def draw(frame, result, tracker, robot_poly_ids, H):
    view = frame.copy()
    for i, c in enumerate(result["obstacles"]):
        cv2.drawContours(view, [c], -1, (255, 120, 0) if i in robot_poly_ids else (0, 0, 255), 2)
    A = result["align"]
    for t in tracker.tracks.values():
        u, v = A[:, :2] @ floor_to_pixel(H, [t.xy])[0] + A[:, 2]    # reference -> this frame
        color = (150, 150, 150) if t.occluded else (0, 255, 0) if t.confirmed else (0, 220, 255)
        cv2.circle(view, (int(u), int(v)), 16, color, 2)
        cv2.putText(view, str(t.id), (int(u) + 18, int(v) + 6), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
    n = len(tracker.confirmed())
    cv2.putText(view, f"{n} parts  (green confirmed, yellow new, grey hidden; blue = robot)",
                (20, 45), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2, cv2.LINE_AA)
    return cv2.resize(view, None, fx=2 / 3, fy=2 / 3, interpolation=cv2.INTER_AREA)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--background", default=str(ROOT / "data" / "overhead" / "empty"),
                   help="folder of empty-floor frames (default: data/overhead/empty)")
    p.add_argument("--rate", type=float, default=3.0, help="frames processed per second")
    p.add_argument("--view", action="store_true", help="show a window with the detections")
    p.add_argument("--viz", action="store_true", help="publish that view for the browser dashboard")
    bus.add_zenoh_args(p)
    args = p.parse_args()

    empties = [cv2.imread(str(f)) for f in sorted(pathlib.Path(args.background).glob("*.png"))]
    if not empties:
        raise SystemExit(f"No empty-floor frames in {args.background}; capture some with "
                         "mapping/capture_overhead.py (label 'empty')")
    detector = PartsDetector(empties)
    tracker = PartsTracker()
    grid = Grid()

    lock = threading.Lock()
    latest = {"image": None, "pose": None}
    removals = collections.deque()

    def on_image(sample):
        with lock:
            latest["image"] = (bytes(sample.payload.to_bytes()), sample.attachment)

    def on_pose(sample):
        with lock:
            latest["pose"] = bus.loads(sample.payload)

    def on_remove(sample):
        removals.append(bus.loads(sample.payload))

    session = bus.open_session(args)
    subs = [session.declare_subscriber(bus.key("overhead/image"), on_image),
            session.declare_subscriber(bus.key("loc/pose"), on_pose),
            session.declare_subscriber(bus.key("map/remove"), on_remove)]
    pub_parts = session.declare_publisher(bus.key("map/parts"))
    pub_grid = session.declare_publisher(bus.key("map/grid"))
    viz = bus.ViewPublisher(session, "parts_mapper") if args.viz else None
    print(f"parts_mapper: {len(empties)} empty-floor frames; waiting for {bus.key('overhead/image')} ...")

    last_grid, last_report, processed = 0.0, time.time(), 0
    try:
        while True:
            with lock:
                item, pose = latest["image"], latest["pose"]
                latest["image"] = None
            if item is None:
                time.sleep(0.01)
                continue
            t0 = time.time()
            frame, meta = bus.decode_jpeg(*item)
            now = meta.get("stamp", t0)
            result = detector.detect(frame)

            robot_xy = None
            if pose and now - pose.get("stamp", 0) < POSE_MAX_AGE_S:
                robot_xy = np.array([pose["x"], pose["y"]])
            polys = result["obstacles_floor"]
            robot_ids = {i for i, poly in enumerate(polys)
                         if robot_xy is not None and inside_or_near(poly, robot_xy, ROBOT_RADIUS_M)}

            if result["lighting_change"]:
                detector.rebase([t.xy for t in tracker.tracks.values()])
                print("  lighting change: empty-floor model rebuilt, known parts kept")
            else:
                def hidden(xy):
                    if robot_xy is not None and np.linalg.norm(xy - robot_xy) < ROBOT_RADIUS_M:
                        return True
                    return any(inside_or_near(poly, xy, HIDE_MARGIN_M) for poly in polys)
                tracker.update(result["parts"], now, hidden)
                detector.adapt()

            while removals:
                msg = removals.popleft()
                xy = tracker.remove(msg.get("id"), msg.get("reason", "picked"))
                if xy is not None and msg.get("reason") == "not_a_part":
                    detector.absorb(xy)
                print(f"  part {msg.get('id')} removed ({msg.get('reason', 'picked')})")

            confirmed = tracker.confirmed()
            pub_parts.put(bus.dumps({"stamp": now, "parts": [t.as_dict() for t in confirmed],
                                     "tentative": len(tracker.tracks) - len(confirmed)}))
            if now - last_grid >= GRID_PERIOD_S:
                cells = grid.render([poly for i, poly in enumerate(polys) if i not in robot_ids],
                                    [t.xy for t in confirmed])
                payload, attachment = bus.encode_grid(cells, stamp=now, robot_excluded=robot_xy is not None,
                                                      **grid.meta())
                pub_grid.put(payload, attachment=attachment)
                last_grid = now

            processed += 1
            if time.time() - last_report >= 10:
                print(f"  {processed / (time.time() - last_report):.1f} frames/s | {len(confirmed)} parts | "
                      f"{len(polys)} obstacles | noise {result['noise_sigma']:.4f}")
                last_report, processed = time.time(), 0
            if viz is not None and viz.due():
                viz.put(draw(frame, result, tracker, robot_ids, detector.H))
            if args.view:
                cv2.imshow("parts_mapper", draw(frame, result, tracker, robot_ids, detector.H))
                if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                    break
            time.sleep(max(0.0, 1.0 / args.rate - (time.time() - t0)))
    except KeyboardInterrupt:
        pass
    finally:
        session.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
