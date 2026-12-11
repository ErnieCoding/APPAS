"""navigation_node: drives the robot to a goal on the floor.

    python navigation_node.py [--view | --viz]

Subscribes
  appas/loc/pose       robot pose from ekf_node
  appas/map/grid       occupancy grid from parts_mapper
  appas/map/parts      parts on the floor (for "part" goals)
  appas/nav/goal       {"goal_id", "type": "pose", "x", "y", "theta"?}       drive to a pose
                       {"goal_id", "type": "part", "part_id": <id> | "nearest"}  stop with the part
                                                     --standoff m straight ahead
                       {"goal_id", "type": "dock"}   back to the dock (calibrate_robot.py dock)
                       {"type": "cancel"}
Publishes
  appas/cmd/base_vel   while driving (20 Hz)
  appas/nav/status     {"stamp", "goal_id", "state": idle|driving|arrived|failed|cancelled,
                        "reason", "goal": [x, y, theta], "pose": [x, y, theta], "dist_m",
                        "heading_err_rad", "path": [[x, y], ...]}, 5 Hz and on every change

Driving: plan with A* (planner.py), follow the path with a look-ahead point, slow down near
the goal, then turn to the goal heading. The base is holonomic, so it translates and turns
at the same time. Commands are divided by the measured odometry scale so the robot moves at
the speed asked for. If the pose stops arriving the robot stops; if it makes no progress it
replans, and gives up after a few tries.
"""
import argparse
import json
import pathlib
import sys
import threading
import time

import cv2
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "localization")]
from common import bus  # noqa: E402
from planner import Planner  # noqa: E402
from robot_tag import load_geometry  # noqa: E402

RATE_HZ = 20
V_MAX, W_MAX = 0.15, 0.5             # m/s, rad/s (slow: the robot is tethered)
LOOKAHEAD_M = 0.15
K_POS, K_HEAD = 1.5, 1.5             # proportional gains (1/s)
POS_TOL_M, HEAD_TOL_RAD = 0.02, np.radians(5)
POSE_TIMEOUT_S = 0.4
STUCK_S, STUCK_PROGRESS_M = 5.0, 0.02
MAX_REPLANS = 3
BLOCK_CHECK_S = 1.0


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def lookahead(path, pos, dist):
    """Point `dist` further along the path than the path point closest to pos."""
    pts = np.asarray(path)
    best = (np.inf, 0, 0.0)
    for i in range(len(pts) - 1):                      # closest point on each segment
        a, b = pts[i], pts[i + 1]
        t = np.clip(np.dot(pos - a, b - a) / max(np.dot(b - a, b - a), 1e-12), 0, 1)
        d = np.linalg.norm(a + t * (b - a) - pos)
        if d < best[0]:
            best = (d, i, t)
    _, i, t = best
    point = pts[i] + t * (pts[i + 1] - pts[i])
    remaining = dist
    while i < len(pts) - 1:
        seg = pts[i + 1] - point
        n = np.linalg.norm(seg)
        if n >= remaining:
            return point + seg / max(n, 1e-12) * remaining
        remaining -= n
        point, i = pts[i + 1], i + 1
    return pts[-1]


def draw(planner, path, pose, goal, parts):
    """Top-down view: obstacles black, safety margin grey, parts orange."""
    if planner.grid is None:
        return np.zeros((200, 300, 3), np.uint8)
    img = np.full(planner.grid.shape + (3,), 255, np.uint8)
    img[planner.forbidden] = (200, 200, 200)
    img[planner.obstacle] = (40, 40, 40)
    img[planner.grid == 50] = (0, 140, 255)
    img = cv2.resize(img, None, fx=5, fy=5, interpolation=cv2.INTER_NEAREST)
    to_px = lambda xy: tuple(int(v * 5) for v in planner.cells(xy)[0])     # noqa: E731
    for p in parts:
        cv2.putText(img, str(p["id"]), to_px([p["x"], p["y"]]), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 90, 200), 1)
    if path:
        cv2.polylines(img, [np.int32([to_px(q) for q in path])], False, (255, 80, 0), 2)
    for xyth, color in ((goal, (0, 160, 0)), (pose, (0, 0, 220))):
        if xyth is not None:
            p0 = to_px(xyth[:2])
            p1 = to_px(np.asarray(xyth[:2]) + 0.12 * np.array([np.cos(xyth[2]), np.sin(xyth[2])]))
            cv2.circle(img, p0, 6, color, 2)
            cv2.arrowedLine(img, p0, p1, color, 2)
    return img


class Navigator:
    def __init__(self, args):
        geometry = load_geometry()
        scale = geometry.get("odom_scale", {})
        self.scale_v, self.scale_w = scale.get("v", 1.0), scale.get("w", 1.0)
        self.dock = geometry.get("dock")
        self.standoff_m = args.standoff
        self.planner = Planner(args.robot_radius)
        self.lock = threading.Lock()
        self.pose = self.pose_t = self.grid = None
        self.parts = []
        self.goal_msg = None          # goal request waiting to be handled
        self.reset("idle")

    def reset(self, state, reason=""):
        self.state, self.reason = state, reason
        self.goal = self.path = self.target_part = None
        self.replans, self.progress, self.last_check = 0, None, 0.0
        self.goal_id = getattr(self, "goal_id", None) if state in ("arrived", "failed", "cancelled") else None

    # -- goals ------------------------------------------------------------------------
    def resolve_goal(self, msg):
        """(goal pose [x, y, theta|None], part xy or None) for a goal message, or an error string."""
        kind = msg.get("type", "pose")
        if kind == "pose":
            return [msg["x"], msg["y"], msg.get("theta")], None
        if kind == "dock":
            if not self.dock:
                return "no dock recorded (calibrate_robot.py dock)"
            return [self.dock["x"], self.dock["y"], self.dock["theta"]], None
        if kind == "part":
            if not self.parts:
                return "no parts on the floor"
            want = msg.get("part_id", "nearest")
            if want == "nearest":
                part = min(self.parts, key=lambda p: np.hypot(p["x"] - self.pose[0], p["y"] - self.pose[1]))
            else:
                match = [p for p in self.parts if p["id"] == want]
                if not match:
                    return f"part {want} is not on the map"
                part = match[0]
            part_xy = np.array([part["x"], part["y"]])
            self.planner.set_grid(*self.grid, target_xy=part_xy)
            pose = self.planner.standoff(self.pose[:2], part_xy, self.standoff_m)
            if pose is None:
                return f"no reachable spot {self.standoff_m:.2f} m from part {part['id']}"
            return list(pose), part_xy
        return f"unknown goal type {kind!r}"

    def replan(self, now):
        self.planner.set_grid(*self.grid, target_xy=self.target_part)
        self.path = self.planner.plan(self.pose[:2], self.goal[:2], goal_in_margin=self.target_part is None)
        self.progress = (now, np.linalg.norm(self.pose[:2] - self.goal[:2]))
        return self.path is not None

    # -- control loop -----------------------------------------------------------------
    def step(self, now):
        """One control tick; returns the base velocity command (vx, vy, wz) or None."""
        with self.lock:
            msg, self.goal_msg = self.goal_msg, None
            pose_ok = self.pose is not None and now - self.pose_t < POSE_TIMEOUT_S

        if msg is not None:
            if msg.get("type") == "cancel":
                self.reset("cancelled", "cancelled by request")
                return (0.0, 0.0, 0.0)
            self.goal_id = msg.get("goal_id")
            if not pose_ok or self.grid is None:
                self.reset("failed", "no robot pose" if not pose_ok else "no map yet")
                return None
            result = self.resolve_goal(msg)
            if isinstance(result, str):
                self.reset("failed", result)
                return None
            self.goal, self.target_part = result
            self.replans, self.state, self.reason = 0, "driving", ""
            if not self.replan(now):
                self.reset("failed", "no path to the goal")
                return None

        if self.state != "driving":
            return None
        if not pose_ok:
            self.reason = "waiting for the robot pose"
            return (0.0, 0.0, 0.0)

        pos, theta = self.pose[:2], self.pose[2]
        dist = np.linalg.norm(self.goal[:2] - pos)
        goal_theta = self.goal[2] if self.goal[2] is not None else theta
        head_err = wrap(goal_theta - theta)
        if dist < POS_TOL_M and abs(head_err) < HEAD_TOL_RAD:
            self.state, self.reason = "arrived", ""
            return (0.0, 0.0, 0.0)

        # something new on the path (a person, a box): plan around it
        if now - self.last_check >= BLOCK_CHECK_S:
            self.last_check = now
            self.planner.set_grid(*self.grid, target_xy=self.target_part)
            path = [pos] + [np.asarray(q) for q in self.path[1:]]
            if self.planner.blocked(path, goal_in_margin=self.target_part is None) and not self.replan(now):
                self.reset("failed", "path blocked")
                return (0.0, 0.0, 0.0)

        # no progress for a while: replan (the map may have changed), then give up
        start_t, start_d = self.progress
        if dist < start_d - STUCK_PROGRESS_M or dist < POS_TOL_M:
            self.progress = (now, dist)
        elif now - start_t > STUCK_S:
            self.replans += 1
            if self.replans > MAX_REPLANS or not self.replan(now):
                self.reset("failed", "no progress")
                return (0.0, 0.0, 0.0)

        target = lookahead(self.path, pos, LOOKAHEAD_M) if dist > POS_TOL_M else pos
        direction = target - pos
        speed = min(V_MAX, K_POS * dist)
        v_world = direction / max(np.linalg.norm(direction), 1e-9) * speed if dist > POS_TOL_M else np.zeros(2)
        wz = float(np.clip(K_HEAD * head_err, -W_MAX, W_MAX))
        c, s = np.cos(theta), np.sin(theta)
        vx, vy = c * v_world[0] + s * v_world[1], -s * v_world[0] + c * v_world[1]     # world -> body
        return (vx / self.scale_v, vy / self.scale_v, wz / self.scale_w)

    def status(self, now):
        dist = head = None
        if self.goal is not None and self.pose is not None:
            dist = float(np.linalg.norm(self.goal[:2] - self.pose[:2]))
            if self.goal[2] is not None:
                head = float(wrap(self.goal[2] - self.pose[2]))
        return {"stamp": now, "goal_id": self.goal_id, "state": self.state, "reason": self.reason,
                "goal": None if self.goal is None else [float(v) if v is not None else None for v in self.goal],
                "pose": None if self.pose is None else [float(v) for v in self.pose],
                "dist_m": dist, "heading_err_rad": head,
                "path": None if self.path is None else [[float(a), float(b)] for a, b in self.path]}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--robot-radius", type=float, default=0.25,
                   help="robot footprint radius incl. the arm in its driving pose, m")
    p.add_argument("--standoff", type=float, default=0.25, help="part distance in front of the base centre, m")
    p.add_argument("--view", action="store_true", help="show the map, path and robot")
    p.add_argument("--viz", action="store_true", help="publish that view for the browser dashboard")
    bus.add_zenoh_args(p)
    args = p.parse_args()

    nav = Navigator(args)
    session = bus.open_session(args)

    def on_pose(sample):
        m = bus.loads(sample.payload)
        with nav.lock:
            nav.pose, nav.pose_t = np.array([m["x"], m["y"], m["theta"]]), time.time()

    def on_grid(sample):
        grid, meta = bus.decode_grid(sample.payload, sample.attachment)
        with nav.lock:
            nav.grid = (grid.copy(), meta)

    def on_parts(sample):
        with nav.lock:
            nav.parts = bus.loads(sample.payload)["parts"]

    def on_goal(sample):
        with nav.lock:
            nav.goal_msg = bus.loads(sample.payload)

    subs = [session.declare_subscriber(bus.key("loc/pose"), on_pose),
            session.declare_subscriber(bus.key("map/grid"), on_grid),
            session.declare_subscriber(bus.key("map/parts"), on_parts),
            session.declare_subscriber(bus.key("nav/goal"), on_goal)]
    pub_cmd = session.declare_publisher(bus.key("cmd/base_vel"))
    pub_status = session.declare_publisher(bus.key("nav/status"))
    viz = bus.ViewPublisher(session, "navigation") if args.viz else None
    print(f"navigation_node: robot radius {args.robot_radius:.2f} m, standoff {args.standoff:.2f} m, "
          f"odometry scale v {nav.scale_v:.3f} w {nav.scale_w:.3f}; waiting for goals on {bus.key('nav/goal')}")

    last_status, last_state = 0.0, None
    try:
        while True:
            t = time.time()
            cmd = nav.step(t)
            if cmd is not None:
                pub_cmd.put(bus.dumps({"stamp": t, "vx": cmd[0], "vy": cmd[1], "wz": cmd[2]}))
            if t - last_status >= 0.2 or nav.state != last_state:
                pub_status.put(bus.dumps(nav.status(t)))
                if nav.state != last_state:
                    print(f"  {nav.state}" + (f": {nav.reason}" if nav.reason else "")
                          + (f" (goal {nav.goal_id})" if nav.goal_id is not None else ""))
                last_status, last_state = t, nav.state
            if args.view or (viz is not None and viz.due()):
                goal = None if nav.goal is None else [nav.goal[0], nav.goal[1], nav.goal[2] or 0.0]
                view = draw(nav.planner, nav.path, nav.pose, goal, nav.parts)
                if viz is not None:
                    viz.put(view)
            if args.view:
                cv2.imshow("navigation", view)
                if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                    break
            time.sleep(max(0.0, 1.0 / RATE_HZ - (time.time() - t)))
    except KeyboardInterrupt:
        pass
    finally:
        pub_cmd.put(bus.dumps({"stamp": time.time(), "vx": 0.0, "vy": 0.0, "wz": 0.0}))
        for s in subs:
            s.undeclare()
        session.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
