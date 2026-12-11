"""task_node: the cleanup mission. Dock -> parts -> dock, and again whenever new parts appear.

    python task/task_node.py [--manual]

Subscribes  appas/map/parts, appas/loc/pose, appas/nav/status, appas/robot/status, appas/task/cmd
Queries     appas/manip/home, appas/manip/grasp_loop, appas/manip/stop   (manipulation_node)
Publishes   appas/nav/goal, appas/map/remove,
            appas/task/status  {"stamp", "state", "auto", "cycle", "target", counts, timers, ...} 2 Hz
            appas/task/event   {"stamp", "event", "cycle", ...} one per step (recorded for analysis)

A cycle starts once parts have been on the floor for --settle-s seconds (automatic) or on a
"start" command (--manual), and ends back at the dock. Within a cycle: put the arm in its
driving pose, drive to the nearest part, run the manipulation grasp loop (it picks every bolt
it can see from there), repeat; when no part is left, drive back to the dock.

Parts added at any time are cleaned up: during a cycle they join the queue (also while
driving back to the dock), while docked they start a new cycle. A part that fails
--max-attempts visits is skipped until it disappears from the floor (or "reset_skipped").
Parts next to a spot the robot has just cleaned are left alone until the overhead camera
has seen that spot again: the robot hides them while it is there, and most were picked.

task/cmd  {"cmd": "start"}          clean automatically (the default unless --manual)
          {"cmd": "stop"}           cancel driving / grasping now and wait
          {"cmd": "dock"}           cancel, drive to the dock and wait there
          {"cmd": "reset_skipped"}  try skipped parts again
"""
import argparse
import pathlib
import sys
import threading
import time

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "localization")]
from common import bus  # noqa: E402
from robot_tag import load_geometry  # noqa: E402

POSE_MAX_AGE_S = 1.0
DOCK_TOL_M, DOCK_TOL_RAD = 0.08, np.radians(15)
SKIP_RADIUS_M = 0.05          # a part this close to a skipped spot is the same part
VISITED_RADIUS_M = 0.15       # parts this close to a cleaned spot wait for a fresh overhead look
STATUS_PERIOD_S = 0.5


class Aborted(Exception):
    pass


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


class Task:
    def __init__(self, session, args):
        self.session, self.args = session, args
        self.dock = load_geometry().get("dock")
        self.lock = threading.Lock()
        self.parts, self.pose, self.pose_t = [], None, 0.0
        self.nav, self.robot = {}, {}
        self.auto = not args.manual
        self.abort = threading.Event()          # set by stop / dock commands
        self.dock_requested = False
        self.state, self.message = "starting", ""
        self.target = None
        self.skipped = []                        # [{"xy", "t", "id"}]
        self.visited = []                        # [(xy, t)] spots just cleaned
        self.attempts = []                       # [[xy, n]] failed visits per spot (this cycle)
        self.cycle = 0
        self.cycle_stats = None
        self.last_cycle = None
        self.picked_total = 0
        self.distance_m, self.last_xy = 0.0, None
        self.pub_goal = session.declare_publisher(bus.key("nav/goal"))
        self.pub_remove = session.declare_publisher(bus.key("map/remove"))
        self.pub_status = session.declare_publisher(bus.key("task/status"))
        self.pub_event = session.declare_publisher(bus.key("task/event"))

    # -- inputs ---------------------------------------------------------------------
    def on_parts(self, sample):
        with self.lock:
            self.parts = bus.loads(sample.payload)["parts"]

    def on_pose(self, sample):
        m = bus.loads(sample.payload)
        xy = np.array([m["x"], m["y"]])
        with self.lock:
            self.pose, self.pose_t = np.array([m["x"], m["y"], m["theta"]]), time.time()
            if self.cycle_stats is not None and self.last_xy is not None:
                step = float(np.linalg.norm(xy - self.last_xy))
                if step < 0.2:                   # ignore jumps (e.g. a tag re-acquired)
                    self.distance_m += step
            self.last_xy = xy

    def on_nav(self, sample):
        with self.lock:
            self.nav = bus.loads(sample.payload)

    def on_robot(self, sample):
        with self.lock:
            self.robot = bus.loads(sample.payload)

    def on_cmd(self, sample):
        cmd = bus.loads(sample.payload).get("cmd")
        print(f"task: command {cmd!r}", flush=True)
        if cmd == "start":
            self.auto, self.dock_requested = True, False
            self.abort.clear()
        elif cmd == "stop":
            self.auto = False
            self.abort.set()
        elif cmd == "dock":
            self.auto, self.dock_requested = False, True
            self.abort.set()
        elif cmd == "reset_skipped":
            with self.lock:
                self.skipped.clear()
            self.event("skipped_reset")
        self.publish_status()

    # -- helpers --------------------------------------------------------------------
    def event(self, name, **data):
        msg = {"stamp": time.time(), "event": name, "cycle": self.cycle, **data}
        self.pub_event.put(bus.dumps(msg))
        extra = " ".join(f"{k}={v}" for k, v in data.items() if k not in ("parts",))
        print(f"task: [{name}] {extra}", flush=True)

    def set_state(self, state, message=""):
        if state != self.state or message != self.message:
            self.state, self.message = state, message
            self.publish_status()

    def snapshot(self):
        with self.lock:
            pose_ok = self.pose is not None and time.time() - self.pose_t < POSE_MAX_AGE_S
            return list(self.parts), (self.pose.copy() if pose_ok else None)

    def at_dock(self, pose):
        if pose is None or not self.dock:
            return False
        return (np.hypot(pose[0] - self.dock["x"], pose[1] - self.dock["y"]) < DOCK_TOL_M
                and abs(wrap(pose[2] - self.dock["theta"])) < DOCK_TOL_RAD)

    def eligible(self, parts=None):
        """Parts the robot should go for now."""
        if parts is None:
            parts, _ = self.snapshot()
        now = time.time()
        with self.lock:
            # forget skipped spots whose part is gone from the floor
            self.skipped = [s for s in self.skipped
                            if any(np.hypot(p["x"] - s["xy"][0], p["y"] - s["xy"][1]) < SKIP_RADIUS_M for p in parts)
                            or now - s["t"] < 10.0]
            skipped = [s["xy"] for s in self.skipped]
            visited = list(self.visited)
        out = []
        for p in parts:
            xy = np.array([p["x"], p["y"]])
            if now - p["first_seen"] < self.args.settle_s:
                continue                         # still being placed: wait until it settles
            if any(np.linalg.norm(xy - s) < SKIP_RADIUS_M for s in skipped):
                continue
            if any(np.linalg.norm(xy - v) < VISITED_RADIUS_M and p["last_seen"] < t + 1.0 for v, t in visited):
                continue                         # hidden by the robot since we cleaned there
            out.append(p)
        return out

    def check_robot(self):
        with self.lock:
            fault = self.robot.get("arm_fault")
        if fault:
            self.auto = False
            self.event("arm_fault", fault=fault)
            raise Aborted(f"arm fault: {fault.get('joint')} (restart robot_node)")

    def wait(self, seconds):
        deadline = time.time() + seconds
        while time.time() < deadline:
            if self.abort.is_set():
                raise Aborted("stopped")
            time.sleep(0.05)

    # -- actions --------------------------------------------------------------------
    def manip(self, action, timeout, **request):
        """Query manipulation_node; returns its reply dict. Stops the arm if aborted."""
        result = {}

        def worker():
            try:
                for reply in self.session.get(bus.key(f"manip/{action}"), payload=bus.dumps(request), timeout=timeout):
                    result.update(bus.loads(reply.ok.payload) if reply.ok is not None
                                  else {"ok": False, "error": "error reply"})
                    return
                result.update({"ok": False, "error": "no reply (is manipulation_node running?)"})
            except Exception as exc:
                result.update({"ok": False, "error": str(exc)})

        t = threading.Thread(target=worker, daemon=True)
        t.start()
        while t.is_alive():
            t.join(0.1)
            if self.abort.is_set():
                list(self.session.get(bus.key("manip/stop"), timeout=3.0))
                t.join(10.0)
                raise Aborted("stopped")
            self.check_robot()
        return result

    def navigate(self, goal, timeout, watch_part=None, watch_new_parts=False):
        """Send a nav goal and wait; returns (state, reason). Cancels on abort, if the watched
        part disappears from the map, or (watch_new_parts) when a part becomes eligible."""
        goal_id = f"task-{self.cycle}-{time.time():.3f}"
        self.pub_goal.put(bus.dumps({"goal_id": goal_id, **goal}))
        t0, missing_since = time.time(), None
        while True:
            time.sleep(0.1)
            with self.lock:
                nav = dict(self.nav)
            if nav.get("goal_id") == goal_id and nav.get("state") in ("arrived", "failed", "cancelled"):
                return nav["state"], nav.get("reason", ""), time.time() - t0
            if self.abort.is_set():
                self.pub_goal.put(bus.dumps({"type": "cancel"}))
                raise Aborted("stopped")
            self.check_robot()
            if time.time() - t0 > timeout:
                self.pub_goal.put(bus.dumps({"type": "cancel"}))
                return "failed", f"timeout after {timeout:.0f} s", time.time() - t0
            if watch_part is not None:
                parts, _ = self.snapshot()
                if any(p["id"] == watch_part for p in parts):
                    missing_since = None
                else:
                    missing_since = missing_since or time.time()
                    if time.time() - missing_since > 2.0:        # someone picked it up
                        self.pub_goal.put(bus.dumps({"type": "cancel"}))
                        return "cancelled", "part disappeared from the map", time.time() - t0
            if watch_new_parts and self.auto and self.eligible():
                self.pub_goal.put(bus.dumps({"type": "cancel"}))
                return "cancelled", "new parts on the floor", time.time() - t0

    def attempt_count(self, xy):
        for spot in self.attempts:
            if np.linalg.norm(np.asarray(spot[0]) - xy) < SKIP_RADIUS_M:
                return spot
        spot = [xy, 0]
        self.attempts.append(spot)
        return spot

    def fail_visit(self, part, reason):
        xy = np.array([part["x"], part["y"]])
        spot = self.attempt_count(xy)
        spot[1] += 1
        self.cycle_stats["failed_visits"] += 1
        if spot[1] >= self.args.max_attempts:
            with self.lock:
                self.skipped.append({"xy": xy, "t": time.time(), "id": part["id"]})
            self.cycle_stats["skipped"].append(part["id"])
            self.event("part_skipped", part_id=part["id"], x=part["x"], y=part["y"], reason=reason, attempts=spot[1])

    # -- the mission ----------------------------------------------------------------
    def visit(self, part):
        """Drive to one part and grasp everything visible from there."""
        s = self.cycle_stats
        self.target = part
        self.event("target", part_id=part["id"], x=part["x"], y=part["y"])
        self.set_state("driving", f"to part {part['id']}")
        state, reason, dt = self.navigate({"type": "part", "part_id": part["id"]}, self.args.nav_timeout,
                                          watch_part=part["id"])
        s["drive_s"] += dt
        s["nav_goals"] += 1
        self.event("nav_done", part_id=part["id"], result=state, reason=reason, duration_s=round(dt, 2))
        if state != "arrived":
            if state == "failed":
                s["nav_failures"] += 1
                self.fail_visit(part, f"navigation: {reason}")
            return

        self.set_state("grasping", f"at part {part['id']}")
        t0 = time.time()
        res = self.manip("grasp_loop", self.args.grasp_timeout, target_mode="bolts")
        dt = time.time() - t0
        count = int(res.get("grasped_count", 0)) if res.get("ok") else 0
        s["grasp_s"] += dt
        s["grasp_loops"] += 1
        s["picked"] += count
        self.picked_total += count
        self.event("grasp_done", part_id=part["id"], ok=bool(res.get("ok")), grasped_count=count,
                   error=res.get("error"), duration_s=round(dt, 2))
        with self.lock:
            self.visited.append((np.array([part["x"], part["y"]]), time.time()))
        if not res.get("ok"):
            # the loop ended early (error): make sure the arm is back in its driving pose
            self.manip("home", 120)
        if count > 0:
            self.pub_remove.put(bus.dumps({"id": part["id"], "reason": "picked"}))
            self.event("part_picked", part_id=part["id"], count=count)
        else:
            self.fail_visit(part, res.get("error") or "nothing grasped")

    def go_dock(self, watch_new_parts):
        """Back to the dock; returns True when there, False if interrupted by new parts."""
        self.target = None
        _, pose = self.snapshot()
        if self.at_dock(pose):
            return True
        self.set_state("docking", "returning to the dock")
        while True:
            state, reason, dt = self.navigate({"type": "dock"}, self.args.nav_timeout, watch_new_parts=watch_new_parts)
            if self.cycle_stats is not None:
                self.cycle_stats["drive_s"] += dt
            self.event("dock_done", result=state, reason=reason, duration_s=round(dt, 2))
            if state == "arrived":
                return True
            if state == "cancelled" and reason == "new parts on the floor":
                return False
            self.set_state("docking", f"dock failed ({reason}); retrying")
            self.wait(3.0)

    def run_cycle(self):
        parts, pose = self.snapshot()
        self.cycle += 1
        start = time.time()
        with self.lock:
            self.distance_m = 0.0
            self.attempts = []
            self.cycle_stats = {"start": start, "picked": 0, "grasp_loops": 0, "nav_goals": 0, "nav_failures": 0,
                                "failed_visits": 0, "drive_s": 0.0, "grasp_s": 0.0, "skipped": [],
                                "parts_at_start": [p["id"] for p in parts], "parts_added": []}
        s = self.cycle_stats
        self.event("cycle_start", at_dock=self.at_dock(pose), n_parts=len(parts),
                   parts=[{"id": p["id"], "x": p["x"], "y": p["y"]} for p in parts],
                   pose=None if pose is None else [round(float(v), 3) for v in pose])
        self.set_state("preparing", "arm to its driving pose")
        res = self.manip("home", 120)
        if not res.get("ok"):
            raise Aborted(f"arm home failed: {res.get('error')}")
        known = set(s["parts_at_start"])
        while True:
            parts, pose = self.snapshot()
            new = [p["id"] for p in parts if p["id"] not in known]
            if new:
                known.update(new)
                s["parts_added"].extend(new)
                self.event("parts_added", part_ids=new)
            todo = self.eligible(parts)
            if todo:
                if pose is None:
                    self.set_state("waiting", "no robot pose (is the tag visible?)")
                    self.wait(1.0)
                    continue
                part = min(todo, key=lambda p: np.hypot(p["x"] - pose[0], p["y"] - pose[1]))
                self.visit(part)
                continue
            if self.go_dock(watch_new_parts=True):
                break
        parts, _ = self.snapshot()
        end = time.time()
        summary = {"duration_s": round(end - start, 1), "picked": s["picked"], "grasp_loops": s["grasp_loops"],
                   "nav_goals": s["nav_goals"], "nav_failures": s["nav_failures"],
                   "failed_visits": s["failed_visits"], "skipped": s["skipped"],
                   "drive_s": round(s["drive_s"], 1), "grasp_s": round(s["grasp_s"], 1),
                   "distance_m": round(self.distance_m, 2), "n_parts_at_start": len(s["parts_at_start"]),
                   "n_parts_added": len(s["parts_added"]), "parts_left": len(parts)}
        self.event("cycle_end", **summary)
        self.last_cycle = summary
        with self.lock:
            self.cycle_stats = None
            self.visited.clear()

    def loop(self):
        print(f"task: {'automatic' if self.auto else 'manual (waiting for start)'}; dock "
              + (f"({self.dock['x']:.2f}, {self.dock['y']:.2f})" if self.dock else "NOT recorded"), flush=True)
        while True:
            try:
                if self.dock_requested:
                    self.dock_requested = False
                    self.abort.clear()
                    self.set_state("preparing", "arm to its driving pose")
                    self.manip("home", 120)              # a stop may have left the arm out
                    self.go_dock(watch_new_parts=False)
                    self.event("docked_on_request")
                parts, pose = self.snapshot()
                todo = self.eligible(parts) if self.auto else []
                if todo and pose is not None:
                    self.run_cycle()
                    continue
                idle = ("waiting for parts" if self.auto else "paused (press Start)")
                if self.auto and pose is None:
                    idle = "no robot pose (is the tag visible?)"
                self.set_state("idle", idle)
                time.sleep(0.2)
            except Aborted as exc:
                if self.cycle_stats is not None:
                    self.event("cycle_aborted", reason=str(exc), picked=self.cycle_stats["picked"],
                               duration_s=round(time.time() - self.cycle_stats["start"], 1))
                    with self.lock:
                        self.cycle_stats = None
                self.target = None
                self.set_state("stopped", str(exc))
                if not self.dock_requested:
                    self.abort.clear()
                time.sleep(0.5)

    def publish_status(self):
        parts, pose = self.snapshot()
        with self.lock:
            s = self.cycle_stats
            skipped = [s_["id"] for s_ in self.skipped]
            nav = dict(self.nav)
            robot = dict(self.robot)
        status = {"stamp": time.time(), "state": self.state, "message": self.message, "auto": self.auto,
                  "cycle": self.cycle, "in_cycle": s is not None,
                  "cycle_elapsed_s": None if s is None else round(time.time() - s["start"], 1),
                  "picked_cycle": None if s is None else s["picked"], "picked_total": self.picked_total,
                  "target": None if self.target is None else {k: self.target[k] for k in ("id", "x", "y")},
                  "parts_on_map": len(parts), "eligible": len(self.eligible(parts)), "skipped": skipped,
                  "at_dock": self.at_dock(pose), "nav_state": nav.get("state"),
                  "battery_v": robot.get("voltage_v"), "arm_fault": robot.get("arm_fault"),
                  "last_cycle": self.last_cycle}
        self.pub_status.put(bus.dumps(status))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--manual", action="store_true", help="wait for a start command instead of starting by itself")
    p.add_argument("--settle-s", type=float, default=3.0, help="a new part must be on the floor this long first")
    p.add_argument("--max-attempts", type=int, default=2, help="failed visits before a part is skipped")
    p.add_argument("--nav-timeout", type=float, default=180.0, help="give up on a drive after this long, s")
    p.add_argument("--grasp-timeout", type=float, default=900.0, help="give up on a grasp loop after this long, s")
    bus.add_zenoh_args(p)
    args = p.parse_args()

    session = bus.open_session(args)
    task = Task(session, args)
    subs = [session.declare_subscriber(bus.key("map/parts"), task.on_parts),
            session.declare_subscriber(bus.key("loc/pose"), task.on_pose),
            session.declare_subscriber(bus.key("nav/status"), task.on_nav),
            session.declare_subscriber(bus.key("robot/status"), task.on_robot),
            session.declare_subscriber(bus.key("task/cmd"), task.on_cmd)]
    threading.Thread(target=task.loop, daemon=True).start()
    try:
        while True:
            task.publish_status()
            time.sleep(STATUS_PERIOD_S)
    except KeyboardInterrupt:
        pass
    finally:
        task.abort.set()
        task.pub_goal.put(bus.dumps({"type": "cancel"}))
        try:
            list(session.get(bus.key("manip/stop"), timeout=2.0))
        except Exception:
            pass
        for s in subs:
            s.undeclare()
        session.close()


if __name__ == "__main__":
    main()
