"""Send a navigation goal and follow it until it ends.

    python nav_goal.py part nearest          drive to the nearest part (stop in front of it)
    python nav_goal.py part 3                drive to part 3 (ids from map/parts)
    python nav_goal.py pose 0.6 1.2 90       drive to x=0.6, y=1.2 m, heading 90 deg (heading optional)
    python nav_goal.py dock                  back to the dock
    python nav_goal.py cancel                stop the current goal

Ctrl+C while waiting cancels the goal (the robot stops).
"""
import argparse
import math
import pathlib
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from common import bus  # noqa: E402

FINAL = ("arrived", "failed", "cancelled")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("kind", choices=["part", "pose", "dock", "cancel"])
    p.add_argument("values", nargs="*", help="part: id or 'nearest'; pose: x y [heading_deg]")
    p.add_argument("--timeout", type=float, default=120.0, help="stop waiting after this many seconds")
    bus.add_zenoh_args(p)
    args = p.parse_args()

    goal_id = f"{args.kind}-{int(time.time())}"
    msg = {"goal_id": goal_id, "type": args.kind}
    if args.kind == "part":
        v = args.values[0] if args.values else "nearest"
        msg["part_id"] = v if v == "nearest" else int(v)
    elif args.kind == "pose":
        if len(args.values) < 2:
            raise SystemExit("pose needs x y [heading_deg]")
        msg.update(x=float(args.values[0]), y=float(args.values[1]))
        if len(args.values) > 2:
            msg["theta"] = math.radians(float(args.values[2]))

    session = bus.open_session(args)
    latest = {}
    sub = session.declare_subscriber(bus.key("nav/status"), lambda s: latest.__setitem__("s", bus.loads(s.payload)))
    pub = session.declare_publisher(bus.key("nav/goal"))
    time.sleep(0.5)
    pub.put(bus.dumps(msg))
    if args.kind == "cancel":
        time.sleep(0.3)
        print("cancel sent")
        return

    start, last_print = time.time(), 0.0
    try:
        while time.time() - start < args.timeout:
            time.sleep(0.1)
            s = latest.get("s")
            if not s or s.get("goal_id") != goal_id:
                if time.time() - start > 3 and not s:
                    print("no nav/status: is navigation_node running?")
                    return
                continue
            if s["state"] in FINAL:
                err = f" ({s['reason']})" if s.get("reason") else ""
                extra = ""
                if s["state"] == "arrived" and s.get("dist_m") is not None:
                    extra = f": {s['dist_m'] * 100:.1f} cm from the goal" + (
                        f", heading off by {math.degrees(s['heading_err_rad']):.1f} deg"
                        if s.get("heading_err_rad") is not None else "")
                print(f"{s['state']}{err}{extra} after {time.time() - start:.1f} s")
                return
            if time.time() - last_print >= 1.0 and s.get("dist_m") is not None:
                print(f"  driving: {s['dist_m'] * 100:.0f} cm to go")
                last_print = time.time()
        print("timed out waiting; cancelling")
        pub.put(bus.dumps({"type": "cancel"}))
    except KeyboardInterrupt:
        pub.put(bus.dumps({"type": "cancel"}))
        print("\ncancelled")
    finally:
        time.sleep(0.2)
        sub.undeclare()
        session.close()


if __name__ == "__main__":
    main()
