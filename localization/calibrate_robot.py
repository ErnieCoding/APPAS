"""Measure the robot-specific numbers localization needs; results go to
calibration/robot_geometry.json (restart tag_tracker and ekf_node afterwards).

    python calibrate_robot.py set --tag-side 0.075 --tag-height 0.28
        your tape measurements: side of the printed black square, and the tag's height
        above the floor (both in metres)
    python calibrate_robot.py still        robot standing still: tag noise + size/height check
    python calibrate_robot.py spin         robot turns once in place: tag-to-base offset, turn scale
    python calibrate_robot.py straight     robot drives 0.5 m forward: odometry speed scale
    python calibrate_robot.py dock         robot parked on the dock: records the dock pose

still, spin, straight and dock need overhead_camera.py and tag_tracker.py running; spin
and straight also need robot_node.py and drive the robot (it stops if this script dies).
"""
import argparse
import pathlib
import sys
import time

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from common import bus  # noqa: E402
from robot_tag import RobotTag, load_geometry, save_geometry  # noqa: E402


class Listener:
    """Collects messages of a few keys with their arrival times."""

    def __init__(self, session, *keys):
        self.data = {k: [] for k in keys}
        self.subs = [session.declare_subscriber(bus.key(k), lambda s, k=k: self.data[k].append(
            (time.time(), bus.loads(s.payload)))) for k in keys]

    def clear(self):
        for v in self.data.values():
            v.clear()


def need(listener, key, what):
    if not listener.data[key]:
        raise SystemExit(f"No {bus.key(key)} messages: is {what} running?")


def drive(session, seconds, vx=0.0, wz=0.0):
    pub = session.declare_publisher(bus.key("cmd/base_vel"))
    end = time.time() + seconds
    while time.time() < end:
        pub.put(bus.dumps({"stamp": time.time(), "vx": vx, "vy": 0.0, "wz": wz}))
        time.sleep(0.05)
    for _ in range(3):
        pub.put(bus.dumps({"stamp": time.time(), "vx": 0.0, "vy": 0.0, "wz": 0.0}))
        time.sleep(0.05)


def confirm(text, yes=False):
    if yes:
        print(text)
        return
    input(f"{text}\nClear the area around the robot, then press Enter (Ctrl+C to cancel) ")


def cmd_set(args, session):
    updates = {}
    if args.tag_side is not None:
        updates["tag_side_m"] = args.tag_side
    if args.tag_height is not None:
        updates["tag_height_m"] = args.tag_height
    if not updates:
        raise SystemExit("Give --tag-side and/or --tag-height")
    print("saved", save_geometry(updates))


def cmd_still(args, session):
    tags = Listener(session, "loc/tag_pose")
    print(f"Recording {args.seconds:.0f} s; keep the robot still and nobody in view ...")
    time.sleep(args.seconds)
    need(tags, "loc/tag_pose", "tag_tracker.py")
    m = [d for _, d in tags.data["loc/tag_pose"]]
    xy = np.array([[d["tag_x"], d["tag_y"]] for d in m])
    th = np.unwrap([d["theta"] for d in m])
    k_size = float(np.median([d["k_size"] for d in m]))
    noise = {"xy_m": float(np.mean(xy.std(axis=0))), "theta_rad": float(np.std(th))}
    save_geometry({"tag_noise": noise})
    print(f"{len(m)} poses in {args.seconds:.0f} s ({len(m) / args.seconds:.0f}/s): position spread "
          f"{noise['xy_m'] * 1000:.2f} mm, heading spread {np.degrees(noise['theta_rad']):.3f} deg (saved)")

    # Does the tag's apparent size agree with its height?
    rt, geometry = RobotTag(), load_geometry()
    side = geometry.get("tag_side_m", 0.075)
    projected = side / k_size
    print(f"\nThe tag looks {projected * 1000:.1f} mm wide on the floor map (camera ~{rt.camera_height:.2f} m up).")
    print(f"  If its printed side is {side * 1000:.1f} mm, it is {(1 - k_size) * rt.camera_height * 100:.1f} cm "
          f"above the floor.")
    if "tag_height_m" in geometry:
        h = geometry["tag_height_m"]
        k_h = (rt.camera_height - h) / rt.camera_height
        print(f"  Your measured height {h * 100:.1f} cm implies a printed side of {projected * k_h * 1000:.1f} mm.")
        if abs(k_h - k_size) > 0.01:
            print("  These disagree by more than 1 %: re-measure the printed side and the height. The height is "
                  "used if it is set, so it must be right.")
    else:
        print("  Measure the tag's height above the floor and run: calibrate_robot.py set --tag-height <m>")


def cmd_spin(args, session):
    lst = Listener(session, "loc/tag_pose", "robot/odom")
    turn = 2 * np.pi * args.turns / abs(args.wz)
    confirm(f"The robot will turn in place at {args.wz} rad/s for {turn:.0f} s.", args.yes)
    time.sleep(0.5)
    lst.clear()
    drive(session, turn, wz=args.wz)
    time.sleep(0.3)
    need(lst, "loc/tag_pose", "tag_tracker.py")
    need(lst, "robot/odom", "robot_node.py")
    m = [d for _, d in lst.data["loc/tag_pose"]]
    xy = np.array([[d["tag_x"], d["tag_y"]] for d in m])
    th = np.unwrap([d["theta"] for d in m])

    # circle through the tag positions: its centre is the base's centre of rotation
    A = np.c_[2 * xy, np.ones(len(xy))]
    a, b, c = np.linalg.lstsq(A, (xy ** 2).sum(1), rcond=None)[0]
    centre, radius = np.array([a, b]), np.sqrt(c + a * a + b * b)
    body = [np.array([[np.cos(t), np.sin(t)], [-np.sin(t), np.cos(t)]]) @ (centre - p) for p, t in zip(xy, th)]
    offset = np.mean(body, axis=0)

    odom = lst.data["robot/odom"]
    t_odom = np.array([t for t, _ in odom])
    turned_odom = np.sum(np.diff(t_odom) * np.array([d["wz"] for _, d in odom])[1:])
    turned_tag = th[-1] - th[0]
    scale_w = turned_tag / turned_odom if abs(turned_odom) > 1 else 1.0
    geometry = load_geometry()
    save_geometry({"tag_to_base_m": [float(offset[0]), float(offset[1])],
                   "odom_scale": {**geometry.get("odom_scale", {}), "w": float(scale_w)}})
    print(f"{len(m)} poses: tag circles {radius * 100:.1f} cm around ({centre[0]:.3f}, {centre[1]:.3f}); "
          f"spread of the offset {np.std(body, axis=0).mean() * 1000:.1f} mm")
    print(f"tag -> base offset: {offset[0] * 100:+.1f} cm forward, {offset[1] * 100:+.1f} cm left (saved)")
    print(f"turned {np.degrees(turned_tag):.0f} deg by the tag vs {np.degrees(turned_odom):.0f} deg by odometry "
          f"-> turn scale {scale_w:.3f} (saved)")


def cmd_straight(args, session):
    lst = Listener(session, "loc/tag_pose", "robot/odom")
    seconds = args.distance / args.vx
    confirm(f"The robot will drive {args.distance} m forward at {args.vx} m/s.", args.yes)
    time.sleep(0.5)
    lst.clear()
    drive(session, seconds, vx=args.vx)
    time.sleep(0.5)
    need(lst, "loc/tag_pose", "tag_tracker.py")
    need(lst, "robot/odom", "robot_node.py")
    m = lst.data["loc/tag_pose"]
    t0, t1 = m[0][0], m[-1][0]
    head = [(t, [d["tag_x"], d["tag_y"]]) for t, d in m if t < t0 + 0.3]      # average the ends to
    tail = [(t, [d["tag_x"], d["tag_y"]]) for t, d in m if t > t1 - 0.3]      # beat the tag noise
    t_first, first = np.mean([t for t, _ in head]), np.mean([p for _, p in head], axis=0)
    t_last, last = np.mean([t for t, _ in tail]), np.mean([p for _, p in tail], axis=0)
    moved_tag = np.linalg.norm(last - first)
    odom = lst.data["robot/odom"]
    t_odom = np.array([t for t, _ in odom])
    speed = np.hypot(*np.array([[d["vx"], d["vy"]] for _, d in odom]).T)
    inside = (t_odom[1:] > t_first) & (t_odom[1:] <= t_last)                 # same time span as the tag
    moved_odom = np.sum((np.diff(t_odom) * speed[1:])[inside])
    scale_v = moved_tag / moved_odom if moved_odom > 0.05 else 1.0
    heading = np.degrees(np.unwrap([d["theta"] for _, d in m]))
    geometry = load_geometry()
    save_geometry({"odom_scale": {**geometry.get("odom_scale", {}), "v": float(scale_v)}})
    print(f"moved {moved_tag * 100:.1f} cm by the tag vs {moved_odom * 100:.1f} cm by odometry -> speed scale "
          f"{scale_v:.3f} (saved); heading drifted {heading[-1] - heading[0]:+.1f} deg")


def cmd_dock(args, session):
    tags = Listener(session, "loc/tag_pose")
    print(f"Recording {args.seconds:.0f} s with the robot parked on the dock ...")
    time.sleep(args.seconds)
    need(tags, "loc/tag_pose", "tag_tracker.py")
    m = [d for _, d in tags.data["loc/tag_pose"]]
    th = np.unwrap([d["theta"] for d in m])
    dock = {"x": float(np.median([d["x"] for d in m])), "y": float(np.median([d["y"] for d in m])),
            "theta": float(np.arctan2(np.mean(np.sin(th)), np.mean(np.cos(th))))}
    save_geometry({"dock": dock})
    if "tag_to_base_m" not in load_geometry():
        print("Note: run spin first so the dock is the base's position, not the tag's.")
    print(f"dock: x {dock['x']:.3f} y {dock['y']:.3f} heading {np.degrees(dock['theta']):+.1f} deg (saved)")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("set")
    s.add_argument("--tag-side", type=float, help="printed black square side, m")
    s.add_argument("--tag-height", type=float, help="tag height above the floor, m")
    st = sub.add_parser("still")
    st.add_argument("--seconds", type=float, default=20.0)
    sp = sub.add_parser("spin")
    sp.add_argument("--wz", type=float, default=0.4, help="turn rate, rad/s")
    sp.add_argument("--turns", type=float, default=1.0)
    sg = sub.add_parser("straight")
    sg.add_argument("--vx", type=float, default=0.1, help="speed, m/s")
    sg.add_argument("--distance", type=float, default=0.5, help="m")
    d = sub.add_parser("dock")
    d.add_argument("--seconds", type=float, default=5.0)
    for x in (sp, sg):
        x.add_argument("--yes", action="store_true", help="skip the 'area clear?' prompt")
    for x in (s, st, sp, sg, d):
        bus.add_zenoh_args(x)
    args = p.parse_args()

    if args.cmd == "set":
        return cmd_set(args, None)
    session = bus.open_session(args)
    time.sleep(0.5)
    try:
        {"still": cmd_still, "spin": cmd_spin, "straight": cmd_straight, "dock": cmd_dock}[args.cmd](args, session)
    except KeyboardInterrupt:
        drive(session, 0.0)
        print("\ncancelled; stop sent")
    finally:
        session.close()


if __name__ == "__main__":
    main()
