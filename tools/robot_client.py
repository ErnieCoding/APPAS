"""Test the robot node from the laptop.

    python robot_client.py watch                  print odometry, arm joints and status
    python robot_client.py snapshot wrist.jpg     save a wrist-camera snapshot
    python robot_client.py drive --vx 0.1 --seconds 1    drive, then stop
    python robot_client.py arm shoulder_pan=10 gripper=50   move arm joints (degrees; gripper 0-100)

drive: vx forward and vy left in m/s, wz counter-clockwise in rad/s. Start slow
(0.05-0.1 m/s) with the robot on the floor and space around it.
"""
import argparse
import pathlib
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from common import bus  # noqa: E402


def watch(session, seconds):
    latest = {}
    subs = [session.declare_subscriber(bus.key(k), lambda s, k=k: latest.__setitem__(k, bus.loads(s.payload)))
            for k in ("robot/odom", "robot/arm/state", "robot/status")]
    end = time.time() + seconds if seconds else float("inf")
    while time.time() < end:
        time.sleep(1.0)
        if not latest:
            print("no messages yet; is robot_node running and on the same network?")
            continue
        o, a, st = latest.get("robot/odom"), latest.get("robot/arm/state"), latest.get("robot/status")
        line = []
        if o:
            line.append(f"odom vx {o['vx']:+.3f} vy {o['vy']:+.3f} wz {o['wz']:+.3f}")
        if a:
            line.append("arm " + " ".join(f"{k}={v:.1f}" for k, v in a["joints"].items()))
        if st:
            line.append(f"| {st['loop_hz']} Hz, {st['voltage_v']} V, base {'stopped' if st['base_stopped'] else 'moving'}, "
                        f"read errors {st['read_errors']}, lag {time.time() - st['stamp']:.2f} s")
        print("  ".join(line))
    for s in subs:
        s.undeclare()


def snapshot(session, path):
    for reply in session.get(bus.key("robot/wrist/snapshot"), timeout=3.0):
        if reply.ok is None:
            print("robot_node reported an error:", bus.loads(reply.err.payload))
            return
        frame, meta = bus.decode_jpeg(reply.ok.payload, reply.ok.attachment)
        import cv2
        cv2.imwrite(path, frame)
        print(f"saved {path} ({meta['width']}x{meta['height']}), joints at capture: {meta.get('joints')}")
        return
    print("no reply: is robot_node running and on the same network?")


def drive(session, vx, vy, wz, seconds):
    pub = session.declare_publisher(bus.key("cmd/base_vel"))
    end = time.time() + seconds
    while time.time() < end:          # keep sending: the robot stops 0.3 s after the last command
        pub.put(bus.dumps({"stamp": time.time(), "vx": vx, "vy": vy, "wz": wz}))
        time.sleep(0.05)
    pub.put(bus.dumps({"stamp": time.time(), "vx": 0.0, "vy": 0.0, "wz": 0.0}))
    print("done; stop sent")


def arm(session, assignments):
    joints = {}
    for a in assignments:
        name, _, value = a.partition("=")
        joints[name] = float(value)
    session.declare_publisher(bus.key("cmd/arm")).put(bus.dumps({"stamp": time.time(), "joints": joints}))
    time.sleep(0.2)                   # let the message go out before closing
    print("sent", joints)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    w = sub.add_parser("watch")
    w.add_argument("--seconds", type=float, default=0, help="stop after this long (default: until Ctrl+C)")
    s = sub.add_parser("snapshot")
    s.add_argument("path", nargs="?", default="wrist.jpg")
    d = sub.add_parser("drive")
    d.add_argument("--vx", type=float, default=0.0)
    d.add_argument("--vy", type=float, default=0.0)
    d.add_argument("--wz", type=float, default=0.0)
    d.add_argument("--seconds", type=float, default=1.0)
    a = sub.add_parser("arm")
    a.add_argument("joints", nargs="+", metavar="NAME=VALUE")
    for x in (w, s, d, a):
        bus.add_zenoh_args(x)
    args = p.parse_args()

    session = bus.open_session(args)
    time.sleep(0.5)                   # give discovery a moment
    try:
        if args.cmd == "watch":
            watch(session, args.seconds)
        elif args.cmd == "snapshot":
            snapshot(session, args.path)
        elif args.cmd == "drive":
            drive(session, args.vx, args.vy, args.wz, args.seconds)
        else:
            arm(session, args.joints)
    except KeyboardInterrupt:
        pass
    finally:
        session.close()


if __name__ == "__main__":
    main()
