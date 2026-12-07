"""experiment_gate node: passes tag poses to the EKF, or withholds them for experiments.

    python experiment_gate.py                              pass everything (normal runs)
    python experiment_gate.py --mode block                 odometry-only runs
    python experiment_gate.py --mode dropouts --period 10 --length 3
                                                           hide 3 s out of every 10 s

Subscribes  appas/loc/tag_pose, appas/eval/dropouts ({"mode", "period", "length"}: change mode live)
Publishes   appas/loc/tag_meas (the poses that are let through)
            appas/eval/gate    {"stamp", "open", "mode"} on every change and once a second

The tag poses keep being published on loc/tag_pose either way, so the recorder still has
them as ground truth for the windows where the EKF did not see them.
"""
import argparse
import pathlib
import sys
import threading
import time

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from common import bus  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--mode", choices=["pass", "block", "dropouts"], default="pass")
    p.add_argument("--period", type=float, default=10.0, help="dropouts: cycle length, s")
    p.add_argument("--length", type=float, default=3.0, help="dropouts: hidden part of each cycle, s")
    bus.add_zenoh_args(p)
    args = p.parse_args()

    lock = threading.Lock()
    plan = {"mode": args.mode, "period": args.period, "length": args.length, "t0": time.time()}

    def is_open(t):
        if plan["mode"] == "pass":
            return True
        if plan["mode"] == "block":
            return False
        return (t - plan["t0"]) % plan["period"] < plan["period"] - plan["length"]

    session = bus.open_session(args)
    pub_meas = session.declare_publisher(bus.key("loc/tag_meas"))
    pub_gate = session.declare_publisher(bus.key("eval/gate"))

    def announce(t):
        pub_gate.put(bus.dumps({"stamp": t, "open": is_open(t), **{k: plan[k] for k in ("mode", "period", "length")}}))

    def on_pose(sample):
        msg = bus.loads(sample.payload)
        with lock:
            if is_open(msg.get("stamp", time.time())):
                pub_meas.put(bus.dumps(msg))

    def on_plan(sample):
        msg = bus.loads(sample.payload)
        with lock:
            plan.update({k: msg[k] for k in ("mode", "period", "length") if k in msg}, t0=time.time())
            print(f"  plan: {plan['mode']}" + (f" {plan['length']} s of every {plan['period']} s"
                                                if plan["mode"] == "dropouts" else ""))
            announce(time.time())

    subs = [session.declare_subscriber(bus.key("loc/tag_pose"), on_pose),
            session.declare_subscriber(bus.key("eval/dropouts"), on_plan)]
    print(f"experiment_gate: mode {plan['mode']}; Ctrl+C to stop")
    was_open = None
    try:
        while True:
            t = time.time()
            with lock:
                now_open = is_open(t)
                if now_open != was_open or int(t) != int(t - 0.05):
                    announce(t)
            was_open = now_open
            time.sleep(0.05)
    except KeyboardInterrupt:
        pass
    finally:
        for s in subs:
            s.undeclare()
        session.close()


if __name__ == "__main__":
    main()
