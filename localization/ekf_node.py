"""ekf_node: fuses wheel odometry and overhead tag poses into the robot's pose.

    python ekf_node.py

Subscribes  appas/robot/odom      {"vx", "vy", "wz"} from robot_node (timed on arrival)
            appas/loc/tag_meas    tag poses let through by experiment_gate
                                  (--meas-key loc/tag_pose to skip the gate)
Publishes   appas/loc/pose        {"stamp", "x", "y", "theta", "cov" (3x3), "tag_age_s",
                                  "odom_ok"}, after every odometry or tag update

Noise settings come from calibration/robot_geometry.json when calibrate_robot.py has
measured them (tag_noise, odom_scale); otherwise defaults are used.
"""
import argparse
import pathlib
import sys
import threading
import time

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from common import bus  # noqa: E402
from ekf import PoseEKF  # noqa: E402
from robot_tag import load_geometry  # noqa: E402

DEFAULT_TAG_NOISE = {"xy_m": 0.005, "theta_rad": 0.015}
ODOM_TIMEOUT_S = 0.5


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--meas-key", default="loc/tag_meas", help="where tag poses come from")
    bus.add_zenoh_args(p)
    args = p.parse_args()

    geometry = load_geometry()
    noise = geometry.get("tag_noise", DEFAULT_TAG_NOISE)
    # floor at 3 mm / 0.5 deg: the measured spread at rest underestimates errors while driving
    R = np.diag([max(noise["xy_m"], 0.003) ** 2] * 2 + [max(noise["theta_rad"], np.radians(0.5)) ** 2])
    scale = geometry.get("odom_scale", {})
    ekf = PoseEKF(odom_scale_v=scale.get("v", 1.0), odom_scale_w=scale.get("w", 1.0))
    print(f"ekf_node: tag noise {noise['xy_m'] * 1000:.1f} mm / {np.degrees(noise['theta_rad']):.2f} deg"
          f"{'' if 'tag_noise' in geometry else ' (default)'}, odometry scale v {ekf.scale_v:.3f} w {ekf.scale_w:.3f}")

    lock = threading.Lock()
    state = {"last_tag": None, "last_odom": None}
    session = bus.open_session(args)
    pub = session.declare_publisher(bus.key("loc/pose"))

    def publish(now):
        if not ekf.initialized:
            return
        pub.put(bus.dumps({"stamp": ekf.t, "x": ekf.x[0], "y": ekf.x[1], "theta": ekf.x[2], "cov": ekf.P,
                           "tag_age_s": None if state["last_tag"] is None else round(now - state["last_tag"], 3),
                           "odom_ok": state["last_odom"] is not None and now - state["last_odom"] < ODOM_TIMEOUT_S}))

    def on_odom(sample):
        now = time.time()                  # robot clock differs from the laptop's: use arrival time
        msg = bus.loads(sample.payload)
        with lock:
            state["last_odom"] = now
            ekf.add_odometry(now, msg["vx"], msg["vy"], msg["wz"])
            publish(now)

    def on_tag(sample):
        msg = bus.loads(sample.payload)
        now = time.time()
        with lock:
            # without odometry there is nothing to predict with: apply the pose at the current time
            t = msg["stamp"] if state["last_odom"] and now - state["last_odom"] < ODOM_TIMEOUT_S else now
            if ekf.add_measurement(t, [msg["x"], msg["y"], msg["theta"]], R):
                state["last_tag"] = msg["stamp"]
            publish(now)

    subs = [session.declare_subscriber(bus.key("robot/odom"), on_odom),
            session.declare_subscriber(bus.key(args.meas_key), on_tag)]
    print(f"  waiting for {bus.key(args.meas_key)} to initialize; Ctrl+C to stop")
    try:
        while True:
            time.sleep(10)
            with lock:
                if ekf.initialized:
                    sd = np.sqrt(np.diag(ekf.P))
                    print(f"  pose x {ekf.x[0]:.3f} y {ekf.x[1]:.3f} th {np.degrees(ekf.x[2]):+.1f} deg | "
                          f"std {sd[0] * 100:.1f}/{sd[1] * 100:.1f} cm {np.degrees(sd[2]):.1f} deg | {ekf.stats}")
    except KeyboardInterrupt:
        pass
    finally:
        for s in subs:
            s.undeclare()
        session.close()


if __name__ == "__main__":
    main()
