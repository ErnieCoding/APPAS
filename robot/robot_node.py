"""robot_node: runs on the Beelink and connects the LeKiwi base + SO-101 arm to the laptop.

    python robot_node.py

Run it in the Beelink's Python environment that has LeRobot installed (the one used
for lekiwi_host), after `pip install eclipse-zenoh`. Nodes on the same network find
each other automatically; if they don't, start this with --connect tcp/<laptop-ip>:7447
and the laptop nodes with --listen tcp/0.0.0.0:7447.

Publishes
  appas/robot/odom          {"stamp", "vx", "vy", "wz"}: body velocity measured by the wheel
                            encoders; m/s and rad/s, x forward, y left, wz counter-clockwise
  appas/robot/arm/state     {"stamp", "joints": {name: value}}: arm joints in degrees,
                            gripper 0-100 (names: shoulder_pan, shoulder_lift, elbow_flex,
                            wrist_flex, wrist_roll, gripper)
  appas/robot/status        {"stamp", "loop_hz", "base_stopped", "cmd_age_s", "voltage_v",
                            "read_errors", "arm_fault"}, twice a second
Subscribes
  appas/cmd/base_vel        {"vx", "vy", "wz"}: m/s and rad/s; the base stops if no command
                            arrives for 0.3 s
  appas/cmd/arm             {"joints": {name: value}}: goal positions (any subset); the arm
                            moves there at most --arm-speed deg/s
Queryable
  appas/robot/wrist/snapshot  a wrist-camera JPEG, 640x480, not rotated (matches
                            calibration/intrinsics/wrist.json), attachment {"stamp", "joints",
                            "joints_stamp", "width", "height"}
"""
import argparse
import math
import pathlib
import signal
import sys
import threading
import time

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from common import bus  # noqa: E402

from lerobot.cameras import ColorMode, Cv2Backends, Cv2Rotation  # noqa: E402
from lerobot.cameras.opencv import OpenCVCameraConfig  # noqa: E402
from lerobot.robots.lekiwi import LeKiwi, LeKiwiConfig  # noqa: E402
from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig  # noqa: E402
from lerobot.utils.constants import HF_LEROBOT_CALIBRATION, ROBOTS  # noqa: E402

WATCHDOG_S = 0.3
STATUS_PERIOD_S = 0.5
VOLTAGE_PERIOD_S = 2.0
GRIPPER_SPEED = 100.0        # gripper units (0-100) per second
ARM_STALL_ERROR_DEG = 12.0
ARM_STALL_TIME_S = 0.35


def find_robot_id(robot_dir="lekiwi"):
    """The robot id is the name of its LeRobot calibration file; use it if there is exactly one."""
    folder = HF_LEROBOT_CALIBRATION / ROBOTS / robot_dir
    ids = sorted(p.stem for p in folder.glob("*.json"))
    if len(ids) != 1:
        raise SystemExit(f"Pass --id: found calibrations {ids or 'none'} in {folder}")
    return ids[0]


def motor_name(name, arm_only=False):
    """'shoulder_pan', 'arm_shoulder_pan' or 'arm_shoulder_pan.pos' -> 'arm_shoulder_pan' (or unprefixed if arm_only)."""
    name = name.removesuffix(".pos").removeprefix("arm_")
    return name if arm_only else f"arm_{name}"


class ArmStallGuard:
    def __init__(self):
        self.since = {}
        self.fault = None

    def check(self, commanded, measured, now):
        if self.fault is not None:
            return self.fault
        for motor, goal in commanded.items():
            # A gripper that stops on an object is behaving as commanded.
            if motor.endswith("gripper"):
                continue
            error = abs(goal - measured[motor])
            if error < ARM_STALL_ERROR_DEG:
                self.since.pop(motor, None)
                continue
            elapsed = now - self.since.setdefault(motor, now)
            if elapsed >= ARM_STALL_TIME_S:
                self.fault = {
                    "reason": "tracking_error",
                    "joint": motor.removeprefix("arm_"),
                    "error_deg": round(error, 2),
                    "hold_sent": False,
                }
                break
        return self.fault


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--id", help="robot id = LeRobot calibration file name (default: the only one found)")
    p.add_argument("--port", default="/dev/ttyACM0", help="motor bus serial port")
    p.add_argument("--wrist-camera", default="/dev/video2", help="wrist camera device")
    p.add_argument("--rate", type=float, default=30.0, help="control loop rate, Hz")
    p.add_argument("--arm-speed", type=float, default=60.0, help="max arm joint speed, deg/s")
    p.add_argument("--arm-only", action="store_true", help="SO-101 arm only (no LeKiwi wheel base)")
    p.add_argument("--no-torque", action="store_true", help="disable motor torque after connect (passive state stream)")
    bus.add_zenoh_args(p)
    args = p.parse_args()

    wrist = OpenCVCameraConfig(index_or_path=pathlib.Path(args.wrist_camera), fps=30, width=640, height=480,
                               fourcc="MJPG", color_mode=ColorMode.BGR, rotation=Cv2Rotation.NO_ROTATION,
                               backend=Cv2Backends.V4L2)   # the default may pick FFmpeg, which can't set size/format
    if args.arm_only:
        rid = args.id or find_robot_id("so_follower")
        cfg = SO101FollowerConfig(port=args.port, id=rid, cameras={"wrist": wrist}, use_degrees=True)
        robot = SO101Follower(cfg)
        arm_motors = list(robot.bus.motors)
    else:
        rid = args.id or find_robot_id("lekiwi")
        cfg = LeKiwiConfig(port=args.port, id=rid, cameras={"wrist": wrist}, use_degrees=True)
        robot = LeKiwi(cfg)
        arm_motors = robot.arm_motors
    robot.connect(calibrate=False) if args.arm_only else robot.connect()
    if args.no_torque:
        robot.bus.disable_torque()
    camera = robot.cameras["wrist"]
    read_frame = getattr(camera, "read_latest", None) or camera.async_read

    lock = threading.Lock()
    shared = {"base_cmd": None, "base_cmd_t": 0.0, "arm_target": {}, "state": None}

    def on_base(sample):
        msg = bus.loads(sample.payload)
        with lock:
            shared["base_cmd"] = (float(msg.get("vx", 0)), float(msg.get("vy", 0)), float(msg.get("wz", 0)))
            shared["base_cmd_t"] = time.time()

    def on_arm(sample):
        joints = bus.loads(sample.payload).get("joints", {})
        target = {motor_name(k, args.arm_only): float(v) for k, v in joints.items()}
        unknown = [k for k in target if k not in arm_motors]
        if unknown:
            print(f"  cmd/arm: ignoring unknown joints {unknown}")
        with lock:
            shared["arm_target"].update({k: v for k, v in target.items() if k in arm_motors})

    def on_snapshot(query):
        try:
            frame = read_frame()
            stamp = time.time()
            with lock:
                state = shared["state"]
            payload, attachment = bus.encode_jpeg(frame, 95, stamp=stamp, joints=state and state["joints"],
                                                  joints_stamp=state and state["stamp"])
            query.reply(query.key_expr, payload, attachment=attachment)
        except Exception as e:      # report the failure to the asker instead of crashing the node
            query.reply_err(bus.dumps({"error": str(e)}))

    session = bus.open_session(args)
    pub_odom = session.declare_publisher(bus.key("robot/odom"))
    pub_arm = session.declare_publisher(bus.key("robot/arm/state"))
    pub_status = session.declare_publisher(bus.key("robot/status"))
    handles = [session.declare_subscriber(bus.key("cmd/base_vel"), on_base),
               session.declare_subscriber(bus.key("cmd/arm"), on_arm),
               session.declare_queryable(bus.key("robot/wrist/snapshot"), on_snapshot)]
    print(f"robot_node: {cfg.id} on {args.port}, wrist camera {args.wrist_camera}; Ctrl+C to stop")

    def on_terminate(*_):          # `kill` stops the robot cleanly, like Ctrl+C
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, on_terminate)

    period = 1.0 / args.rate
    arm_cmd = None                  # what the arm is being driven to this loop (rate-limited)
    last_arm_goal = {}
    stall = ArmStallGuard()
    base_stopped, read_errors, voltage = True, 0, None
    last_status = last_voltage = 0.0
    loop_times = []
    try:
        while True:
            t = time.time()
            try:
                pos = robot.bus.sync_read("Present_Position", arm_motors, num_retry=cfg.num_read_retries)
                vel = None if args.arm_only else robot.bus.sync_read("Present_Velocity", robot.base_motors, num_retry=cfg.num_read_retries)
            except Exception as e:
                read_errors += 1
                # Failed reads cannot establish sustained tracking error.
                stall.since.clear()
                print(f"  motor read failed: {e}")
                time.sleep(period)
                continue

            if not args.arm_only:
                body = robot._wheel_raw_to_body(vel["base_left_wheel"], vel["base_back_wheel"], vel["base_right_wheel"])
                pub_odom.put(bus.dumps({"stamp": t, "vx": body["x.vel"], "vy": body["y.vel"],
                                        "wz": math.radians(body["theta.vel"])}))
            state = {"stamp": t, "joints": {k.removeprefix("arm_"): v for k, v in pos.items()}}
            pub_arm.put(bus.dumps(state))

            with lock:
                shared["state"] = state
                cmd, cmd_t = shared["base_cmd"], shared["base_cmd_t"]
                target = dict(shared["arm_target"])

            # Base: follow the latest command, stop if it is older than the watchdog limit
            if not args.arm_only and not args.no_torque:
                if cmd is not None and t - cmd_t < WATCHDOG_S:
                    vx, vy, wz = cmd
                    robot.bus.sync_write("Goal_Velocity", robot._body_to_wheel_raw(vx, vy, math.degrees(wz)))
                    base_stopped = False
                elif not base_stopped:
                    robot.stop_base()
                    base_stopped = True

            # Compare feedback to the last command actually sent, not the final target.
            fault = None if args.no_torque else stall.check(last_arm_goal, pos, time.monotonic())
            if fault is not None:
                if not fault["hold_sent"]:
                    try:
                        robot.bus.sync_write("Goal_Position", {motor: pos[motor] for motor in last_arm_goal})
                    except Exception as exc:
                        print(f"  arm fault: hold write failed, will retry: {exc}", flush=True)
                    else:
                        fault["hold_sent"] = True
                        print(f"  arm fault latched: {fault}; restart required", flush=True)
            elif target and not args.no_torque:
                arm_cmd = arm_cmd or dict(pos)
                step = {m: (GRIPPER_SPEED if m.endswith("gripper") else args.arm_speed) * period for m in target}
                for m, goal in target.items():
                    arm_cmd[m] += max(-step[m], min(step[m], goal - arm_cmd[m]))
                goal = {motor: arm_cmd[motor] for motor in target}
                robot.bus.sync_write("Goal_Position", goal)
                last_arm_goal = goal

            if t - last_voltage >= VOLTAGE_PERIOD_S:
                try:
                    v_motor = "shoulder_pan" if args.arm_only else "base_left_wheel"
                    voltage = robot.bus.read("Present_Voltage", v_motor, normalize=False) / 10.0
                except Exception:
                    voltage = None
                last_voltage = t
            if t - last_status >= STATUS_PERIOD_S:
                hz = len(loop_times) / (loop_times[-1] - loop_times[0]) if len(loop_times) > 1 else 0.0
                pub_status.put(bus.dumps({"stamp": t, "loop_hz": round(hz, 1), "base_stopped": base_stopped,
                                          "cmd_age_s": None if cmd is None else round(t - cmd_t, 3),
                                          "voltage_v": voltage, "read_errors": read_errors,
                                          "arm_fault": fault}))
                last_status = t
            loop_times = (loop_times + [t])[-30:]
            time.sleep(max(0.0, period - (time.time() - t)))
    except KeyboardInterrupt:
        pass
    finally:
        print("stopping: base halted, disconnecting")
        for h in handles:
            h.undeclare()
        session.close()
        robot.disconnect()


if __name__ == "__main__":
    main()
