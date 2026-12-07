"""Interactive rapid pose transition speed calibration UI for the SO-101 arm.

Lets you test cosine ease-in-out transitions between `home_joints` and
`view_joints`, tune the peak transition speed (`deg/s`), and click Done to
store `rapid_pose_transition_speed_deg_s`.
"""
import math
import threading
import time
import tkinter as tk

from manipulation.kinematics import ARM_JOINTS
from manipulation_calibration.home_calibration import read_joints

ALL_JOINTS = (*ARM_JOINTS, "gripper")


def calibrate_speed(
    robot,
    num_retries: int,
    home_joints: dict[str, float],
    view_joints: dict[str, float],
    initial_speed: float = 15.0,
) -> dict:
    """Open the 5-button + Done UI to tune `rapid_pose_transition_speed_deg_s`."""
    home_j = {k: float(home_joints[k]) for k in ALL_JOINTS}
    view_j = {k: float(view_joints[k]) for k in ALL_JOINTS}

    # Hold current pose before enabling torque so the arm never jumps
    cur_start = read_joints(robot, num_retries)
    robot.bus.sync_write("Goal_Position", cur_start)
    robot.bus.enable_torque()

    lock = threading.Lock()
    state = {
        "current": cur_start,
        "speed": float(initial_speed),
        "status": "READY (IDLE)",
        "traj": None,
        "done": False,
    }
    stop_flag = threading.Event()

    def control_loop():
        while not stop_flag.is_set():
            t = time.time()
            try:
                pos = read_joints(robot, num_retries)
            except Exception:
                time.sleep(1.0 / 30.0)
                continue

            cmd = None
            with lock:
                state["current"] = pos
                traj = state["traj"]
                if traj is not None:
                    start_j, target_j, t0, dur, label = traj
                    u = min(max((t - t0) / dur, 0.0), 1.0)
                    s = 0.5 * (1.0 - math.cos(math.pi * u))
                    cmd = {k: start_j[k] + s * (target_j[k] - start_j[k]) for k in ALL_JOINTS}
                    if u >= 1.0:
                        state["traj"] = None
                        state["status"] = f"ARRIVED: {label}"
                    else:
                        state["status"] = f"MOVING -> {label} ({int(u * 100)}%)"
            if cmd is not None:
                robot.bus.sync_write("Goal_Position", cmd)
            time.sleep(1.0 / 30.0)

    worker = threading.Thread(target=control_loop, daemon=True)
    worker.start()

    def start_move(target: dict[str, float], label: str) -> None:
        with lock:
            cur = dict(state["current"])
            max_delta = max(abs(target[k] - cur[k]) for k in ARM_JOINTS)
            dur = max((math.pi / 2.0) * max_delta / state["speed"], 1.0)
            state["traj"] = (cur, dict(target), time.time(), dur, label)
            state["status"] = f"MOVING -> {label} (0%)"

    def stop_motion() -> None:
        with lock:
            state["traj"] = None
            cur = dict(state["current"])
            state["status"] = "STOPPED"
        robot.bus.sync_write("Goal_Position", cur)

    def change_speed(delta: float) -> None:
        with lock:
            state["speed"] = max(5.0, min(60.0, state["speed"] + delta))

    root = tk.Tk()
    root.title("Step 3/3: Rapid Pose Transition Speed")
    root.configure(bg="#181a1f")
    root.geometry("430x450")

    status_var = tk.StringVar(value="READY (IDLE)")
    speed_var = tk.StringVar(value=f"Speed: {initial_speed:.0f} deg/s (cosine ease-in-out)")
    joints_var = tk.StringVar(value="")

    tk.Label(root, textvariable=status_var, fg="#80e5ff", bg="#181a1f", font=("TkDefaultFont", 12, "bold")).pack(pady=(14, 4))
    tk.Label(root, textvariable=speed_var, fg="#cccccc", bg="#181a1f", font=("TkDefaultFont", 11)).pack(pady=(0, 10))

    btn_cfg = {"font": ("TkDefaultFont", 11, "bold"), "height": 2, "width": 26}
    tk.Button(root, text="1. To Viewing Position", bg="#2b5b84", fg="white", command=lambda: start_move(view_j, "Viewing"), **btn_cfg).pack(pady=4)
    tk.Button(root, text="2. To Homing Position", bg="#2d6a4f", fg="white", command=lambda: start_move(home_j, "Home"), **btn_cfg).pack(pady=4)
    tk.Button(root, text="3. STOP", bg="#b02a37", fg="white", command=stop_motion, **btn_cfg).pack(pady=4)

    row = tk.Frame(root, bg="#181a1f")
    row.pack(pady=6)
    tk.Button(row, text="4. Lower Speed (-5)", bg="#444851", fg="white", font=("TkDefaultFont", 10, "bold"), width=17, height=2, command=lambda: change_speed(-5.0)).pack(side=tk.LEFT, padx=4)
    tk.Button(row, text="5. Increase Speed (+5)", bg="#444851", fg="white", font=("TkDefaultFont", 10, "bold"), width=18, height=2, command=lambda: change_speed(5.0)).pack(side=tk.LEFT, padx=4)

    def finish() -> None:
        with lock:
            state["traj"] = None
            state["done"] = True
        stop_flag.set()
        root.destroy()

    tk.Button(root, text="Done (Save Speed)", bg="#1f7a3e", fg="white", font=("TkDefaultFont", 11, "bold"), height=2, width=26, command=finish).pack(pady=(6, 4))
    tk.Label(root, textvariable=joints_var, fg="#9aa0a6", bg="#181a1f", font=("TkFixedFont", 9)).pack(pady=(6, 4))

    def refresh_ui() -> None:
        with lock:
            status_var.set(state["status"])
            speed_var.set(f"Speed: {state['speed']:.0f} deg/s (cosine ease-in-out)")
            cur = state["current"]
        if cur:
            joints_var.set(
                f"pan:{cur['shoulder_pan']:5.1f}  lift:{cur['shoulder_lift']:5.1f}  elbow:{cur['elbow_flex']:5.1f}\n"
                f"w_flex:{cur['wrist_flex']:5.1f}  w_roll:{cur['wrist_roll']:5.1f}  grip:{cur['gripper']:4.1f}%"
            )
        if not stop_flag.is_set():
            root.after(80, refresh_ui)

    root.protocol("WM_DELETE_WINDOW", finish)
    try:
        refresh_ui()
        root.mainloop()
    finally:
        stop_flag.set()
        worker.join(timeout=2.0)
        robot.bus.disable_torque()

    with lock:
        saved_speed = round(float(state["speed"]), 1)
    print(f"  rapid_pose_transition_speed_deg_s: {saved_speed}")
    return {"rapid_pose_transition_speed_deg_s": saved_speed}
