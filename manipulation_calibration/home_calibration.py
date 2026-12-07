"""Home / resting pose calibration for the SO-101 arm.

Records `home_joints` (with wrist camera mount facing UP) and computes the
`wrist_roll` offset so the simulated gripper head always aligns with the wrist.
"""
from manipulation.kinematics import forward_kinematics

URDF_CAMERA_UP_WRIST_ROLL_DEG = -90.0


def read_joints(robot, num_retries: int) -> dict[str, float]:
    """Read calibrated joint angles (degrees / 0-100) from all arm motors."""
    pos = robot.bus.sync_read("Present_Position", list(robot.bus.motors), num_retry=num_retries)
    return {k: float(v) for k, v in pos.items()}


def calibrate_home(robot, num_retries: int, interactive: bool = True) -> dict:
    """Prompt user to pose arm at resting home (camera mount UP) and compute offsets."""
    if interactive:
        print("\n[Step 1/2] Move arm to HOME / resting pose (wrist camera mount facing UP), then press ENTER...")
        input()

    home_joints = read_joints(robot, num_retries)
    wrist_roll_home = float(home_joints.get("wrist_roll", 0.0))
    offsets = {"wrist_roll": round(URDF_CAMERA_UP_WRIST_ROLL_DEG - wrist_roll_home, 2)}
    home_frames = forward_kinematics(home_joints, joint_offsets_degrees=offsets)

    print("  home_joints:", {k: round(v, 2) for k, v in home_joints.items()})
    print("  wrist_roll offset:", offsets["wrist_roll"], "deg")

    return {
        "home_joints": {k: round(v, 2) for k, v in home_joints.items()},
        "joint_offsets_degrees": offsets,
        "home_gripper_tip_xyz_m": [round(float(v), 4) for v in home_frames["gripper_tip"][:3, 3]],
    }
