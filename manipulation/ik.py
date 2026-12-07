"""Bounded numerical Inverse Kinematics for the SO-101 5-DoF arm.

Uses `scipy.optimize.least_squares` directly over `manipulation.kinematics.forward_kinematics`
so IK stays 100% consistent with URDF link geometry, `manipulation_calib.json` offsets,
and joint limits.
"""
import math
from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares

from manipulation.kinematics import (
    ARM_JOINTS,
    DEFAULT_GRIPPER_TIP_OFFSET_METERS,
    forward_kinematics,
    load_arm_home,
)

# Conservative joint limits (degrees) matching SO-101 URDF & calibrated ranges
DEFAULT_JOINT_BOUNDS_DEGREES: dict[str, tuple[float, float]] = {
    "shoulder_pan": (-110.0, 110.0),
    "shoulder_lift": (-100.0, 100.0),
    "elbow_flex": (-95.0, 100.0),
    "wrist_flex": (-95.0, 95.0),
    "wrist_roll": (-160.0, 160.0),
}

_FALLBACK_SEED_DEGREES: dict[str, float] = {
    "shoulder_pan": 0.0,
    "shoulder_lift": -45.0,
    "elbow_flex": 45.0,
    "wrist_flex": 65.0,
    "wrist_roll": 0.0,
}


@dataclass
class IKResult:
    """Result of an inverse kinematics solve."""

    joints: dict[str, float]
    success: bool
    position_error_meters: float
    approach_error_degrees: float
    achieved_xyz_meters: tuple[float, float, float]
    iterations: int


def _default_seed() -> dict[str, float]:
    calib = load_arm_home()
    if calib and "view_joints" in calib:
        return {k: float(calib["view_joints"][k]) for k in ARM_JOINTS}
    return dict(_FALLBACK_SEED_DEGREES)


def solve_ik(
    target_xyz_meters: tuple[float, float, float],
    approach_direction: tuple[float, float, float] = (0.0, 0.0, -1.0),
    grasp_yaw_degrees: float | None = None,
    initial_joints: dict[str, float] | None = None,
    joint_bounds_degrees: dict[str, tuple[float, float]] | None = None,
    gripper_tip_offset_meters: float = DEFAULT_GRIPPER_TIP_OFFSET_METERS,
    position_tolerance_meters: float = 0.005,
    approach_tolerance_degrees: float = 12.0,
) -> IKResult:
    """Solve 5-DoF IK for `gripper_tip` position, approach direction, and optional jaw yaw.

    Args:
        target_xyz_meters: Desired `(x, y, z)` of `gripper_tip` in the SO-101 `base` frame (m).
        approach_direction: Desired unit vector of the gripper finger axis (`-Z_tip`) in `base` frame.
        grasp_yaw_degrees: Optional desired direction of gripper local `+X` in the `base` XY plane (deg).
        initial_joints: Optional warm-start joint dict (deg). Defaults to `view_joints`.
        joint_bounds_degrees: Optional per-joint `(min_deg, max_deg)` bounds.
        gripper_tip_offset_meters: Gripper tip offset along `-Z` of `wrist_roll`.
        position_tolerance_meters: Success threshold on Euclidean position error.
        approach_tolerance_degrees: Success threshold on approach axis angle error.
    """
    target_xyz = np.asarray(target_xyz_meters, dtype=np.float64)
    desired_dir = np.asarray(approach_direction, dtype=np.float64)
    desired_dir = desired_dir / np.linalg.norm(desired_dir)

    seed_dict = _default_seed() if initial_joints is None else {k: float(initial_joints[k]) for k in ARM_JOINTS}
    bounds_dict = DEFAULT_JOINT_BOUNDS_DEGREES if joint_bounds_degrees is None else joint_bounds_degrees

    lower = np.array([bounds_dict[j][0] for j in ARM_JOINTS], dtype=np.float64)
    upper = np.array([bounds_dict[j][1] for j in ARM_JOINTS], dtype=np.float64)

    q_seed = np.array([seed_dict[j] for j in ARM_JOINTS], dtype=np.float64)
    # Seed shoulder_pan toward target (x, y) if target is away from origin
    if math.hypot(target_xyz[0], target_xyz[1]) > 0.02:
        q_seed[0] = math.degrees(math.atan2(target_xyz[1], target_xyz[0]))
    q_seed = np.clip(q_seed, lower + 1e-3, upper - 1e-3)

    if grasp_yaw_degrees is not None:
        yaw_rad = math.radians(grasp_yaw_degrees)
        desired_x_xy = np.array([math.cos(yaw_rad), math.sin(yaw_rad)], dtype=np.float64)
    else:
        desired_x_xy = None

    def residuals(q: np.ndarray) -> np.ndarray:
        joints = {name: float(val) for name, val in zip(ARM_JOINTS, q)}
        tip = forward_kinematics(joints, gripper_tip_offset_meters=gripper_tip_offset_meters)["gripper_tip"]
        pos_err = (tip[:3, 3] - target_xyz) * 100.0  # 1 cm -> 1.0
        finger_dir = -tip[:3, 2]
        dir_err = (finger_dir - desired_dir) * 2.0

        if desired_x_xy is not None:
            tip_x_xy = tip[:2, 0]
            norm_xy = np.linalg.norm(tip_x_xy)
            if norm_xy > 1e-4:
                tip_x_xy = tip_x_xy / norm_xy
                yaw_err = (tip_x_xy - desired_x_xy) * 1.5
            else:
                yaw_err = np.zeros(2, dtype=np.float64)
        else:
            # Keep wrist_roll near seed when no yaw is specified
            yaw_err = np.array([(q[4] - q_seed[4]) * 0.02, 0.0], dtype=np.float64)

        reg = (q - q_seed) * 0.002
        return np.concatenate([pos_err, dir_err, yaw_err, reg])

    sol = least_squares(residuals, q_seed, bounds=(lower, upper), method="trf", ftol=1e-7, xtol=1e-7)
    solved_joints = {name: round(float(val), 2) for name, val in zip(ARM_JOINTS, sol.x)}

    tip_final = forward_kinematics(solved_joints, gripper_tip_offset_meters=gripper_tip_offset_meters)["gripper_tip"]
    achieved_xyz = tip_final[:3, 3]
    pos_err_m = float(np.linalg.norm(achieved_xyz - target_xyz))
    cos_ang = float(np.clip(np.dot(-tip_final[:3, 2], desired_dir), -1.0, 1.0))
    approach_err_deg = float(math.degrees(math.acos(cos_ang)))

    success = (pos_err_m <= position_tolerance_meters) and (approach_err_deg <= approach_tolerance_degrees)
    return IKResult(
        joints=solved_joints,
        success=success,
        position_error_meters=round(pos_err_m, 5),
        approach_error_degrees=round(approach_err_deg, 2),
        achieved_xyz_meters=(
            round(float(achieved_xyz[0]), 4),
            round(float(achieved_xyz[1]), 4),
            round(float(achieved_xyz[2]), 4),
        ),
        iterations=int(sol.nfev),
    )
