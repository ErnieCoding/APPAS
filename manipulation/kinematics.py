"""Forward kinematics for the SO-101 5-DoF arm (URDF so101_new_calib conventions).

All joint angles are in degrees (matching `appas/robot/arm/state` and
`appas/robot/wrist/snapshot`), and all positions/transforms are in meters
in the arm `base` frame (+X forward, +Y left, +Z up).
"""
import json
import math
import pathlib

import numpy as np

ARM_JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll")
DEFAULT_GRIPPER_TIP_OFFSET_METERS = 0.098
# Nominal `wrist_camera_link` in `wrist_roll` frame (`so101_new_calib_camera.urdf`:
# `wrist_camera_mount_joint` -> `wrist_camera_joint`), used as fallback until
# `manipulation_calibration/camera_extrinsics.py` writes `wrist_camera_in_wrist_roll`.
_WRIST_CAMERA_CHAIN = (
    ((-0.0150, 0.0240, -0.0315), (-1.5708, -0.0008, -1.5708)),
    ((-0.04941, -0.03813, 0.0175), (0.0, -1.5708, -2.0076)),
)
ARM_HOME_PATH = pathlib.Path(__file__).resolve().parent.parent / "calibration" / "arm_home.json"
MANIP_CALIB_PATH = pathlib.Path(__file__).resolve().parent.parent / "manipulation_calibration" / "manipulation_calib.json"
# Physical calibrated zero on this SO-101 has the wrist camera mount facing up (~-90 deg in URDF)
DEFAULT_JOINT_OFFSETS_DEGREES: dict[str, float] = {"wrist_roll": -90.0}


def load_arm_home(path: pathlib.Path | None = None) -> dict | None:
    """Load calibration/manipulation_calib.json (or arm_home.json) if present."""
    candidates = [path] if path is not None else [MANIP_CALIB_PATH, ARM_HOME_PATH]
    for candidate in candidates:
        if candidate.exists():
            return json.loads(candidate.read_text())
    return None


def default_joint_offsets() -> dict[str, float]:
    """Return calibrated joint offsets from arm_home.json, or fallback defaults."""
    home = load_arm_home()
    if home and "joint_offsets_degrees" in home:
        return {k: float(v) for k, v in home["joint_offsets_degrees"].items()}
    return dict(DEFAULT_JOINT_OFFSETS_DEGREES)

# (joint_name, origin_xyz_meters, origin_rpy_radians) from so101_new_calib.urdf
_URDF_CHAIN = (
    ("shoulder_pan", (0.0388353, 0.0, 0.0624), (math.pi, 0.0, -math.pi)),
    ("shoulder_lift", (-0.0303992, -0.0182778, -0.0542), (-math.pi / 2, -math.pi / 2, 0.0)),
    ("elbow_flex", (-0.11257, -0.028, 0.0), (0.0, 0.0, math.pi / 2)),
    ("wrist_flex", (-0.1349, 0.0052, 0.0), (0.0, 0.0, -math.pi / 2)),
    ("wrist_roll", (0.0, -0.0611, 0.0181), (math.pi / 2, 0.0486795, math.pi)),
)


def _rotation_matrix_from_rpy(roll: float, pitch: float, yaw: float) -> np.ndarray:
    cos_roll, sin_roll = math.cos(roll), math.sin(roll)
    cos_pitch, sin_pitch = math.cos(pitch), math.sin(pitch)
    cos_yaw, sin_yaw = math.cos(yaw), math.sin(yaw)

    rot_z = np.array([[cos_yaw, -sin_yaw, 0.0], [sin_yaw, cos_yaw, 0.0], [0.0, 0.0, 1.0]])
    rot_y = np.array([[cos_pitch, 0.0, sin_pitch], [0.0, 1.0, 0.0], [-sin_pitch, 0.0, cos_pitch]])
    rot_x = np.array([[1.0, 0.0, 0.0], [0.0, cos_roll, -sin_roll], [0.0, sin_roll, cos_roll]])
    return rot_z @ rot_y @ rot_x


def _transform_matrix(
    xyz_meters: tuple[float, float, float],
    rpy_radians: tuple[float, float, float],
) -> np.ndarray:
    matrix = np.eye(4, dtype=np.float64)
    matrix[:3, :3] = _rotation_matrix_from_rpy(*rpy_radians)
    matrix[:3, 3] = xyz_meters
    return matrix


def _z_rotation_transform(angle_radians: float) -> np.ndarray:
    cos_angle, sin_angle = math.cos(angle_radians), math.sin(angle_radians)
    matrix = np.eye(4, dtype=np.float64)
    matrix[0, 0], matrix[0, 1] = cos_angle, -sin_angle
    matrix[1, 0], matrix[1, 1] = sin_angle, cos_angle
    return matrix


def default_wrist_camera_transform() -> np.ndarray:
    """Return 4x4 T_wrist_roll_camera from manipulation_calib.json, or URDF nominal."""
    home = load_arm_home()
    if home and "wrist_camera_in_wrist_roll" in home:
        return np.asarray(home["wrist_camera_in_wrist_roll"], dtype=np.float64)
    return _transform_matrix(*_WRIST_CAMERA_CHAIN[0]) @ _transform_matrix(*_WRIST_CAMERA_CHAIN[1])


def forward_kinematics(
    joints: dict[str, float],
    gripper_tip_offset_meters: float = DEFAULT_GRIPPER_TIP_OFFSET_METERS,
    joint_offsets_degrees: dict[str, float] | None = None,
    wrist_camera_transform: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Return 4x4 homogeneous transforms (base frame) for every joint, `gripper_tip`, and `wrist_camera`."""
    offsets = default_joint_offsets() if joint_offsets_degrees is None else joint_offsets_degrees
    transform = np.eye(4, dtype=np.float64)
    frames: dict[str, np.ndarray] = {"base": transform.copy()}
    for name, xyz_meters, rpy_radians in _URDF_CHAIN:
        angle_degrees = float(joints.get(name, joints.get(f"arm_{name}", 0.0))) + offsets.get(name, 0.0)
        transform = (
            transform
            @ _transform_matrix(xyz_meters, rpy_radians)
            @ _z_rotation_transform(math.radians(angle_degrees))
        )
        frames[name] = transform.copy()
    frames["gripper_tip"] = transform @ _transform_matrix(
        (0.0, 0.0, -gripper_tip_offset_meters),
        (0.0, 0.0, 0.0),
    )
    cam_tf = default_wrist_camera_transform() if wrist_camera_transform is None else wrist_camera_transform
    frames["wrist_camera"] = transform @ cam_tf
    return frames


def end_effector_pose(
    joints: dict[str, float],
    gripper_tip_offset_meters: float = DEFAULT_GRIPPER_TIP_OFFSET_METERS,
) -> np.ndarray:
    """Return the 4x4 transform of `gripper_tip` in the arm `base` frame."""
    return forward_kinematics(joints, gripper_tip_offset_meters=gripper_tip_offset_meters)[
        "gripper_tip"
    ]


def joint_positions(
    joints: dict[str, float],
    gripper_tip_offset_meters: float = DEFAULT_GRIPPER_TIP_OFFSET_METERS,
) -> dict[str, np.ndarray]:
    """Return (3,) (x, y, z) positions in meters for every frame."""
    return {
        name: transform[:3, 3].copy()
        for name, transform in forward_kinematics(joints, gripper_tip_offset_meters).items()
    }
