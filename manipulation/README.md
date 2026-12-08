# `manipulation/`

SO-101 5-DoF kinematics, inverse kinematics, grasp state machine, and Zenoh manipulation node.

## Entry Points

### `manipulation_node.py`
Zenoh manipulation node skeleton serving `appas/manip/pick` and `appas/manip/drop`, coordinating `appas/robot/wrist/snapshot`, `appas/perception/segment`, `appas/robot/arm/state`, and `appas/cmd/arm`.

```bash
uv run python manipulation/manipulation_node.py --prompts screw "hex nut" --confidence 0.5
```

Or via the group launcher:

```bash
uv run python launch.py manipulation
```

## Library Modules

- **`kinematics.py`**: SO-101 5-DoF URDF forward kinematics (`forward_kinematics`, `end_effector_pose`), loading `joint_offsets_degrees` and `wrist_camera_in_wrist_roll` from `manipulation_calibration/manipulation_calib.json`.
- **`ik.py`**: Bounded numerical 5-DoF IK (`solve_ik`) using `scipy.optimize.least_squares` over `forward_kinematics`.
- **`grasp_control.py`**: `GraspControl` state machine (`Home -> View -> SAM 3 + PCA -> Hover -> Refine (up to 5x) -> Drop -> Close -> Lift -> Gripper-stall verify -> Home`), driven by `manipulation_calibration/grasp_calibration.py`.
