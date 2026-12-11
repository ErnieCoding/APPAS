# `manipulation_calibration/`

SO-101 arm and wrist-camera calibration pipeline. All calibration results are saved locally into the gitignored `manipulation_calibration/manipulation_calib.json`.

## Entry Points

### 1. `calibrate.py` (Unified Arm + Camera Pipeline)
Runs intrinsics (if needed or `--redo-intrinsics`), **Home**, **View** (with ArUco check), **Bolt bucket**, **Nut bucket**, transition **Speed**, and **Hand-Eye** (`camera_extrinsics.py`). Every pose prompt supports pressing `ENTER` to capture or `s` + `ENTER` to skip and keep the existing saved pose.

```bash
uv run python manipulation_calibration/calibrate.py --port /dev/ttyACM0 --wrist-camera /dev/video0
```

Set only the four poses (**Home**, **View**, **Bolt bucket**, **Nut bucket**) with skip support:

```bash
uv run python manipulation_calibration/calibrate.py --poses-only --port /dev/ttyACM0 --wrist-camera /dev/video0
```

### 2. `grasp_calibration.py` (Grasp Calibration GUI)
Interactive Tkinter GUI for tuning and saving `grasp_params` (`grasp_z_mm`, `hover_above_grasp_mm`, `left_bias_mm`, `gripper_open`) with live camera, target + bolt/jaw axis overlay, multi-color instance segmentation, `Step run` / `Full run`, `Slow mode` (`15 deg/s` vs `60/30/15`), `Release gripper`, `Reset`, `Save calib`, and `Restore calib`.

Standalone (auto-launches `robot_node --arm-only` and `segmentation_node`):

```bash
uv run python manipulation_calibration/grasp_calibration.py --standalone
```

With already-running `robot_node` and `segmentation_node`:

```bash
uv run python manipulation_calibration/grasp_calibration.py
```

Options: `--port /dev/ttyACM0`, `--wrist-camera /dev/video0`, `--model sam3` (or `sam3.1`), `--grasp-z-mm -15`.

### 3. `camera_intrinsics.py` (Standalone Wrist Intrinsics)
Checkerboard calibration for the SO-101 wrist camera (`640x480`), saving `wrist_camera_intrinsics` into `manipulation_calib.json`.

```bash
uv run python manipulation_calibration/camera_intrinsics.py --wrist-camera /dev/video0 --auto --fresh
```

### 4. `camera_extrinsics.py` (Standalone Hand-Eye Calibration)
Multi-pose eye-in-hand calibration against the printed `6x4` ArUco GridBoard (`pdfs/handeye_board.pdf`), with live AX=XB observability checklist and saving `wrist_camera_in_wrist_roll`.

```bash
uv run python manipulation_calibration/camera_extrinsics.py --port /dev/ttyACM0 --wrist-camera /dev/video0 --min-tags 6
```

### 5. `refit_handeye.py` (Re-solve Hand-Eye + Joint Offsets)
Re-solves `wrist_camera_in_wrist_roll` from a saved `handeye_sessions/` run and also fits constant zero offsets for `shoulder_lift`, `elbow_flex` and `wrist_flex` (saved into `joint_offsets_degrees`, which FK/IK use). Use it when `camera_extrinsics.py` reports a high RMS / board-centre spread: joint zeros a few degrees off the URDF show up there. Needs no robot or LeRobot, so it runs on the laptop. Afterwards `camera_extrinsics.py` uses the fitted offsets too.

```bash
uv run python manipulation_calibration/refit_handeye.py --dry-run   # newest session, print only
uv run python manipulation_calibration/refit_handeye.py             # save if RMS <= 7 px
```

### 6. Printable Targets & Helpers
- `make_handeye_board.py` → generates `pdfs/handeye_board.pdf` (`6x4` `DICT_4X4_50`, IDs `16-39`, `32 mm` tag, `8 mm` gap).
- `make_focus_chart.py` → generates `pdfs/focus_chart.pdf` (ArUco IDs `42` & `43`).
- `focus_meter.py` / `home_calibration.py` / `view_calibration.py` / `speed_calibration.py` → helper modules used by `calibrate.py`.
