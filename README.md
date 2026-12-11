# APPAS: Autonomous Parts Picker and Sorter

**Project page: https://erniecoding.github.io/APPAS/** (source in [`website/`](website/))

Autonomous workshop-floor cleanup: a LeKiwi base with an SO-101 arm picks screws and nuts
off the floor and sorts them into bins on the robot. Nodes talk over [Zenoh](https://zenoh.io);
all keys start with `appas/`.

| Folder | What | Runs on |
|---|---|---|
| `robot/` | `robot_node.py`: motors, wheel odometry, wrist camera | Beelink |
| `overhead/` | `overhead_camera.py`: publishes the overhead camera | laptop |
| `localization/` | `tag_tracker.py`, `experiment_gate.py`, `ekf_node.py`: robot pose; `calibrate_robot.py` | laptop |
| `mapping/` | `parts_mapper.py`: parts on the floor + occupancy grid; floor map and capture tools | laptop |
| `calibration/` | camera calibration, floor frame, printable targets | laptop |
| `navigation/` | `navigation_node.py`: A* planning + path following; `planner.py` | laptop |
| `manipulation/` | `manipulation_node.py`: grasp loop (SO-101 FK/IK, wrist camera) | laptop |
| `manipulation_calibration/` | arm, wrist-camera and grasp calibration (`manipulation_calib.json`) | Beelink / laptop |
| `sam3_segmentation/` | `segmentation_node.py`: SAM 3 on the wrist images | laptop (GPU) |
| `task/` | `task_node.py`: the cleanup mission, dock to parts to dock | laptop |
| `tools/` | `dashboard.py`, `recorder.py`, `analyze_cleanup.py`, `analyze_run.py`, `robot_client.py`, `nav_goal.py` | laptop |
| `common/` | shared Zenoh helpers | both |

## Full cleanup demo

1. Beelink: `python robot/robot_node.py --wrist-camera /dev/video0`
2. Laptop, from the repo root:

   ```bash
   python launch.py cleanup --view --record demo_1
   ```

   and open http://localhost:8080. One page shows the overhead parts view, the robot-tag
   view, the navigation map, the wrist camera (with each grasp's target), the mission status,
   timers, counts and an event log.
3. The robot starts by itself once parts have been on the floor for 3 s (`--manual`: wait for
   **Start**). Each cycle: arm to its driving pose, drive to the nearest part, pick every bolt
   the wrist camera sees there, repeat, then back to the dock. Parts dropped at any time are
   picked up: during a cycle they join the queue, after docking they start a new cycle. A part
   that fails two visits is skipped until it is removed (**Reset skipped** retries it).
   **Stop** cancels driving or grasping at once; **Dock** stops and drives back to the dock.
4. Ctrl+C stops everything and closes the recording. Then

   ```bash
   python tools/analyze_cleanup.py demo_1 --placed 6
   ```

   (`--placed` = parts you actually put down) writes `data/runs/demo_1/analysis/`:
   `cleanup.md` (tables: dock-to-dock time, picked, grasp success, driving / grasping time,
   distance, parts added mid-run and how long they waited), `cleanup.json`,
   `cleanup_timeline.png` and `cleanup_map.png`. Every annotated grasp frame is in
   `data/runs/demo_1/images/manip_*.jpg`.

Navigation stops with the part `--standoff` m (default 0.25) in front of the base centre. The
arm sees and reaches parts about 12-28 cm in front of its base, best around 21 cm, so
standoff ≈ (base centre to the arm's rotation axis) + 0.17 m. If `analyze_cleanup.py` reports
visits where nothing was in view, or `part_xy_in_arm_frame_mean` far from x = 0.21 m, adjust it:
`python launch.py cleanup --view --standoff 0.28`.

To test the software without the robot, give every process `APPAS_PREFIX=<something>`: all
keys then start with that name instead of `appas/`, so nothing reaches the real robot.

## Laptop

```bash
conda activate appas
pip install -r requirements.txt
```

Start all laptop nodes at once (one Ctrl+C stops them all; `python launch.py -h` for options):

```bash
python launch.py run
python launch.py run --gate dropouts --period 10 --length 3    # localization experiment
python launch.py run --record trial_1 --view                  # record the run, show windows
```

Drive the robot (the robot node must be running on the Beelink):

```bash
python tools/nav_goal.py part nearest      # stop in front of the nearest part
python tools/nav_goal.py dock              # back to the dock
```

Analyse a recorded run (numbers + plots in `data/runs/<trial>/analysis/`):

```bash
python tools/analyze_run.py trial_1
```

Or run each node in its own terminal, from the repo root:

```bash
python overhead/overhead_camera.py
python localization/tag_tracker.py
python localization/experiment_gate.py
python localization/ekf_node.py
python mapping/parts_mapper.py --view
```

`experiment_gate.py` passes every tag pose to the EKF by default; `--mode block` gives
odometry-only runs and `--mode dropouts --period 10 --length 3` hides the tag 3 s out of
every 10 s (the raw tag poses stay on `loc/tag_pose` as ground truth).

### Robot calibration (once, and after changing the robot)

With `robot_node`, `overhead_camera` and `tag_tracker` running:

```bash
python localization/calibrate_robot.py set --tag-side 0.075 --tag-height 0.28
python localization/calibrate_robot.py still
python localization/calibrate_robot.py spin
python localization/calibrate_robot.py straight
python localization/calibrate_robot.py dock
```

`set` takes your tape measurements (printed black-square side and the tag's height above
the floor, in metres). Results go to `calibration/robot_geometry.json`; restart
`tag_tracker` and `ekf_node` afterwards.

## Beelink (robot)

Use the Python environment that already has LeRobot (the one used for `lekiwi_host`):

```bash
git clone git@github.com:ErnieCoding/APPAS.git
cd APPAS
pip install eclipse-zenoh
python robot/robot_node.py
```

The robot id is read from the LeRobot calibration file (pass `--id` if there are several).
Defaults: motors on `/dev/ttyACM0`, wrist camera on `/dev/video2`; change with `--port` and
`--wrist-camera`. Ctrl+C stops the base and disconnects.

The arm latches a tracking fault if a joint is at least 12° from its last
commanded position for 350 ms. The gripper is excluded from detection so it can
close on objects. On a fault, `robot_node` stops accepting motion targets and
commands the affected arm's previously commanded motors to hold their measured
positions without disabling torque. The mobile base is not stopped by this fault.
Check `appas/robot/status` → `arm_fault` (`joint`, `error_deg`, `hold_sent`).
`hold_sent` confirms the command was sent, not that the arm is holding safely.
Clear the obstruction, support the arm before stopping the node (torque may
release), and restart `robot_node` to clear the latch. This is stall detection,
not an emergency stop or a guarantee against collisions.

Check it from the laptop:

```bash
python tools/robot_client.py watch
python tools/robot_client.py snapshot wrist.jpg
python tools/robot_client.py drive --vx 0.05 --seconds 1
```

## Network

Both machines must be on the same network. Nodes find each other automatically. If they
don't (some networks block multicast), start one laptop node with `--listen tcp/0.0.0.0:7447`
(e.g. `overhead_camera.py`) and the robot node with `--connect tcp/<laptop-ip>:7447`; the
other laptop nodes are found through it.
