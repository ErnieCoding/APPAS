# APPAS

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
| `tools/` | `robot_client.py`, `nav_goal.py`, `recorder.py`, `analyze_run.py` | laptop |
| `common/` | shared Zenoh helpers | both |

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
