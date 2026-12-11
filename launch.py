"""Start a group of laptop nodes together; one Ctrl+C stops them all.

    python launch.py cleanup --view           the full demo: everything below + segmentation,
                                              manipulation and task_node, dashboard in the browser
    python launch.py run                      localization, mapping and navigation only
    python launch.py localization             overhead camera, tag tracker, gate, EKF
    python launch.py calibrate                overhead camera + tag tracker (for calibrate_robot.py)
    python launch.py mapping                  overhead camera + parts mapper
    python launch.py manipulation             SAM 3 segmentation node (appas/perception/segment)

Options:
    --gate block | dropouts                   experiment gate mode (default: pass everything)
    --period 10 --length 3                    dropouts: hide the tag 3 s out of every 10 s
    --view                                    browser dashboard with every view (http://localhost:8080)
    --windows                                 the old separate OpenCV windows instead
    --manual                                  cleanup: wait for Start on the dashboard instead of
                                              starting as soon as parts are on the floor
    --record TRIAL                            also record everything to data/runs/TRIAL (analyze_run.py)
    --robot-radius 0.25 --standoff 0.25       navigation settings (metres)
    --listen tcp/0.0.0.0:7447                 if the robot can't find the laptop automatically
                                              (robot_node then needs --connect tcp/<laptop-ip>:7447)
    --dry-run                                 print the commands without starting anything

Every output line is prefixed with its node's name. If a node exits, the launcher says so
and keeps the others running. The robot node runs on the Beelink and is started there.
"""
import argparse
import pathlib
import signal
import subprocess
import sys
import threading
import time

ROOT = pathlib.Path(__file__).resolve().parent

NODES = {
    "overhead": "overhead/overhead_camera.py",
    "tag_tracker": "localization/tag_tracker.py",
    "gate": "localization/experiment_gate.py",
    "ekf": "localization/ekf_node.py",
    "parts_mapper": "mapping/parts_mapper.py",
    "navigation": "navigation/navigation_node.py",
    "recorder": "tools/recorder.py",
    "segmentation": "sam3_segmentation/segmentation_node.py",
    "manipulation": "manipulation/manipulation_node.py",
    "task": "task/task_node.py",
    "dashboard": "tools/dashboard.py",
}
GROUPS = {
    "cleanup": ["overhead", "tag_tracker", "gate", "ekf", "parts_mapper", "navigation", "segmentation",
                "manipulation", "task"],
    "run": ["overhead", "tag_tracker", "gate", "ekf", "parts_mapper", "navigation"],
    "localization": ["overhead", "tag_tracker", "gate", "ekf"],
    "calibrate": ["overhead", "tag_tracker"],
    "mapping": ["overhead", "parts_mapper"],
    "manipulation": ["segmentation", "manipulation"],
}
COLORS = ["36", "33", "35", "32", "34", "31"]
VIEWS = ("tag_tracker", "parts_mapper", "navigation", "segmentation")
STOP_TIMEOUT_S = 5.0


def commands(args):
    """[(name, argv)] for the chosen group, in start order."""
    port = args.listen.rsplit(":", 1)[-1] if args.listen else None
    names = list(GROUPS[args.group])
    if args.record:                        # right after the camera, so it records from the start
        names.insert(1, "recorder")
    if args.view:
        names.append("dashboard")
    out = []
    for i, name in enumerate(names):
        argv = [sys.executable, "-u", str(ROOT / NODES[name])]
        if name == "recorder":
            condition = "gate " + (args.gate if args.gate != "dropouts"
                                   else f"dropouts {args.length:g} s of every {args.period:g} s")
            argv += ["--trial", args.record, "--condition", condition]
        if name == "navigation":
            argv += ["--robot-radius", str(args.robot_radius), "--standoff", str(args.standoff)]
        if name == "gate" and args.gate != "pass":
            argv += ["--mode", args.gate, "--period", str(args.period), "--length", str(args.length)]
        if name in VIEWS and (args.view or args.windows):
            argv.append("--viz" if args.view else "--view")
        if name == "task" and args.manual:
            argv.append("--manual")
        if port:      # first node listens for the robot; the rest join it on this machine
            argv += ["--listen", args.listen] if i == 0 else ["--connect", f"tcp/127.0.0.1:{port}"]
        out.append((name, argv))
    return out


def pump(name, proc, color, width):
    """Copy a node's output to ours, line by line, with its name in front."""
    tag = f"\033[{color}m{name:<{width}}\033[0m" if sys.stdout.isatty() else f"{name:<{width}}"
    for line in proc.stdout:
        print(f"{tag} | {line}", end="", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("group", choices=sorted(GROUPS))
    p.add_argument("--gate", choices=["pass", "block", "dropouts"], default="pass")
    p.add_argument("--period", type=float, default=10.0)
    p.add_argument("--length", type=float, default=3.0)
    p.add_argument("--view", action="store_true")
    p.add_argument("--windows", action="store_true")
    p.add_argument("--manual", action="store_true")
    p.add_argument("--record", metavar="TRIAL")
    p.add_argument("--robot-radius", type=float, default=0.25)
    p.add_argument("--standoff", type=float, default=0.25)
    p.add_argument("--listen", metavar="ENDPOINT")
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()

    cmds = commands(args)
    if args.dry_run:
        for name, argv in cmds:
            print(f"{name}: {' '.join(argv)}")
        return

    def on_terminate(*_):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, on_terminate)

    width = max(len(n) for n, _ in cmds)
    procs = {}
    try:
        for i, (name, argv) in enumerate(cmds):
            # own session: the launcher decides when and how each node is stopped
            proc = subprocess.Popen(argv, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                    text=True, start_new_session=True)
            procs[name] = proc
            threading.Thread(target=pump, args=(name, proc, COLORS[i % len(COLORS)], width), daemon=True).start()
            time.sleep(0.5)          # the camera publishes before its subscribers start
        print(f"launch: {', '.join(procs)} running; Ctrl+C to stop all", flush=True)
        reported = set()
        while True:
            for name, proc in procs.items():
                if proc.poll() is not None and name not in reported:
                    print(f"launch: {name} exited with code {proc.returncode}", flush=True)
                    reported.add(name)
            if len(reported) == len(procs):
                print("launch: all nodes have exited")
                return
            time.sleep(0.5)
    except KeyboardInterrupt:
        pass
    finally:
        running = [(n, p) for n, p in procs.items() if p.poll() is None]
        for _, proc in running:
            proc.send_signal(signal.SIGINT)        # each node's own clean shutdown
        deadline = time.time() + STOP_TIMEOUT_S
        for name, proc in running:
            try:
                proc.wait(timeout=max(0.1, deadline - time.time()))
            except subprocess.TimeoutExpired:
                print(f"launch: {name} did not stop in {STOP_TIMEOUT_S:.0f} s, killing it", flush=True)
                proc.kill()
        if running:
            print("launch: all nodes stopped", flush=True)


if __name__ == "__main__":
    main()
