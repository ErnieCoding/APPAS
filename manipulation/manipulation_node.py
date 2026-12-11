"""Manipulation node: coordinates wrist snapshot, SAM 3 segmentation, and arm commands.

Queryable
  appas/manip/single_grasp   request JSON (optional {target_mode, max_speed}) -> {ok, grasped}
  appas/manip/grasp_loop     request JSON (optional {target_mode, max_speed}) -> {ok, grasped_count}
  appas/manip/home           request JSON (optional {max_speed})              -> {ok}
  appas/manip/stop           priority stop (always accepted)                  -> {ok, stopped}

Subscribes
  appas/robot/arm/state   {"stamp", "joints": {name: value}}

Publishes
  appas/cmd/arm           {"joints": {name: value}}
  appas/manip/event       {"stamp", "event": "action_start" | "action_done" | "grasp", ...}:
                          one "grasp" per attempt with "grasped", "label", "part_xy_arm" or "reason"
  appas/viz/manipulation  the annotated wrist frame of each planning step (for tools/dashboard.py)

Queries
  appas/robot/wrist/snapshot   -> JPEG + {stamp, joints, ...}
  appas/perception/segment     -> {stamp, width, height, inference_s, detections}
"""
import argparse
import json
import pathlib
import signal
import sys
import threading
import time

ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from common import bus
import zenoh


def get_wrist_snapshot(session, timeout=5.0):
    """Query appas/robot/wrist/snapshot and return (frame_bgr, meta)."""
    for reply in session.get(
        bus.key("robot/wrist/snapshot"),
        consolidation=zenoh.ConsolidationMode.NONE,
        timeout=timeout,
    ):
        if reply.ok is not None:
            return bus.decode_jpeg(reply.ok.payload, reply.ok.attachment)
        err = bus.loads(reply.err.payload) if reply.err is not None else {"error": "unknown"}
        raise RuntimeError(f"wrist/snapshot failed: {err}")
    raise TimeoutError("wrist/snapshot: no reply")


def segment_frame(session, frame_bgr, prompts=("screw", "hex nut"), confidence=0.5, timeout=10.0):
    """Query appas/perception/segment and return the parsed response dict."""
    payload, attachment = bus.encode_jpeg(frame_bgr, 90, prompts=list(prompts), confidence=confidence)
    for reply in session.get(
        bus.key("perception/segment"),
        payload=payload,
        attachment=attachment,
        consolidation=zenoh.ConsolidationMode.NONE,
        timeout=timeout,
    ):
        if reply.ok is not None:
            return bus.loads(reply.ok.payload)
    raise TimeoutError("perception/segment: no reply")


def send_arm_goal(pub_arm, joints):
    """Publish a joint goal dict to appas/cmd/arm."""
    pub_arm.put(bus.dumps({"joints": joints}))


DEFAULT_CALIB_PATH = ROOT / "manipulation_calibration" / "manipulation_calib.json"


def _load_grasp_settings(calib_path: pathlib.Path, req: dict) -> tuple[dict, dict, dict, float, str]:
    calib = json.loads(calib_path.read_text())
    bolt_p = calib.get("grasp_params", {})
    nut_p = calib.get("nut_grasp_params", {})
    max_speed = float(req.get("max_speed", calib.get("grasp_max_speed_deg_s", 15.0)))
    if not (15.0 <= max_speed <= 60.0):
        raise ValueError("max_speed must be between 15 and 60 deg/s")
    target_mode = str(req.get("target_mode", "both"))

    bolt_args = {
        "grasp_z_m": float(bolt_p.get("grasp_z_mm", -7.0)) / 1000.0,
        "hover_above_grasp_m": float(bolt_p.get("hover_above_grasp_mm", 35.0)) / 1000.0,
        "left_bias_m": float(bolt_p.get("left_bias_mm", 0.0)) / 1000.0,
        "gripper_open": float(bolt_p.get("gripper_open", 15.0)),
        "tilt_deg": float(bolt_p.get("tilt_deg", 4.0)),
    }
    nut_args = {
        "grasp_z_m": float(nut_p.get("grasp_z_mm", bolt_p.get("grasp_z_mm", -7.0))) / 1000.0,
        "hover_above_grasp_m": float(nut_p.get("hover_above_grasp_mm", bolt_p.get("hover_above_grasp_mm", 35.0))) / 1000.0,
        "left_bias_m": float(nut_p.get("left_bias_mm", bolt_p.get("left_bias_mm", 0.0))) / 1000.0,
        "gripper_open": float(nut_p.get("gripper_open", 20.0)),
        "tilt_deg": float(nut_p.get("tilt_deg", 15.0)),
    }
    return calib, bolt_args, nut_args, max_speed, target_mode


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--calib", type=pathlib.Path, default=DEFAULT_CALIB_PATH, help="path to manipulation_calib.json")
    p.add_argument("--confidence", type=float, default=0.5, help="SAM 3 confidence threshold")
    p.add_argument("--prompts", nargs="+", default=["screw", "hex nut"], help="SAM 3 text prompts")
    bus.add_zenoh_args(p)
    args = p.parse_args()

    from manipulation.grasp_control import GraspControl

    calib = json.loads(args.calib.read_text())
    session = bus.open_session(args)
    pub_event = session.declare_publisher(bus.key("manip/event"))
    viz = bus.ViewPublisher(session, "manipulation", rate=10)
    control = GraspControl(session, calib, emit=lambda msg: print(f"manipulation_node: {msg}", flush=True),
                           on_vis=viz.put)

    def event(name, **data):
        pub_event.put(bus.dumps({"stamp": time.time(), "event": name, **data}))

    control.on_result = lambda result: event("grasp", **result)

    action_lock = threading.Lock()
    active = {"name": None, "thread": None}

    def on_stop(query):
        control.stop()
        query.reply(query.key_expr, bus.dumps({"ok": True, "stopped": True}))

    def start_action(name: str, query):
        req = bus.loads(query.payload) if query.payload else {}
        with action_lock:
            if active["name"] is not None:
                query.reply(query.key_expr, bus.dumps({"ok": False, "error": f"busy ({active['name']})"}))
                return
            active["name"] = name

        def runner():
            event("action_start", action=name, request=req)
            res = {"ok": False, "error": "no result"}
            try:
                cur_calib, bolt_args, nut_args, max_speed, target_mode = _load_grasp_settings(args.calib, req)
                control.calib = cur_calib
                control.reset()
                control.set_speed(max_speed)
                control.set_step_mode(False)

                if name == "home":
                    control.go_home(bolt_args["gripper_open"])
                    res = {"ok": True}
                elif name == "single_grasp":
                    grasped = control.run(
                        bolt_args["grasp_z_m"],
                        bolt_args["hover_above_grasp_m"],
                        left_bias_m=bolt_args["left_bias_m"],
                        gripper_open=bolt_args["gripper_open"],
                        tilt_deg=bolt_args["tilt_deg"],
                        target_mode=target_mode,
                        nut_params=nut_args,
                    )
                    res = {"ok": True, "grasped": grasped}
                elif name == "grasp_loop":
                    count = control.run_loop(
                        bolt_args["grasp_z_m"],
                        bolt_args["hover_above_grasp_m"],
                        left_bias_m=bolt_args["left_bias_m"],
                        gripper_open=bolt_args["gripper_open"],
                        tilt_deg=bolt_args["tilt_deg"],
                        target_mode=target_mode,
                        nut_params=nut_args,
                    )
                    res = {"ok": True, "grasped_count": count}
                else:
                    res = {"ok": False, "error": f"unknown action {name}"}
            except Exception as e:
                res = {"ok": False, "error": str(e)}
            finally:
                event("action_done", action=name, **res)
                query.reply(query.key_expr, bus.dumps(res))
                with action_lock:
                    active["name"] = None
                    active["thread"] = None

        t = threading.Thread(target=runner, name=f"manip-{name}", daemon=True)
        with action_lock:
            active["thread"] = t
        t.start()

    handles = [
        session.declare_queryable(bus.key("manip/single_grasp"), lambda q: start_action("single_grasp", q)),
        session.declare_queryable(bus.key("manip/grasp_loop"), lambda q: start_action("grasp_loop", q)),
        session.declare_queryable(bus.key("manip/home"), lambda q: start_action("home", q)),
        session.declare_queryable(bus.key("manip/stop"), on_stop),
    ]
    print("manipulation_node: serving appas/manip/{single_grasp,grasp_loop,home,stop} (Ctrl+C to stop)", flush=True)

    def on_terminate(*_):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, on_terminate)

    try:
        while True:
            time.sleep(0.2)
    except KeyboardInterrupt:
        pass
    finally:
        control.stop()
        for h in handles:
            h.undeclare()
        control.close()
        session.close()
        print("manipulation_node: stopped", flush=True)


if __name__ == "__main__":
    main()
