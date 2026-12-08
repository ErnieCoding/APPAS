"""Manipulation node skeleton: coordinates wrist snapshot, SAM 3 segmentation, and arm commands.

Queryable
  appas/manip/pick    request JSON (optional hints) -> reply JSON {ok, label, ...}
  appas/manip/drop    request JSON {bin | label}     -> reply JSON {ok, bin}

Subscribes
  appas/robot/arm/state   {"stamp", "joints": {name: value}}

Publishes
  appas/cmd/arm           {"joints": {name: value}}

Queries
  appas/robot/wrist/snapshot   -> JPEG + {stamp, joints, ...}
  appas/perception/segment     -> {stamp, width, height, inference_s, detections}
"""
import argparse
import pathlib
import queue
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


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--confidence", type=float, default=0.5, help="SAM 3 confidence threshold")
    p.add_argument("--prompts", nargs="+", default=["screw", "hex nut"], help="SAM 3 text prompts")
    bus.add_zenoh_args(p)
    args = p.parse_args()

    lock = threading.Lock()
    latest = {"arm_state": None}
    req_queue: queue.Queue = queue.Queue()

    def on_arm_state(sample):
        msg = bus.loads(sample.payload)
        with lock:
            latest["arm_state"] = msg

    session = bus.open_session(args)
    pub_arm = session.declare_publisher(bus.key("cmd/arm"))

    def handle_pick(query, _req):
        # TODO: snapshot -> segment -> filter target -> FK + hand-eye -> IK -> grasp
        frame, snap_meta = get_wrist_snapshot(session)
        seg = segment_frame(session, frame, prompts=args.prompts, confidence=args.confidence)
        return {
            "ok": False,
            "status": "skeleton_not_implemented",
            "detections": len(seg.get("detections", [])),
            "snapshot_joints": snap_meta.get("joints"),
        }

    def handle_drop(query, req):
        # TODO: map class/bin -> bin joint pose -> open gripper -> return to scan pose
        target_bin = req.get("bin") or req.get("label") or "left"
        return {
            "ok": False,
            "status": "skeleton_not_implemented",
            "bin": target_bin,
        }

    def worker():
        while True:
            item = req_queue.get()
            try:
                if item is None:
                    return
                kind, query = item
                try:
                    req = bus.loads(query.payload) if query.payload else {}
                    res = handle_pick(query, req) if kind == "pick" else handle_drop(query, req)
                    query.reply(query.key_expr, bus.dumps(res))
                except Exception as e:
                    query.reply_err(bus.dumps({"error": str(e)}))
            finally:
                req_queue.task_done()

    worker_thread = threading.Thread(target=worker, daemon=True)
    worker_thread.start()

    handles = [
        session.declare_subscriber(bus.key("robot/arm/state"), on_arm_state),
        session.declare_queryable(bus.key("manip/pick"), lambda q: req_queue.put(("pick", q))),
        session.declare_queryable(bus.key("manip/drop"), lambda q: req_queue.put(("drop", q))),
    ]
    print("manipulation_node: serving appas/manip/{pick,drop} (Ctrl+C to stop)", flush=True)

    def on_terminate(*_):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, on_terminate)

    try:
        while True:
            time.sleep(0.2)
    except KeyboardInterrupt:
        pass
    finally:
        for h in handles:
            h.undeclare()
        req_queue.put(None)
        worker_thread.join(timeout=2.0)
        session.close()
        print("manipulation_node: stopped", flush=True)


if __name__ == "__main__":
    main()
