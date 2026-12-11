"""Browser dashboard: every view of a run on one page, plus status, events and controls.

    python tools/dashboard.py [--port 8080]        then open http://localhost:8080

Shows the debug views the nodes publish with --viz (appas/viz/<node>: parts_mapper,
tag_tracker, navigation, manipulation / segmentation), the wrist camera when the arm is idle,
task_node's status and events, grasp results, the robot's battery and arm-fault state, and
whether recorder.py is running. Start / Stop / Dock / Reset skipped send appas/task/cmd.
launch.py --view starts it together with the nodes.
"""
import argparse
import collections
import datetime
import json
import pathlib
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from common import bus  # noqa: E402

WRIST_IDLE_S = 4.0            # show the live wrist camera when manipulation has been quiet this long
WRIST_PERIOD_S = 0.5
COMMANDS = {"start", "stop", "dock", "reset_skipped"}


class Hub:
    """Latest frames and messages, shared between the Zenoh callbacks and the HTTP threads."""

    def __init__(self):
        self.cond = threading.Condition()
        self.frames = {}                       # name -> (jpeg bytes, seq, time)
        self.seq = 0
        self.lock = threading.Lock()
        self.msgs = {}
        self.events = collections.deque(maxlen=80)

    def frame(self, name, jpeg):
        with self.cond:
            self.seq += 1
            self.frames[name] = (jpeg, self.seq, time.time())
            self.cond.notify_all()

    def log(self, stamp, text, kind="info"):
        t = datetime.datetime.fromtimestamp(stamp).strftime("%H:%M:%S")
        with self.lock:
            self.events.appendleft({"t": t, "text": text, "kind": kind})


def describe_task_event(m):
    e = m.get("event")
    if e == "cycle_start":
        return f"Cycle {m['cycle']} started: {m.get('n_parts', 0)} part(s) on the floor" + \
            (" (from the dock)" if m.get("at_dock") else ""), "cycle"
    if e == "cycle_end":
        return (f"Cycle {m['cycle']} done in {m['duration_s']:.0f} s: picked {m['picked']}, "
                f"{m['n_parts_added']} added mid-run, {len(m['skipped'])} skipped, {m['distance_m']:.1f} m driven"), "cycle"
    if e == "target":
        return f"Next target: part {m['part_id']} at ({m['x']:.2f}, {m['y']:.2f})", "info"
    if e == "nav_done":
        return f"Drive to part {m['part_id']}: {m['result']} in {m['duration_s']:.0f} s" + \
            (f" ({m['reason']})" if m.get("reason") else ""), "good" if m["result"] == "arrived" else "bad"
    if e == "grasp_done":
        return f"Grasp loop at part {m['part_id']}: {m['grasped_count']} picked in {m['duration_s']:.0f} s" + \
            (f" ({m['error']})" if m.get("error") else ""), "good" if m["grasped_count"] else "bad"
    if e == "part_skipped":
        return f"Skipping part {m['part_id']} after {m['attempts']} failed visit(s): {m['reason']}", "bad"
    if e == "parts_added":
        return f"New part(s) on the floor: {m['part_ids']}", "info"
    if e == "dock_done":
        return f"Dock: {m['result']}" + (f" ({m['reason']})" if m.get("reason") else ""), "info"
    if e == "part_picked":
        return f"Picked part {m['part_id']}" + (f" (+{m['count'] - 1} more nearby)" if m.get("count", 1) > 1 else ""), "good"
    if e == "skipped_reset":
        return "Skipped parts will be tried again", "info"
    if e == "docked_on_request":
        return "Docked (requested); press Start to clean again", "info"
    if e == "cycle_aborted":
        return f"Cycle {m['cycle']} aborted: {m['reason']}", "bad"
    if e == "arm_fault":
        return f"ARM FAULT: {m.get('fault')}", "bad"
    return f"{e}", "info"


def make_handler(hub, session, page):
    pub_cmd = session.declare_publisher(bus.key("task/cmd"))

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def send(self, code, body, ctype):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path in ("/", "/index.html"):
                self.send(200, page, "text/html; charset=utf-8")
            elif self.path == "/api/state":
                now = time.time()
                with hub.lock:
                    msgs = {k: v for k, v in hub.msgs.items()}
                    events = list(hub.events)
                with hub.cond:
                    ages = {name: round(now - t, 1) for name, (_, _, t) in hub.frames.items()}
                nav = dict(msgs.get("nav/status") or {})
                nav.pop("path", None)
                rec = msgs.get("recorder/status")
                state = {"now": now, "task": msgs.get("task/status"), "nav": nav, "robot": msgs.get("robot/status"),
                         "parts": len((msgs.get("map/parts") or {}).get("parts", [])), "events": events,
                         "streams": ages, "recorder": rec if rec and now - rec.get("stamp", 0) < 15 else None}
                self.send(200, json.dumps(state).encode(), "application/json")
            elif self.path.startswith("/stream/"):
                self.stream(self.path.split("/")[-1].split("?")[0])
            else:
                self.send(404, b"not found", "text/plain")

        def do_POST(self):
            if self.path != "/api/cmd":
                return self.send(404, b"not found", "text/plain")
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
            if body.get("cmd") not in COMMANDS:
                return self.send(400, b"unknown command", "text/plain")
            pub_cmd.put(bus.dumps({"stamp": time.time(), "cmd": body["cmd"]}))
            hub.log(time.time(), f"Command sent: {body['cmd']}", "cmd")
            self.send(200, b"{}", "application/json")

        def stream(self, name):
            """MJPEG: push each new frame of this view as it arrives."""
            self.send_response(200)
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            last = None
            try:
                while True:
                    with hub.cond:
                        hub.cond.wait_for(lambda: name in hub.frames and hub.frames[name][1] != last, timeout=10)
                        item = hub.frames.get(name)
                    if item is None or item[1] == last:
                        continue
                    jpeg, last, _ = item
                    self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                                     + str(len(jpeg)).encode() + b"\r\n\r\n" + jpeg + b"\r\n")
                    self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError):
                pass

    return Handler


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--port", type=int, default=8080)
    p.add_argument("--host", default="127.0.0.1", help="0.0.0.0 to allow other devices on the network")
    bus.add_zenoh_args(p)
    args = p.parse_args()

    hub = Hub()
    session = bus.open_session(args)

    def on_viz(sample):
        name = str(sample.key_expr).split("/")[-1]
        jpeg = bytes(sample.payload.to_bytes())
        hub.frame(name, jpeg)
        # wrist panel: the grasp planner's annotated frame; raw segmentation only when it is quiet
        manip = hub.frames.get("manipulation")
        if name == "manipulation" or (name == "segmentation" and (manip is None or time.time() - manip[2] > 3.0)):
            hub.frame("wrist", jpeg)

    def on_msg(sample):
        key = str(sample.key_expr).removeprefix(bus.PREFIX + "/")
        m = bus.loads(sample.payload)
        with hub.lock:
            hub.msgs[key] = m
        if key == "task/event":
            text, kind = describe_task_event(m)
            hub.log(m.get("stamp", time.time()), text, kind)
        elif key == "manip/event" and m.get("event") == "grasp":
            if m.get("grasped"):
                hub.log(m["stamp"], f"Grasp OK: {m.get('label', 'part')} (gripper {m.get('gripper', 0):.1f})", "good")
            else:
                hub.log(m["stamp"], "Grasp missed" + (f": {m['reason']}" if m.get("reason") else ""), "bad")

    subs = [session.declare_subscriber(bus.key("viz/*"), on_viz)]
    for k in ("task/status", "task/event", "nav/status", "robot/status", "map/parts", "manip/event", "recorder/status"):
        subs.append(session.declare_subscriber(bus.key(k), on_msg))

    def wrist_poller():
        """Live wrist camera while manipulation is idle (its own frames take over during grasps)."""
        while True:
            time.sleep(WRIST_PERIOD_S)
            with hub.cond:
                manip = max((hub.frames[n][2] for n in ("manipulation", "segmentation") if n in hub.frames), default=0)
            if time.time() - manip < WRIST_IDLE_S:
                continue
            try:
                for reply in session.get(bus.key("robot/wrist/snapshot"), timeout=2.0):
                    if reply.ok is not None:
                        hub.frame("wrist", bytes(reply.ok.payload.to_bytes()))
                    break
            except Exception:
                pass

    threading.Thread(target=wrist_poller, daemon=True).start()
    page = (pathlib.Path(__file__).with_name("dashboard.html")).read_bytes()
    server = ThreadingHTTPServer((args.host, args.port), make_handler(hub, session, page))
    server.daemon_threads = True
    print(f"dashboard: http://{'localhost' if args.host in ('127.0.0.1', '0.0.0.0') else args.host}:{args.port}",
          flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        for s in subs:
            s.undeclare()
        session.close()


if __name__ == "__main__":
    main()
