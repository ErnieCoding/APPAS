"""Minimal Zenoh GUI tester for `manipulation_node.py` (`single_grasp`, `grasp_loop`, `home`, `stop`)."""
import argparse
import json
import pathlib
import queue
import sys
import threading
import time
import tkinter as tk
from tkinter import ttk

import zenoh

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from common import bus


class ManipTesterWindow:
    def __init__(self, root, session):
        self.root = root
        self.session = session
        self.events = queue.Queue()
        root.title("SO-101 · Manipulation API Tester")

        box = ttk.Frame(root, padding=12)
        box.pack(fill="both", expand=True)
        ttk.Label(box, text="Manipulation API Tester", font=("TkDefaultFont", 14, "bold")).pack(anchor="w")
        ttk.Label(box, text="Sends Zenoh queries to appas/manip/{single_grasp, grasp_loop, home, stop} (target_mode='both').").pack(
            anchor="w", pady=(2, 8)
        )

        row = ttk.Frame(box)
        row.pack(fill="x", pady=(0, 8))
        ttk.Button(
            row, text="Single grasp", command=lambda: self.send("manip/single_grasp", {"target_mode": "both"}, 120.0), takefocus=False
        ).pack(side="left")
        ttk.Button(
            row, text="Grasp loop", command=lambda: self.send("manip/grasp_loop", {"target_mode": "both"}, 600.0), takefocus=False
        ).pack(side="left", padx=6)
        ttk.Button(
            row, text="Home", command=lambda: self.send("manip/home", {}, 60.0), takefocus=False
        ).pack(side="left")
        tk.Button(
            row, text="STOP  [Esc]", bg="#aa2636", fg="white", command=lambda: self.send("manip/stop", {}, 5.0), takefocus=0
        ).pack(side="right")

        self.log = tk.Text(box, height=16, width=76, wrap="word", state="disabled")
        self.log.pack(fill="both", expand=True)
        self.line("Ready. Click any button to send a Zenoh request.")

        root.bind("<Escape>", lambda _: self.send("manip/stop", {}, 5.0))
        root.after(50, self._drain)

    def line(self, text: str) -> None:
        self.log.configure(state="normal")
        self.log.insert("end", f"[{time.strftime('%H:%M:%S')}] {text}\n")
        self.log.see("end")
        self.log.configure(state="disabled")

    def send(self, endpoint: str, payload: dict, timeout: float) -> None:
        key = bus.key(endpoint)
        self.events.put(f"-> GET {key} {json.dumps(payload)}")

        def worker():
            try:
                got_reply = False
                for reply in self.session.get(
                    key,
                    payload=bus.dumps(payload),
                    consolidation=zenoh.ConsolidationMode.NONE,
                    timeout=timeout,
                ):
                    got_reply = True
                    if reply.ok is not None:
                        self.events.put(f"<- {key} OK: {json.dumps(bus.loads(reply.ok.payload))}")
                    else:
                        err = bus.loads(reply.err.payload) if reply.err is not None else {"error": "unknown"}
                        self.events.put(f"<- {key} ERR: {json.dumps(err)}")
                    break
                if not got_reply:
                    self.events.put(f"<- {key} TIMEOUT ({timeout:g}s, no reply)")
            except Exception as exc:
                self.events.put(f"<- {key} EXCEPTION: {exc}")

        threading.Thread(target=worker, daemon=True).start()

    def _drain(self) -> None:
        while True:
            try:
                self.line(self.events.get_nowait())
            except queue.Empty:
                break
        self.root.after(50, self._drain)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    bus.add_zenoh_args(p)
    args = p.parse_args()

    root = tk.Tk()
    with bus.open_session(args) as session:
        ManipTesterWindow(root, session)
        root.mainloop()


if __name__ == "__main__":
    main()
