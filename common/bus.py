"""Shared Zenoh helpers: session setup, key names and message encoding.

All keys are prefixed "appas/". Payload formats:
  - JSON messages: UTF-8 JSON              (dumps / loads)
  - images: JPEG bytes + JSON attachment   (encode_jpeg / decode_jpeg)
  - grids: raw uint8 cells + JSON attachment (encode_grid / decode_grid)
  - debug views: JPEG on appas/viz/<node>   (ViewPublisher; shown by tools/dashboard.py)
Every message carries "stamp": the sender's time.time() when the data was produced.

Nodes on the same network find each other automatically (multicast discovery).
If your network blocks that, start one laptop node with --listen tcp/0.0.0.0:7447
and the robot node with --connect tcp/<laptop-ip>:7447; the other nodes are found through it.
"""
import json
import os
import time

import cv2
import numpy as np
import zenoh

PREFIX = os.environ.get("APPAS_PREFIX", "appas")      # override only to test in isolation


def key(name):
    return f"{PREFIX}/{name}"


def add_zenoh_args(parser):
    group = parser.add_argument_group("network (Zenoh)")
    group.add_argument("--connect", action="append", default=[], metavar="ENDPOINT",
                       help="peer to connect to, e.g. tcp/192.168.1.20:7447 (repeatable)")
    group.add_argument("--listen", action="append", default=[], metavar="ENDPOINT",
                       help="address to accept connections on, e.g. tcp/0.0.0.0:7447 (repeatable)")


def open_session(args):
    conf = zenoh.Config()
    conf.insert_json5("mode", '"peer"')
    if args.connect:
        conf.insert_json5("connect/endpoints", json.dumps(args.connect))
    if args.listen:
        conf.insert_json5("listen/endpoints", json.dumps(args.listen))
    return zenoh.open(conf)


def _raw(data):
    """Plain bytes from Zenoh ZBytes (or bytes)."""
    return bytes(data.to_bytes()) if hasattr(data, "to_bytes") else bytes(data)


def _jsonable(obj):
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.generic):
        return obj.item()
    raise TypeError(f"not JSON serializable: {type(obj)}")


def dumps(obj):
    return json.dumps(obj, default=_jsonable).encode()


def loads(data):
    return json.loads(_raw(data))


def encode_jpeg(frame, quality=90, **meta):
    """(payload, attachment) for a BGR frame."""
    ok, jpeg = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        raise ValueError("JPEG encoding failed")
    meta.update(width=frame.shape[1], height=frame.shape[0])
    return jpeg.tobytes(), dumps(meta)


def decode_jpeg(payload, attachment):
    """(BGR frame, metadata dict) from a sample's payload and attachment."""
    frame = cv2.imdecode(np.frombuffer(_raw(payload), np.uint8), cv2.IMREAD_COLOR)
    return frame, (loads(attachment) if attachment is not None else {})


class ViewPublisher:
    """A node's debug view as JPEG on appas/viz/<name>, for tools/dashboard.py.

    Call due() before drawing (drawing costs time) and put(frame) to send; at most `rate` frames/s."""

    def __init__(self, session, name, rate=5.0, quality=75, max_width=960):
        self.pub = session.declare_publisher(key(f"viz/{name}"))
        self.period, self.quality, self.max_width = 1.0 / rate, quality, max_width
        self.last = 0.0

    def due(self):
        return time.time() - self.last >= self.period

    def put(self, frame):
        now = time.time()
        if now - self.last < self.period or frame is None:
            return
        self.last = now
        if frame.shape[1] > self.max_width:
            s = self.max_width / frame.shape[1]
            frame = cv2.resize(frame, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        payload, attachment = encode_jpeg(frame, self.quality, stamp=now)
        self.pub.put(payload, attachment=attachment)


def encode_grid(grid, **meta):
    """(payload, attachment) for a 2D uint8 grid; meta should give origin and resolution."""
    grid = np.ascontiguousarray(grid, np.uint8)
    meta.update(rows=grid.shape[0], cols=grid.shape[1])
    return grid.tobytes(), dumps(meta)


def decode_grid(payload, attachment):
    meta = loads(attachment)
    grid = np.frombuffer(_raw(payload), np.uint8).reshape(meta["rows"], meta["cols"])
    return grid, meta
