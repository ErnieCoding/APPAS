"""SAM 3 segmentation node: serves the `appas/perception/segment` Zenoh queryable.

Request (Zenoh `get` on `appas/perception/segment`):
  - payload:    JPEG bytes (via `bus.encode_jpeg`)
  - attachment: optional JSON with `prompts` (list[str]), `confidence` (float)

Reply:
  - payload:    UTF-8 JSON `{stamp, width, height, inference_s, detections: [...]}`
                Each detection includes `label`, `score`, `box`, `centroid`,
                `area`, `angle_deg`, `aspect_ratio`, `length_px`, `width_px`,
                `major_axis`, `minor_axis`.
"""
import argparse
import pathlib
import queue
import signal
import sys
import threading
import time

import cv2
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from common import bus
from sam3_segmentation import Sam3Segmenter, annotate_detections


def _mask_geometry(det):
    """Compute PCA axes, oriented box dimensions, and area for one Detection."""
    ys, xs = np.where(det.mask)
    area = int(len(xs))
    if area < 3:
        x1, y1, x2, y2 = det.box
        w, h = max(x2 - x1, 1.0), max(y2 - y1, 1.0)
        return {
            "area": area,
            "angle_deg": 0.0,
            "aspect_ratio": round(max(w, h) / min(w, h), 3),
            "length_px": round(max(w, h), 1),
            "width_px": round(min(w, h), 1),
            "major_axis": [1.0, 0.0],
            "minor_axis": [0.0, 1.0],
        }

    pts = np.column_stack([xs, ys]).astype(np.float64)
    centered = pts - pts.mean(axis=0)
    eigvals, eigvecs = np.linalg.eigh(np.cov(centered, rowvar=False))
    order = np.argsort(eigvals)[::-1]
    major = eigvecs[:, order[0]]
    minor = eigvecs[:, order[1]]

    # Point major axis toward the wider end (cap head on screws) for a consistent angle
    proj_maj = centered @ major
    proj_min = centered @ minor
    pos_w = np.std(proj_min[proj_maj > 0]) if np.any(proj_maj > 0) else 0.0
    neg_w = np.std(proj_min[proj_maj < 0]) if np.any(proj_maj < 0) else 0.0
    if neg_w > pos_w:
        major = -major

    rect = cv2.minAreaRect(pts.astype(np.int32))
    _, (rw, rh), _ = rect
    length = max(rw, rh)
    width = max(min(rw, rh), 1e-6)

    return {
        "area": area,
        "angle_deg": round(float(np.degrees(np.arctan2(major[1], major[0]))), 2),
        "aspect_ratio": round(float(length / width), 3),
        "length_px": round(float(length), 1),
        "width_px": round(float(width), 1),
        "major_axis": [round(float(major[0]), 4), round(float(major[1]), 4)],
        "minor_axis": [round(float(minor[0]), 4), round(float(minor[1]), 4)],
    }


def _format_detection(det):
    geom = _mask_geometry(det)
    raw_cnts, _ = cv2.findContours(det.mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contours = [
        cv2.approxPolyDP(c, 1.5, True).reshape(-1, 2).tolist()
        for c in raw_cnts
        if cv2.contourArea(c) >= 9
    ]
    return {
        "label": det.label,
        "score": round(det.score, 4),
        "box": [round(v, 1) for v in det.box],
        "centroid": [round(det.centroid[0], 1), round(det.centroid[1], 1)],
        "contours": contours,
        **geom,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default="sam3", help="SAM model alias ('sam3', 'sam3.1') or path/HF ID")
    p.add_argument("--device", default="auto", choices=["auto", "cuda", "mps", "cpu"])
    p.add_argument("--confidence", type=float, default=0.5, help="default detection threshold")
    p.add_argument("--prompts", nargs="+", default=["screw", "hex nut"], help="default text prompts")
    p.add_argument("--view", action="store_true", help="show the latest segmented frame")
    p.add_argument("--viz", action="store_true", help="publish the latest segmented frame for the browser dashboard")
    bus.add_zenoh_args(p)
    args = p.parse_args()

    segmenter = Sam3Segmenter(model_path=args.model, device=args.device, confidence=args.confidence)
    print(f"segmentation: loaded {segmenter.model_path} on {segmenter.device}", flush=True)
    # Warm up CUDA/cuDNN kernels before accepting Zenoh queries (~14s once vs ~0.3s per query)
    segmenter.segment(np.zeros((480, 640, 3), dtype=np.uint8), prompts=args.prompts)
    print("segmentation: warmup complete", flush=True)

    lock = threading.Lock()
    latest = {"vis": None}
    viz = []                     # dashboard ViewPublisher, once the session is open
    req_queue: queue.Queue = queue.Queue()

    def process_query(query):
        try:
            frame, meta = bus.decode_jpeg(query.payload, query.attachment)
            if frame is None:
                raise ValueError("Failed to decode JPEG payload")
            prompts = meta.get("prompts", args.prompts)
            confidence = float(meta.get("confidence", args.confidence))

            t0 = time.time()
            dets = segmenter.segment(frame, prompts=prompts, confidence=confidence)
            dt = time.time() - t0

            resp = {
                "stamp": time.time(),
                "width": frame.shape[1],
                "height": frame.shape[0],
                "inference_s": round(dt, 3),
                "detections": [_format_detection(d) for d in dets],
            }
            if args.view or viz:
                vis = annotate_detections(frame, dets)
                if viz:
                    viz[0].put(vis)
                with lock:
                    latest["vis"] = vis
            query.reply(query.key_expr, bus.dumps(resp))
        except Exception as e:
            query.reply_err(bus.dumps({"error": str(e)}))

    def worker():
        while True:
            query = req_queue.get()
            try:
                if query is None:
                    return
                process_query(query)
            finally:
                query = None
                req_queue.task_done()

    def on_segment(query):
        req_queue.put(query)

    worker_thread = threading.Thread(target=worker, daemon=True)
    worker_thread.start()

    session = bus.open_session(args)
    if args.viz:
        viz.append(bus.ViewPublisher(session, "segmentation", rate=10))
    q = session.declare_queryable(bus.key("perception/segment"), on_segment)
    print(f"segmentation: serving {bus.key('perception/segment')} (Ctrl+C to stop)", flush=True)

    def on_terminate(*_):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, on_terminate)

    try:
        while True:
            if args.view:
                with lock:
                    vis, latest["vis"] = latest["vis"], None
                if vis is not None:
                    cv2.imshow("segmentation", vis)
                if (cv2.waitKey(30) & 0xFF) == ord("q"):
                    break
            else:
                time.sleep(0.2)
    except KeyboardInterrupt:
        pass
    finally:
        q.undeclare()
        req_queue.put(None)
        worker_thread.join(timeout=2.0)
        session.close()
        if args.view:
            cv2.destroyAllWindows()
        print("segmentation: stopped", flush=True)


if __name__ == "__main__":
    main()
