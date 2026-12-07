"""Capture labelled overhead frames for developing the parts mapper.

    python capture_overhead.py

Viewer controls:
    1-6           choose the label for the next frames (shown at the top)
    left click    save the current frame under that label
    right click   delete the last saved frame
    N             type a note in the terminal; it is attached to every frame
                  saved after it (e.g. "6 screws + 6 nuts, lights dimmed")
    Q / Esc       quit

Frames go to data/overhead/<label>/ (ignored by git). Every save is logged in
data/overhead/captures.jsonl with its label, time, note and the tags in view.
The overlay shows which floor tags (0-3) and robot tag (10) are detected.
"""
import argparse
import datetime
import json
import pathlib
import sys

import cv2

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "calibration"))
from calibrate_camera import CAMERAS, find_device, open_camera  # noqa: E402

LABELS = {"1": "empty", "2": "board", "3": "parts", "4": "robot", "5": "person", "6": "other"}
OUT = ROOT / "data" / "overhead"
LOG = OUT / "captures.jsonl"
WINDOW = "overhead capture"

TARGETS = json.loads((ROOT / "calibration" / "targets" / "targets.json").read_text())
FLOOR_IDS = TARGETS["floor_tags"]["ids"]
ROBOT_ID = TARGETS["robot_tag"]["id"]
DETECTOR = cv2.aruco.ArucoDetector(
    cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, TARGETS["aruco_dictionary"])),
    cv2.aruco.DetectorParameters())
CLAHE = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))


def detect_tags(gray):
    """{tag id: (4, 2) corners}; CLAHE first, or the right-side floor tags are missed."""
    corners, ids, _ = DETECTOR.detectMarkers(CLAHE.apply(gray))
    return {} if ids is None else {int(i): c.reshape(4, 2) for c, i in zip(corners, ids.ravel())}


def draw(frame, tags, label, counts, note, message, scale):
    view = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    w = view.shape[1]
    for i, c in tags.items():
        color = (0, 200, 255) if i == ROBOT_ID else (0, 220, 0)
        cv2.polylines(view, [(c * scale).astype(int)], True, color, 2)
        cv2.putText(view, str(i), tuple((c.mean(axis=0) * scale).astype(int) + (-6, 5)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2, cv2.LINE_AA)

    floor = "  ".join(str(i) if i in tags else f"[{i} MISSING]" for i in FLOOR_IDS)
    robot = "visible" if ROBOT_ID in tags else "not visible"
    labels = "  ".join(f"{k}:{v}({counts.get(v, 0)})" for k, v in LABELS.items())
    lines = [(f"label: {label.upper()}   |   floor tags: {floor}   |   robot tag: {robot}",
              (255, 255, 255) if all(i in tags for i in FLOOR_IDS) else (80, 80, 255)),
             (labels, (210, 210, 210)),
             (f"note: {note or '(none)'}   |   L-click save  R-click undo  N note  Q quit",
              (210, 210, 210)),
             (message, (120, 255, 120))]
    # Text goes in a panel above the image so it never hides the tags at the edges
    panel = cv2.copyMakeBorder(view, 98, 0, 0, 0, cv2.BORDER_CONSTANT, value=(0, 0, 0))
    for k, (text, color) in enumerate(lines):
        cv2.putText(panel, text, (8, 20 + 23 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1,
                    cv2.LINE_AA)
    return panel


def read_log():
    if not LOG.exists():
        return []
    return [json.loads(line) for line in LOG.read_text().splitlines() if line.strip()]


def write_log(entries):
    LOG.write_text("".join(json.dumps(e) + "\n" for e in entries))


def next_index(label):
    files = list((OUT / label).glob(f"{label}_*.png"))
    return 1 + max([int(f.stem.split("_")[-1]) for f in files] or [0])


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--device", help="camera device (default: find the overhead camera by name)")
    args = p.parse_args()

    try:
        cv2.namedWindow(WINDOW, cv2.WINDOW_AUTOSIZE)
    except cv2.error:
        raise SystemExit("This OpenCV has no GUI support. Install it with: pip install opencv-python")
    clicks = []
    cv2.setMouseCallback(WINDOW, lambda event, *_: clicks.append(event)
                         if event in (cv2.EVENT_LBUTTONDOWN, cv2.EVENT_RBUTTONDOWN) else None)

    size = CAMERAS["overhead"]["size"]
    device = args.device or find_device(CAMERAS["overhead"]["match"])
    cap = open_camera(device, size)
    OUT.mkdir(parents=True, exist_ok=True)
    log = read_log()
    counts = {}
    for e in log:
        counts[e["label"]] = counts.get(e["label"], 0) + 1

    label, note, message, message_until = "empty", "", "", 0.0
    session = []                      # entries saved in this run, for undo
    scale = min(1280 / size[0], 800 / size[1])
    print(f"overhead: {device}; saving to {OUT}")
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                continue
            tags = detect_tags(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))

            while clicks:
                event = clicks.pop(0)
                if event == cv2.EVENT_LBUTTONDOWN:
                    path = OUT / label / f"{label}_{next_index(label):03d}.png"
                    path.parent.mkdir(exist_ok=True)
                    cv2.imwrite(str(path), frame)
                    entry = {"file": str(path.relative_to(OUT)), "label": label,
                             "time": datetime.datetime.now().isoformat(timespec="seconds"),
                             "note": note, "floor_tags": sorted(i for i in tags if i in FLOOR_IDS),
                             "robot_tag": ROBOT_ID in tags}
                    log.append(entry)
                    session.append(entry)
                    write_log(log)
                    counts[label] = counts.get(label, 0) + 1
                    message = f"saved {entry['file']}"
                elif session:
                    entry = session.pop()
                    (OUT / entry["file"]).unlink(missing_ok=True)
                    log = [e for e in log if e["file"] != entry["file"]]
                    write_log(log)
                    counts[entry["label"]] -= 1
                    message = f"deleted {entry['file']}"
                else:
                    message = "nothing to undo in this session"
                print(message)
                message_until = datetime.datetime.now().timestamp() + 2

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27) or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                break
            if chr(key) in LABELS:
                label = LABELS[chr(key)]
            if key == ord("n"):
                note = input(f"note for the next frames (current: '{note}', empty to clear): ").strip()

            shown = message if datetime.datetime.now().timestamp() < message_until else ""
            cv2.imshow(WINDOW, draw(frame, tags, label, counts, note, shown, scale))
    finally:
        cap.release()
        cv2.destroyAllWindows()
    print(f"{len(session)} frames saved this session; log: {LOG}")


if __name__ == "__main__":
    main()
