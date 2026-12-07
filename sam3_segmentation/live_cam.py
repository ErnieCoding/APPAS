# live_cam.py - USB webcam + SAM 3.
# Keys:  SPACE = segment now | a = auto on/off | q = quit

import sys
import time
from pathlib import Path

import cv2

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sam3_segmentation import DEFAULT_COLORS, Sam3Segmenter, annotate_detections

CAMERA_INDEX = 0
PROMPTS = ["screw", "hex nut"]
CONFIDENCE = 0.5
MAX_WIDTH = 640


def get_fresh_frame(cap: cv2.VideoCapture):
    for _ in range(5):
        cap.grab()
    ok, frame = cap.read()
    if not ok:
        return None
    h, w = frame.shape[:2]
    if w > MAX_WIDTH:
        frame = cv2.resize(frame, (MAX_WIDTH, int(h * MAX_WIDTH / w)))
    return frame


def main() -> None:
    segmenter = Sam3Segmenter(confidence=CONFIDENCE)
    print(f"Running on: {segmenter.device} ({segmenter.model_path})")

    cap = cv2.VideoCapture(CAMERA_INDEX)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    if not cap.isOpened():
        raise SystemExit("Cannot open camera. Run check_camera.py, then change CAMERA_INDEX.")

    auto_mode = False
    result_img = None
    print("Keys: SPACE = segment now | a = auto on/off | q = quit (click the camera window first)")

    try:
        while True:
            ok, live = cap.read()
            if not ok:
                print("Camera read failed.")
                break
            shown = live.copy()
            cv2.putText(
                shown,
                f"SPACE=segment  a=auto({'ON' if auto_mode else 'off'})  q=quit",
                (10, 25),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 255),
                2,
            )
            cv2.imshow("Live camera", shown)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("a"):
                auto_mode = not auto_mode
            if key == ord(" ") or auto_mode:
                frame = get_fresh_frame(cap)
                if frame is None:
                    continue
                start = time.time()
                detections = segmenter.segment(frame, prompts=PROMPTS)
                out = annotate_detections(frame, detections)
                counts = {w: sum(1 for d in detections if d.label == w) for w in PROMPTS}
                for i, word in enumerate(PROMPTS):
                    cv2.putText(
                        out,
                        f"{word}: {counts[word]}",
                        (10, 30 + 30 * i),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.9,
                        DEFAULT_COLORS[word],
                        2,
                    )
                result_img = out
                print(f"{counts} in {time.time() - start:.2f} s")
            if result_img is not None:
                cv2.imshow("SAM 3 result", result_img)
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
