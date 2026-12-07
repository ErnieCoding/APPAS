# test_photo.py - find screws and hex nuts in ONE photo with SAM 3 and save a picture with colored masks.
# How to run:  uv run python sam3_segmentation/test_photo.py my_photo.jpg [output.jpg]

import sys
from pathlib import Path

import cv2

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sam3_segmentation import Sam3Segmenter, annotate_detections

PHOTO = sys.argv[1] if len(sys.argv) > 1 else "screws.jpg"
OUTPUT = sys.argv[2] if len(sys.argv) > 2 else "result.jpg"
PROMPTS = ["screw", "hex nut"]
CONFIDENCE = 0.5


def main() -> None:
    frame = cv2.imread(PHOTO)
    if frame is None:
        raise SystemExit(f"Could not read image: {PHOTO}")

    segmenter = Sam3Segmenter(confidence=CONFIDENCE)
    print(f"Running on: {segmenter.device} ({segmenter.model_path})")

    detections = segmenter.segment(frame, prompts=PROMPTS)
    for word in PROMPTS:
        matches = [d for d in detections if d.label == word]
        print(f"{word}: found {len(matches)}")

    canvas = annotate_detections(frame, detections)
    cv2.imwrite(OUTPUT, canvas)
    print("Saved:", OUTPUT)


if __name__ == "__main__":
    main()
