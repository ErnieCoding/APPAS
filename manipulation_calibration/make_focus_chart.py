from pathlib import Path

import cv2
import numpy as np
from PIL import Image

OUT_DIR = Path(__file__).resolve().parent

# 2550x1800 @ 300 DPI (8.5" x 6.0" landscape, fits cleanly on US Letter or A4)
W, H = 2550, 1800
canvas = np.full((H, W), 255, dtype=np.uint8)

# 1. Center Siemens Star (36 wedges = 72 half-sectors)
cx, cy = W // 2, H // 2
R = 620
yy, xx = np.ogrid[:H, :W]
dx = xx - cx
dy = yy - cy
r2 = dx * dx + dy * dy
theta = np.arctan2(dy, dx)
n_spokes = 36
sector = np.floor((theta + np.pi) / (2 * np.pi) * (2 * n_spokes)).astype(np.int32)
in_star = (r2 <= R * R) & (r2 >= 8 * 8)
star_black = in_star & ((sector % 2) == 0)
canvas[star_black] = 0
cv2.circle(canvas, (cx, cy), R, 0, 4)

# 2. Top-left: ArUco DICT_4X4_50 ID 42 (~35 mm at 300 DPI: 413 px)
#    Bottom-right: ArUco DICT_4X4_50 ID 43 (distinct ID for unambiguous hand-eye)
aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
tag_px = 413
marker_42 = cv2.aruco.generateImageMarker(aruco_dict, 42, tag_px)
marker_43 = cv2.aruco.generateImageMarker(aruco_dict, 43, tag_px)
canvas[110 : 110 + tag_px, 110 : 110 + tag_px] = marker_42
canvas[H - 110 - tag_px : H - 110, W - 110 - tag_px : W - 110] = marker_43
cv2.putText(canvas, "DICT_4X4_50 ID 42 (35mm)", (110, 110 + tag_px + 45), cv2.FONT_HERSHEY_SIMPLEX, 0.9, 0, 2)
cv2.putText(canvas, "DICT_4X4_50 ID 43 (35mm)", (W - 110 - tag_px, H - 110 - tag_px - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.9, 0, 2)

# 3. Top-right: Fine horizontal & vertical line-pair bars (astigmatism / blur check)
x0, y0 = W - 530, 110
for idx, pitch in enumerate([4, 8, 14, 24]):
    by = y0 + idx * 105
    for row in range(0, 80, pitch):
        canvas[by + row : min(by + row + pitch // 2, by + 80), x0 : x0 + 200] = 0
    for col in range(0, 200, pitch):
        canvas[by : by + 80, x0 + 220 + col : min(x0 + 220 + col + pitch // 2, x0 + 420)] = 0
cv2.putText(canvas, "LINE PAIRS (H / V)", (x0, y0 + 455), cv2.FONT_HERSHEY_SIMPLEX, 0.9, 0, 2)

# 4. Bottom-left: Fine checkerboard patch
cb_x, cb_y = 110, H - 530
sq = 35
for r in range(12):
    for c in range(12):
        if (r + c) % 2 == 0:
            canvas[cb_y + r * sq : cb_y + (r + 1) * sq, cb_x + c * sq : cb_x + (c + 1) * sq] = 0
cv2.putText(canvas, "CHECKERBOARD (35px)", (cb_x, cb_y - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.9, 0, 2)

# 5. Title & fine text scale at top/bottom center
cv2.putText(canvas, "APPAS LENS FOCUS CALIBRATION CHART", (cx - 430, 95), cv2.FONT_HERSHEY_SIMPLEX, 1.25, 0, 3)
cv2.putText(canvas, "Focus until center spokes & finest bars are sharp (not gray)", (cx - 470, H - 70), cv2.FONT_HERSHEY_SIMPLEX, 0.9, 0, 2)

pdf_path = OUT_DIR / "pdfs" / "focus_chart.pdf"
pdf_path.parent.mkdir(parents=True, exist_ok=True)
Image.fromarray(canvas).convert("RGB").save(pdf_path, resolution=300.0)
print(f"Saved {pdf_path}")
