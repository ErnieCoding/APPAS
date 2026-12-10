"""Generate a printable 6x4 DICT_4X4_50 ArUco GridBoard PDF for hand-eye calibration.

Specs (at 300 DPI on US Letter landscape, print at 100% / Actual Size):
  - Dictionary: DICT_4X4_50
  - Grid: 6 columns x 4 rows (IDs 16..39, avoids 0-3 floor, 10 robot, 42-43 focus)
  - Tag side: 32.0 mm (0.032 m)
  - Gap:       8.0 mm (0.008 m)
  - Board:    232 x 152 mm
"""
import pathlib

import cv2
import numpy as np
from PIL import Image

OUT_DIR = pathlib.Path(__file__).resolve().parent
DPI = 300.0
MM_TO_PX = DPI / 25.4

COLS = 6
ROWS = 4
START_ID = 16
TAG_MM = 32.0
GAP_MM = 8.0


def build_gridboard(tag_size_m: float = TAG_MM / 1000.0, gap_m: float = GAP_MM / 1000.0):
    aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    ids = np.arange(START_ID, START_ID + COLS * ROWS, dtype=np.int32)
    return cv2.aruco.GridBoard((COLS, ROWS), tag_size_m, gap_m, aruco_dict, ids), aruco_dict


def main() -> None:
    board, _ = build_gridboard()
    board_w_px = int(round((COLS * TAG_MM + (COLS - 1) * GAP_MM) * MM_TO_PX))
    board_h_px = int(round((ROWS * TAG_MM + (ROWS - 1) * GAP_MM) * MM_TO_PX))
    board_img = board.generateImage((board_w_px, board_h_px), marginSize=0, borderBits=1)

    # US Letter landscape at 300 DPI: 11.0" x 8.5" = 3300 x 2550 px
    W, H = 3300, 2550
    canvas = np.full((H, W), 255, dtype=np.uint8)
    x0 = (W - board_w_px) // 2
    y0 = (H - board_h_px) // 2
    canvas[y0 : y0 + board_h_px, x0 : x0 + board_w_px] = board_img

    cv2.putText(
        canvas,
        "APPAS HAND-EYE CALIBRATION BOARD (6x4 DICT_4X4_50, IDs 16-39)",
        (x0, y0 - 80),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.25,
        0,
        3,
    )
    cv2.putText(
        canvas,
        f"PRINT AT 100% SCALE (DO NOT FIT TO PAGE)  |  Tag = {TAG_MM:.0f} mm, Gap = {GAP_MM:.0f} mm",
        (x0 + 40, y0 + board_h_px + 100),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.0,
        0,
        2,
    )

    pdf_path = OUT_DIR / "pdfs" / "handeye_board.pdf"
    pdf_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(canvas).convert("RGB").save(pdf_path, resolution=DPI)
    print(f"Saved {pdf_path} (board {board_w_px}x{board_h_px} px = {COLS*TAG_MM+(COLS-1)*GAP_MM:.0f}x{ROWS*TAG_MM+(ROWS-1)*GAP_MM:.0f} mm)")


if __name__ == "__main__":
    main()
