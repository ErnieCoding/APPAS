"""Generate printable calibration targets (US Letter, exact physical size).

Outputs (next to this file):
  robot_tag.pdf     ArUco tag for the top of the Beelink (+ one spare)
  floor_tags.pdf    four ArUco tags for the floor corners (world frame)
  checkerboard.pdf  9x6 inner-corner checkerboard for intrinsic calibration
  all_targets.pdf   the three above in one file
  targets.json      the numbers the localization code needs

Requires OpenCV >= 4.7 (cv2.aruco.generateImageMarker), google-chrome and
pdfunite. Print every page at 100% / "Actual size" and check the 100 mm bar.

Run:  python make_targets.py
"""
import json
import pathlib
import subprocess

import cv2

OUT = pathlib.Path(__file__).resolve().parent
DICT_NAME = "DICT_4X4_50"
DICTIONARY = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, DICT_NAME))

ROBOT_ID = 10
ROBOT_MARKER_MM = 75.0     # black square; one cell = 12.5 mm
ROBOT_CUT_MM = 100.0       # white square incl. one-cell quiet zone; fits the 102 mm Beelink side

FLOOR_IDS = [0, 1, 2, 3]
FLOOR_MARKER_MM = 120.0    # black square; one cell = 20 mm
FLOOR_CUT_MM = 160.0
FLOOR_NAMES = {
    0: "dock corner (world origin)",
    1: "+x corner (along the long edge from tag 0)",
    2: "far corner (diagonal from tag 0)",
    3: "+y corner (along the short edge from tag 0)",
}

CB_INNER = (9, 6)          # inner corners (cols, rows) -> 10 x 7 squares
CB_SQUARE_MM = 25.0

PAGE_W, PAGE_H = 215.9, 279.4   # US Letter portrait, mm
FONT = "Arial, 'Liberation Sans', Helvetica, sans-serif"


def marker_cells(marker_id):
    """Marker as a list of rows of 0/1 (1 = black), border included."""
    n = DICTIONARY.markerSize + 2
    img = cv2.aruco.generateImageMarker(DICTIONARY, marker_id, n)
    return [[1 if img[r, c] < 128 else 0 for c in range(n)] for r in range(n)]


def marker_svg(marker_id, x, y, side):
    cells = marker_cells(marker_id)
    n = len(cells)
    s = side / n
    rects = [f'<rect x="{x + c * s:.3f}" y="{y + r * s:.3f}" width="{s + 0.02:.3f}" '
             f'height="{s + 0.02:.3f}" fill="#000"/>'
             for r in range(n) for c in range(n) if cells[r][c]]
    return "".join(rects)


def text(x, y, s, size=4.2, weight="normal", anchor="middle", fill="#000"):
    return (f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" '
            f'text-anchor="{anchor}" fill="{fill}">{s}</text>')


def dashed_square(cx, cy, side):
    return (f'<rect x="{cx - side / 2}" y="{cy - side / 2}" width="{side}" height="{side}" '
            f'fill="none" stroke="#999" stroke-width="0.3" stroke-dasharray="2 1.5"/>')


def up_arrow(cx, y_tip, label):
    return (f'<path d="M{cx},{y_tip} l-4,6 h8 z" fill="#000"/>'
            + text(cx, y_tip + 10.5, label, 4.2, "bold"))


def center_ticks(cx, cy, side):
    """Ticks on the cut line at the tag's midlines, for tape-measuring the centre."""
    h, t = side / 2, 5
    return "".join(
        f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="#000" stroke-width="0.4"/>'
        for x1, y1, x2, y2 in [
            (cx, cy - h - t, cx, cy - h), (cx, cy + h, cx, cy + h + t),
            (cx - h - t, cy, cx - h, cy), (cx + h, cy, cx + h + t, cy)])


def scale_bar(x, y):
    """100 mm bar with its caption above, so printer margins cannot clip it."""
    return (text(x + 50, y - 3.5, "This bar must measure exactly 100 mm. "
                 "If not, reprint at 100% / Actual size.", 3.3)
            + f'<rect x="{x}" y="{y}" width="100" height="2.5" fill="#000"/>'
            + "".join(f'<line x1="{x + 10 * i}" y1="{y - 1.5}" x2="{x + 10 * i}" y2="{y}" '
                      f'stroke="#000" stroke-width="0.3"/>' for i in range(11)))


def page(svg_body, w=PAGE_W, h=PAGE_H):
    return (f'<div class="page" style="width:{w}mm;height:{h}mm">'
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}mm" height="{h}mm" '
            f'viewBox="0 0 {w} {h}" font-family="{FONT}">{svg_body}</svg></div>')


def html(pages, w=PAGE_W, h=PAGE_H):
    return (f'<!doctype html><html><head><meta charset="utf-8"><style>'
            f'@page {{ size: {w}mm {h}mm; margin: 0 }}'
            f'html,body {{ margin:0; padding:0 }}'
            f'.page {{ page-break-after: always; overflow:hidden }}'
            f'.page:last-child {{ page-break-after: auto }}'
            f'* {{ -webkit-print-color-adjust: exact; print-color-adjust: exact }}'
            f'</style></head><body>{"".join(pages)}</body></html>')


def robot_page():
    cx = PAGE_W / 2
    body = [text(cx, 14, f"ROBOT TAG  ·  ArUco {DICT_NAME}  ·  ID {ROBOT_ID}", 5.5, "bold"),
            text(cx, 20.5, f"Black square = {ROBOT_MARKER_MM:.0f} mm. Cut on the dashed line "
                 f"({ROBOT_CUT_MM:.0f} × {ROBOT_CUT_MM:.0f} mm). Mount flat on the Beelink,", 3.6),
            text(cx, 25.5, "arrow pointing to the robot's FRONT. Use only ONE copy; the second "
                 "is a spare.", 3.6)]
    for cy in (91, 207):
        body += [up_arrow(cx, cy - ROBOT_CUT_MM / 2 - 12, "ROBOT FRONT"),
                 dashed_square(cx, cy, ROBOT_CUT_MM),
                 marker_svg(ROBOT_ID, cx - ROBOT_MARKER_MM / 2, cy - ROBOT_MARKER_MM / 2,
                            ROBOT_MARKER_MM)]
    body.append(scale_bar(cx - 50, 266))
    return page("".join(body))


def floor_page(marker_id):
    cx, cy = PAGE_W / 2, 140
    body = [text(cx, 14, f"FLOOR TAG  ·  ArUco {DICT_NAME}  ·  ID {marker_id}", 5.5, "bold"),
            text(cx, 21, f"Corner: {FLOOR_NAMES[marker_id]}", 4.2),
            text(cx, 27, f"Black square = {FLOOR_MARKER_MM:.0f} mm. Optional: trim on the dashed "
                 f"line ({FLOOR_CUT_MM:.0f} mm).", 3.6),
            text(cx, 32, "Tape all four tags with the TOP arrow pointing the same way (+y). "
                 "Ticks mark the tag centre.", 3.6),
            up_arrow(cx, cy - FLOOR_CUT_MM / 2 - 22, "TOP  (+y)"),
            dashed_square(cx, cy, FLOOR_CUT_MM),
            center_ticks(cx, cy, FLOOR_CUT_MM),
            marker_svg(marker_id, cx - FLOOR_MARKER_MM / 2, cy - FLOOR_MARKER_MM / 2,
                       FLOOR_MARKER_MM),
            scale_bar(cx - 50, 262)]
    return page("".join(body))


def checkerboard_page():
    w, h = PAGE_H, PAGE_W            # landscape
    cols, rows = CB_INNER[0] + 1, CB_INNER[1] + 1
    bw, bh = cols * CB_SQUARE_MM, rows * CB_SQUARE_MM
    x0, y0 = (w - bw) / 2, 15
    sq = [f'<rect x="{x0 + c * CB_SQUARE_MM}" y="{y0 + r * CB_SQUARE_MM}" '
          f'width="{CB_SQUARE_MM + 0.02}" height="{CB_SQUARE_MM + 0.02}" fill="#000"/>'
          for r in range(rows) for c in range(cols) if (r + c) % 2 == 0]
    body = [text(w / 2, 10.5, f"CHECKERBOARD  ·  {cols} × {rows} squares  ·  inner corners "
                 f"{CB_INNER[0]} × {CB_INNER[1]}  ·  square = {CB_SQUARE_MM:.0f} mm", 4.6, "bold"),
            "".join(sq),
            text(w / 2, y0 + bh + 6, "Glue or tape flat to a rigid board. Measure a square "
                 "with a ruler and use that value in calibration.", 3.6),
            scale_bar(w / 2 - 50, y0 + bh + 14.5)]
    return page("".join(body), w, h), w, h


def print_pdf(name, html_text):
    src = OUT / f".{name}.html"
    src.write_text(html_text)
    pdf = OUT / f"{name}.pdf"
    subprocess.run(["google-chrome", "--headless=new", "--disable-gpu", "--no-sandbox",
                    "--no-pdf-header-footer", f"--print-to-pdf={pdf}", src.as_uri()],
                   check=True, capture_output=True)
    src.unlink()
    return pdf


def main():
    pdfs = [print_pdf("robot_tag", html([robot_page()])),
            print_pdf("floor_tags", html([floor_page(i) for i in FLOOR_IDS]))]
    cb_page, cw, ch = checkerboard_page()
    pdfs.append(print_pdf("checkerboard", html([cb_page], cw, ch)))
    subprocess.run(["pdfunite", *map(str, pdfs), str(OUT / "all_targets.pdf")], check=True)

    config = {
        "aruco_dictionary": DICT_NAME,
        "robot_tag": {
            "id": ROBOT_ID,
            "marker_size_m": ROBOT_MARKER_MM / 1000,
            "forward": "marker top edge (+y of the OpenCV marker frame)",
            "offset_to_base_center_m": None,   # TODO: measure (x forward, y left)
            "height_above_floor_m": None,      # TODO: measure
        },
        "floor_tags": {
            "ids": FLOOR_IDS,
            "marker_size_m": FLOOR_MARKER_MM / 1000,
            "orientation": "all tags' top edge points along world +y",
            "world_frame": "origin = centre of tag 0; +x toward tag 1; +y toward tag 3; z up",
            "centers_m": {str(i): None for i in FLOOR_IDS},   # TODO: measure on the floor
        },
        "checkerboard": {"inner_corners": list(CB_INNER), "square_size_m": CB_SQUARE_MM / 1000},
    }
    (OUT / "targets.json").write_text(json.dumps(config, indent=2) + "\n")
    print("wrote", ", ".join(p.name for p in pdfs), "all_targets.pdf, targets.json")


if __name__ == "__main__":
    main()
