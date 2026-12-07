"""Floor checkpoints: small marks on the floor with known world positions.

For each mark, tape-measure the distance from the mark to the centres of 2-3
floor tags (the tick marks on the printed tags), enter them below in
centimetres, then run:
    python checkpoints.py      (writes checkpoints.json)

Three distances per mark are better than two: the third one checks the others.
With only two, use two tags on the same edge of the arena (e.g. 0 and 3).
Positions are in the world frame of floor_frame.json.
"""
import json
import pathlib

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent

# Distance from each mark to floor-tag centres, cm:  {mark: {tag_id: distance}}
MEASURED_CM = {
    # "A": {0: 85.0, 3: 60.0, 1: 190.0},
}


def solve(tags, dist_cm):
    """Least-squares position from distances to known points. Returns (xy, residuals_m)."""
    ids = list(dist_cm)
    pts = np.array([tags[i] for i in ids])
    d = np.array([dist_cm[i] for i in ids]) / 100.0
    xy = np.mean(list(tags.values()), axis=0)    # start inside the arena
    for _ in range(50):
        diff = xy - pts
        n = np.linalg.norm(diff, axis=1)
        step = np.linalg.lstsq(diff / n[:, None], d - n, rcond=None)[0]
        xy = xy + step
        if np.abs(step).max() < 1e-10:
            break
    return xy, np.linalg.norm(xy - pts, axis=1) - d


def main():
    if not MEASURED_CM:
        raise SystemExit("No checkpoints yet: add the measured distances to MEASURED_CM.")
    frame = json.loads((HERE / "floor_frame.json").read_text())
    tags = {int(k): np.array(v) for k, v in frame["floor_tag_centers_m"].items()}

    out = {"world_frame": frame["world_frame"], "measured_cm": {}, "checkpoints_m": {},
           "residuals_cm": {}}
    for mark, dist in MEASURED_CM.items():
        xy, res = solve(tags, dist)
        out["measured_cm"][mark] = {str(k): v for k, v in dist.items()}
        out["checkpoints_m"][mark] = [round(float(v), 4) for v in xy]
        out["residuals_cm"][mark] = [round(float(r) * 100, 1) for r in res]
        worst = 100 * np.abs(res).max()
        flag = "  <- re-measure (distances disagree)" if len(dist) > 2 and worst > 2 else ""
        print(f"{mark}: x = {xy[0]:+.3f} m, y = {xy[1]:+.3f} m"
              + (f"   (worst residual {worst:.1f} cm){flag}" if len(dist) > 2 else ""))
    path = HERE / "checkpoints.json"
    path.write_text(json.dumps(out, indent=2) + "\n")
    print("wrote", path.name)


if __name__ == "__main__":
    main()
