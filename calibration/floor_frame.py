"""Solve the floor-tag centres (world frame) from tape-measured distances.

World frame (right-handed, z up, as seen by the overhead camera):
  origin = centre of floor tag 0 (dock corner)
  +x     = toward tag 3 (short edge)
  +y     = toward tag 1 (long edge)
Only tag centres are used, so how each floor tag is rotated does not matter.

Edit MEASURED_M after re-taping or re-measuring, then run:
  python floor_frame.py      (writes floor_frame.json)
"""
import json
import pathlib

import numpy as np

# Centre-to-centre distances, metres (measured 2026-12-06)
MEASURED_M = {
    (0, 1): 2.42, (1, 2): 1.25, (2, 3): 2.13, (3, 0): 1.24,
    (0, 2): 2.56, (3, 1): 2.58,
}


def centres(q):
    """q = [x3, x1, y1, x2, y2]; tag 0 at the origin, tag 3 on the +x axis."""
    return {0: np.zeros(2), 3: np.array([q[0], 0.0]), 1: q[1:3], 2: q[3:5]}


def solve(dist, iters=50):
    """Gauss-Newton least squares on all six distances."""
    q = np.array([dist[(3, 0)], 0.0, dist[(0, 1)], dist[(3, 0)], dist[(0, 1)]])
    col = {3: (0, None), 1: (1, 2), 2: (3, 4)}
    for _ in range(iters):
        p = centres(q)
        res, jac = [], []
        for (a, b), d in dist.items():
            u = p[a] - p[b]
            n = np.linalg.norm(u)
            res.append(n - d)
            row = np.zeros(5)
            for t, sign in ((a, 1.0), (b, -1.0)):
                if t == 0:
                    continue
                ix, iy = col[t]
                row[ix] += sign * u[0] / n
                if iy is not None:
                    row[iy] += sign * u[1] / n
            jac.append(row)
        step = np.linalg.lstsq(np.array(jac), -np.array(res), rcond=None)[0]
        q += step
        if np.abs(step).max() < 1e-10:
            break
    return centres(q), dict(zip(dist, res))


def main():
    p, res = solve(MEASURED_M)
    out = {
        "world_frame": "origin = centre of tag 0; +x toward tag 3; +y toward tag 1; z up",
        "measured_distances_m": {f"{a}-{b}": d for (a, b), d in MEASURED_M.items()},
        "fit_residuals_m": {f"{a}-{b}": round(float(r), 4) for (a, b), r in res.items()},
        "floor_tag_centers_m": {str(i): [round(float(v), 4) for v in p[i]] for i in sorted(p)},
        "dock_pose": None,   # TODO: park on the dock, read [x, y, yaw] once intrinsics exist
    }
    path = pathlib.Path(__file__).with_suffix(".json")
    path.write_text(json.dumps(out, indent=2) + "\n")
    for i in sorted(p):
        print(f"tag {i}: x = {p[i][0]:+.3f} m, y = {p[i][1]:+.3f} m")
    print("worst residual: %.1f cm" % (100 * max(abs(r) for r in res.values())))
    print("wrote", path.name)


if __name__ == "__main__":
    main()
