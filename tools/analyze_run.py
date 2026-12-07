"""Report numbers and plots from a recorded run (recorder.py).

    python analyze_run.py data/runs/<trial>          (or just the trial name)

Localization (ground truth = the raw overhead tag pose, loc/tag_pose):
  - while the EKF sees the tag: EKF vs tag (consistency check)
  - during dropouts (tag poses withheld by experiment_gate): position / heading error of
      EKF                       the fused estimate
      odometry only             dead reckoning from the last tag pose before the dropout,
                                with the measured odometry scale (and without it)
      last tag pose             what you would have without odometry
    overall and against time since the dropout began
Navigation (nav/goal, nav/status): per goal its outcome, time, planned vs driven length,
and the final error measured by the overhead camera.

Writes <run>/analysis/: metrics.json, trajectory.png, localization_error.png, dropout_growth.png
"""
import argparse
import collections
import json
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "localization"))
from robot_tag import load_geometry  # noqa: E402

GAP_S = 0.3              # a pause this long between withheld poses starts a new dropout
MAX_EKF_GAP_S = 0.1      # compare with the EKF only where it has an estimate this close in time
BIN_S = 0.5


def wrap(a):
    return (np.asarray(a) + np.pi) % (2 * np.pi) - np.pi


def load(run):
    msgs = collections.defaultdict(list)
    with open(run / "messages.jsonl") as f:
        for line in f:
            m = json.loads(line)
            msgs[m["key"].removeprefix("appas/")].append(m)
    return msgs


def rms(e):
    e = np.asarray(e, float)
    return float(np.sqrt(np.mean(e ** 2))) if len(e) else None


# ---------------------------------------------------------------------------
# Localization
# ---------------------------------------------------------------------------
def integrate(odom, t0, pose0, t_query, scale_v, scale_w):
    """Dead-reckon from pose0 at t0 through the odometry, returning the pose at each query time."""
    x, y, th = pose0
    out, i, t = [], 0, t0
    times = odom[:, 0]
    i = np.searchsorted(times, t0)
    for tq in t_query:
        while i < len(times) and times[i] <= tq:
            dt = times[i] - t
            vx, vy, wz = odom[i, 1] * scale_v, odom[i, 2] * scale_v, odom[i, 3] * scale_w
            c, s = np.cos(th), np.sin(th)
            x, y, th = x + (c * vx - s * vy) * dt, y + (s * vx + c * vy) * dt, th + wz * dt
            t, i = times[i], i + 1
        out.append((x, y, th))
    return np.array(out)


def localization(msgs, geometry):
    tags = sorted((m["data"] for m in msgs.get("loc/tag_pose", [])), key=lambda d: d["stamp"])
    if not tags:
        return None, None
    passed = {(d.get("seq"), d["stamp"]) for d in (m["data"] for m in msgs.get("loc/tag_meas", []))}
    gate_used = bool(msgs.get("loc/tag_meas"))
    T = np.array([[d["stamp"], d["x"], d["y"], d["theta"]] for d in tags])
    withheld = np.array([gate_used and (d.get("seq"), d["stamp"]) not in passed for d in tags])

    ekf = sorted((m["data"] for m in msgs.get("loc/pose", [])), key=lambda d: d["stamp"])
    E = np.array([[d["stamp"], d["x"], d["y"], d["theta"]] for d in ekf]) if ekf else np.zeros((0, 4))
    ekf_at = np.full((len(T), 3), np.nan)
    if len(E) > 1:
        idx = np.clip(np.searchsorted(E[:, 0], T[:, 0]), 1, len(E) - 1)
        near = np.minimum(np.abs(E[idx, 0] - T[:, 0]), np.abs(E[idx - 1, 0] - T[:, 0])) <= MAX_EKF_GAP_S
        th = np.unwrap(E[:, 3])
        for k, col in enumerate((E[:, 1], E[:, 2], th)):
            ekf_at[:, k] = np.where(near, np.interp(T[:, 0], E[:, 0], col), np.nan)

    odom = np.array([[m["t"], m["data"]["vx"], m["data"]["vy"], m["data"]["wz"]]
                     for m in msgs.get("robot/odom", [])]) if msgs.get("robot/odom") else np.zeros((0, 4))
    scale = geometry.get("odom_scale", {})
    sv, sw = scale.get("v", 1.0), scale.get("w", 1.0)

    def errors(est, rows):
        ok = ~np.isnan(est[:, 0])
        pos = np.hypot(est[ok, 0] - T[rows][ok, 1], est[ok, 1] - T[rows][ok, 2])
        head = np.abs(wrap(est[ok, 2] - T[rows][ok, 3]))
        return pos, head, ok

    report = {"tag_poses": int(len(T)), "withheld": int(withheld.sum()), "gate_used": gate_used,
              "odom_scale": {"v": sv, "w": sw}}
    vis = np.flatnonzero(~withheld)
    pos, head, _ = errors(ekf_at[vis], vis)
    report["ekf_while_visible"] = {"pos_rmse_m": rms(pos), "heading_rmse_deg": rms(np.degrees(head))}

    # dropout windows
    wh = np.flatnonzero(withheld)
    windows = []
    if len(wh):
        start = wh[0]
        for a, b in zip(wh, wh[1:]):
            if T[b, 0] - T[a, 0] > GAP_S:
                windows.append((start, a))
                start = b
        windows.append((start, wh[-1]))

    methods = {"EKF": [], "odometry only (scaled)": [], "odometry only (raw)": [], "last tag pose": []}
    growth = {k: [] for k in methods}
    for s, e in windows:
        before = np.flatnonzero(~withheld[:s])
        if not len(before):
            continue
        b = before[-1]                                    # last pose the EKF saw
        rows = np.arange(s, e + 1)
        rows = rows[withheld[rows]]
        since = T[rows, 0] - T[b, 0]
        ests = {"EKF": ekf_at[rows],
                "last tag pose": np.repeat(T[b:b + 1, 1:], len(rows), axis=0)}
        if len(odom):
            ests["odometry only (scaled)"] = integrate(odom, T[b, 0], T[b, 1:], T[rows, 0], sv, sw)
            ests["odometry only (raw)"] = integrate(odom, T[b, 0], T[b, 1:], T[rows, 0], 1.0, 1.0)
        for name, est in ests.items():
            pos, head, ok = errors(est, rows)
            methods[name].append((pos, head))
            growth[name] += list(zip(since[ok], pos))
    report["dropouts"] = {"count": len(windows),
                          "mean_length_s": float(np.mean([T[e, 0] - T[s, 0] for s, e in windows])) if windows else None}
    report["during_dropouts"] = {}
    for name, parts in methods.items():
        if not parts:
            continue
        pos = np.concatenate([p for p, _ in parts])
        head = np.concatenate([h for _, h in parts])
        report["during_dropouts"][name] = {"pos_rmse_m": rms(pos), "pos_max_m": float(pos.max()) if len(pos) else None,
                                           "heading_rmse_deg": rms(np.degrees(head))}
    series = {"T": T, "withheld": withheld, "ekf_at": ekf_at, "E": E, "growth": growth}
    return report, series


# ---------------------------------------------------------------------------
# Navigation
# ---------------------------------------------------------------------------
def navigation(msgs, series):
    status = [m["data"] for m in msgs.get("nav/status", [])]
    goals = collections.OrderedDict()
    for s in status:
        if s.get("goal_id") is not None:
            goals.setdefault(s["goal_id"], []).append(s)
    T = series["T"] if series else None
    out = []
    for gid, ss in goals.items():
        driving = [s for s in ss if s["state"] == "driving"]
        final = next((s for s in ss if s["state"] in ("arrived", "failed", "cancelled")), ss[-1])
        g = {"goal_id": gid, "outcome": final["state"], "reason": final.get("reason", "")}
        if driving:
            t0, t1 = driving[0]["stamp"], final["stamp"]
            g["time_s"] = round(t1 - t0, 2)
            path = next((s["path"] for s in driving if s.get("path")), None)
            if path:
                p = np.asarray(path)
                g["planned_length_m"] = round(float(np.sum(np.linalg.norm(np.diff(p, axis=0), axis=1))), 3)
            if T is not None:
                seg = T[(T[:, 0] >= t0) & (T[:, 0] <= t1)]
                if len(seg) > 1:
                    g["driven_length_m"] = round(float(np.sum(np.hypot(*np.diff(seg[:, 1:3], axis=0).T))), 3)
                after = T[(T[:, 0] >= t1) & (T[:, 0] <= t1 + 1.0)]
                if final["state"] == "arrived" and len(after) and final.get("goal"):
                    gx, gy, gth = final["goal"]
                    gt = after[:, 1:].mean(axis=0)
                    g["final_error_m"] = round(float(np.hypot(gt[0] - gx, gt[1] - gy)), 4)
                    if gth is not None:
                        g["final_heading_error_deg"] = round(float(np.degrees(abs(wrap(gt[2] - gth)))), 2)
        out.append(g)
    return out, goals


# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------
def plots(out, series, nav_goals):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    T, wh, ekf_at, E = series["T"], series["withheld"], series["ekf_at"], series["E"]
    t0 = T[0, 0]
    floor = json.loads((ROOT / "calibration" / "floor_frame.json").read_text())["floor_tag_centers_m"]

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(T[:, 2], T[:, 1], ".", ms=2, color="0.6", label="overhead tag (ground truth)")
    ax.plot(T[wh, 2], T[wh, 1], ".", ms=3, color="tab:red", label="hidden from the EKF")
    if len(E):
        ax.plot(E[:, 2], E[:, 1], "-", lw=1, color="tab:blue", label="EKF")
    for k, ss in nav_goals.items():
        path = next((s["path"] for s in ss if s.get("path")), None)
        if path:
            p = np.asarray(path)
            ax.plot(p[:, 1], p[:, 0], "--", lw=1, color="tab:green")
            ax.plot(p[-1, 1], p[-1, 0], "*", ms=10, color="tab:green")
    for k, (x, y) in floor.items():
        ax.plot(y, x, "ks", ms=6)
        ax.annotate(f"tag {k}", (y, x), textcoords="offset points", xytext=(4, 4), fontsize=8)
    ax.set_xlabel("y [m]")
    ax.set_ylabel("x [m]")
    ax.invert_yaxis()            # same orientation as the overhead image
    ax.set_aspect("equal")
    ax.legend(fontsize=8, loc="best")
    ax.set_title("Trajectory (dashed: planned paths, star: goals)")
    fig.tight_layout()
    fig.savefig(out / "trajectory.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 3.5))
    err = np.hypot(ekf_at[:, 0] - T[:, 1], ekf_at[:, 1] - T[:, 2]) * 100
    ax.plot(T[:, 0] - t0, err, lw=1, color="tab:blue", label="EKF position error")
    if wh.any():
        ax.fill_between(T[:, 0] - t0, 0, np.nanmax(err) if np.isfinite(err).any() else 1, where=wh,
                        color="tab:red", alpha=0.15, step="mid", label="tag hidden from the EKF")
    ax.set_xlabel("time [s]")
    ax.set_ylabel("error [cm]")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "localization_error.png", dpi=150)
    plt.close(fig)

    growth = {k: np.array(v) for k, v in series["growth"].items() if v}
    if growth:
        fig, ax = plt.subplots(figsize=(6, 3.5))
        for name, g in growth.items():
            bins = np.floor(g[:, 0] / BIN_S)
            xs = sorted(set(bins))
            ax.plot([(b + 0.5) * BIN_S for b in xs], [np.sqrt(np.mean(g[bins == b, 1] ** 2)) * 100 for b in xs],
                    "o-", ms=3, label=name)
        ax.set_xlabel("time since the tag was hidden [s]")
        ax.set_ylabel("position RMSE [cm]")
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(out / "dropout_growth.png", dpi=150)
        plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("run")
    args = p.parse_args()
    run = pathlib.Path(args.run)
    if not run.exists():
        run = ROOT / "data" / "runs" / args.run
    msgs = load(run)
    geometry = load_geometry()
    info = json.loads((run / "trial.json").read_text())

    loc, series = localization(msgs, geometry)
    nav, nav_goals = navigation(msgs, series)
    out = run / "analysis"
    out.mkdir(exist_ok=True)
    report = {"trial": info.get("trial"), "condition": info.get("condition"), "localization": loc, "navigation": nav}
    (out / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")

    print(f"trial {info.get('trial')}  ({info.get('condition') or 'no condition given'})")
    if loc:
        v = loc["ekf_while_visible"]
        print(f"\nLocalization: {loc['tag_poses']} tag poses, {loc['withheld']} hidden from the EKF "
              f"in {loc['dropouts']['count']} dropouts")
        if v["pos_rmse_m"] is not None:
            print(f"  EKF vs tag while visible: {v['pos_rmse_m'] * 100:.2f} cm, {v['heading_rmse_deg']:.2f} deg RMSE")
        if loc["during_dropouts"]:
            print(f"  during dropouts (mean {loc['dropouts']['mean_length_s']:.1f} s):")
            print(f"    {'method':26s} {'pos RMSE':>9s} {'pos max':>8s} {'heading RMSE':>13s}")
            for name, m in loc["during_dropouts"].items():
                if m["pos_rmse_m"] is not None:
                    print(f"    {name:26s} {m['pos_rmse_m'] * 100:7.2f} cm {m['pos_max_m'] * 100:6.2f} cm "
                          f"{m['heading_rmse_deg']:10.2f} deg")
    else:
        print("\nLocalization: no loc/tag_pose messages")
    if nav:
        print("\nNavigation:")
        for g in nav:
            parts = [f"{g['outcome']}" + (f" ({g['reason']})" if g.get("reason") else "")]
            for k, label, f in (("time_s", "time", "{:.1f} s"), ("planned_length_m", "planned", "{:.2f} m"),
                                ("driven_length_m", "driven", "{:.2f} m"), ("final_error_m", "final error", None),
                                ("final_heading_error_deg", "heading", "{:.1f} deg")):
                if k in g:
                    parts.append(f"{label} " + (f"{g[k] * 100:.1f} cm" if k == "final_error_m" else f.format(g[k])))
            print(f"  goal {g['goal_id']}: " + ", ".join(parts))
    if series is not None:
        plots(out, series, nav_goals)
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
