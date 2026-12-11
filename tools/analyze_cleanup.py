"""Cleanup metrics from a recorded run (recorder.py with task_node running).

    python tools/analyze_cleanup.py <trial> [--placed 6]

Per cycle (dock -> parts -> dock, from appas/task/event):
  dock-to-dock time, parts on the floor at the start and added during the cycle, parts
  picked, grasp attempts and success rate (appas/manip/event), time driving / grasping /
  other, distance driven (appas/loc/pose), failed visits and skipped parts, parts left on
  the floor, time per picked part, and how long parts added mid-run waited to be picked.
--placed: how many parts you actually put down (ground truth) for the overall pick rate.

Writes <run>/analysis/: cleanup.json, cleanup.md (tables for the report),
cleanup_timeline.png (what the robot did when), cleanup_map.png (paths, parts, outcomes).
"""
import argparse
import collections
import json
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[1]
RUNS = ROOT / "data" / "runs"


def load(run):
    msgs = collections.defaultdict(list)
    with open(run / "messages.jsonl") as f:
        for line in f:
            m = json.loads(line)
            if "data" in m:
                msgs[m["key"].split("/", 1)[1]].append(m)          # drop the "appas/" prefix
    return msgs


def cycles_from(events):
    """[(start event, end event or None, aborted event or None, events in between)]"""
    out, cur = [], None
    for e in events:
        d = e["data"]
        if d["event"] == "cycle_start":
            cur = {"start": e, "end": None, "aborted": None, "events": []}
            out.append(cur)
        elif cur is not None:
            cur["events"].append(e)
            if d["event"] == "cycle_end":
                cur["end"], cur = e, None
            elif d["event"] == "cycle_aborted":
                cur["aborted"], cur = e, None
    return out


def path_length(poses, t0, t1):
    xy = np.array([[p["data"]["x"], p["data"]["y"]] for p in poses if t0 <= p["t"] <= t1])
    if len(xy) < 2:
        return 0.0, xy
    steps = np.linalg.norm(np.diff(xy, axis=0), axis=1)
    return float(steps[steps < 0.2].sum()), xy


def analyze(run, placed):
    msgs = load(run)
    events = msgs["task/event"]
    grasps = [m for m in msgs["manip/event"] if m["data"].get("event") == "grasp"]
    poses = msgs["loc/pose"]
    first_seen = {}
    for m in msgs["map/parts"]:
        for p in m["data"]["parts"]:
            first_seen.setdefault(p["id"], (p["first_seen"], p["x"], p["y"]))
    last_parts = msgs["map/parts"][-1]["data"]["parts"] if msgs["map/parts"] else []

    results = []
    for c in cycles_from(events):
        t0 = c["start"]["t"]
        stop = c["end"] or c["aborted"]
        t1 = stop["t"] if stop else (poses[-1]["t"] if poses else t0)
        start = c["start"]["data"]
        ev = [e["data"] for e in c["events"]]
        cyc_grasps = [g["data"] for g in grasps if t0 <= g["t"] <= t1]
        picked = sum(e.get("grasped_count", 0) for e in ev if e["event"] == "grasp_done")
        drive = sum(e.get("duration_s", 0) for e in ev if e["event"] in ("nav_done", "dock_done"))
        grasp_t = sum(e.get("duration_s", 0) for e in ev if e["event"] == "grasp_done")
        dist, _ = path_length(poses, t0, t1)
        added = [i for e in ev if e["event"] == "parts_added" for i in e["part_ids"]]
        waits = {"start": [], "added": []}
        for msg in c["events"]:
            d = msg["data"]
            if d["event"] == "part_picked" and d["part_id"] in first_seen:
                waits["added" if d["part_id"] in added else "start"].append(msg["t"] - first_seen[d["part_id"]][0])
        attempts = len(cyc_grasps)
        ok = sum(1 for g in cyc_grasps if g.get("grasped"))
        # a grasp loop with no attempt at all: the wrist camera saw no bolt from the view pose
        # (often the part stopped outside the arm's reach: check navigation --standoff)
        blind = 0
        for msg in c["events"]:
            d = msg["data"]
            if d["event"] == "grasp_done" and not any(msg["t"] - d["duration_s"] <= g["t"] <= msg["t"] for g in grasps):
                blind += 1
        arm_xy = [g["part_xy_arm"] for g in cyc_grasps if g.get("part_xy_arm")]
        results.append({
            "cycle": start["cycle"], "complete": c["end"] is not None, "started_at_dock": start.get("at_dock"),
            "dock_to_dock_s": round(t1 - t0, 1), "parts_at_start": start.get("n_parts"), "parts_added": len(added),
            "picked": picked, "grasp_attempts": attempts, "grasp_success_rate": round(ok / attempts, 3) if attempts else None,
            "visits_nothing_in_view": blind,
            "part_xy_in_arm_frame_mean": [round(float(v), 3) for v in np.mean(arm_xy, axis=0)] if arm_xy else None,
            "nav_goals": sum(1 for e in ev if e["event"] == "nav_done"),
            "nav_failures": sum(1 for e in ev if e["event"] == "nav_done" and e["result"] == "failed"),
            "skipped": [e["part_id"] for e in ev if e["event"] == "part_skipped"],
            "drive_s": round(drive, 1), "grasp_s": round(grasp_t, 1), "other_s": round(max(0.0, t1 - t0 - drive - grasp_t), 1),
            "distance_m": round(dist, 2), "s_per_pick": round((t1 - t0) / picked, 1) if picked else None,
            "parts_left": stop["data"].get("parts_left") if c["end"] else None,
            "pick_wait_s_initial": round(float(np.mean(waits["start"])), 1) if waits["start"] else None,
            "pick_wait_s_added": round(float(np.mean(waits["added"])), 1) if waits["added"] else None,
            "abort_reason": c["aborted"]["data"].get("reason") if c["aborted"] else None,
            "t0": t0, "t1": t1,
        })

    done = [r for r in results if r["complete"]]
    attempts = sum(r["grasp_attempts"] for r in results)
    ok = sum(1 for g in grasps if g["data"].get("grasped"))
    total = {
        "cycles": len(results), "complete_cycles": len(done),
        "picked": sum(r["picked"] for r in results),
        "parts_seen": len(first_seen), "placed": placed,
        "pick_rate_vs_placed": round(sum(r["picked"] for r in results) / placed, 3) if placed else None,
        "grasp_attempts": attempts, "grasp_success_rate": round(ok / attempts, 3) if attempts else None,
        "mean_dock_to_dock_s": round(float(np.mean([r["dock_to_dock_s"] for r in done])), 1) if done else None,
        "total_cleanup_s": round(sum(r["dock_to_dock_s"] for r in results), 1),
        "distance_m": round(sum(r["distance_m"] for r in results), 2),
        "parts_left_at_end": len(last_parts),
    }
    return msgs, results, total, first_seen


def fmt(v):
    if v is None:
        return "–"
    if isinstance(v, float):
        return f"{v:.1f}"
    if isinstance(v, list):
        return ", ".join(map(str, v)) or "–"
    return str(v)


def write_markdown(path, run, results, total):
    cols = [("cycle", "Cycle"), ("dock_to_dock_s", "Dock to dock (s)"), ("parts_at_start", "Parts at start"),
            ("parts_added", "Added mid-run"), ("picked", "Picked"), ("grasp_attempts", "Grasp attempts"),
            ("grasp_success_rate", "Grasp success"), ("drive_s", "Driving (s)"), ("grasp_s", "Grasping (s)"),
            ("distance_m", "Distance (m)"), ("s_per_pick", "s / pick"), ("pick_wait_s_added", "Wait, added parts (s)"),
            ("visits_nothing_in_view", "Visits, nothing in view"),
            ("skipped", "Skipped"), ("parts_left", "Left on floor")]
    lines = [f"# Cleanup run `{run.name}`", "", "## Totals", "", "| Metric | Value |", "|---|---|"]
    lines += [f"| {k.replace('_', ' ')} | {f'{v:.0%}' if 'rate' in k and v is not None else fmt(v)} |"
              for k, v in total.items()]
    lines += ["", "## Cycles", "", "| " + " | ".join(c for _, c in cols) + " |", "|" + "---|" * len(cols)]
    for r in results:
        row = [fmt(r[k]) if k != "grasp_success_rate" or r[k] is None else f"{r[k]:.0%}" for k, _ in cols]
        lines.append("| " + " | ".join(row) + (" |" if r["complete"] else f" | (aborted: {r['abort_reason']})"))
    path.write_text("\n".join(lines) + "\n")


def plot_timeline(path, msgs, results):
    if not results:
        return
    fig, axes = plt.subplots(len(results), 1, figsize=(11, 1.6 * len(results) + 0.6), squeeze=False)
    colors = {"driving": "#4ea1ff", "docking": "#7bb8ff", "grasping": "#3fbf7f", "preparing": "#ffb547"}
    status = [(m["t"], m["data"]["state"]) for m in msgs["task/status"]]
    grasps = [m for m in msgs["manip/event"] if m["data"].get("event") == "grasp"]
    for ax, r in zip(axes[:, 0], results):
        t0, t1 = r["t0"], r["t1"]
        seg = [(t, s) for t, s in status if t0 <= t <= t1]
        for (ta, s), (tb, _) in zip(seg, seg[1:] + [(t1, None)]):
            if s in colors:
                ax.barh(0, tb - ta, left=ta - t0, color=colors[s], height=0.6)
        for g in grasps:
            if t0 <= g["t"] <= t1:
                ax.plot(g["t"] - t0, 0.45, "v", color="#1a7f4b" if g["data"].get("grasped") else "#d64545", ms=8)
        for e in msgs["task/event"]:
            if t0 <= e["t"] <= t1 and e["data"]["event"] == "parts_added":
                ax.axvline(e["t"] - t0, color="#b18cff", ls="--", lw=1)
        ax.set_xlim(0, max(1.0, t1 - t0))
        ax.set_yticks([])
        ax.set_title(f"cycle {r['cycle']}: {r['dock_to_dock_s']:.0f} s, picked {r['picked']}"
                     + ("" if r["complete"] else " (aborted)"), fontsize=10, loc="left")
    axes[-1, 0].set_xlabel("time since cycle start (s)")
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in colors.values()]
    handles += [plt.Line2D([], [], marker="v", ls="", color="#1a7f4b"), plt.Line2D([], [], marker="v", ls="", color="#d64545"),
                plt.Line2D([], [], color="#b18cff", ls="--")]
    fig.legend(handles, list(colors) + ["grasp ok", "grasp missed", "parts added"], loc="upper right", ncol=4, fontsize=8)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_map(path, msgs, results, first_seen):
    fig, ax = plt.subplots(figsize=(8, 6))
    tags = json.loads((ROOT / "calibration" / "floor_frame.json").read_text())["floor_tag_centers_m"]
    pts = np.array(list(tags.values()), float)
    hull = pts[np.argsort(np.arctan2(*(pts - pts.mean(0)).T[::-1]))]
    ax.fill(*np.r_[hull, hull[:1]].T, color="#f4f4f4", ec="#999")
    picked = {e["data"]["part_id"] for e in msgs["task/event"] if e["data"]["event"] == "part_picked"}
    skipped = {e["data"]["part_id"] for e in msgs["task/event"] if e["data"]["event"] == "part_skipped"}
    for pid, (_, x, y) in first_seen.items():
        style = ("o", "#1a7f4b") if pid in picked else ("x", "#d64545") if pid in skipped else ("o", "#bbbbbb")
        ax.plot(x, y, style[0], color=style[1], ms=7, mfc="none" if pid not in picked else style[1])
    for r in results:
        _, xy = path_length(msgs["loc/pose"], r["t0"], r["t1"])
        if len(xy):
            ax.plot(xy[:, 0], xy[:, 1], lw=1.2, label=f"cycle {r['cycle']}")
    ax.set_aspect("equal")
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.set_title("Robot paths; parts: filled green = picked, red x = skipped, grey = other")
    if results:
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("run", help="trial name or path to data/runs/<trial>")
    p.add_argument("--placed", type=int, help="number of parts actually placed (ground truth)")
    args = p.parse_args()
    run = pathlib.Path(args.run)
    run = run if run.exists() else RUNS / args.run
    msgs, results, total, first_seen = analyze(run, args.placed)
    out = run / "analysis"
    out.mkdir(exist_ok=True)
    (out / "cleanup.json").write_text(json.dumps({"total": total, "cycles": results}, indent=2) + "\n")
    write_markdown(out / "cleanup.md", run, results, total)
    plot_timeline(out / "cleanup_timeline.png", msgs, results)
    plot_map(out / "cleanup_map.png", msgs, results, first_seen)
    print(json.dumps(total, indent=2))
    for r in results:
        print(f"cycle {r['cycle']}: {r['dock_to_dock_s']:.0f} s dock to dock, picked {r['picked']}/"
              f"{r['parts_at_start']}+{r['parts_added']} added, grasp success {fmt(r['grasp_success_rate'])}"
              + ("" if r["complete"] else f" (aborted: {r['abort_reason']})"))
    print(f"wrote {out}/cleanup.json, cleanup.md, cleanup_timeline.png, cleanup_map.png")


if __name__ == "__main__":
    main()
