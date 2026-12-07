"""Turn per-frame part detections into persistent parts with IDs.

Rules:
  - a detection within GATE_M of a known part is the same part (optimal assignment)
  - a new part is announced (confirmed) only after it has been seen for CONFIRM_S
    and CONFIRM_HITS frames: ignores hands, shadows and feet passing by
  - a part hidden by the robot, a person or another obstacle is kept as long as it is hidden
  - a part that is visible-but-gone for REMOVE_S is dropped (someone picked it up)
  - remove(id, "picked") drops it at once; remove(id, "not_a_part") also remembers the
    spot, so the same debris is not reported again
"""
import itertools

import numpy as np
from scipy.optimize import linear_sum_assignment

GATE_M = 0.04
CONFIRM_S, CONFIRM_HITS = 1.0, 3
TENTATIVE_TIMEOUT_S = 1.0
REMOVE_S = 2.0
SMOOTHING = 0.3            # weight of each new detection in the position estimate
REJECT_RADIUS_M = 0.03


class Track:
    def __init__(self, tid, det, now):
        self.id = tid
        self.xy = np.asarray(det["xy"], float)
        self.area_mm2 = det["area_mm2"]
        self.first_seen = self.last_seen = now
        self.hits = 1
        self.confirmed = False
        self.occluded = False
        self.missing_since = None

    def as_dict(self):
        return {"id": self.id, "x": round(float(self.xy[0]), 4), "y": round(float(self.xy[1]), 4),
                "area_mm2": round(float(self.area_mm2), 1), "first_seen": self.first_seen,
                "last_seen": self.last_seen, "occluded": self.occluded}


class PartsTracker:
    def __init__(self):
        self.tracks = {}
        self.rejected = []          # floor spots that turned out not to be parts
        self._ids = itertools.count(1)

    def update(self, detections, now, hidden):
        """detections: [{"xy", "area_mm2", ...}]; hidden(xy) -> True if that floor point
        is currently covered (robot, person, obstacle) and so cannot be checked."""
        dets = [d for d in detections
                if all(np.linalg.norm(np.subtract(d["xy"], r)) > REJECT_RADIUS_M for r in self.rejected)]
        tracks = list(self.tracks.values())
        matched_t, matched_d = set(), set()
        if tracks and dets:
            cost = np.linalg.norm(np.array([t.xy for t in tracks])[:, None, :]
                                  - np.array([d["xy"] for d in dets])[None, :, :], axis=2)
            for i, j in zip(*linear_sum_assignment(cost)):
                if cost[i, j] <= GATE_M:
                    t, d = tracks[i], dets[j]
                    t.xy = (1 - SMOOTHING) * t.xy + SMOOTHING * np.asarray(d["xy"], float)
                    t.area_mm2 = d["area_mm2"]
                    t.last_seen, t.hits, t.missing_since, t.occluded = now, t.hits + 1, None, False
                    if now - t.first_seen >= CONFIRM_S and t.hits >= CONFIRM_HITS:
                        t.confirmed = True
                    matched_t.add(t.id)
                    matched_d.add(j)

        for t in tracks:
            if t.id in matched_t:
                continue
            t.occluded = hidden(t.xy)
            if t.occluded:
                t.missing_since = None
                continue
            t.missing_since = t.missing_since or now
            if (not t.confirmed and now - t.last_seen > TENTATIVE_TIMEOUT_S) or \
                    (t.confirmed and now - t.missing_since > REMOVE_S):
                del self.tracks[t.id]

        for j, d in enumerate(dets):
            if j not in matched_d:
                t = Track(next(self._ids), d, now)
                self.tracks[t.id] = t

    def remove(self, tid, reason="picked"):
        """Returns the removed track's position (None if unknown)."""
        t = self.tracks.pop(tid, None)
        if t is None:
            return None
        if reason == "not_a_part":
            self.rejected.append(t.xy.copy())
        return t.xy

    def confirmed(self):
        return [t for t in self.tracks.values() if t.confirmed]
