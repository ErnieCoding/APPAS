"""Path planning on the parts_mapper occupancy grid.

Grid (map/grid): 0 free, 50 part, 100 obstacle or outside the arena; rows along world +x,
columns along world +y, cell [r, c] centred at (x0 + (r + .5) res, y0 + (c + .5) res).

The robot is planned as a point, so the map is made safe for its size:
  - obstacles are grown by the robot's radius (the robot's own blob is already removed
    by parts_mapper when it has the robot's pose)
  - the robot's centre must stay ARENA_MARGIN_M inside the floor-tag area, where the
    overhead camera can still see the robot's tag
  - driving over other parts is allowed but costs extra (A* avoids it when it can)
A* runs on the 8-connected grid; the path is then shortened by straight-line shortcuts.
"""
import heapq
import json
import pathlib

import cv2
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
ARENA_MARGIN_M = 0.10
PART_PENALTY = 20.0          # extra cost per cell for passing over (the robot's radius around) a part
SQRT2 = np.sqrt(2.0)


def disk(radius_cells):
    r = max(1, int(np.ceil(radius_cells)))
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))


class Planner:
    def __init__(self, robot_radius_m):
        self.robot_radius = robot_radius_m
        self.grid = None

    # -- map ------------------------------------------------------------------------
    def set_grid(self, grid, meta, target_xy=None):
        """Prepare the cost map; target_xy = the part being approached (no penalty for it)."""
        self.res = meta["resolution"]
        self.x0, self.y0 = meta["origin"]
        self.grid = grid
        rows, cols = grid.shape
        tags = json.loads((ROOT / "calibration" / "floor_frame.json").read_text())["floor_tag_centers_m"]
        arena = np.zeros(grid.shape, np.uint8)
        cv2.fillPoly(arena, [self.cells(cv2.convexHull(np.float32(list(tags.values()))).reshape(-1, 2))], 1)
        inside = cv2.erode(arena, disk(ARENA_MARGIN_M / self.res)) > 0
        # outside-the-arena cells are 100 too; stay 2 cells clear of the outline so its
        # rasterisation does not turn into a band of obstacles along the edge
        core = cv2.erode(arena, np.ones((3, 3), np.uint8), iterations=2) > 0
        obstacles = ((grid == 100) & core).astype(np.uint8)
        grown = cv2.dilate(obstacles, disk(self.robot_radius / self.res)) > 0
        self.obstacle = obstacles > 0
        self.forbidden = grown | ~inside

        parts = (grid == 50).astype(np.uint8)
        if target_xy is not None:                # the target part is where we are going
            cv2.circle(parts, tuple(int(v) for v in self.cells(target_xy)[0]),
                       int(np.ceil(0.05 / self.res)), 0, -1)
        near_part = cv2.dilate(parts, disk(self.robot_radius / self.res)) > 0
        self.cost = np.where(near_part, 1.0 + PART_PENALTY, 1.0)

    def cells(self, xy):
        """World xy (N, 2) -> grid (col, row) integer points, as OpenCV draws them."""
        xy = np.asarray(xy, float).reshape(-1, 2)
        return np.int32(np.floor(np.c_[(xy[:, 1] - self.y0) / self.res, (xy[:, 0] - self.x0) / self.res]))

    def rc(self, xy):
        c, r = self.cells(xy)[0]
        return int(r), int(c)

    def xy(self, r, c):
        return np.array([self.x0 + (r + 0.5) * self.res, self.y0 + (c + 0.5) * self.res])

    def inside(self, r, c):
        return 0 <= r < self.grid.shape[0] and 0 <= c < self.grid.shape[1]

    def free(self, xy):
        r, c = self.rc(xy)
        return self.inside(r, c) and not self.forbidden[r, c]

    # -- search ---------------------------------------------------------------------
    def _neighbours(self, r, c):
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)):
            rr, cc = r + dr, c + dc
            if self.inside(rr, cc):
                yield rr, cc, (SQRT2 if dr and dc else 1.0)

    def _near(self, r, c, cell):
        return cell is not None and np.hypot(r - cell[0], c - cell[1]) * self.res <= self.robot_radius

    def _search(self, start, goal=None, goal_zone=False):
        """A* to goal (or Dijkstra to everything when goal is None). The start may lie in the
        safety margin (e.g. the dock near the arena edge): forbidden cells can be crossed
        only until the robot is out of it, never into a real obstacle. With goal_zone, the
        margin may also be entered within one robot radius of the goal."""
        g = {start: 0.0}
        parent = {start: None}
        h = (lambda r, c: 0.0) if goal is None else (lambda r, c: np.hypot(r - goal[0], c - goal[1]))
        heap = [(h(*start), start)]
        done = set()
        while heap:
            _, node = heapq.heappop(heap)
            if node in done:
                continue
            done.add(node)
            if node == goal:
                break
            r, c = node
            escaping = self.forbidden[r, c] and self._near(r, c, start)     # leaving the start's margin
            for rr, cc, step in self._neighbours(r, c):
                if self.obstacle[rr, cc] or (self.forbidden[rr, cc] and not escaping
                                             and not (goal_zone and self._near(rr, cc, goal))):
                    continue
                cost = g[node] + step * self.cost[rr, cc]
                if cost < g.get((rr, cc), np.inf):
                    g[(rr, cc)] = cost
                    parent[(rr, cc)] = node
                    heapq.heappush(heap, (cost + h(rr, cc), (rr, cc)))
        return g, parent

    def plan(self, start_xy, goal_xy, goal_in_margin=False):
        """List of world waypoints from start to goal, or None if unreachable. With
        goal_in_margin, the goal may lie in a safety margin (not in an obstacle): for goals
        asked for explicitly, like the dock."""
        start, goal = self.rc(start_xy), self.rc(goal_xy)
        if not (self.inside(*start) and self.inside(*goal)) or self.obstacle[goal]:
            return None
        if self.forbidden[goal] and not goal_in_margin:
            return None
        g, parent = self._search(start, goal, goal_zone=goal_in_margin)
        if goal not in parent:
            return None
        cells, node = [], goal
        while node is not None:
            cells.append(node)
            node = parent[node]
        cells.reverse()
        self._goal_cell = goal if goal_in_margin else None
        return self._shortcut(cells, np.asarray(start_xy, float), np.asarray(goal_xy, float))

    def _clear_line(self, a, b, allow_start_margin):
        n = int(max(abs(b[0] - a[0]), abs(b[1] - a[1]))) + 1
        for t in np.linspace(0, 1, n + 1):
            r, c = int(round(a[0] + t * (b[0] - a[0]))), int(round(a[1] + t * (b[1] - a[1])))
            if self.obstacle[r, c] or self.cost[r, c] > 1.0:
                return False
            if self.forbidden[r, c] and not (allow_start_margin and self._near(r, c, a)) \
                    and not self._near(r, c, getattr(self, "_goal_cell", None)):
                return False
        return True

    def _shortcut(self, cells, start_xy, goal_xy):
        """Keep only the cells where the path has to turn (straight lines between them are clear)."""
        keep, i = [cells[0]], 0
        while i < len(cells) - 1:
            j = len(cells) - 1
            while j > i + 1 and not self._clear_line(cells[i], cells[j], i == 0):
                j -= 1
            keep.append(cells[j])
            i = j
        pts = [self.xy(*c) for c in keep]
        pts[0], pts[-1] = start_xy, goal_xy
        return pts

    def blocked(self, path, goal_in_margin=False):
        """True if a new obstacle now lies on the path (a part on it does not count)."""
        pts = [self.rc(p) for p in path]
        goal = pts[-1] if goal_in_margin else None
        for i, (a, b) in enumerate(zip(pts, pts[1:])):
            n = int(max(abs(b[0] - a[0]), abs(b[1] - a[1]))) + 1
            for t in np.linspace(0, 1, n + 1):
                r, c = int(round(a[0] + t * (b[0] - a[0]))), int(round(a[1] + t * (b[1] - a[1])))
                if not self.inside(r, c) or self.obstacle[r, c]:
                    return True
                if self.forbidden[r, c] and not (i == 0 and self._near(r, c, a)) and not self._near(r, c, goal):
                    return True
        return False

    def standoff(self, robot_xy, part_xy, distance_m, directions=16):
        """Best pose to stop at with the part `distance_m` straight ahead: reachable and
        cheapest to drive to. Returns (x, y, heading) or None."""
        g, _ = self._search(self.rc(robot_xy))
        best = None
        for a in np.linspace(0, 2 * np.pi, directions, endpoint=False):
            pos = np.asarray(part_xy) - distance_m * np.array([np.cos(a), np.sin(a)])
            r, c = self.rc(pos)
            if not self.inside(r, c) or self.forbidden[r, c] or (r, c) not in g:
                continue
            if best is None or g[(r, c)] < best[0]:
                best = (g[(r, c)], (float(pos[0]), float(pos[1]), float(a)))
        return None if best is None else best[1]
