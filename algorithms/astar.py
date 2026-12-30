"""A* search on an occupancy grid."""
import heapq

import numpy as np

from bench import MOVES, compare_planner
from classic_kit import outcome

INFO = dict(
    type="algorithm", family="grid search",
    name="A*", paper="Hart, Nilsson & Raphael, A formal basis for the heuristic determination of minimum cost paths, 1968",
    function="planning.path_motion_planning", nodes=["E09"], inputs="occupancy grid, start cell, goal cell", outputs="cell path",
    origin="PLAN_Classic_AStar", limits="point robot: inflate the map by the robot radius first; diagonal moves may touch corners")


def astar(occ, s, g, heuristic=True):
    n, m = occ.shape
    h = (lambda c: np.hypot(c[0] - g[0], c[1] - g[1])) if heuristic else (lambda c: 0.0)
    best, parent, q = {s: 0.0}, {s: None}, [(h(s), 0.0, s)]
    while q:
        _, c, u = heapq.heappop(q)
        if u == g:
            p = [u]
            while parent[p[-1]] is not None:
                p.append(parent[p[-1]])
            return p[::-1]
        if c > best[u]:
            continue
        for di, dj in MOVES:
            v = (u[0] + di, u[1] + dj)
            if 0 <= v[0] < n and 0 <= v[1] < m and not occ[v]:
                nc = c + (1.4142 if di and dj else 1.0)
                if nc < best.get(v, np.inf):
                    best[v], parent[v] = nc, u
                    heapq.heappush(q, (nc + h(v), nc, v))
    return None


def check(seed):
    v, r, _ = compare_planner(lambda occ, s, g, rng: astar(occ, s, g), seed)
    return outcome("planning success", v, r, "higher", notes="100 random maps; reference: the straight line is free")
