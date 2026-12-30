"""Probabilistic roadmap with lazy edge checks."""
import heapq

import numpy as np

from bench import compare_planner, point_free, segment_free
from classic_kit import outcome

INFO = dict(
    type="algorithm", family="sampling-based planning",
    name="PRM", paper="Kavraki et al., Probabilistic roadmaps for path planning in high-dimensional configuration spaces, 1996",
    function="planning.path_motion_planning", nodes=["E09", "E11"], inputs="occupancy grid, start, goal", outputs="waypoints",
    origin="PLAN_Classic_PRM", limits="builds a new roadmap for each query; can miss narrow passages")


def prm(occ, s, g, rng, n=600, radius=10.0):
    pts = [np.array(s, float), np.array(g, float)]
    while len(pts) < n:
        x = rng.uniform(0, occ.shape[0] - 1, 2)
        if point_free(occ, x):
            pts.append(x)
    A = np.array(pts)
    D = np.linalg.norm(A[:, None] - A[None], axis=2)
    best, parent, q = {0: 0.0}, {0: None}, [(0.0, 0)]
    while q:
        c, u = heapq.heappop(q)
        if u == 1:
            p = [1]
            while parent[p[-1]] is not None:
                p.append(parent[p[-1]])
            return [A[i] for i in p[::-1]]
        if c > best[u]:
            continue
        for v in np.nonzero((D[u] < radius) & (D[u] > 0))[0]:
            nc = c + D[u, v]
            if nc < best.get(v, np.inf) and segment_free(occ, A[u], A[v]):
                best[v], parent[v] = nc, u
                heapq.heappush(q, (nc, v))
    return None


def check(seed):
    v, r, rel = compare_planner(prm, seed)
    return outcome("planning success", v, r, "higher",
                   notes=f"100 random maps, path length / A* = {rel:.3f}; reference: the straight line is free")
