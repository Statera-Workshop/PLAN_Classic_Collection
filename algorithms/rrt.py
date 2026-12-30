"""Rapidly-exploring random tree."""
import numpy as np

from bench import compare_planner, point_free, segment_free
from classic_kit import outcome

INFO = dict(
    type="algorithm", family="sampling-based planning",
    name="RRT", paper="LaValle, Rapidly-exploring random trees, 1998", function="planning.path_motion_planning",
    nodes=["E09", "E11"], inputs="occupancy grid, start, goal", outputs="waypoints", origin="PLAN_Classic_RRT",
    limits="paths are not short: smooth them or use RRT*; no proof that a path does not exist")


def rrt(occ, s, g, rng, star=False, n=3000, step=3.0, radius=6.0):
    """star=True adds parent choice and rewiring (RRT*) and uses the whole sample budget."""
    V, P, C, goal, last = [np.array(s, float)], [-1], [0.0], np.array(g, float), None
    for _ in range(n):
        x = goal if rng.random() < 0.05 else rng.uniform(0, occ.shape[0] - 1, 2)
        A = np.array(V)
        k = int(np.argmin(((A - x) ** 2).sum(1)))
        d = x - A[k]
        nd = np.linalg.norm(d)
        new = A[k] + (d / nd * min(step, nd) if nd > 0 else 0)
        if not point_free(occ, new) or not segment_free(occ, A[k], new):
            continue
        parent, cost = k, C[k] + np.linalg.norm(new - A[k])
        near = np.nonzero(((A - new) ** 2).sum(1) < radius ** 2)[0] if star else []
        for m in near:
            c = C[m] + np.linalg.norm(new - A[m])
            if c < cost and segment_free(occ, A[m], new):
                parent, cost = m, c
        V.append(new), P.append(parent), C.append(cost)
        i = len(V) - 1
        for m in near:                                        # rewire the neighbours through the new node
            c = cost + np.linalg.norm(A[m] - new)
            if c < C[m] and segment_free(occ, new, A[m]):
                P[m], C[m] = i, c
        if np.linalg.norm(new - goal) < step and segment_free(occ, new, goal):
            if last is None or cost + np.linalg.norm(new - goal) < C[last] + np.linalg.norm(V[last] - goal):
                last = i
            if not star:
                break
    if last is None:
        return None
    p, i = [goal], last
    while i != -1:
        p.append(V[i])
        i = P[i]
    return p[::-1]


def check(seed):
    v, r, rel = compare_planner(rrt, seed)
    return outcome("planning success", v, r, "higher",
                   notes=f"100 random maps, path length / A* = {rel:.3f}; reference: the straight line is free")
