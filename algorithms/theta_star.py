"""Theta*: any-angle grid search with line-of-sight parents."""
import heapq
import math

import numpy as np

from bench import MOVES, free_cell, octile, rect_map, step_ok, strict_astar
from classic_kit import outcome

INFO = dict(
    type="algorithm", family="grid search",
    name="Theta*", paper="Nash et al., Theta*: any-angle path planning on grids, AAAI 2007",
    function="planning.path_motion_planning", nodes=["E09"], inputs="occupancy grid, start cell, goal cell",
    outputs="any-angle waypoints", origin="PLAN_Classic_ThetaStar", limits="point robot: inflate the map first; not strictly optimal")


def line_of_sight(g, a, b):
    """Every cell touched by the segment between two cell centres is free."""
    (r, c), (r1, c1) = a, b
    dr, dc = abs(r1 - r), abs(c1 - c)
    sr, sc, e = (1 if r1 > r else -1), (1 if c1 > c else -1), dr - dc
    for _ in range(dr + dc + 1):
        if g[r, c]:
            return False
        if (r, c) == (r1, c1):
            return True
        if e > 0:
            r, e = r + sr, e - 2 * dc
        elif e < 0:
            c, e = c + sc, e + 2 * dr
        else:                                                 # through a corner: both sides must be free
            if g[r + sr, c] or g[r, c + sc]:
                return False
            r, c, e = r + sr, c + sc, e + 2 * dr - 2 * dc
    return (r, c) == (r1, c1)


def theta_star(g, s, t):
    q, G, parent, done = [(math.dist(s, t), s)], {s: 0.0}, {s: s}, set()
    while q:
        _, u = heapq.heappop(q)
        if u in done:
            continue
        done.add(u)
        if u == t:
            p = [u]
            while parent[p[-1]] != p[-1]:
                p.append(parent[p[-1]])
            return G[t], p[::-1]
        for d in MOVES:
            v = (u[0] + d[0], u[1] + d[1])
            if not step_ok(g, u, d) or v in done:
                continue
            w = parent[u] if line_of_sight(g, parent[u], v) else u
            c = G[w] + math.dist(w, v)
            if c < G.get(v, math.inf) - 1e-12:
                G[v], parent[v] = c, w
                heapq.heappush(q, (c + math.dist(v, t), v))
    return math.inf, []


def check(seed, n=200):
    rng, ratio, bad = np.random.default_rng(seed), [], 0
    while len(ratio) < n:
        g = rect_map(rng)
        s, t = free_cell(rng, g), free_cell(rng, g)
        ref = strict_astar(g, s, t)[0]
        if octile(s, t) < 15 or not np.isfinite(ref):
            continue
        c, p = theta_star(g, s, t)
        bad += not p
        for a, b in zip(p, p[1:]):                            # independent check by dense sampling
            f = np.linspace(a, b, int(math.dist(a, b) * 20) + 2) + 0.5 - 1e-9
            bad += bool(g[np.floor(f[:, 0]).astype(int), np.floor(f[:, 1]).astype(int)].any())
        ratio.append(c / ref)
    return outcome("path length / grid A*", np.mean(ratio), 1.0, ok=bad == 0,
                   notes=f"{n} random maps, {bad} unsolved maps or blocked segments; reference: 8-connected A*")
