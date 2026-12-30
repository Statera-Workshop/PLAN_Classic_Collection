"""Maps, grid helpers and validity checks used by the checks of this collection (not an algorithm)."""
import heapq

import numpy as np

SQ2 = 2 ** 0.5
MOVES = [(-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)]


# ---- 64 x 64 maps for the search and sampling planners
def planning_maps(n, seed):
    """Solvable problems (occupancy, start, goal), start and goal at least 25 cells apart."""
    from astar import astar
    rng, out = np.random.default_rng(seed), []
    while len(out) < n:
        occ = np.zeros((64, 64), bool)
        for _ in range(6):
            h, w = rng.integers(6, 18, 2)
            y, x = rng.integers(0, 64 - h), rng.integers(0, 64 - w)
            occ[y:y + h, x:x + w] = True
        free = np.argwhere(~occ)
        s, g = (tuple(int(v) for v in free[i]) for i in rng.choice(len(free), 2, replace=False))
        if np.hypot(s[0] - g[0], s[1] - g[1]) >= 25 and astar(occ, s, g):
            out.append((occ, s, g))
    return out


def point_free(occ, p):
    i, j = np.round(p).astype(int)
    return 0 <= i < occ.shape[0] and 0 <= j < occ.shape[1] and not occ[i, j]


def segment_free(occ, a, b):
    t = np.linspace(0, 1, 50)[:, None]
    p = np.round(np.asarray(a, float) * (1 - t) + np.asarray(b, float) * t).astype(int)
    return not occ[p[:, 0], p[:, 1]].any()


def path_length(p):
    return float(np.linalg.norm(np.diff(np.array(p, float), axis=0), axis=1).sum())


def compare_planner(plan, seed, n=100):
    """plan(occ, start, goal, rng) -> path or None. Success rate, straight-line rate, mean length / A*."""
    from astar import astar
    rng, won, straight, rel = np.random.default_rng(seed), 0, 0, []
    for occ, s, g in planning_maps(n, seed + 1):
        straight += segment_free(occ, s, g)
        p = plan(occ, s, g, rng)
        if p is not None and all(segment_free(occ, a, b) for a, b in zip(p, p[1:])):
            won += 1
            rel.append(path_length(p) / path_length(astar(occ, s, g)))
    return won / n, straight / n, float(np.mean(rel))


# ---- 48 x 48 maps and strict grid moves (no corner cutting)
def rect_map(rng, n=48, k=14, lo=3, hi=11):
    g = np.zeros((n, n), bool)
    for _ in range(k):
        h, w = rng.integers(lo, hi, 2)
        r, c = rng.integers(0, n - 3, 2)
        g[r:r + h, c:c + w] = True
    return g


def free_cell(rng, g):
    ids = np.argwhere(~g)
    return tuple(int(v) for v in ids[rng.integers(len(ids))])


def step_ok(g, a, d):
    """8-connected move from cell a by d: target free and no corner cutting."""
    r, c = a[0] + d[0], a[1] + d[1]
    if not (0 <= r < g.shape[0] and 0 <= c < g.shape[1]) or g[r, c]:
        return False
    return not (d[0] and d[1]) or not (g[a[0], c] or g[r, a[1]])


def octile(a, b):
    dr, dc = abs(a[0] - b[0]), abs(a[1] - b[1])
    return max(dr, dc) + (SQ2 - 1) * min(dr, dc)


def strict_astar(g, s, t):
    """Reference search with strict moves. Returns (cost or inf, expansions)."""
    q, best, done = [(octile(s, t), 0.0, s)], {s: 0.0}, set()
    while q:
        _, _, u = heapq.heappop(q)
        if u in done:
            continue
        done.add(u)
        if u == t:
            return best[u], len(done)
        for d in MOVES:
            if step_ok(g, u, d):
                v, c = (u[0] + d[0], u[1] + d[1]), best[u] + (SQ2 if d[0] and d[1] else 1.0)
                if c < best.get(v, np.inf) - 1e-12:
                    best[v] = c
                    heapq.heappush(q, (c + octile(v, t), -c, v))
    return np.inf, len(done)


# ---- planar arm with six joints among discs
def arm_free(q, obs, margin=0.0, link=0.5):
    a = np.cumsum(q)
    j = np.concatenate([[[0, 0]], np.cumsum(link * np.stack([np.cos(a), np.sin(a)], 1), 0)])
    f = np.linspace(0, 1, 6)[None, :, None]
    P = (j[:-1, None] * (1 - f) + j[1:, None] * f).reshape(-1, 2)
    return bool((np.linalg.norm(P[:, None] - obs[None, :, :2], axis=2) - obs[None, :, 2] > margin).all())


def arm_problem(rng):
    while True:
        rad, ang = rng.uniform(1.0, 2.6, 5), rng.uniform(-np.pi, np.pi, 5)
        obs = np.c_[rad * np.cos(ang), rad * np.sin(ang), rng.uniform(0.2, 0.4, 5)]
        a, b = rng.uniform(-2.6, 2.6, (2, 6)) * np.array([1.0, 0.6, 0.6, 0.6, 0.6, 0.6])
        if arm_free(a, obs, 0.05) and arm_free(b, obs, 0.05) and np.abs(a - b).max() >= 1.0:
            return a, b, obs
