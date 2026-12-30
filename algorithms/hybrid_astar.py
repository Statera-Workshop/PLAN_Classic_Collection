"""Hybrid A* for a car-like robot, with analytic Dubins expansion."""
import heapq
import itertools
import math

import numpy as np
from scipy.ndimage import distance_transform_edt
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra

from bench import SQ2, strict_astar
from classic_kit import outcome

INFO = dict(
    type="algorithm", family="grid search",
    name="Hybrid A*", paper="Dolgov et al., Path planning for autonomous vehicles in unknown semi-structured environments, IJRR 2010",
    function="planning.path_motion_planning", nodes=["E09", "E10"], inputs="occupancy grid, start pose, goal pose",
    outputs="drivable poses, forward and reverse", origin="PLAN_Classic_HybridAStar",
    limits="fixed car footprint of three discs (CAR); no smoothing; not every problem is solved within the node limit")


def mod2pi(a):
    return a % (2 * math.pi)


def dubins(q0, q1, R):
    """Shortest Dubins word: (length, [(type, length in radius units) x 3]) or None."""
    dx, dy = (q1[0] - q0[0]) / R, (q1[1] - q0[1]) / R
    d, th = math.hypot(dx, dy), math.atan2(dy, dx)
    a, b = mod2pi(q0[2] - th), mod2pi(q1[2] - th)
    sa, sb, ca, cb, cab = math.sin(a), math.sin(b), math.cos(a), math.cos(b), math.cos(a - b)
    W = []
    p2 = 2 + d * d - 2 * cab + 2 * d * (sa - sb)
    if p2 >= 0:
        t = math.atan2(cb - ca, d + sa - sb)
        W.append(("LSL", mod2pi(-a + t), math.sqrt(p2), mod2pi(b - t)))
    p2 = 2 + d * d - 2 * cab + 2 * d * (sb - sa)
    if p2 >= 0:
        t = math.atan2(ca - cb, d - sa + sb)
        W.append(("RSR", mod2pi(a - t), math.sqrt(p2), mod2pi(-b + t)))
    p2 = -2 + d * d + 2 * cab + 2 * d * (sa + sb)
    if p2 >= 0:
        p = math.sqrt(p2)
        t = math.atan2(-ca - cb, d + sa + sb) - math.atan2(-2, p)
        W.append(("LSR", mod2pi(-a + t), p, mod2pi(-mod2pi(b) + t)))
    p2 = -2 + d * d + 2 * cab - 2 * d * (sa + sb)
    if p2 >= 0:
        p = math.sqrt(p2)
        t = math.atan2(ca + cb, d - sa - sb) - math.atan2(2, p)
        W.append(("RSL", mod2pi(a - t), p, mod2pi(b - t)))
    x = (6 - d * d + 2 * cab + 2 * d * (sa - sb)) / 8
    if abs(x) <= 1:
        p = mod2pi(2 * math.pi - math.acos(x))
        t = mod2pi(a - math.atan2(ca - cb, d - sa + sb) + p / 2)
        W.append(("RLR", t, p, mod2pi(a - b - t + p)))
    x = (6 - d * d + 2 * cab + 2 * d * (sb - sa)) / 8
    if abs(x) <= 1:
        p = mod2pi(2 * math.pi - math.acos(x))
        t = mod2pi(-a - math.atan2(ca - cb, d + sa - sb) + p / 2)
        W.append(("LRL", t, p, mod2pi(mod2pi(b) - a - t + p)))
    for w in sorted(W, key=lambda w: w[1] + w[2] + w[3]):
        pts = sample_word(q0, w, R, 0.1)
        e = pts[-1]
        if math.hypot(e[0] - q1[0], e[1] - q1[1]) < 1e-3 and abs(math.sin((e[2] - q1[2]) / 2)) < 1e-3:
            return (w[1] + w[2] + w[3]) * R, pts  # words are verified by integration
    return None


def arc(q, k, s):
    """Pose after driving signed distance s with curvature k."""
    x, y, t = q
    if abs(k) < 1e-9:
        return x + s * math.cos(t), y + s * math.sin(t), t
    t2 = t + k * s
    return x + (math.sin(t2) - math.sin(t)) / k, y - (math.cos(t2) - math.cos(t)) / k, t2


def sample_word(q, w, R, ds):
    pts = [q]
    for c, L in zip(w[0], w[1:]):
        k, L = {"L": 1 / R, "R": -1 / R, "S": 0.0}[c], L * R
        n = max(1, int(math.ceil(L / ds)))
        q0 = pts[-1]
        pts += [arc(q0, k, L * (i + 1) / n) for i in range(n)]
    return pts


SIZE, RES, RMIN, CAR = 20.0, 0.25, 2.0, ((0.0, 0.55), (0.6, 0.55), (1.2, 0.55))  # CAR: disc offsets / radii


SIZE, RES, RMIN = 20.0, 0.25, 2.0  # map size (m), cell size (m), turning radius (m)
CAR = ((0.0, 0.55), (0.6, 0.55), (1.2, 0.55))  # disc offsets and radii (m)


class Clearance:
    def __init__(self, g):
        self.d = distance_transform_edt(np.pad(~g, 1, constant_values=False)) * RES
        self.rows, self.n = self.d.tolist(), self.d.shape[0]  # plain lists: faster for a few poses

    def free(self, pts):
        if len(pts) <= 40:
            n, D = self.n, self.rows
            for x, y, t in pts:
                c, s = math.cos(t), math.sin(t)
                for off, r in CAR:
                    i, j = math.floor((y + off * s) / RES) + 1, math.floor((x + off * c) / RES) + 1
                    if i < 0 or j < 0 or i >= n or j >= n or D[i][j] < r + RES:
                        return False
            return True
        p = np.asarray(pts, float)
        for off, r in CAR:
            x, y = p[:, 0] + off * np.cos(p[:, 2]), p[:, 1] + off * np.sin(p[:, 2])
            i, j = np.floor(y / RES).astype(int) + 1, np.floor(x / RES).astype(int) + 1
            n = self.d.shape[0]
            if (i < 0).any() or (j < 0).any() or (i >= n).any() or (j >= n).any():
                return False
            if (self.d[i, j] < r + RES).any():  # one cell of margin for the cell-centre distance
                return False
        return True


def exact_free(boxes, pts):
    """Independent check against the box geometry (no grid)."""
    p = np.asarray(pts, float)
    for off, r in CAR:
        x, y = p[:, 0] + off * np.cos(p[:, 2]), p[:, 1] + off * np.sin(p[:, 2])
        if (x < r).any() or (y < r).any() or (x > SIZE - r).any() or (y > SIZE - r).any():
            return False
        for x0, y0, x1, y1 in boxes:
            if (np.hypot(np.maximum(np.maximum(x0 - x, x - x1), 0), np.maximum(np.maximum(y0 - y, y - y1), 0))
                    < r).any():
                return False
    return True


def hybrid_astar(clr, s, t, max_exp=20000):
    n = clr.d.shape[0]
    ok = clr.d >= CAR[0][1]
    idx = np.arange(n * n).reshape(n, n)
    A, B, C = [], [], []
    for dr, dc, w in ((0, 1, 1), (1, 0, 1), (1, 1, SQ2), (1, -1, SQ2)):
        a = idx[:n - dr, max(0, -dc):n - max(0, dc)]
        b = idx[dr:, max(0, dc):n + min(0, dc)]
        m = ok.ravel()[a] & ok.ravel()[b]
        A.append(a[m]), B.append(b[m]), C.append(np.full(m.sum(), w * RES))
    G = coo_matrix((np.concatenate(C), (np.concatenate(A), np.concatenate(B))), (n * n, n * n)).tocsr()
    cell = lambda q: (int(q[1] / RES) + 1, int(q[0] / RES) + 1)
    h2 = dijkstra(G, directed=False, indices=idx[cell(t)]).reshape(n, n)
    h2 = (h2 * 0.95).tolist()
    H = lambda q: h2[int(q[1] / RES) + 1][int(q[0] / RES) + 1]
    key = lambda q: (int(q[0] / 0.5), int(q[1] / 0.5), int(mod2pi(q[2]) / math.radians(5)) % 72)
    prim = [(k / RMIN, d) for d in (1, -1) for k in (-1, -0.5, 0, 0.5, 1)]
    cnt = itertools.count()
    q = [(H(s), next(cnt), 0.0, s, 1, None, [s])]
    done, exp = set(), 0
    while q and exp < max_exp:
        f, _, g, u, dirn, par, seg = heapq.heappop(q)
        k = key(u) + (dirn,)
        if k in done:
            continue
        done.add(k)
        exp += 1
        node = (par, seg)
        if exp % 10 == 1:
            D = dubins(u, t, RMIN)
            if D and clr.free(D[1]):
                path = [D[1]]
                while node is not None:
                    path.append(node[1])
                    node = node[0]
                return [p for sg in path[::-1] for p in sg], exp
        for c, d in prim:
            sg = [arc(u, c, d * s_) for s_ in (0.25, 0.5, 0.75)]
            v = sg[-1]
            if not clr.free(sg) or H(v) == math.inf:
                continue
            ng = g + 0.75 * (1.0 if d > 0 else 2.0) + (1.0 if d != dirn else 0) + 0.05 * abs(c) * RMIN
            if key(v) + (d,) not in done:
                heapq.heappush(q, (ng + H(v), next(cnt), ng, v, d, node, sg))
    return None, exp


def problem(rng):
    """Random boxes with a start and goal pose that a disc robot can connect."""
    n = int(SIZE / RES)
    while True:
        g, boxes = np.zeros((n, n), bool), []
        for _ in range(7):
            w, h = rng.integers(4, 21, 2)
            r, c = rng.integers(0, n - 4, 2)
            r1, c1 = min(n, r + h), min(n, c + w)
            g[r:r1, c:c1] = True
            boxes.append((c * RES, r * RES, c1 * RES, r1 * RES))
        clr = Clearance(g)
        s, t = ((*rng.uniform(1.5, SIZE - 1.5, 2), rng.uniform(-math.pi, math.pi)) for _ in range(2))
        if math.hypot(s[0] - t[0], s[1] - t[1]) < 8 or not clr.free([s]) or not clr.free([t]):
            continue
        cs, ct = (tuple(int(v / RES) for v in (p[1], p[0])) for p in (s, t))
        if np.isfinite(strict_astar(clr.d[1:-1, 1:-1] < CAR[0][1] + RES, cs, ct)[0]):
            return boxes, clr, s, t


def drivable(boxes, path, t):
    P = np.array(path)
    step = np.hypot(*np.diff(P[:, :2], axis=0).T)
    turn = np.abs((np.diff(P[:, 2]) + np.pi) % (2 * np.pi) - np.pi)
    k = step > 1e-6
    return exact_free(boxes, path) and (turn[k] / step[k]).max() < 1.02 / RMIN and step.max() < 0.3 \
        and np.hypot(P[-1, 0] - t[0], P[-1, 1] - t[1]) < 1e-2


def check(seed, n=15):
    rng, won, ref, bad = np.random.default_rng(seed), 0, 0, 0
    for _ in range(n):
        boxes, clr, s, t = problem(rng)
        D = dubins(s, t, RMIN)
        ref += bool(D and exact_free(boxes, D[1]))
        path, _e = hybrid_astar(clr, s, t)
        good = path is not None and drivable(boxes, path, t)
        won, bad = won + good, bad + (path is not None and not good)
    return outcome("planning success", won / n, ref / n, "higher", ok=bad == 0,
                   notes=f"{n} problems, {bad} invalid plans; reference: the direct Dubins curve is free")
