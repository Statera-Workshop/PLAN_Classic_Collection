"""D* Lite: repairs the last search when the robot discovers new obstacles."""
import heapq
import math

import numpy as np

from bench import MOVES, SQ2, free_cell, octile, rect_map, step_ok, strict_astar
from classic_kit import outcome

INFO = dict(
    type="algorithm", family="grid search",
    name="D* Lite", paper="Koenig & Likhachev, D* Lite, AAAI 2002", function="planning.path_motion_planning", nodes=["E09"],
    inputs="known map, robot cell, goal cell, newly blocked cells", outputs="next cell, path cost", origin="PLAN_Classic_DStarLite",
    limits="point robot on a grid; call changed() with every cell that changed")


class DStarLite:
    def __init__(self, g, s, t):
        self.map, self.s, self.last, self.t, self.km = g, s, s, t, 0.0
        self.g, self.rhs, self.q, self.key, self.expansions = {}, {t: 0.0}, [], {}, 0
        self.push(t)

    def calc(self, u):
        m = min(self.g.get(u, math.inf), self.rhs.get(u, math.inf))
        return round(m + octile(self.s, u) + self.km, 6), round(m, 6)     # equal keys must compare equal

    def push(self, u):
        self.key[u] = self.calc(u)
        heapq.heappush(self.q, (*self.key[u], u))

    def cost(self, a, b):
        d = (b[0] - a[0], b[1] - a[1])
        if self.map[a] or not step_ok(self.map, a, d):
            return math.inf
        return SQ2 if d[0] and d[1] else 1.0

    def neighbours(self, u):
        n, m = self.map.shape
        return [(u[0] + a, u[1] + b) for a, b in MOVES if 0 <= u[0] + a < n and 0 <= u[1] + b < m]

    def update(self, u):
        if u != self.t:
            self.rhs[u] = min((self.cost(u, v) + self.g.get(v, math.inf) for v in self.neighbours(u)), default=math.inf)
        if self.g.get(u, math.inf) != self.rhs.get(u, math.inf):
            self.push(u)
        else:
            self.key.pop(u, None)

    def solve(self):
        """Path cost from the robot cell to the goal."""
        while self.q:
            k1, k2, u = self.q[0]
            if self.key.get(u) != (k1, k2):                   # stale entry
                heapq.heappop(self.q)
                continue
            if (k1, k2) >= self.calc(self.s) and self.rhs.get(self.s, math.inf) == self.g.get(self.s, math.inf):
                break
            heapq.heappop(self.q)
            self.key.pop(u)
            if (k1, k2) < self.calc(u):
                self.push(u)
                continue
            self.expansions += 1
            if self.g.get(u, math.inf) > self.rhs.get(u, math.inf):
                self.g[u], todo = self.rhs[u], self.neighbours(u)
            else:
                self.g[u], todo = math.inf, self.neighbours(u) + [u]
            for v in todo:
                self.update(v)
        return self.rhs.get(self.s, math.inf)

    def next(self):
        return min(self.neighbours(self.s), key=lambda v: self.cost(self.s, v) + self.g.get(v, math.inf))

    def changed(self, cells):
        self.km += octile(self.last, self.s)
        self.last = self.s
        n, m = self.map.shape
        for u in {(r + a, c + b) for r, c in cells for a in (-1, 0, 1) for b in (-1, 0, 1)}:
            if 0 <= u[0] < n and 0 <= u[1] < m:
                self.update(u)


def check(seed, n=40):
    rng, ours, scratch, wrong, reached, i = np.random.default_rng(seed), 0, 0, 0, 0, 0
    while i < n:
        true = rect_map(rng)
        s, t = free_cell(rng, true), free_cell(rng, true)
        if octile(s, t) < 25 or not np.isfinite(strict_astar(true, s, t)[0]):
            continue
        known, (rr, cc) = np.zeros_like(true), np.indices(true.shape)

        def sense(p):
            new = true & ~known & (np.maximum(abs(rr - p[0]), abs(cc - p[1])) <= 5)
            known[new] = True
            return [tuple(map(int, x)) for x in np.argwhere(new)]
        sense(s)
        D, need = DStarLite(known, s, t), True
        for _ in range(2000):
            if need:
                c, (ca, na) = D.solve(), strict_astar(known, D.s, t)
                scratch += na
                wrong += not abs(c - ca) < 1e-6
            if D.s == t:
                break
            D.s = D.next()
            if true[D.s]:
                wrong += 1
                break
            new = sense(D.s)
            need = bool(new)
            if new:
                D.changed(new)
        ours, reached, i = ours + D.expansions, reached + (D.s == t), i + 1
    return outcome("cell expansions / A* from scratch", ours / scratch, 1.0, ok=wrong == 0 and reached == n,
                   notes=f"{n} unknown maps explored with a 5-cell sensor, goal reached {reached}/{n}, {wrong} cost "
                         "mismatches; reference: A* at every replan")
