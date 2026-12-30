"""Safe interval path planning: shortest arrival time between moving obstacles with known motion."""
import heapq

import numpy as np

from cbs import N5, bfs, st_astar
from classic_kit import outcome

INFO = dict(
    type="algorithm", family="multi-robot path planning",
    name="SIPP", paper="Phillips & Likhachev, SIPP: safe interval path planning for dynamic environments, ICRA 2011",
    function="planning.path_motion_planning", nodes=["E09", "F02"], inputs="grid, start, goal, timed paths of the other robots or reserved time slots",
    outputs="timed path with waiting", origin="new", limits="the motion of the obstacles must be known; one cell per step, robots stay at their last cell")


class Reservations:
    """Blocked times of cells and moves from the timed paths of others."""

    def __init__(self, paths, horizon):
        self.T, self.busy, self.moves = horizon, {}, set()
        for p in paths:
            full = p + [p[-1]] * (horizon + 1 - len(p))
            for k, u in enumerate(full[:horizon + 1]):
                self.busy.setdefault(u, set()).add(k)
            self.moves |= {(u, v, k + 1) for k, (u, v) in enumerate(zip(full, full[1:])) if u != v}

    def intervals(self, u):
        """Longest free time intervals [first, last] of a cell."""
        b = sorted(self.busy.get(u, ()))
        edge = [-1] + b + [self.T + 1]
        return [(a + 1, c - 1) for a, c in zip(edge, edge[1:]) if c - a > 1]


def sipp(g, s, t, res):
    """States are (cell, safe interval) with the earliest arrival. Returns the timed path or None, and the expansions."""
    h = bfs(g, t)
    if s not in h:
        return None, 0
    free, best, parent, done = {}, {}, {}, set()
    get = lambda u: free.setdefault(u, res.intervals(u))
    i0 = next((i for i, (a, b) in enumerate(get(s)) if a == 0), None)
    if i0 is None:
        return None, 0
    best[s, i0], q = 0, [(h[s], 0, s, i0)]
    while q:
        _, k, u, i = heapq.heappop(q)
        if (u, i) in done:
            continue
        done.add((u, i))
        if u == t and get(t)[i][1] >= res.T:                  # can stay at the goal
            p, state = [], (u, i)
            while state is not None:
                p.append((state[0], best[state]))
                state = parent.get(state)
            out = [p[-1][0]]
            for (v, kv) in p[-2::-1]:
                out += [out[-1]] * (kv - len(out)) + [v]
            return out, len(done)
        end = get(u)[i][1]
        for d in N5:
            v = (u[0] + d[0], u[1] + d[1])
            if v == u or v not in h:
                continue
            for j, (a, b) in enumerate(get(v)):
                for kv in range(max(a, k + 1), min(b, end + 1) + 1):           # earliest arrival inside both intervals
                    if (v, u, kv) not in res.moves:
                        if kv < best.get((v, j), np.inf):
                            best[v, j], parent[v, j] = kv, (u, i)
                            heapq.heappush(q, (kv + h[v], kv, v, j))
                        break
    return None, len(done)


def check(seed, n=60, size=16, others=12, T=120):
    rng, won, ref, wrong, tested = np.random.default_rng(seed), 0, 0, 0, 0
    while tested < n:
        g = rng.random((size, size)) < 0.15
        free = [tuple(map(int, c)) for c in np.argwhere(~g)]
        h0 = bfs(g, free[0])
        comp = [c for c in free if c in h0]
        if len(comp) < 0.7 * len(free):
            continue
        pick = lambda: comp[rng.integers(len(comp))]
        paths = []
        for _ in range(others):                               # others drive between three random cells
            a, b, c = pick(), pick(), pick()
            p = st_astar(g, bfs(g, b), a, b, set(), set(), T)
            paths.append(p + st_astar(g, bfs(g, c), b, c, set(), set(), T)[1:])
        s, t = pick(), pick()
        if h0[s] == h0[t] or any(p[0] == s or p[-1] == t for p in paths):
            continue
        res = Reservations(paths, T)
        safe = lambda p: all(k not in res.busy.get(u, ()) for k, u in enumerate(p)) and all((v, u, k + 1) not in res.moves for k, (u, v) in enumerate(zip(p, p[1:])))
        cells = {(u, k) for u, b in res.busy.items() for k in b}
        best = st_astar(g, bfs(g, t), s, t, cells, {(v, u, k) for u, v, k in res.moves}, T)       # full search in space and time
        p, _ = sipp(g, s, t, res)
        tested += 1
        wrong += (p is None) != (best is None) or (p is not None and (len(p) != len(best) or not safe(p)))
        won += p is not None and safe(p)
        ref += safe(st_astar(g, bfs(g, t), s, t, set(), set(), T))
    return outcome("safe arrival rate", won / n, ref / n, "higher", ok=wrong == 0,
                   notes=f"{n} problems with {others} moving robots, {wrong} differences in arrival time to a full space-time search; reference: "
                         "shortest path without looking at the others")
