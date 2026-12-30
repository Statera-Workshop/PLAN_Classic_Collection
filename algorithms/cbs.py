"""Conflict-Based Search: optimal collision-free paths for several robots on a grid."""
import heapq
import itertools
from collections import deque

import numpy as np

from classic_kit import outcome

INFO = dict(
    type="algorithm", family="multi-robot path planning",
    name="Conflict-Based Search", paper="Sharon et al., Conflict-based search for optimal multi-agent pathfinding, AIJ 2015",
    function="interaction_coordination.multi_robot_coordination", nodes=["F02"], inputs="grid, start and goal cell of each robot",
    outputs="one timed path per robot", origin="PLAN_Classic_CBS",
    limits="run time grows quickly with the number of conflicts; robots move one cell per step in lockstep")


N5 = [(0, 0), (-1, 0), (1, 0), (0, -1), (0, 1)]


def st_astar(g, h, s, t, vc, ec, tmax):
    last = max([k[1] for k in vc if k[0] == t], default=-1)
    q, seen, cnt = [(h[s], 0, 0, s, None)], set(), itertools.count(1)
    while q:
        f, _, k, u, par = heapq.heappop(q)
        if (u, k) in seen:
            continue
        seen.add((u, k))
        if u == t and k > last:
            p = [u]
            while par is not None:
                p.append(par[0])
                par = par[1]
            return p[::-1]
        if k >= tmax:
            continue
        for d in N5:
            v = (u[0] + d[0], u[1] + d[1])
            if not (0 <= v[0] < g.shape[0] and 0 <= v[1] < g.shape[1]) or g[v] or (v, k + 1) in vc \
                    or (u, v, k + 1) in ec or (v, k + 1) in seen:
                continue
            heapq.heappush(q, (k + 1 + h[v], next(cnt), k + 1, v, (u, par)))
    return None


def conflict(P):
    at = lambda p, k: p[min(k, len(p) - 1)]
    for k in range(max(map(len, P))):
        seen = {}
        for i, p in enumerate(P):
            u = at(p, k)
            if u in seen:
                return ("v", seen[u], i, u, k)
            seen[u] = i
        if k:
            mv = {(at(p, k - 1), at(p, k)): i for i, p in enumerate(P) if at(p, k - 1) != at(p, k)}
            for (a, b), i in mv.items():
                j = mv.get((b, a))
                if j is not None and i < j:
                    return ("e", i, j, (a, b), k)
    return None


def bfs(g, t):
    h, q = {t: 0}, deque([t])
    while q:
        u = q.popleft()
        for d in N5[1:]:
            v = (u[0] + d[0], u[1] + d[1])
            if 0 <= v[0] < g.shape[0] and 0 <= v[1] < g.shape[1] and not g[v] and v not in h:
                h[v] = h[u] + 1
                q.append(v)
    return h

def cbs(g, S, T, tmax=100, max_nodes=5000):
    """Returns (sum of costs, paths) or None."""
    n, H = len(S), [bfs(g, t) for t in T]
    root = [st_astar(g, H[a], S[a], T[a], set(), set(), tmax) for a in range(n)]
    cost, cnt = lambda P: sum(len(p) - 1 for p in P), itertools.count()
    q = [(cost(root), next(cnt), root, [set() for _ in S], [set() for _ in S])]
    for _ in range(max_nodes):
        if not q:
            return None
        c, _, P, V, E = heapq.heappop(q)
        cf = conflict(P)
        if cf is None:
            return c, P
        kind, a1, a2, w, t = cf
        for a in (a1, a2):  # forbid the conflict for one robot in each child
            V2, E2 = list(V), list(E)
            if kind == "v":
                V2[a] = V[a] | {(w, t)}
            else:
                E2[a] = E[a] | {(w if a == a1 else w[::-1]) + (t,)}
            p = st_astar(g, H[a], S[a], T[a], V2[a], E2[a], tmax)
            if p:
                P2 = P[:a] + [p] + P[a + 1:]
                heapq.heappush(q, (cost(P2), next(cnt), P2, V2, E2))
    return None


def valid(g, paths):
    """Independent check: no shared cell, no swap, unit steps, free cells."""
    n, T = len(paths), max(map(len, paths))
    X = np.array([p + [p[-1]] * (T - len(p)) for p in paths])
    return all(len({tuple(x) for x in X[:, j]}) == n for j in range(T)) and not any(
        (X[a, j] == X[b, j + 1]).all() and (X[b, j] == X[a, j + 1]).all()
        for j in range(T - 1) for a in range(n) for b in range(a)) \
        and (np.abs(np.diff(X, axis=1)).sum(2) <= 1).all() and not g[X[..., 0], X[..., 1]].any()


def check(seed, n=60, robots=8, size=12, max_nodes=1500):
    rng, won, ref, bad, i = np.random.default_rng(seed), 0, 0, 0, 0
    while i < n:
        g = rng.random((size, size)) < 0.15
        free = [tuple(map(int, c)) for c in np.argwhere(~g)]
        reach = bfs(g, free[0])
        comp = [c for c in free if c in reach]
        if len(comp) < 0.7 * len(free):
            continue
        S, T = ([comp[k] for k in rng.permutation(len(comp))[:robots]] for _ in range(2))
        i += 1
        ref += conflict([st_astar(g, bfs(g, t), s, t, set(), set(), 100) for s, t in zip(S, T)]) is None
        sol = cbs(g, S, T, max_nodes=max_nodes)
        if sol:
            good = valid(g, sol[1])
            won, bad = won + good, bad + (not good)
    return outcome("conflict-free solution rate", won / n, ref / n, "higher", ok=bad == 0,
                   notes=f"{n} problems, {robots} robots on {size} x {size} cells, {bad} invalid plans; reference: "
                         "independent shortest paths")
