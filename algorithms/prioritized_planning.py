"""Prioritized planning: robots plan one after the other around the paths that are already fixed."""
import numpy as np

from cbs import bfs, conflict, st_astar, valid
from classic_kit import outcome

INFO = dict(
    type="algorithm", family="multi-robot path planning",
    name="Prioritized planning", paper="Erdmann & Lozano-Perez, On multiple moving objects, Algorithmica 1987",
    function="interaction_coordination.multi_robot_coordination", nodes=["F02"], inputs="grid, start and goal cell of each robot",
    outputs="one timed path per robot", origin="new", limits="fast but not complete: some solvable problems fail for every tried order")


def prioritized(g, S, T, rng, tmax=80, tries=10):
    """Random priority orders until one works. Returns the paths or None."""
    n, H = len(S), [bfs(g, t) for t in T]
    for _ in range(tries):
        cells, edges, P = set(), set(), [None] * n
        for a in rng.permutation(n):
            p = st_astar(g, H[a], S[a], T[a], cells, edges, tmax)
            if p is None:
                break
            P[a] = p
            full = p + [p[-1]] * (tmax + 1 - len(p))          # the robot stays on its goal
            cells |= {(u, k) for k, u in enumerate(full)}
            edges |= {(v, u, k + 1) for k, (u, v) in enumerate(zip(full, full[1:])) if u != v}
        else:
            if conflict(P) is None:                           # also finds blocked start cells
                return P
    return None


def check(seed, n=40, robots=15, size=16):
    rng, won, ref, bad = np.random.default_rng(seed), 0, 0, 0
    for _ in range(n):
        while True:
            g = rng.random((size, size)) < 0.15
            free = [tuple(map(int, c)) for c in np.argwhere(~g)]
            reach = bfs(g, free[0])
            comp = [c for c in free if c in reach]
            if len(comp) > 0.7 * len(free):
                break
        S, T = ([comp[k] for k in rng.permutation(len(comp))[:robots]] for _ in range(2))
        ref += conflict([st_astar(g, bfs(g, t), s, t, set(), set(), 80) for s, t in zip(S, T)]) is None
        P = prioritized(g, S, T, rng)
        if P:
            good = valid(g, P)
            won, bad = won + good, bad + (not good)
    return outcome("conflict-free solution rate", won / n, ref / n, "higher", ok=bad == 0,
                   notes=f"{n} problems, {robots} robots on {size} x {size} cells, {bad} invalid plans; reference: independent shortest paths")
