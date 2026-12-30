"""PIBT: one-step coordination of a large fleet with priority inheritance and backtracking."""
import numpy as np

from cbs import N5, bfs
from classic_kit import outcome

INFO = dict(
    type="algorithm", family="multi-robot path planning",
    name="PIBT", paper="Okumura et al., Priority inheritance with backtracking for iterative multi-agent path finding, AIJ 2022",
    function="interaction_coordination.multi_robot_coordination", nodes=["F02"], inputs="grid, robot cells, goal distances, priorities",
    outputs="next cell of every robot", origin="new",
    limits="every robot reaches its goal only on maps without dead ends; robots move one cell per step in lockstep")


def pibt_step(g, Q, H, priority, rng):
    """Q: cells, H: distance table to the goal of every robot. Returns the next cells without conflicts."""
    n, new = len(Q), [None] * len(Q)
    at, taken = {q: i for i, q in enumerate(Q)}, {}

    def plan(i, pusher):
        C = [(Q[i][0] + a, Q[i][1] + b) for a, b in N5]
        C = [c for c in C if c in H[i]]
        C.sort(key=lambda c: (H[i][c], c in at, rng.random()))
        for c in C:
            if c in taken or (pusher is not None and c == Q[pusher]):
                continue
            new[i], taken[c] = c, i
            j = at.get(c)
            if j is not None and j != i and new[j] is None and not plan(j, i):
                continue                                      # the robot there cannot leave (and now holds the cell)
            return True
        new[i], taken[Q[i]] = Q[i], i
        return False
    for i in sorted(range(n), key=lambda i: -priority[i]):
        if new[i] is None:
            plan(i, None)
    return new


def blocking_step(g, Q, H, priority, rng):
    """Reference: every robot takes its shortest path and waits when the cell is not free."""
    new, busy = list(Q), set(Q)
    for i in sorted(range(len(Q)), key=lambda i: -priority[i]):
        c = min((c for c in ((Q[i][0] + a, Q[i][1] + b) for a, b in N5) if c in H[i]), key=lambda c: (H[i][c], rng.random()))
        if c not in busy:
            busy.remove(Q[i]), busy.add(c)
            new[i] = c
    return new


def warehouse():
    g = np.zeros((17, 22), bool)
    for r in range(2, 15, 3):
        for c in (2, 8, 14):
            g[r:r + 2, c:c + 5] = True                        # shelves with aisles of one cell between them
    return g


def operate(step, seed, robots=50, steps=300):
    """Robots get a new random goal whenever they arrive. Returns finished tasks and conflicts."""
    rng, g = np.random.default_rng(seed), warehouse()
    free = [tuple(map(int, c)) for c in np.argwhere(~g)]
    table = {c: bfs(g, c) for c in free}
    Q = [free[k] for k in rng.permutation(len(free))[:robots]]
    G, pr, done, bad = [free[k] for k in rng.integers(len(free), size=robots)], rng.random(robots), 0, 0
    for _ in range(steps):
        N = step(g, Q, [table[t] for t in G], pr, rng)
        at = {q: i for i, q in enumerate(Q)}
        bad += len(set(N)) < robots or any(g[c] for c in N) or any(at.get(N[i], i) != i and N[at[N[i]]] == Q[i] for i in range(robots))
        Q, pr = N, pr + 1
        for i in range(robots):
            if Q[i] == G[i]:
                G[i], pr[i], done = free[rng.integers(len(free))], rng.random(), done + 1
    return done, bad


def check(seed, n=3):
    a, b = ([operate(f, [seed, i]) for i in range(n)] for f in (pibt_step, blocking_step))
    return outcome("finished transport tasks", np.mean([x for x, _ in a]), np.mean([x for x, _ in b]), "higher", ok=sum(x for _, x in a) == 0,
                   notes=f"{n} warehouse runs, 50 robots, 300 steps, {sum(x for _, x in a)} steps with a conflict; reference: shortest path and wait")
