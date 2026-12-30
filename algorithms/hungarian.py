"""Hungarian method: optimal assignment of robots to tasks."""
import numpy as np
from scipy.optimize import linear_sum_assignment

from classic_kit import outcome

INFO = dict(
    type="algorithm", family="task assignment",
    name="Hungarian assignment", paper="Kuhn, The Hungarian method for the assignment problem, 1955",
    function="interaction_coordination.multi_robot_coordination", nodes=["F01", "E03"], inputs="cost matrix (robots x tasks)",
    outputs="task index for each robot", origin="new", limits="one task per robot, needs at least as many tasks as robots; O(n^2 m)")


def hungarian(C):
    """Shortest augmenting paths with potentials; rows <= columns."""
    n, m = C.shape
    u, v, row, way = np.zeros(n + 1), np.zeros(m + 1), np.zeros(m + 1, int), np.zeros(m + 1, int)
    for i in range(1, n + 1):
        row[0], j0 = i, 0
        low, used = np.full(m + 1, np.inf), np.zeros(m + 1, bool)
        while True:
            used[j0] = True
            red = np.r_[np.inf, C[row[j0] - 1] - u[row[j0]] - v[1:]]
            better = ~used & (red < low)
            low[better], way[better] = red[better], j0
            j1 = int(np.argmin(np.where(used, np.inf, low)))
            d = low[j1]
            u[row[used]] += d
            v[used] -= d
            low[~used] -= d
            j0 = j1
            if row[j0] == 0:
                break
        while j0:
            row[j0], j0 = row[way[j0]], way[j0]
    out = np.empty(n, int)
    out[row[1:][row[1:] > 0] - 1] = np.nonzero(row[1:])[0]
    return out


def greedy(C):
    C, out = C.copy(), np.empty(len(C), int)
    for _ in range(len(C)):
        i, j = np.unravel_index(np.argmin(C), C.shape)
        out[i], C[i], C[:, j] = j, np.inf, np.inf
    return out


def fleet_costs(rng, robots=20, tasks=25):
    a, b = rng.uniform(0, 100, (robots, 2)), rng.uniform(0, 100, (tasks, 2))
    return np.linalg.norm(a[:, None] - b[None], axis=2)


def check(seed, n=100):
    rng, a, b, gap = np.random.default_rng(seed), [], [], 0.0
    for _ in range(n):
        C = fleet_costs(rng)
        i, h = np.arange(len(C)), hungarian(C)
        best = C[linear_sum_assignment(C)].sum()
        gap = max(gap, abs(C[i, h].sum() - best) if len(set(h)) == len(h) else np.inf)
        a.append(C[i, h].sum()), b.append(C[i, greedy(C)].sum())
    return outcome("mean travel distance of the fleet (m)", np.mean(a), np.mean(b), ok=gap < 1e-6,
                   notes=f"{n} problems, 20 robots and 25 tasks, largest difference to the SciPy optimum {gap:.0e}; reference: greedy")
