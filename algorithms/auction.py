"""Auction algorithm: robots bid for tasks until everyone is assigned."""
import numpy as np
from scipy.optimize import linear_sum_assignment

from classic_kit import outcome
from hungarian import fleet_costs, greedy

INFO = dict(
    type="algorithm", family="task assignment",
    name="Auction assignment", paper="Bertsekas, The auction algorithm: a distributed relaxation method for the assignment problem, 1988",
    function="interaction_coordination.multi_robot_coordination", nodes=["F01"], inputs="cost of each robot for each task",
    outputs="task index for each robot", origin="new",
    limits="one task per robot; the total cost is within robots x eps of the optimum; all prices start at zero")


def auction(C, eps=0.05):
    """Forward auction for rows <= columns. Each bid needs only the row of one robot and the prices."""
    n, m = C.shape
    price, owner, task, bids = np.zeros(m), np.full(m, -1), np.full(n, -1), 0
    open_ = list(range(n))
    while open_:
        i = open_.pop()
        value = -C[i] - price
        j = int(np.argmax(value))
        second = np.partition(value, -2)[-2]
        price[j] += value[j] - second + eps
        if owner[j] >= 0:
            task[owner[j]] = -1
            open_.append(int(owner[j]))
        owner[j], task[i], bids = i, j, bids + 1
    return task, bids


def check(seed, n=100, eps=0.05):
    rng, a, b, gap, rounds = np.random.default_rng(seed), [], [], 0.0, []
    for _ in range(n):
        C = fleet_costs(rng)
        i, (t, k) = np.arange(len(C)), auction(C, eps)
        gap = max(gap, C[i, t].sum() - C[linear_sum_assignment(C)].sum() if len(set(t)) == len(t) else np.inf)
        a.append(C[i, t].sum()), b.append(C[i, greedy(C)].sum()), rounds.append(k)
    return outcome("mean travel distance of the fleet (m)", np.mean(a), np.mean(b), ok=gap <= 20 * eps + 1e-9,
                   notes=f"{n} problems, 20 robots and 25 tasks, largest gap to the optimum {gap:.2f} m (bound {20 * eps:.2f} "
                         f"m), {np.mean(rounds):.0f} bids on average; reference: greedy")
