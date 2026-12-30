"""Sequential single-item auction: several tasks per robot, one task sold in every round."""
import numpy as np

from classic_kit import outcome

INFO = dict(
    type="algorithm", family="task assignment",
    name="Sequential single-item auction", paper="Lagoudakis et al., Auction-based multi-robot routing, RSS 2005",
    function="interaction_coordination.multi_robot_coordination", nodes=["F01"], inputs="robot and task positions", outputs="ordered task list of every robot",
    origin="new", limits="straight-line travel, no deadlines, no battery and no capacity; good but not optimal")


def tour_length(start, order, tasks):
    p = np.vstack([start, tasks[order]]) if len(order) else start[None]
    return float(np.linalg.norm(np.diff(p, axis=0), axis=1).sum())


def cheapest_insertion(start, order, k, tasks):
    """Extra way when task k is put at the best place of the tour."""
    old = tour_length(start, order, tasks)
    return min((tour_length(start, order[:i] + [k] + order[i:], tasks) - old, i) for i in range(len(order) + 1))


def sequential_auction(robots, tasks):
    plans, open_ = [[] for _ in robots], set(range(len(tasks)))
    bids = {(r, k): cheapest_insertion(robots[r], plans[r], k, tasks) for r in range(len(robots)) for k in open_}
    while open_:
        (r, k), (_, i) = min(((a, b) for a, b in bids.items() if a[1] in open_), key=lambda x: x[1][0])
        plans[r].insert(i, k)
        open_.remove(k)
        for j in open_:                                       # only the winner has to bid again
            bids[r, j] = cheapest_insertion(robots[r], plans[r], j, tasks)
    return plans


def nearest_robot(robots, tasks):
    """Reference: tasks in order of arrival, each to the robot that is nearest at the end of its list."""
    pos, plans = robots.copy(), [[] for _ in robots]
    for k, t in enumerate(tasks):
        r = int(np.linalg.norm(pos - t, axis=1).argmin())
        plans[r].append(k)
        pos[r] = t
    return plans


def check(seed, n=60, robots=5, tasks=25):
    rng, a, b, ok = np.random.default_rng(seed), [], [], True
    for _ in range(n):
        R, T = rng.uniform(0, 100, (robots, 2)), rng.uniform(0, 100, (tasks, 2))
        for f, out in ((sequential_auction, a), (nearest_robot, b)):
            P = f(R, T)
            ok &= sorted(sum(P, [])) == list(range(tasks))
            out.append(sum(tour_length(r, p, T) for r, p in zip(R, P)))
    return outcome("total travel distance (m)", np.mean(a), np.mean(b), ok=ok,
                   notes=f"{n} problems, {robots} robots and {tasks} tasks, every task assigned once; reference: nearest robot in order of arrival")
