"""RRT-Connect: two trees that grow towards each other, for robot-arm planning."""
import numpy as np

from bench import arm_free, arm_problem
from classic_kit import outcome

INFO = dict(
    type="algorithm", family="sampling-based planning",
    name="RRT-Connect", paper="Kuffner & LaValle, RRT-Connect: an efficient approach to single-query path planning, ICRA 2000",
    function="planning.path_motion_planning", nodes=["E11"], inputs="start and goal joints, collision test, joint limits",
    outputs="joint waypoints", origin="new (same problems as PLAN_Classic_OMPL)",
    limits="no path shortcutting and no time parametrisation; use OMPL or MoveIt 2 on a robot")


def rrt_connect(start, goal, free, lo, hi, rng, step=0.25, check_step=0.02, n=3000):
    def edge_free(a, b):
        k = int(np.ceil(np.abs(b - a).max() / check_step)) + 1
        return all(free(q) for q in np.linspace(a, b, k)[1:])

    def extend(T, x):
        """One step towards x: (index of the new node, reached) or (None, False)."""
        A = np.array(T[0])
        k = int(np.argmin(((A - x) ** 2).sum(1)))
        d = np.linalg.norm(x - A[k])
        new = x if d <= step else A[k] + (x - A[k]) / d * step
        if not edge_free(A[k], new):
            return None, False
        T[0].append(new), T[1].append(k)
        return len(T[0]) - 1, d <= step

    def branch(T, i):
        p = []
        while i != -1:
            p.append(T[0][i])
            i = T[1][i]
        return p
    a, b, swapped = ([np.array(start)], [-1]), ([np.array(goal)], [-1]), False
    for _ in range(n):
        i, _r = extend(a, rng.uniform(lo, hi, len(start)))
        if i is not None:
            j, there = extend(b, a[0][i])
            while j is not None and not there:                # greedy connection
                j, there = extend(b, a[0][i])
            if there:
                p, q = branch(a, i)[::-1], branch(b, j)
                path = p + q[1:]
                return path[::-1] if swapped else path
        a, b, swapped = b, a, not swapped
    return None


def check(seed, n=60):
    rng, won, ref, bad = np.random.default_rng(seed), 0, 0, 0
    for _ in range(n):
        s, g, obs = arm_problem(rng)
        ref += all(arm_free(q, obs) for q in np.linspace(s, g, 200))
        p = rrt_connect(s, g, lambda q: arm_free(q, obs, 0.02), -np.pi, np.pi, rng)
        if p:
            good = all(arm_free(q, obs) for u, w in zip(p, p[1:]) for q in np.linspace(u, w, 60))
            won += good and np.allclose(p[0], s) and np.allclose(p[-1], g)
            bad += not good
    return outcome("planning success", won / n, ref / n, "higher", ok=bad == 0,
                   notes=f"{n} problems, planar arm with 6 joints among 5 discs, {bad} invalid plans; reference: straight joint line")
