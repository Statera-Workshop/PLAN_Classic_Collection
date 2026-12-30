"""Mixed-integer task assignment: deadlines, robot abilities, order of tasks, battery and charging."""
import itertools

import numpy as np
from scipy.optimize import LinearConstraint, milp

from classic_kit import outcome

INFO = dict(
    type="algorithm", family="task assignment",
    name="MILP task assignment", paper="Gerkey & Mataric, A formal analysis and taxonomy of task allocation in multi-robot systems, IJRR 2004",
    function="interaction_coordination.multi_robot_coordination", nodes=["F01"],
    inputs="robots (position, abilities, battery), tasks (position, needed ability, duration, deadline), order rules", outputs="task list and start times of every robot",
    origin="new", limits="for about 10 tasks at a time: the run time grows very quickly; charging only before the first task; HiGHS solver of SciPy")

LATE = 5.0                                                    # one second of delay costs as much as five seconds of driving


def solve(p, time_limit=20):
    """p: see problem(). Returns tours, charge flags, cost, or None."""
    R, N, D, S = len(p["start"]), len(p["pos"]), p["D"], p["S"]
    arcs = [(r, i, j) for r in range(R) for i in range(-1, N) for j in range(N) if i != j and p["able"][r, j] and (i < 0 or p["able"][r, i])]
    A = len(arcs)
    nz = A + R + 2 * N                                        # arcs, charge flags, start times, delays
    ch, t, late = A, A + R, A + R + N
    way = lambda r, i, j: S[r, j] if i < 0 else D[i, j]
    c = np.zeros(nz)
    c[:A], c[ch:ch + R], c[late:] = [way(*a) for a in arcs], 0.01 * p["T_charge"], LATE
    rows, lo, hi, M = [], [], [], p["horizon"]

    def add(terms, a, b):
        v = np.zeros(nz)
        for i, x in terms:
            v[i] += x
        rows.append(v), lo.append(a), hi.append(b)
    for j in range(N):
        add([(k, 1) for k, a in enumerate(arcs) if a[2] == j], 1, 1)              # every task exactly once
        add([(late + j, 1), (t + j, -1)], p["dur"][j] - p["due"][j], np.inf)
    for r in range(R):
        add([(k, 1) for k, a in enumerate(arcs) if a[0] == r and a[1] < 0], 0, 1)
        for i in range(N):                                    # leave a task only when this robot did it, and only once
            add([(k, 1) for k, a in enumerate(arcs) if a[0] == r and a[2] == i] + [(k, -1) for k, a in enumerate(arcs) if a[0] == r and a[1] == i], 0, np.inf)
        add([(k, way(*a) + p["dur"][a[2]]) for k, a in enumerate(arcs) if a[0] == r] + [(ch + r, -p["full"] + p["battery"][r])], -np.inf, p["battery"][r])
    for k, (r, i, j) in enumerate(arcs):
        if i < 0:
            add([(t + j, 1), (ch + r, -p["T_charge"]), (k, -M)], S[r, j] - M, np.inf)
        else:
            add([(t + j, 1), (t + i, -1), (k, -M)], p["dur"][i] + D[i, j] - M, np.inf)
    for i, j in p["order"]:
        add([(t + j, 1), (t + i, -1)], p["dur"][i], np.inf)
    ub = np.r_[np.ones(A + R), np.full(2 * N, M)]
    s = milp(c, integrality=np.r_[np.ones(A + R), np.zeros(2 * N)], bounds=(0, ub), constraints=LinearConstraint(np.array(rows), lo, hi),
             options=dict(time_limit=time_limit, mip_rel_gap=1e-4))
    if s.x is None:
        return None
    nxt, tours = {(r, i): j for k, (r, i, j) in enumerate(arcs) if s.x[k] > 0.5}, []
    for r in range(R):
        tour, i = [], -1
        while (r, i) in nxt:
            i = nxt[r, i]
            tour.append(i)
        tours.append(tour)
    return tours, s.x[ch:ch + R] > 0.5, s.status == 0


def evaluate(p, tours, charge):
    """Independent simulation of the plan: driving + weighted delay, or None when a rule is broken."""
    R, N, start, drive = len(tours), len(p["pos"]), {}, 0.0
    if sorted(sum(tours, [])) != list(range(N)):
        return None
    clock, use = [p["T_charge"] * charge[r] for r in range(R)], [0.0] * R
    at, todo, before = [-1] * R, [list(x) for x in tours], {j: i for i, j in p["order"]}
    while any(todo):
        for r in range(R):                                    # next robot whose task is allowed to start
            if todo[r] and before.get(todo[r][0], -1) in list(start) + [-1]:
                break
        else:
            return None
        j = todo[r].pop(0)
        w = p["S"][r, j] if at[r] < 0 else p["D"][at[r], j]
        b = before.get(j)
        start[j] = max(clock[r] + w, start[b] + p["dur"][b] if b is not None else 0)
        clock[r], at[r], drive, use[r] = start[j] + p["dur"][j], j, drive + w, use[r] + w + p["dur"][j]
        if not p["able"][r, j]:
            return None
    if any(use[r] > (p["full"] if charge[r] else p["battery"][r]) + 1e-6 for r in range(R)):
        return None
    return drive + LATE * sum(max(0, start[j] + p["dur"][j] - p["due"][j]) for j in range(N)) + 0.01 * p["T_charge"] * sum(charge)


def greedy(p):
    """Reference: tasks by deadline, each to the able robot that gives the lowest cost at the end of its list."""
    R, tours, charge = len(p["start"]), None, None
    first = {j: i for i, j in p["order"]}
    order = sorted(range(len(p["pos"])), key=lambda j: (p["due"][j]))
    order.sort(key=lambda j: j in first)
    tours, charge = [[] for _ in range(R)], p["battery"] < 0.5 * p["full"]
    for j in order:
        best = None
        for r in range(R):
            if p["able"][r, j]:
                T = [x + [j] * (k == r) for k, x in enumerate(tours)]
                sub = sorted(sum(T, []))
                q = dict(p, pos=p["pos"][sub], D=p["D"][np.ix_(sub, sub)], S=p["S"][:, sub], dur=p["dur"][sub], due=p["due"][sub], able=p["able"][:, sub],
                         order=[(sub.index(a), sub.index(b)) for a, b in p["order"] if a in sub and b in sub])
                c = evaluate(q, [[sub.index(k) for k in x] for x in T], charge)
                if c is not None and (best is None or c < best[0]):
                    best = c, T
        if best is None:
            return None
        tours = best[1]
    return tours, charge


def problem(rng, robots=3, tasks=7):
    start, pos = rng.uniform(0, 100, (robots, 2)), rng.uniform(0, 100, (tasks, 2))
    able = rng.random((robots, tasks)) < 0.7
    able[rng.integers(robots, size=tasks), np.arange(tasks)] = True
    dist = lambda a, b: np.linalg.norm(a[:, None] - b[None], axis=2)              # speed 1 m/s
    return dict(start=start, pos=pos, able=able, S=dist(start, pos), D=dist(pos, pos), dur=rng.uniform(10, 30, tasks), due=rng.uniform(60, 320, tasks),
                battery=rng.uniform(80, 400, robots), full=600.0, T_charge=60.0, order=[tuple(int(k) for k in rng.permutation(tasks)[:2])], horizon=1500.0)


def brute_force(p):
    """All plans of a small problem."""
    R, N, best = len(p["start"]), len(p["pos"]), np.inf
    for perm in itertools.permutations(range(N)):
        for cut in itertools.combinations_with_replacement(range(N + 1), R - 1):
            c = (0, *cut, N)
            T = [list(perm[a:b]) for a, b in zip(c, c[1:])]
            for f in itertools.product((False, True), repeat=R):
                v = evaluate(p, T, f)
                best = v if v is not None and v < best else best
    return best


def check(seed, n=8):
    rng, a, b, bad, gap = np.random.default_rng(seed), [], [], 0, 0.0
    for _ in range(4):                                        # proof on small problems
        p = problem(rng, 2, 4)
        s, best = solve(p), brute_force(p)
        v = evaluate(p, s[0], s[1]) if s else np.inf
        gap = max(gap, 0.0 if v == best else abs(v - best) / best)
    while len(a) < n:
        p = problem(rng)
        g = greedy(p)
        if g is None:
            continue
        s = solve(p)
        v = evaluate(p, s[0], s[1]) if s else None
        bad += v is None
        a.append(v if v is not None else 1e9), b.append(evaluate(p, *g))
    return outcome("mean cost (s driving + 5 x delay)", np.mean(a), np.mean(b), ok=bad == 0 and gap < 1e-3,
                   notes=f"{n} problems, 3 robots, 7 tasks with deadlines, abilities, one order rule and batteries; difference to all possible plans on 4 "
                         f"small problems {100 * gap:.2f} %; reference: greedy by deadline")
