"""Compare this collection with NetworkX, SciPy, TOPPRA, OMPL and statsmodels.   pip install -r requirements-check.txt"""
import sys

import numpy as np

import lib_kit


def grid(search):
    """Path length against NetworkX on the same grid graph."""
    def f():
        import networkx as nx
        import astar
        import dijkstra
        from bench import MOVES, planning_maps
        plan, worst = getattr({"astar": astar, "dijkstra": dijkstra}[search], search), 0.0
        cost = lambda p: sum(1.4142 if a[0] != b[0] and a[1] != b[1] else 1.0 for a, b in zip(p, p[1:]))
        for occ, s, g in planning_maps(20, 778):
            G = nx.Graph()
            for u in zip(*np.nonzero(~occ)):
                for d in MOVES:
                    v = (u[0] + d[0], u[1] + d[1])
                    if 0 <= v[0] < 64 and 0 <= v[1] < 64 and not occ[v]:
                        G.add_edge(u, v, weight=1.4142 if d[0] and d[1] else 1.0)
            worst = max(worst, abs(cost(plan(occ, s, g)) - nx.shortest_path_length(G, s, g, "weight")))
        return worst, 1e-6
    return f


def assignment(which):
    def f():
        from scipy.optimize import linear_sum_assignment
        from auction import auction
        from hungarian import fleet_costs, hungarian
        rng, worst, i = np.random.default_rng(777), 0.0, np.arange(20)
        for _ in range(100):
            C = fleet_costs(rng)
            t = hungarian(C) if which == "hungarian" else auction(C, 0.05)[0]
            worst = max(worst, C[i, t].sum() - C[linear_sum_assignment(C)].sum())
        return worst, 1e-6 if which == "hungarian" else 1.0   # the auction promises robots x eps
    return f


def timing():
    import toppra
    import toppra.algorithm as algo
    import toppra.constraint as con
    from scipy.interpolate import CubicSpline
    from topp_ra import topp_ra
    toppra.setup_logging("ERROR")
    rng, worst, lim = np.random.default_rng(777), 0.0, np.array([[-1.0, 1.0]] * 6)
    for _ in range(20):
        P = np.cumsum(rng.uniform(-1, 1, (6, 6)), 0)
        k = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
        _s, _x, t = topp_ra(CubicSpline(k, P), np.full(6, 2.0), np.full(6, 5.0))
        c = [con.JointVelocityConstraint(2 * lim), con.JointAccelerationConstraint(5 * lim, discretization_scheme=con.DiscretizationType.Interpolation)]
        ref = algo.TOPPRA(c, toppra.SplineInterpolator(k, P, "not-a-knot"), gridpoints=np.linspace(0, k[-1], 201)).compute_trajectory()
        worst = max(worst, abs(t[-1] / ref.duration - 1))
    return worst, 5e-3


def dubins_length():
    from ompl import base as ob
    from hybrid_astar import RMIN, dubins
    S, rng, worst = ob.DubinsStateSpace(RMIN), np.random.default_rng(777), 0.0
    b = ob.RealVectorBounds(2)
    b.setLow(-50), b.setHigh(50)
    S.setBounds(b)
    for _ in range(300):
        p, q = (np.r_[rng.uniform(-10, 10, 2), rng.uniform(-3.1, 3.1)] for _ in range(2))
        if np.linalg.norm(p[:2] - q[:2]) < 8.5:               # hybrid_astar.py uses the four CSC words only
            continue
        s = [S.allocState(), S.allocState()]
        for x, v in zip(s, (p, q)):
            x.setX(v[0]), x.setY(v[1]), x.setYaw(v[2])
        worst = max(worst, abs(dubins(p, q, RMIN)[0] - S.distance(*s)))
    return worst, 1e-6


def smoothing():
    from statsmodels.tsa.holtwinters import ExponentialSmoothing
    from exponential_smoothing import HoltWinters
    rng = np.random.default_rng(777)
    y = 20 + 8 * np.sin(np.arange(240) * 2 * np.pi / 24) + rng.normal(0, 1, 240)
    D, a, b, g = y[:240].reshape(10, 24), 0.1, 0.01, 0.2
    m = HoltWinters(y, 24, a, b, g)
    season = (D[:2] - D[:2].mean(1, keepdims=True)).mean(0)
    # our update takes the seasonal error from the new level, statsmodels from the old one: g (1 - a) gives the same recursion
    ref = ExponentialSmoothing(y, trend="add", seasonal="add", seasonal_periods=24, initialization_method="known", initial_level=D[0].mean(), initial_trend=0.0,
                               initial_seasonal=season).fit(smoothing_level=a, smoothing_trend=b, smoothing_seasonal=g * (1 - a), optimized=False)
    # hour 24 is left out: statsmodels takes an older seasonal value there
    return max(np.abs(np.array(m.err) - (y - ref.fittedvalues)).max(), np.abs(m.forecast(23) - ref.forecast(23)).max()), 1e-9


sys.exit(lib_kit.run([
    ("astar", "networkx", "path length (cells)", grid("astar")), ("dijkstra", "networkx", "path length (cells)", grid("dijkstra")),
    ("hungarian", "scipy", "total cost (m)", assignment("hungarian")), ("auction", "scipy", "extra cost (m)", assignment("auction")),
    ("topp_ra", "toppra", "relative duration", timing), ("hybrid_astar", "ompl", "Dubins length (m)", dubins_length),
    ("exponential_smoothing", "statsmodels", "errors of 240 h, forecast of 23 h (orders)", smoothing)]))
