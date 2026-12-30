"""TOPP-RA: fastest timing of a given path under joint velocity and acceleration limits."""
import numpy as np
from scipy.interpolate import CubicSpline

from classic_kit import outcome

INFO = dict(
    type="algorithm", family="trajectory timing",
    name="TOPP-RA", paper="Pham & Pham, A new approach to time-optimal path parameterization based on reachability analysis, IEEE T-RO 2018",
    function="planning.path_motion_planning", nodes=["E10", "E11"], inputs="geometric path, velocity and acceleration limits per joint",
    outputs="duration, joint positions over time", origin="new",
    limits="jumps in the acceleration (no jerk limit) and no torque limits; keeps the path, so it must already be free of collisions")


def lp2(c, A, b):
    """max c.z s.t. A z <= b for two variables, by checking all corners. None when there is no solution."""
    i, j = np.triu_indices(len(A), 1)
    D = A[i, 0] * A[j, 1] - A[i, 1] * A[j, 0]
    k = np.abs(D) > 1e-12
    i, j, D = i[k], j[k], D[k]
    Z = np.stack([b[i] * A[j, 1] - A[i, 1] * b[j], A[i, 0] * b[j] - b[i] * A[j, 0]], 1) / D[:, None]
    Z = Z[(Z @ A.T <= b + 1e-8 * (1 + np.abs(b))).all(1)]
    return None if not len(Z) else Z[(Z @ c).argmax()]


def topp_ra(path, vmax, amax, n=200, v0=0.0, v1=0.0):
    """path: spline over s with derivatives, vmax, amax: limits per joint. Returns grid s, squared path speed x, time."""
    s = np.linspace(path.x[0], path.x[-1], n + 1)
    h, d1, d2 = s[1] - s[0], path(s, 1), path(s, 2)
    with np.errstate(divide="ignore"):
        cap = np.minimum((vmax / np.maximum(np.abs(d1), 1e-9)).min(1) ** 2, 1e6)

    def rows(i, lo, hi):
        """Variables: path acceleration u and squared speed x. The next x = x + 2 h u must lie in [lo, hi]."""
        a = np.c_[d1[i], d2[i]]
        e = np.c_[d1[i + 1] + 2 * h * d2[i + 1], d2[i + 1]]    # the same limits at the end of the grid cell
        A = np.vstack([a, -a, e, -e, [[0, 1], [0, -1], [2 * h, 1], [-2 * h, -1]]])
        return A, np.r_[amax, amax, amax, amax, cap[i], 0, hi, -lo]
    K = np.zeros((n + 1, 2))
    K[n] = v1 ** 2
    for i in range(n - 1, -1, -1):                            # speeds from which the end can still be reached
        A, b = rows(i, *K[i + 1])
        hi, lo = lp2(np.array([0, 1.0]), A, b), lp2(np.array([0, -1.0]), A, b)
        if hi is None:
            return None
        K[i] = max(lo[1], 0), hi[1]
    if not K[0, 0] - 1e-9 <= v0 ** 2 <= K[0, 1] + 1e-9:
        return None
    x = np.zeros(n + 1)
    x[0] = v0 ** 2
    for i in range(n):                                        # largest acceleration that stays inside
        A, b = rows(i, *K[i + 1])
        a, c = A[:, 0], b - A[:, 1] * x[i]
        u = np.min(c[a > 1e-12] / a[a > 1e-12])
        x[i + 1] = np.clip(x[i] + 2 * h * u, *K[i + 1])
    v = np.sqrt(np.maximum(x, 0))
    return s, x, np.r_[0, np.cumsum(2 * h / np.maximum(v[1:] + v[:-1], 1e-9))]


def sample(path, s, x, t, dt=0.002):
    """Joint positions at equal time steps (constant path acceleration inside every grid cell)."""
    T = np.arange(0, t[-1], dt)
    i = np.clip(np.searchsorted(t, T, "right") - 1, 0, len(s) - 2)
    u, v = (x[i + 1] - x[i]) / (2 * (s[1] - s[0])), np.sqrt(np.maximum(x[i], 0))
    return path(s[i] + v * (T - t[i]) + u * (T - t[i]) ** 2 / 2)


def one_scale(path, vmax, amax):
    """Reference: smooth start and stop along s, one time factor for the whole path."""
    k = np.linspace(0, 1, 2001)
    L = path.x[-1] - path.x[0]
    s, v, a = L * (10 * k ** 3 - 15 * k ** 4 + 6 * k ** 5), L * 30 * k ** 2 * (1 - k) ** 2, L * 60 * k * (1 - k) * (1 - 2 * k)
    q1, q2 = path(path.x[0] + s, 1), path(path.x[0] + s, 2)
    return max((np.abs(q1 * v[:, None]) / vmax).max(), np.sqrt((np.abs(q2 * v[:, None] ** 2 + q1 * a[:, None]) / amax).max()))


def check(seed, n=40, joints=6):
    rng, a, b, over, gap = np.random.default_rng(seed), [], [], 0.0, 0.0
    vmax, amax = np.full(joints, 2.0), np.full(joints, 5.0)
    for _ in range(n):
        P = np.cumsum(rng.uniform(-1, 1, (6, joints)), 0)
        path = CubicSpline(np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))], P)
        s, x, t = topp_ra(path, vmax, amax)
        q = sample(path, s, x, t)
        over = max(over, np.abs(np.diff(q, axis=0) / 0.002).max() / 2.0, np.quantile(np.abs(np.diff(q, 2, axis=0) / 0.002 ** 2), 0.999) / 5.0)
        a.append(t[-1]), b.append(one_scale(path, vmax, amax))
        d = rng.uniform(-3, 3, joints)                        # straight line: the optimum is known (trapezoidal speed)
        _, _, tl = topp_ra(CubicSpline([0, 0.5, 1], [0 * d, d / 2, d]), vmax, amax)
        m = np.abs(d).max()
        gap = max(gap, abs(tl[-1] / (m / 2 + 2 / 5 if m > 4 / 5 else 2 * np.sqrt(m / 5)) - 1))
    return outcome("mean duration (s)", np.mean(a), np.mean(b), ok=over < 1.05 and gap < 0.01,
                   notes=f"{n} joint paths with 6 waypoints, limits used {100 * over:.0f} %, largest difference to the known optimum on straight lines "
                         f"{100 * gap:.2f} %; reference: one time factor for a smooth start and stop")
