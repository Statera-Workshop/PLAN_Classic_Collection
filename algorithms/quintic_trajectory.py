"""Minimum-jerk (quintic) trajectory through waypoints, scaled to velocity and acceleration limits."""
import numpy as np

from classic_kit import outcome

INFO = dict(
    type="algorithm", family="trajectory timing",
    name="Quintic trajectory", paper="Flash & Hogan, The coordination of arm movements, J. Neuroscience 1985",
    function="planning.path_motion_planning", nodes=["E10", "E11"], inputs="waypoints, velocity and acceleration limits",
    outputs="position, velocity, acceleration over time", origin="new",
    limits="no obstacle check between the waypoints; the segment times are proportional, not optimal")


def quintic(p0, v0, a0, p1, v1, a1, T):
    """Coefficients c0..c5 (rows) of the minimum-jerk segment between two full states."""
    c = [p0, v0, a0 / 2]
    A = np.array([[T ** 3, T ** 4, T ** 5], [3 * T ** 2, 4 * T ** 3, 5 * T ** 4], [6 * T, 12 * T ** 2, 20 * T ** 3]])
    b = np.array([p1 - (p0 + v0 * T + a0 / 2 * T * T), v1 - (v0 + a0 * T), a1 - a0])
    return np.vstack([c, np.linalg.solve(A, b)])


def evaluate(c, t, d=0):
    k = np.arange(len(c))
    f = np.array([np.prod(np.arange(i, i - d, -1)) if i >= d else 0 for i in k])
    return (f * np.asarray(t)[:, None] ** np.maximum(k - d, 0)) @ c


def plan(P, vmax, amax, samples=200):
    """Rest-to-rest trajectory through the rows of P. Returns [(coefficients, duration)]."""
    P = np.asarray(P, float)
    T = np.maximum(np.linalg.norm(np.diff(P, axis=0), axis=1), 1e-6) / vmax
    z = np.zeros(P.shape[1])
    for _ in range(30):
        V = [z] + [(P[i + 1] - P[i - 1]) / (T[i - 1] + T[i]) for i in range(1, len(P) - 1)] + [z]
        S = [(quintic(P[i], V[i], z, P[i + 1], V[i + 1], z, T[i]), T[i]) for i in range(len(T))]
        peak = [max(np.linalg.norm(evaluate(c, np.linspace(0, t, samples), d), axis=1).max() for c, t in S) for d in (1, 2)]
        s = max(peak[0] / vmax, np.sqrt(peak[1] / amax))
        if abs(s - 1) < 1e-6:
            break
        T = T * s
    return S


def peak_jerk(S):
    """Largest jerk seen at 1 kHz, jumps of the acceleration included."""
    acc = np.vstack([evaluate(c, np.arange(0, t, 1e-3), 2) for c, t in S])
    acc = np.vstack([0 * acc[:1], acc, 0 * acc[:1]])
    return np.linalg.norm(np.diff(acc, axis=0), axis=1).max() / 1e-3


def cubic(P, S):
    """Cubic Hermite segments with the same waypoints, velocities and times."""
    out = []
    for i, (c, T) in enumerate(S):
        v0, v1, d = c[1], evaluate(c, [T], 1)[0], P[i + 1] - P[i]
        out.append((np.vstack([P[i], v0, (3 * d / T - 2 * v0 - v1) / T, (v0 + v1 - 2 * d / T) / T ** 2, 0 * d, 0 * d]), T))
    return out


def check(seed, n=50, vmax=1.0, amax=2.0):
    rng, a, b, over, miss = np.random.default_rng(seed), [], [], 0.0, 0.0
    for _ in range(n):
        P = np.cumsum(rng.uniform(-1, 1, (6, 3)) + [0.5, 0, 0], axis=0)
        S = plan(P, vmax, amax)
        for i, (c, T) in enumerate(S):
            t = np.linspace(0, T, 400)
            over = max(over, np.linalg.norm(evaluate(c, t, 1), axis=1).max() / vmax, np.linalg.norm(evaluate(c, t, 2), axis=1).max() / amax)
            miss = max(miss, np.abs(evaluate(c, [T])[0] - P[i + 1]).max())
        a.append(peak_jerk(S)), b.append(peak_jerk(cubic(P, S)))
    return outcome("mean peak jerk (m/s^3)", np.mean(a), np.mean(b), ok=over < 1.01 and miss < 1e-9,
                   notes=f"{n} paths with 6 waypoints, limits used {100 * over:.0f} %; reference: cubic segments with the same times")
