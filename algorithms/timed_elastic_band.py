"""Timed elastic band: optimises poses and time steps of a local trajectory together."""
import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix

from classic_kit import outcome, wrap

INFO = dict(
    type="algorithm", family="local planning",
    name="Timed elastic band", paper="Rosmann et al., Trajectory modification considering dynamic constraints of autonomous robots, ROBOTIK 2012",
    function="planning.path_motion_planning", nodes=["E10"], inputs="start and goal pose, disc obstacles, velocity and acceleration limits",
    outputs="timed poses and the speeds between them", origin="new",
    limits="local optimum: tries three first bands only; soft constraints, so check the result; too slow in Python for a control loop, use teb_local_planner")

V, W, AV, AW, ROBOT = 1.0, 1.5, 1.0, 3.0, 0.3


def band_residuals(z, s, g, obs, n):
    P = np.vstack([s, z[:3 * (n - 2)].reshape(-1, 3), g])
    dt = np.exp(z[3 * (n - 2):])
    d, a = np.diff(P[:, :2], axis=0), wrap(np.diff(P[:, 2]))
    c, sn = np.cos(P[:, 2]), np.sin(P[:, 2])
    side = (c[:-1] + c[1:]) * d[:, 1] - (sn[:-1] + sn[1:]) * d[:, 0]            # both poses on one circular arc
    ahead = (c[:-1] + c[1:]) * d[:, 0] / 2 + (sn[:-1] + sn[1:]) * d[:, 1] / 2
    v, w = ahead / dt, a / dt
    av, aw = np.diff(np.r_[0, v, 0]) / np.r_[dt[:1] / 2, (dt[1:] + dt[:-1]) / 2, dt[-1:] / 2] / 1.0, np.diff(w) / ((dt[1:] + dt[:-1]) / 2)
    over = lambda x, lim: np.maximum(np.abs(x) - 0.95 * lim, 0)
    M = np.vstack([P[1:-1, :2], (P[1:, :2] + P[:-1, :2]) / 2])
    near = np.maximum(0.1 - (np.linalg.norm(M[:, None] - obs[:, :2], axis=2) - obs[:, 2] - ROBOT), 0)
    return [0.15 * np.sqrt(dt), 30 * side, 10 * np.maximum(-ahead, 0), 4 * over(v, V), 4 * over(w, W), 1.5 * over(av, AV), 1.5 * over(aw, AW),
            20 * near[:n - 2].ravel(), 20 * near[n - 2:].ravel()]


def sparsity(n, m):
    """Which variables each residual depends on."""
    poses, S = 3 * (n - 2), []

    def block(rows):
        B = lil_matrix((len(rows), poses + n - 1), dtype=int)
        for r, (ps, ts) in enumerate(rows):
            for p in ps:
                if 1 <= p <= n - 2:
                    B[r, 3 * (p - 1):3 * p] = 1
            for t in ts:
                if 0 <= t < n - 1:
                    B[r, poses + t] = 1
        S.append(B)
    seg = [((k, k + 1), (k,)) for k in range(n - 1)]
    block([((), (k,)) for k in range(n - 1)])
    for _ in range(4):
        block(seg)
    block([((k - 1, k, k + 1), (k - 1, k)) for k in range(n)])
    block([((k - 1, k, k + 1), (k - 1, k)) for k in range(1, n - 1)])
    block([((k,), ()) for k in range(1, n - 1) for _ in range(m)])
    block([((k, k + 1), ()) for k in range(n - 1) for _ in range(m)])
    from scipy.sparse import vstack
    return vstack(S).tocsr()


def plan(s, g, obs, n=26):
    """Best of three first bands: straight, bent to the left, bent to the right. Returns poses, time steps, cost."""
    s, g, best = np.asarray(s, float), np.asarray(g, float), None
    g = np.r_[g[:2], s[2] + wrap(g[2] - s[2])]
    k, line, sp = np.linspace(0, 1, n)[:, None], g[:2] - s[:2], sparsity(n, len(obs))
    for bend in (0.0, 0.3, -0.3):
        P = s[:2] + k * line + bend * np.sin(np.pi * k) * np.array([-line[1], line[0]])
        d = np.diff(P, axis=0)
        th = np.unwrap(np.r_[s[2], np.arctan2(d[:, 1], d[:, 0])[1:], g[2]])
        dt = np.maximum(np.linalg.norm(d, axis=1) / (0.7 * V), 0.05)
        z = np.r_[np.c_[P, th][1:-1].ravel(), np.log(dt)]
        r = least_squares(lambda z: np.concatenate(band_residuals(z, s, g, obs, n)), z, jac_sparsity=sp, max_nfev=60, x_scale=1.0)
        if best is None or r.cost < best[2]:
            best = np.vstack([s, r.x[:3 * (n - 2)].reshape(-1, 3), g]), np.exp(r.x[3 * (n - 2):]), r.cost
    return best


def drive(P, dt, obs, sub=20):
    """Independent check: drive the arcs open loop. Returns end error, smallest clearance, largest use of the speed limits."""
    x, near, use = P[0].copy(), np.inf, 0.0
    for a, b, T in zip(P, P[1:], dt):
        w = wrap(b[2] - a[2]) / T
        m = a[2] + wrap(b[2] - a[2]) / 2
        v = (np.cos(m) * (b[0] - a[0]) + np.sin(m) * (b[1] - a[1])) / T
        use = max(use, abs(v) / V, abs(w) / W)
        for _ in range(sub):
            x = x + T / sub * np.array([v * np.cos(x[2] + w * T / sub / 2), v * np.sin(x[2] + w * T / sub / 2), w])
            near = min(near, (np.linalg.norm(obs[:, :2] - x[:2], axis=1) - obs[:, 2]).min() - ROBOT)
    return np.linalg.norm(x[:2] - P[-1, :2]), near, use


def check(seed, n=25):
    rng, won, ref, T, bound = np.random.default_rng(seed), 0, 0, [], []
    while len(bound) < n:
        s, g = np.r_[0, 0, rng.uniform(-0.8, 0.8)], np.r_[rng.uniform(5, 7), rng.uniform(-1.5, 1.5), rng.uniform(-0.8, 0.8)]
        obs = np.c_[rng.uniform(1.2, 4.5, 4), rng.uniform(-1.8, 1.8, 4), rng.uniform(0.2, 0.45, 4)]
        gap = np.linalg.norm(obs[:, None, :2] - obs[None, :, :2], axis=2) - obs[:, 2] - obs[:, None, 2] + 9 * np.eye(4)
        if gap.min() < 1.0 or min(np.linalg.norm(obs[:, :2] - p[:2], axis=1).min() for p in (s, g)) < 1.1:
            continue
        P, dt, _ = plan(s, g, obs)
        end, near, use = drive(P, dt, obs)
        good = end < 0.1 and near > 0 and use < 1.05
        won += good
        d = np.linalg.norm(g[:2] - s[:2])
        T += [dt.sum()] if good else []
        bound.append(d / V + V / AV)
        q = s[:2] + np.linspace(0, 1, 200)[:, None] * (g[:2] - s[:2])
        ref += (np.linalg.norm(q[:, None] - obs[:, :2], axis=2) - obs[:, 2]).min() > ROBOT
    return outcome("collision-free trajectories inside the limits", won / n, ref / n, "higher",
                   notes=f"{n} scenes with 4 disc obstacles, driven open loop, mean duration {np.mean(T) if T else np.nan:.1f} s (straight line "
                         f"{np.mean(bound):.1f} s); reference: straight line")
