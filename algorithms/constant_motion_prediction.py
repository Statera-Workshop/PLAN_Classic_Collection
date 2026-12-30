"""Motion prediction with constant velocity, constant acceleration, or constant turn rate."""
import numpy as np

from classic_kit import outcome

INFO = dict(
    type="algorithm", family="motion prediction",
    name="Constant-motion prediction", paper="Scholler et al., What the constant velocity model can teach us about pedestrian motion prediction, IEEE RA-L 2020",
    function="prediction.trajectory_forecast", nodes=["E06", "F04"], inputs="last positions of an object", outputs="future positions",
    origin="new (TRAJ_Baseline_KalmanCV stays the baseline for trajectory models)", limits="no intention, no interaction and no map; short horizons only")


def fit(track, dt, order):
    """Polynomial of the track with the time zero at the last sample."""
    t = (np.arange(len(track)) - len(track) + 1) * dt
    return np.linalg.lstsq(t[:, None] ** np.arange(order + 1), track, rcond=None)[0]


def predict(track, dt, steps, model="cv"):
    """track: n x 2. model: cv, ca or ctrv."""
    t = np.arange(1, steps + 1)[:, None] * dt
    if model == "ca":
        return t ** np.arange(3) @ fit(track, dt, 2)
    p, v = fit(track, dt, 1)
    if model == "cv":
        return p + v * t
    d = np.diff(track, axis=0)
    w = np.polyfit(np.arange(len(d)) * dt, np.unwrap(np.arctan2(d[:, 1], d[:, 0])), 1)[0] if np.linalg.norm(v) > 0.3 else 0.0
    s, a = np.linalg.norm(v), np.arctan2(v[1], v[0]) + w * (len(track) - 1) * dt / 2         # heading at the last sample
    if abs(w) < 1e-3:
        return p + v * t
    return track[-3:].mean(0) + d[-3:].mean(0) + s / w * np.c_[np.sin(a + w * t) - np.sin(a), np.cos(a) - np.cos(a + w * t)]


def tracks(rng, n, past=16, future=24, dt=0.125):
    """Straight, turning, braking and speeding objects at 0.5-2 m/s with position noise."""
    for _ in range(n):
        v, a, w = rng.uniform(0.5, 2.0), 0.0, 0.0
        kind = rng.integers(4)
        if kind == 1:
            w = rng.uniform(0.2, 0.6) * rng.choice([-1, 1])
        elif kind > 1:
            a = rng.uniform(0.1, 0.3) * (1 if kind == 3 else -1)
        th, p, P = rng.uniform(-3, 3), np.zeros(2), []
        for _k in range(past + future):
            P.append(p)
            p = p + dt * v * np.array([np.cos(th), np.sin(th)])
            v, th = max(0.0, v + a * dt), th + w * dt
        P = np.array(P)
        yield P[:past] + rng.normal(0, 0.03, (past, 2)), P[past:]


def check(seed, n=1000, dt=0.125):
    e = {k: [] for k in ("cv", "ca", "ctrv", "stand")}
    for past, future in tracks(np.random.default_rng(seed), n):
        for k in e:
            q = predict(past, dt, len(future), k) if k != "stand" else past[-1:]
            e[k].append(np.linalg.norm(q - future, axis=1).mean())
    m = {k: np.mean(v) for k, v in e.items()}
    return outcome("mean error over 3 s (m), constant velocity", m["cv"], m["stand"],
                   notes=f"{n} simulated tracks; constant acceleration {m['ca']:.2f} m, constant turn rate {m['ctrv']:.2f} m; reference: standing still")
