"""Social force model: pedestrian motion with goals and mutual repulsion."""
import numpy as np

from classic_kit import outcome
from orca import orca_step

INFO = dict(
    type="algorithm", family="motion prediction",
    name="Social force model", paper="Helbing & Molnar, Social force model for pedestrian dynamics, Physical Review E 1995",
    function="prediction.trajectory_forecast", nodes=["E06", "F04"], inputs="positions, velocities and goals of all people", outputs="future positions",
    origin="new", limits="needs a guess of the goals; parameters differ between places; no groups and no walls in this file")


def acceleration(X, V, goal, speed, tau=0.5, A=4.0, B=0.35, radius=0.6, sight=0.3):
    """Pull to the goal and exponential repulsion, weaker from behind."""
    d = goal - X
    dist = np.linalg.norm(d, axis=1, keepdims=True)
    e = d / np.maximum(dist, 1e-9)
    pull = (speed[:, None] * e * np.minimum(1, dist) - V) / tau
    r = X[:, None] - X[None]
    q = np.linalg.norm(r, axis=2) + 1e9 * np.eye(len(X))
    n = r / q[..., None]
    w = sight + (1 - sight) * (1 - (n * e[:, None]).sum(2)) / 2
    side = np.stack([-n[..., 1], n[..., 0]], 2)               # small turn to one side: people do not stop head-on
    f = A * np.exp((radius - q) / B) * w
    return pull + (f[..., None] * (n + 0.3 * side)).sum(1)


def simulate(X, V, goal, speed, steps, dt=0.1):
    out = []
    for _ in range(steps):
        V = V + acceleration(X, V, goal, speed) * dt
        s = np.linalg.norm(V, axis=1, keepdims=True)
        V = V * np.minimum(1, 1.3 * speed[:, None] / np.maximum(s, 1e-9))
        X = X + V * dt
        out.append(X)
    return np.array(out)


def crossing(rng, n=12):
    """Two groups that meet head-on in a corridor of 4 m."""
    side = np.repeat([-1, 1], n // 2)
    while True:
        X = np.c_[side * rng.uniform(2, 7, n), rng.uniform(-2, 2, n)]
        if (np.linalg.norm(X[:, None] - X[None], axis=2) + 9 * np.eye(n)).min() > 0.8:
            return X, X * [-1, 1] + np.c_[-side * 4, np.zeros(n)], rng.uniform(1.0, 1.5, n)


def check(seed, n=60, dt=0.1, steps=80):
    """Share of person pairs closer than 0.5 m, and the error against another crowd model (ORCA)."""
    rng, close, err = np.random.default_rng(seed), [[], []], [[], []]
    for _ in range(n):
        X, goal, speed = crossing(rng)
        d = goal - X
        V = d / np.linalg.norm(d, axis=1, keepdims=True) * speed[:, None]
        paths = simulate(X, V, goal, speed, steps), X + V * np.arange(1, steps + 1)[:, None, None] * dt
        for p, c in zip(paths, close):
            q = np.linalg.norm(p[:, :, None] - p[:, None], axis=3) + 9 * np.eye(len(X))
            c.append((q.min(0) < 0.5).any(1).mean())
        if len(err[0]) < 5:
            T, U, Y = [], V.copy(), X.copy()
            for _k in range(steps):
                U = orca_step(Y, U, V, 0.3, 1.5, 2.0, dt)
                Y = Y + U * dt
                T.append(Y)
            for p, e in zip(paths, err):
                e.append(np.linalg.norm(p - np.array(T), axis=2).mean())
    v, r = np.mean(close[0]), np.mean(close[1])
    return outcome("people with a contact closer than 0.5 m", v, r,
                   notes=f"{n} simulated corridor meetings of 12 people; mean difference to an ORCA crowd {np.mean(err[0]):.2f} m (straight "
                         f"{np.mean(err[1]):.2f} m); not compared with recorded people; reference: everybody walks straight")
