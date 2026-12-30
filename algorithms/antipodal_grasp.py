"""Antipodal grasp planning for a two-finger gripper from above."""
import numpy as np

from classic_kit import outcome, rot2

INFO = dict(
    type="algorithm", family="grasp planning",
    name="Antipodal grasp", paper="Nguyen, Constructing force-closure grasps, IJRR 1988", function="planning.grasp_planning", nodes=["E11", "E05"],
    inputs="object contour points with normals (top view), gripper opening, friction", outputs="ranked grasps: centre, angle, width", origin="new",
    limits="top view only; no arm reachability, finger width or object weight; needs a clean object outline")


def antipodal_grasps(P, N, width=0.10, mu=0.4, best=10):
    """Pairs of contour points whose connecting line lies inside both friction cones."""
    d = P[None] - P[:, None]
    w = np.linalg.norm(d, axis=2) + 1e-12
    u = d / w[..., None]
    a, b = -(u * N[:, None]).sum(2), (u * N[None]).sum(2)     # cosine between the closing direction and the inward normal
    lim, com = np.cos(np.arctan(mu)), P.mean(0)
    i, j = np.nonzero((a > lim) & (b > lim) & (w < width) & (np.arange(len(P))[:, None] < np.arange(len(P))))
    c = (P[i] + P[j]) / 2
    s = np.minimum(a, b)[i, j] - 3.0 * np.linalg.norm(c - com, axis=1) - 0.5 * w[i, j]
    k = np.argsort(-s)[:best]
    return [(c[m], float(np.arctan2(*u[i[m], j[m]][::-1])), float(w[i[m], j[m]])) for m in k]


def outline(rng):
    """Random convex or L-shaped part (corner points, counter-clockwise)."""
    if rng.random() < 0.5:
        a = np.sort(rng.uniform(0, 2 * np.pi, 6))
        while np.diff(np.r_[a, a[0] + 2 * np.pi]).max() > 2.2:
            a = np.sort(rng.uniform(0, 2 * np.pi, 6))
        V = np.stack([np.cos(a), np.sin(a)], 1) * rng.uniform([0.02, 0.03], [0.045, 0.07])
    else:
        L, H, t = rng.uniform(0.08, 0.15), rng.uniform(0.06, 0.12), rng.uniform(0.02, 0.04)
        V = np.array([[0, 0], [L, 0], [L, t], [t, t], [t, H], [0, H]])
    return (V - V.mean(0)) @ rot2(rng.uniform(0, 2 * np.pi)).T


def contour(V, step=0.003):
    P, N = [], []
    for a, b in zip(V, np.roll(V, -1, 0)):
        L = np.linalg.norm(b - a)
        s = np.arange(step / 2, L, step)[:, None] / L
        P.append(a + s * (b - a)), N.append(np.tile(np.array([b[1] - a[1], a[0] - b[0]]) / L, (len(s), 1)))
    return np.vstack(P), np.vstack(N)


def holds(V, centre, angle, width=0.10, mu=0.4):
    """Close the fingers along the line on the true outline: both contacts must lie inside the friction cone."""
    u, hit = np.array([np.cos(angle), np.sin(angle)]), []
    for a, b in zip(V, np.roll(V, -1, 0)):
        M = np.stack([u, a - b], 1)
        if abs(np.linalg.det(M)) > 1e-12:
            t, s = np.linalg.solve(M, a - centre)
            if 0 <= s <= 1:
                hit.append((t, np.array([b[1] - a[1], a[0] - b[0]]) / np.linalg.norm(b - a)))
    if len(hit) < 2:
        return False
    hit.sort(key=lambda h: h[0])
    (t0, n0), (t1, n1) = hit[0], hit[-1]
    lim = np.cos(np.arctan(mu))
    return max(-t0, t1) < width / 2 + 0.005 and -(u @ n0) > lim and u @ n1 > lim


def check(seed, n=400):
    rng, a, b = np.random.default_rng(seed), 0, 0
    for _ in range(n):
        V = outline(rng)
        P, N = contour(V)
        P, e = P + rng.normal(0, 0.001, P.shape), rng.normal(0, 0.08, len(P))
        N = np.stack([N[:, 0] * np.cos(e) - N[:, 1] * np.sin(e), N[:, 0] * np.sin(e) + N[:, 1] * np.cos(e)], 1)
        G = antipodal_grasps(P, N)
        a += bool(G) and holds(V, *G[0][:2])
        ax = np.linalg.svd(P - P.mean(0), full_matrices=False)[2][1]
        b += holds(V, P.mean(0), np.arctan2(ax[1], ax[0]))
    return outcome("stable grasps", a / n, b / n, "higher",
                   notes=f"{n} random convex and L-shaped parts with a noisy outline, friction 0.4; reference: across the short axis at the centre")
