"""ORCA: reciprocal collision avoidance for many robots without communication.

The linear programs (lp1, lp2, lp3) are a Python port of the RVO2 library, Copyright University of North Carolina at
Chapel Hill, Apache License 2.0, https://github.com/snape/RVO2 (changed: Python, no static obstacles).
"""
import math

import numpy as np

from classic_kit import outcome

INFO = dict(
    type="algorithm", family="multi-robot path planning",
    name="ORCA", paper="van den Berg et al., Reciprocal n-body collision avoidance, ISRR 2011",
    function="interaction_coordination.multi_robot_coordination", nodes=["E10", "F02"],
    inputs="positions, velocities and preferred velocities of all robots", outputs="new velocities", origin="PLAN_Classic_ORCA",
    limits="holonomic discs, every robot must follow the same rule; no static obstacles in this file")


EPS = 1e-5


def det(a, b):
    return a[0] * b[1] - a[1] * b[0]


def lp1(L, k, R, opt, dirn, res):
    p, d = L[k]
    dp = p[0] * d[0] + p[1] * d[1]
    disc = dp * dp + R * R - (p[0] ** 2 + p[1] ** 2)
    if disc < 0:
        return False, res
    s = math.sqrt(disc)
    tl, tr = -dp - s, -dp + s
    for pi, di in L[:k]:
        den, num = det(d, di), det(di, (p[0] - pi[0], p[1] - pi[1]))
        if abs(den) <= EPS:
            if num < 0:
                return False, res
            continue
        t = num / den
        if den >= 0:
            tr = min(tr, t)
        else:
            tl = max(tl, t)
        if tl > tr:
            return False, res
    if dirn:
        t = tr if opt[0] * d[0] + opt[1] * d[1] > 0 else tl
    else:
        t = min(max(d[0] * (opt[0] - p[0]) + d[1] * (opt[1] - p[1]), tl), tr)
    return True, (p[0] + t * d[0], p[1] + t * d[1])


def lp2(L, R, opt, dirn):
    n = math.hypot(*opt)
    res = (opt[0] * R, opt[1] * R) if dirn else ((opt[0] / n * R, opt[1] / n * R) if n > R else opt)
    for i, (p, d) in enumerate(L):
        if det(d, (p[0] - res[0], p[1] - res[1])) > 0:
            ok, r = lp1(L, i, R, opt, dirn, res)
            if not ok:
                return i, res
            res = r
    return len(L), res


def lp3(L, start, R, res):
    dist = 0.0
    for i in range(start, len(L)):
        p, d = L[i]
        if det(d, (p[0] - res[0], p[1] - res[1])) > dist:
            P = []
            for pj, dj in L[:i]:
                de = det(d, dj)
                if abs(de) <= EPS:
                    if d[0] * dj[0] + d[1] * dj[1] > 0:
                        continue
                    pt = ((p[0] + pj[0]) / 2, (p[1] + pj[1]) / 2)
                else:
                    t = det(dj, (p[0] - pj[0], p[1] - pj[1])) / de
                    pt = (p[0] + t * d[0], p[1] + t * d[1])
                dd = (dj[0] - d[0], dj[1] - d[1])
                m = math.hypot(*dd)
                P.append((pt, (dd[0] / m, dd[1] / m)))
            k, r = lp2(P, R, (-d[1], d[0]), True)
            if k == len(P):
                res = r
            dist = det(d, (p[0] - res[0], p[1] - res[1]))
    return res


def orca_step(X, V, Vp, r, vmax, tau, dt):
    out = np.empty_like(V)
    for i in range(len(X)):
        L = []
        order = np.argsort(np.linalg.norm(X - X[i], axis=1))[1:11]
        for j in order:
            rp, rv = X[j] - X[i], V[i] - V[j]
            d2, R = rp @ rp, 2 * r
            if d2 > R * R:
                w = rv - rp / tau
                wl2, dp = w @ w, w @ rp
                if dp < 0 and dp * dp > R * R * wl2:
                    wl = math.sqrt(wl2)
                    uw = w / wl
                    d, u = (uw[1], -uw[0]), (R / tau - wl) * uw
                else:
                    leg = math.sqrt(d2 - R * R)
                    if det(rp, w) > 0:
                        d = ((rp[0] * leg - rp[1] * R) / d2, (rp[0] * R + rp[1] * leg) / d2)
                    else:
                        d = (-(rp[0] * leg + rp[1] * R) / d2, -(-rp[0] * R + rp[1] * leg) / d2)
                    u = (rv @ np.array(d)) * np.array(d) - rv
            else:
                w = rv - rp / dt
                wl = math.sqrt(w @ w) + 1e-12
                uw = w / wl
                d, u = (uw[1], -uw[0]), (R / dt - wl) * uw
            L.append((tuple(V[i] + 0.5 * u), tuple(d)))
        k, res = lp2(L, vmax, tuple(Vp[i]), False)
        out[i] = lp3(L, k, vmax, res) if k < len(L) else res
    return out


def check(seed, scenes=15, n=16, r=0.3, dt=0.1, vmax=1.2):
    rng, score, closest = np.random.default_rng(seed), {"orca": 0, "straight": 0}, np.inf
    for _ in range(scenes):
        a = np.linspace(0, 2 * np.pi, n, endpoint=False) + rng.uniform(-0.08, 0.08, n)
        X0 = 6 * np.c_[np.cos(a), np.sin(a)] + rng.uniform(-0.2, 0.2, (n, 2))
        for how in score:
            X, V, gap = X0.copy(), np.zeros((n, 2)), np.inf
            for _k in range(600):
                D = -X0 - X
                d = np.linalg.norm(D, axis=1, keepdims=True)
                want = D / np.maximum(d, 1e-9) * np.minimum(1.0, d / dt) + rng.normal(0, 1e-3, (n, 2))
                V = orca_step(X, V, want, r + 0.01, vmax, 4.0, dt) if how == "orca" else want
                X = X + V * dt
                gap = min(gap, float((np.linalg.norm(X[:, None] - X[None], axis=2) + 1e9 * np.eye(n)).min()))
                there = np.linalg.norm(-X0 - X, axis=1) < 0.15
                if there.all():
                    break
            score[how] += bool(there.all() and gap >= 2 * r)
            closest = min(closest, gap) if how == "orca" else closest
    return outcome("collision-free arrival rate (scenes)", score["orca"] / scenes, score["straight"] / scenes, "higher",
                   notes=f"{scenes} scenes, {n} robots cross a circle, smallest centre distance {closest:.3f} m (contact "
                         "0.6 m); reference: straight motion")
