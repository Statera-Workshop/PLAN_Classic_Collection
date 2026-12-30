"""Shared helpers of the PAI-SG classic collections. This file is identical in all eight repositories."""
import numpy as np

G = 9.81


def outcome(metric, value, reference, better="lower", ok=True, notes=""):
    """Result of one check. It passes when the value is finite, beats the reference and `ok` holds."""
    value, reference = float(value), float(reference)
    beats = value < reference if better == "lower" else value > reference
    return dict(metric=metric, value=value, reference=reference, better=better,
                passed=bool(np.isfinite(value) and beats and ok), notes=notes)


def rms(x):
    return float(np.sqrt(np.mean(np.square(x))))


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def rot2(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s], [s, c]])


def skew(w):
    return np.array([[0, -w[2], w[1]], [w[2], 0, -w[0]], [-w[1], w[0], 0.0]])


def so3_exp(w):
    a = np.linalg.norm(w)
    K = skew(w)
    if a < 1e-8:
        return np.eye(3) + K + K @ K / 2
    return np.eye(3) + np.sin(a) / a * K + (1 - np.cos(a)) / a ** 2 * K @ K


def so3_log(R):
    a = np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))
    v = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    if a < 1e-7:
        return v / 2
    if np.pi - a < 1e-5:                                    # near half a turn: axis from the symmetric part
        B = (R + np.eye(3)) / 2
        i = int(np.argmax(np.diag(B)))
        return a * B[i] / np.linalg.norm(B[i])
    return v * a / (2 * np.sin(a))


def so3_left_jacobian(w):
    a = np.linalg.norm(w)
    K = skew(w)
    if a < 1e-8:
        return np.eye(3) + K / 2
    return np.eye(3) + (1 - np.cos(a)) / a ** 2 * K + (a - np.sin(a)) / a ** 3 * K @ K


def rpy_to_R(r, p, y):
    cr, sr, cp, sp, cy, sy = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(y), np.sin(y)
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                     [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr], [-sp, cp * sr, cp * cr]])


def quat_mul(a, b):
    """Hamilton product, order (w, x, y, z)."""
    w, x, y, z = a
    W, X, Y, Z = b
    return np.array([w * W - x * X - y * Y - z * Z, w * X + x * W + y * Z - z * Y,
                     w * Y - x * Z + y * W + z * X, w * Z + x * Y - y * X + z * W])


def solve_qp(P, q, A, lo, hi, iters=400, rho=1.0, sigma=1e-6):
    """min 1/2 x'Px + q'x  s.t.  lo <= Ax <= hi, dense ADMM (operator splitting, Stellato et al. 2020).

    Small teaching solver: use OSQP, qpOASES or a similar library on a robot.
    """
    n, eq = len(q), np.isclose(lo, hi)
    r = np.where(eq, 1e3 * rho, rho)
    K = np.linalg.inv(P + sigma * np.eye(n) + (A.T * r) @ A)
    x, z, y = np.zeros(n), np.zeros(len(lo)), np.zeros(len(lo))
    for _ in range(iters):
        x = K @ (sigma * x - q + A.T @ (r * z - y))
        Ax = A @ x
        z = np.clip(Ax + y / r, lo, hi)
        y = y + r * (Ax - z)
    return x
