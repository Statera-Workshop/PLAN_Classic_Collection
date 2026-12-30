"""Holt-Winters exponential smoothing: demand forecast with a level, a trend and a daily pattern."""
import numpy as np

from classic_kit import outcome, rms

INFO = dict(
    type="algorithm", family="demand forecast",
    name="Exponential smoothing (Holt-Winters)", paper="Winters, Forecasting sales by exponentially weighted moving averages, Management Science 1960",
    function="prediction.time_series_forecast", nodes=["F04", "F01"], inputs="past demand per time slot, slots per day", outputs="forecast for the next slots",
    origin="new", limits="one repeating pattern; needs several days of data; holidays and campaigns must be handled outside")


class HoltWinters:
    def __init__(self, y, season, a=0.05, b=0.005, g=0.15):
        y = np.asarray(y, float)
        k = len(y) // season
        self.a, self.b, self.g, self.n = a, b, g, season
        D = y[:k * season].reshape(k, season)
        self.level, self.trend = D[0].mean(), 0.0
        self.s = (D[:min(k, 2)] - D[:min(k, 2)].mean(1, keepdims=True)).mean(0)
        self.t, self.err = 0, []
        for v in y:
            self.update(v)

    def update(self, y):
        i, old = self.t % self.n, self.level
        self.err.append(y - (self.level + self.trend + self.s[i]))
        self.level = self.a * (y - self.s[i]) + (1 - self.a) * (self.level + self.trend)
        self.trend = self.b * (self.level - old) + (1 - self.b) * self.trend
        self.s[i] = self.g * (y - self.level) + (1 - self.g) * self.s[i]
        self.t += 1

    def forecast(self, steps):
        h = np.arange(1, steps + 1)
        return np.maximum(0, self.level + h * self.trend + self.s[(self.t + h - 1) % self.n])


def fit(y, season):
    """Smoothing factors with the smallest one-step error on the past data."""
    grid = [(a, b, g) for a in (0.01, 0.03, 0.1, 0.3) for b in (0.0, 0.003, 0.01) for g in (0.05, 0.15, 0.3)]
    return min((HoltWinters(y, season, *p) for p in grid), key=lambda m: rms(m.err[2 * season:]))


def check(seed, sites=20, days=14, slots=24):
    rng, a, b = np.random.default_rng(seed), [], []
    for _ in range(sites):
        t = np.arange((days + 1) * slots)
        peak, base = rng.uniform(8, 18, 2), rng.uniform(10, 30)
        day = sum(np.exp(-((t % slots - p) / 2.5) ** 2) for p in peak)
        y = rng.poisson(np.maximum(base * (0.3 + day) * (1 + rng.uniform(-0.01, 0.03) * t / slots), 0))
        past, future = y[:-slots], y[-slots:]
        a.append(np.abs(fit(past, slots).forecast(slots) - future).mean()), b.append(np.abs(past[-slots:] - future).mean())
    return outcome("mean error of the next day (orders per hour)", np.mean(a), np.mean(b),
                   notes=f"{sites} simulated sites with two daily peaks and a trend, {days} days of data; reference: same hour of the last day")
