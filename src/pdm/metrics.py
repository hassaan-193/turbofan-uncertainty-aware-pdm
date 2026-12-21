from __future__ import annotations

import numpy as np


def rmse(y, p):
    y, p = np.asarray(y, float), np.asarray(p, float)
    return float(np.sqrt(np.mean((p - y) ** 2)))


def mae(y, p):
    return float(np.mean(np.abs(np.asarray(p, float) - np.asarray(y, float))))


def phm08_score(y, p):
    """Asymmetric PHM08 score: late predictions (p>y) are penalised more heavily. Lower is better."""
    d = np.asarray(p, float) - np.asarray(y, float)
    return float(np.sum(np.where(d < 0, np.exp(-d / 13.0) - 1.0, np.exp(d / 10.0) - 1.0)))


def interval_metrics(y, lo, hi, tail_below: float | None = None):
    y, lo, hi = (np.asarray(a, float) for a in (y, lo, hi))
    inside = (y >= lo) & (y <= hi)
    out = {
        "picp": float(inside.mean()),
        "mpiw": float(np.mean(hi - lo)),
        "lower_violation": float(np.mean(y < lo)),   # truth shorter than lower bound: optimistic bound
        "upper_violation": float(np.mean(y > hi)),
    }
    return out


def bootstrap_ci(values, stat=np.mean, n=2000, seed=0, level=0.95):
    v = np.asarray(values, float)
    rng = np.random.default_rng(seed)
    stats = np.array([stat(v[rng.integers(0, len(v), len(v))]) for _ in range(n)])
    a = (1 - level) / 2
    return float(np.quantile(stats, a)), float(np.quantile(stats, 1 - a))


def mean_sd_ci(per_seed: list[float]):
    a = np.asarray(per_seed, float)
    sd = float(a.std(ddof=1)) if len(a) > 1 else 0.0
    return {"mean": float(a.mean()), "sd": sd, "min": float(a.min()), "max": float(a.max()),
            "values": [float(x) for x in a]}
