"""Causal, versioned feature engineering (training and inference share this one function)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import CFG

SENSORS = list(CFG.data.sensors)
EWM_SPAN = 10
STD_WIN = 10
LAG = 10
BASE_N = 5


def feature_names(sensors=SENSORS) -> list[str]:
    names = []
    for kind in ("raw", "ewm", "std", "lag", "dbase"):
        names += [f"{s}_{kind}" for s in sensors]
    return names + ["cycle"]


def engineer(x: np.ndarray, kind: str = "full", cycles=None) -> np.ndarray:
    """x: (T, C) cleaned sensor history of ONE engine, oldest first. Returns (T, F).

    Every row only uses data up to and including that cycle (causal), so the last row of
    engineer(history) equals the training-time feature of that cycle (tested in tests/).
    cycles: the engine's own cycle numbers. Without them rows are assumed to be cycles 1..T.
    The healthy baseline is the first rows of x, so x must start early in the engine's life
    (the service refuses to show a RUL otherwise).
    kind='raw' is the plain "snapshot + cycle" variant (no engineered features).
    """
    x = np.asarray(x, dtype=float)
    T = len(x)
    cyc = (np.arange(1, T + 1) if cycles is None else np.asarray(cycles)).astype(float)[:, None]
    if kind == "raw":
        return np.hstack([x, cyc])
    df = pd.DataFrame(x)
    ewm = df.ewm(span=EWM_SPAN, adjust=False).mean().to_numpy()
    std = df.rolling(STD_WIN, min_periods=2).std().fillna(0.0).to_numpy()
    lag = x - x[np.maximum(np.arange(T) - LAG, 0)]
    csum = np.cumsum(x, axis=0)
    idx = np.minimum(np.arange(T), BASE_N - 1)          # mean of the first <=5 cycles (causal)
    base = csum[idx] / (idx + 1)[:, None]
    return np.hstack([x, ewm, std, lag, ewm - base, cyc])


def build_matrix(df: pd.DataFrame, sensors=SENSORS, target: str = "rul_cap", kind: str = "full"):
    """Return X, y (or None), meta DataFrame[engine_id, cycle] for all engines in df."""
    Xs, ys, metas = [], [], []
    for eid, g in df.groupby("engine_id", sort=True):
        g = g.sort_values("cycle")
        Xs.append(engineer(g[sensors].to_numpy(), kind, g["cycle"].to_numpy()))
        if target in g:
            ys.append(g[target].to_numpy(dtype=float))
        metas.append(g[["engine_id", "cycle"]])
    X = np.vstack(Xs)
    y = np.concatenate(ys) if ys else None
    return X, y, pd.concat(metas, ignore_index=True)
