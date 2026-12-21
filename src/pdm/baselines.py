"""Non-AI comparators: a health-index threshold/trend rule and a fixed-schedule maintenance policy."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import CFG


class ThresholdTrendRule:
    """Health index (HI) = mean of signed z-scores of degrading sensors (EWM-smoothed).
    RUL = (HI_fail - HI_now) / recent HI slope  (linear extrapolation); clipped to [0, cap].
    This is the type of rule an engineer could write without ML."""

    def __init__(self, sensors, slope_win: int = 20, span: int = 10):
        self.sensors, self.win, self.span = sensors, slope_win, span

    def fit(self, train_df: pd.DataFrame):
        X = train_df[self.sensors]
        self.mu, self.sd = X.mean(), X.std().replace(0, 1)
        cor = pd.concat([train_df[s] for s in self.sensors], axis=1).corrwith(train_df["rul_cap"])
        self.sign = -np.sign(cor.to_numpy())          # negative correlation with RUL => increases with wear
        hi = self._hi(train_df)
        last = train_df.assign(hi=hi).groupby("engine_id").tail(1)["hi"]
        self.hi_fail = float(last.median())
        return self

    def _hi(self, df):
        z = ((df[self.sensors] - self.mu) / self.sd).to_numpy() * self.sign
        h = pd.Series(z.mean(axis=1), index=df.index)
        return h.groupby(df["engine_id"]).transform(lambda s: s.ewm(span=self.span, adjust=False).mean())

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        hi = self._hi(df).to_numpy()
        out = np.zeros(len(df))
        eng = df["engine_id"].to_numpy()
        for e in np.unique(eng):
            ix = np.where(eng == e)[0]
            h = hi[ix]
            for j, i in enumerate(ix):
                lo = max(0, j - self.win)
                slope = (h[j] - h[lo]) / max(j - lo, 1)
                out[i] = CFG.data.rul_cap if slope <= 1e-6 else (self.hi_fail - h[j]) / slope
        return np.clip(out, 0, CFG.data.rul_cap)


def fixed_schedule_policy(lives: np.ndarray, schedule: int):
    """Replace every engine at cycle `schedule` (or at failure if it fails first)."""
    lives = np.asarray(lives)
    failed = lives < schedule
    wasted = np.where(failed, 0, lives - schedule)
    return {"schedule": int(schedule), "failure_rate": float(failed.mean()), "mean_wasted_cycles": float(wasted.mean())}
