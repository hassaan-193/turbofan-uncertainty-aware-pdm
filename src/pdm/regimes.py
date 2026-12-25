"""Operating conditions: which flight condition a record comes from, and sensor values on a per-condition scale.

FD001 and FD003 have one condition, so sensor values are used as they are. FD002 and FD004 have six: k-means on the
three operating settings finds them, and every sensor becomes a z-score within its condition (docs/protocol.md).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.cluster import KMeans

from .config import CFG

SETTINGS = ["op1", "op2", "op3"]
STD_FLOOR = 1e-6        # a sensor that is constant within a condition must not divide by zero


@dataclass
class Regimes:
    centroids: np.ndarray             # (k, 3) operating settings of each condition
    mean: np.ndarray | None = None    # (k, n_sensors) sensor mean per condition (not needed for one condition)
    std: np.ndarray | None = None     # (k, n_sensors) sensor standard deviation per condition

    @classmethod
    def fit(cls, df, sensors, k: int, seed: int = 0) -> "Regimes":
        """Find k conditions in the operating settings of df (the fit engines) and each sensor's statistics in them."""
        km = KMeans(n_clusters=k, n_init=10, random_state=seed).fit(df[SETTINGS].to_numpy(float))
        x = df[list(sensors)].to_numpy(float)
        mean = np.vstack([x[km.labels_ == i].mean(axis=0) for i in range(k)])
        std = np.vstack([x[km.labels_ == i].std(axis=0) for i in range(k)])
        return cls(km.cluster_centers_, mean, np.maximum(std, STD_FLOOR))

    @classmethod
    def single(cls, centre) -> "Regimes":
        """One condition at these operating settings; sensor values are left unchanged."""
        return cls(np.array([centre], dtype=float))

    @property
    def multi(self) -> bool:
        return len(self.centroids) > 1

    def assign(self, settings):
        """settings (n, 3) -> (labels, known): the nearest condition, and whether the record is close enough to it."""
        s = np.asarray(settings, dtype=float).reshape(-1, len(SETTINGS))
        diff = np.abs(s[:, None, :] - self.centroids[None, :, :])
        labels = np.argmin((diff ** 2).sum(axis=2), axis=1)
        known = np.all(diff[np.arange(len(s)), labels] <= np.array(CFG.regimes.tolerance), axis=1)
        return labels, known

    def transform(self, values, settings) -> np.ndarray:
        """values (n, n_sensors) -> z-scores within the nearest condition (unchanged for one condition). NaN stays NaN.

        The nearest condition is used even when a record is not `known`: check `assign` first."""
        v = np.array(values, dtype=float)
        if not self.multi:
            return v
        labels, _ = self.assign(settings)
        return (v - self.mean[labels]) / self.std[labels]

    def convert(self, df, sensors):
        """A copy of df with the sensor columns transformed (unchanged for one condition)."""
        out = df.copy()
        if self.multi:
            out[list(sensors)] = self.transform(df[list(sensors)].to_numpy(float), df[SETTINGS].to_numpy(float))
        return out
