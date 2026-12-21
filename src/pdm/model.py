"""GBR point model + asymmetric conformalised quantile regression (CQR).

Point estimate : gradient-boosted regression trees (squared loss).
Interval       : two gradient-boosted quantile models (alpha/2, 1-alpha/2) whose bounds are
                 shifted by SEPARATE conformal corrections for the lower and upper side
                 (asymmetric CQR), calibrated on engines never used for training.
"""
from __future__ import annotations

import math

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor

from .config import CFG


def _conformal_q(scores: np.ndarray, level: float) -> float:
    """Finite-sample corrected empirical quantile: ceil((n+1)*level)/n."""
    n = len(scores)
    k = min(n, math.ceil((n + 1) * level))
    return float(np.sort(scores)[k - 1])


MONDRIAN_EDGES = np.array([30.0, 60.0, 100.0])      # predicted-RUL bin edges (cycles)


class GBRCQR:
    def __init__(self, alpha: float | None = None, seed: int = 0, cap: int | None = None, **params):
        m = CFG.model
        self.alpha = alpha or m.alpha
        self.seed = seed
        self.cap = cap or CFG.data.rul_cap
        self.params = dict(max_iter=m.max_iter, learning_rate=m.learning_rate,
                           max_leaf_nodes=m.max_leaf_nodes, min_samples_leaf=m.min_samples_leaf,
                           l2_regularization=m.l2_regularization)
        self.params.update(params)
        self.cal: dict | None = None

    def _hgb(self, **kw):
        return HistGradientBoostingRegressor(random_state=self.seed, early_stopping=False,
                                             **self.params, **kw)

    def fit(self, X, y):
        a = self.alpha
        self.point_ = self._hgb(loss="squared_error").fit(X, y)
        self.q_lo_ = self._hgb(loss="quantile", quantile=a / 2).fit(X, y)
        self.q_hi_ = self._hgb(loss="quantile", quantile=1 - a / 2).fit(X, y)
        return self

    # ---- calibration -------------------------------------------------------------------
    def calibrate(self, Xc, yc):
        a = self.alpha
        lo, hi = self.q_lo_.predict(Xc), self.q_hi_.predict(Xc)
        pt = self.point_.predict(Xc)
        e_lo, e_hi = lo - yc, yc - hi
        self.cal = {
            "n": int(len(yc)),
            "q_lo": _conformal_q(e_lo, 1 - a / 2),                      # asymmetric CQR, lower side
            "q_hi": _conformal_q(e_hi, 1 - a / 2),                      # asymmetric CQR, upper side
            "q_sym": _conformal_q(np.maximum(e_lo, e_hi), 1 - a),       # symmetric CQR
            "q_res": _conformal_q(np.abs(yc - pt), 1 - a),              # split conformal on residuals
        }
        # Mondrian (stage-conditional) variant: separate corrections per predicted-RUL bin.
        # Extension evaluated in E2 only; the deployed gate keeps the Part 1 asymmetric CQR.
        bins = np.digitize(pt, MONDRIAN_EDGES)
        self.cal["mondrian"] = {}
        for k in range(len(MONDRIAN_EDGES) + 1):
            m = bins == k
            if m.sum() >= 50:
                self.cal["mondrian"][k] = (_conformal_q(e_lo[m], 1 - a / 2), _conformal_q(e_hi[m], 1 - a / 2))
            else:
                self.cal["mondrian"][k] = (self.cal["q_lo"], self.cal["q_hi"])
        # width distribution on calibration engines -> used to derive the frozen gate threshold
        l, h = self.interval(Xc, "cqr_asym")
        self.cal["widths"] = (h - l).tolist()
        return self

    # ---- inference ---------------------------------------------------------------------
    def predict(self, X):
        return np.clip(self.point_.predict(X), 0, self.cap)

    def interval(self, X, mode: str = "cqr_asym"):
        lo, hi = self.q_lo_.predict(X), self.q_hi_.predict(X)
        if mode == "raw":
            l, h = lo, hi
        elif mode == "cqr_asym":
            l, h = lo - self.cal["q_lo"], hi + self.cal["q_hi"]
        elif mode == "cqr_mondrian":
            k = np.digitize(self.point_.predict(X), MONDRIAN_EDGES)
            ql = np.array([self.cal["mondrian"][i][0] for i in k])
            qh = np.array([self.cal["mondrian"][i][1] for i in k])
            l, h = lo - ql, hi + qh
        elif mode == "cqr_sym":
            l, h = lo - self.cal["q_sym"], hi + self.cal["q_sym"]
        elif mode == "split_conformal":
            pt = self.point_.predict(X)
            l, h = pt - self.cal["q_res"], pt + self.cal["q_res"]
        else:
            raise ValueError(mode)
        return np.clip(l, 0, self.cap), np.clip(np.maximum(h, l), 0, self.cap)

    def predict_all(self, X, mode: str = "cqr_asym"):
        p = self.predict(X)
        l, h = self.interval(X, mode)
        return p, np.minimum(l, p), np.maximum(h, p)  # point always inside its own interval


class PointGBR:
    """Point-only comparator (no interval): used as the plain 'AI baseline'."""

    def __init__(self, seed: int = 0, **params):
        m = CFG.model
        p = dict(max_iter=m.max_iter, learning_rate=m.learning_rate, max_leaf_nodes=m.max_leaf_nodes,
                 min_samples_leaf=m.min_samples_leaf, l2_regularization=m.l2_regularization)
        p.update(params)
        self.m = HistGradientBoostingRegressor(random_state=seed, early_stopping=False, **p)

    def fit(self, X, y):
        self.m.fit(X, y)
        return self

    def predict(self, X):
        return np.clip(self.m.predict(X), 0, CFG.data.rul_cap)
