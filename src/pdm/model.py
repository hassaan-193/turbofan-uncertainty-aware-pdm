"""GBR point model + asymmetric conformalised quantile regression (CQR).

Point estimate : gradient-boosted regression trees (squared loss).
Interval       : two gradient-boosted quantile models whose bounds are shifted by separate conformal
                 corrections, calibrated on engines never used for training. The miscoverage budget is
                 split unequally (Robinson, IJPHM 2026): alpha/(1+r) below the lower bound and
                 alpha*r/(1+r) above the upper bound, so an over-optimistic RUL is the rarer error.
"""
from __future__ import annotations

import math

import numpy as np
from sklearn.ensemble import GradientBoostingRegressor

from .config import CFG


def _conformal_q(scores: np.ndarray, level: float) -> float:
    """Finite-sample corrected empirical quantile: ceil((n+1)*level)/n."""
    n = len(scores)
    k = min(n, math.ceil((n + 1) * level))
    return float(np.sort(scores)[k - 1])


MONDRIAN_EDGES = np.array([30.0, 60.0, 100.0])      # predicted-RUL bin edges (cycles)


class GBRCQR:
    def __init__(self, alpha: float | None = None, seed: int = 0, cap: int | None = None,
                 r: float | None = None, compare: bool = False):
        m = CFG.model
        self.alpha = alpha or m.alpha
        self.r = m.asymmetry_r if r is None else r
        self.alpha_lo = self.alpha / (1 + self.r)
        self.alpha_hi = self.alpha * self.r / (1 + self.r)
        self.seed = seed
        self.cap = cap or CFG.data.rul_cap
        self.compare = compare          # also fit equal-tail models (method comparison only)
        self.cal: dict | None = None

    def _quantile(self, q: float):
        return GradientBoostingRegressor(loss="quantile", alpha=q, random_state=self.seed, **vars(CFG.model.quantile))

    def fit(self, X, y):
        self.point_ = GradientBoostingRegressor(random_state=self.seed, **vars(CFG.model.point)).fit(X, y)
        self.q_lo_ = self._quantile(self.alpha_lo).fit(X, y)
        self.q_hi_ = self._quantile(1 - self.alpha_hi).fit(X, y)
        if self.compare:
            self.eq_lo_ = self._quantile(self.alpha / 2).fit(X, y)
            self.eq_hi_ = self._quantile(1 - self.alpha / 2).fit(X, y)
        return self

    # ---- calibration -------------------------------------------------------------------
    def calibrate(self, Xc, yc):
        a = self.alpha
        lo, hi = self.q_lo_.predict(Xc), self.q_hi_.predict(Xc)
        pt = self.point_.predict(Xc)
        e_lo, e_hi = lo - yc, yc - hi
        self.cal = {
            "n": int(len(yc)),
            "q_lo": _conformal_q(e_lo, 1 - self.alpha_lo),              # asymmetric CQR, lower side
            "q_hi": _conformal_q(e_hi, 1 - self.alpha_hi),              # asymmetric CQR, upper side
            "q_res": _conformal_q(np.abs(yc - pt), 1 - a),              # split conformal on residuals
        }
        if self.compare:
            l_eq, h_eq = self.eq_lo_.predict(Xc) - yc, yc - self.eq_hi_.predict(Xc)
            self.cal.update({"eq_lo": _conformal_q(l_eq, 1 - a / 2), "eq_hi": _conformal_q(h_eq, 1 - a / 2),
                             "q_sym": _conformal_q(np.maximum(l_eq, h_eq), 1 - a)})
        # Mondrian (stage-conditional) variant: separate corrections per predicted-RUL bin.
        # Extension evaluated in E2 only; the deployed gate uses the global asymmetric CQR.
        bins = np.digitize(pt, MONDRIAN_EDGES)
        self.cal["mondrian"] = {}
        for k in range(len(MONDRIAN_EDGES) + 1):
            m = bins == k
            if m.sum() >= 50:
                self.cal["mondrian"][k] = (_conformal_q(e_lo[m], 1 - self.alpha_lo), _conformal_q(e_hi[m], 1 - self.alpha_hi))
            else:
                self.cal["mondrian"][k] = (self.cal["q_lo"], self.cal["q_hi"])
        # width distribution on calibration engines -> used to derive the gate threshold
        l, h = self.interval(Xc, "cqr_asym")
        self.cal["widths"] = (h - l).tolist()
        return self

    # ---- inference ---------------------------------------------------------------------
    def predict(self, X):
        return np.clip(self.point_.predict(X), 0, self.cap)

    def interval(self, X, mode: str = "cqr_asym"):
        if mode in ("cqr_equal", "cqr_sym"):
            if not self.compare:
                raise ValueError(f"{mode} needs a model trained with compare=True")
            lo, hi = self.eq_lo_.predict(X), self.eq_hi_.predict(X)
            ql, qh = ((self.cal["eq_lo"], self.cal["eq_hi"]) if mode == "cqr_equal"
                      else (self.cal["q_sym"], self.cal["q_sym"]))
            l, h = lo - ql, hi + qh
        elif mode == "split_conformal":
            pt = self.point_.predict(X)
            l, h = pt - self.cal["q_res"], pt + self.cal["q_res"]
        else:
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
            else:
                raise ValueError(mode)
        return np.clip(l, 0, self.cap), np.clip(np.maximum(h, l), 0, self.cap)

    def predict_all(self, X, mode: str = "cqr_asym"):
        p = self.predict(X)
        l, h = self.interval(X, mode)
        return p, np.minimum(l, p), np.maximum(h, p)  # point always inside its own interval
