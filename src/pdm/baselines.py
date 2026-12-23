"""Comparators: the published GBR-CQR method, a health-index threshold/trend rule and a fixed schedule."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats as sps
from sklearn.decomposition import PCA
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.model_selection import KFold, RandomizedSearchCV
from sklearn.preprocessing import StandardScaler

from .config import CFG
from .model import _conformal_q

WINDOW = 30


def _lempel_ziv(x: np.ndarray, bins: int = 5) -> float:
    edges = np.linspace(x.min(), x.max(), bins + 1)[1:-1]
    s = "".join(map(str, np.searchsorted(edges, x)))
    seen, i, ln = set(), 0, 1
    while i + ln <= len(s):
        if s[i:i + ln] in seen:
            ln += 1
        else:
            seen.add(s[i:i + ln])
            i, ln = i + ln, 1
    return len(seen) / len(s)


def window_features(w: np.ndarray) -> list[float]:
    """Statistics of one sensor over one window (the paper's Table 2, computed without TSFresh).
    Left out: the augmented Dickey-Fuller test (needs statsmodels); 'cross entropy' is taken as binned entropy."""
    n = len(w)
    t = np.arange(n)
    c = w - w.mean()
    var = float(c @ c) / n
    r1 = float(c[1:] @ c[:-1]) / (n * var) if var > 0 else 0.0
    r2 = float(c[2:] @ c[:-2]) / (n * var) if var > 0 else 0.0
    slope, icpt = np.polyfit(t, w, 1)
    res = w - (slope * t + icpt)
    se = float(np.sqrt((res @ res) / (n - 2) / ((t - t.mean()) @ (t - t.mean()))))
    hist = np.histogram(w, 10)[0] / n
    pats = np.argsort(np.lib.stride_tricks.sliding_window_view(w, 3), axis=1) @ np.array([9, 3, 1])
    pp = np.unique(pats, return_counts=True)[1] / len(pats)
    fft = np.abs(np.fft.rfft(w))
    f = np.arange(len(fft))
    p = fft / fft.sum() if fft.sum() > 0 else np.full(len(fft), 1 / len(fft))
    centroid = float(p @ f)
    spread = float(p @ (f - centroid) ** 2)
    sd = np.sqrt(spread) or 1.0
    return [w.mean(), np.sqrt(var), np.sqrt(np.mean(w ** 2)), w.max(), w.min(),
            np.argmax(w) / n, np.argmin(w) / n, (n - 1 - np.argmax(w[::-1])) / n, (n - 1 - np.argmin(w[::-1])) / n,
            np.mean(np.diff(w)), icpt, slope, se, r1, (r2 - r1 ** 2) / (1 - r1 ** 2) if abs(r1) < 1 else 0.0,
            np.mean(w[2:] ** 2 * w[1:-1] - w[1:-1] * w[:-2] ** 2), np.mean(w[2:] * w[1:-1] * w[:-2]),
            float(sps.entropy(hist[hist > 0])), _lempel_ziv(w), float(sps.entropy(pp)),
            *fft[:11], centroid, spread, float(p @ ((f - centroid) / sd) ** 3), float(p @ ((f - centroid) / sd) ** 4)]


class PaperBaseline:
    """Re-implementation of Robinson (IJPHM 17(1), 2026) for FD001: per-engine normalisation on the first
    10 cycles, 30-cycle windows with a random 5-20 stride, window statistics, standardised PCA to 50 % variance, random-forest
    selection, gradient boosting (randomised search) and asymmetric CQR with r = 2."""

    def __init__(self, sensors, seed: int = 0, alpha: float | None = None, r: float = 2.0):
        self.sensors, self.seed = list(sensors), seed
        a = alpha or CFG.model.alpha
        self.alpha_lo, self.alpha_hi = a / (1 + r), a * r / (1 + r)

    def _windows(self, df: pd.DataFrame, last_only: bool = False):
        rng = np.random.default_rng(self.seed)
        X, y = [], []
        for _, g in df.groupby("engine_id", sort=True):
            g = g.sort_values("cycle")
            v = g[self.sensors].to_numpy(float)
            v = (v - v[:10].mean(0)) / (v[:10].std(0) + 1e-3)
            target = g["rul_cap"].to_numpy(float)
            ends = [len(g)] if last_only else []
            if not last_only:
                stride, end = int(rng.integers(5, 21)), WINDOW
                while end <= len(g):
                    ends.append(end)
                    end += stride
            for e in ends:
                w = v[max(0, e - WINDOW):e]
                X.append([x for j in range(len(self.sensors)) for x in window_features(w[:, j])])
                y.append(target[e - 1])
        return np.nan_to_num(np.array(X)), np.array(y)

    def fit(self, train_df: pd.DataFrame, calib_df: pd.DataFrame, point_df: pd.DataFrame | None = None):
        """point_df: engines for the point model when they differ (the paper uses all of them)."""
        X, y = self._windows(train_df)
        # the paper says "centred"; without unit scaling one large-valued statistic is the only component (RMSE ~30)
        self.scale = StandardScaler().fit(X)
        self.pca = PCA(n_components=0.5, svd_solver="full").fit(self.scale.transform(X))
        Z = self.pca.transform(self.scale.transform(X))
        rf = RandomForestRegressor(n_estimators=100, random_state=self.seed, n_jobs=1).fit(Z, y)
        imp = rf.feature_importances_
        self.keep = imp >= np.median(imp)
        Z = Z[:, self.keep]
        grid = {"n_estimators": [100, 200, 300], "max_depth": [3, 5, 7], "learning_rate": [0.01, 0.05, 0.1],
                "subsample": [0.8, 0.9, 1.0], "min_samples_split": [2, 5, 10], "min_samples_leaf": [2, 4]}
        self.point = RandomizedSearchCV(GradientBoostingRegressor(random_state=self.seed), grid, n_iter=15,
                                        cv=KFold(5, shuffle=True, random_state=self.seed),
                                        scoring="neg_mean_absolute_error", random_state=self.seed)
        if point_df is None:
            self.point = self.point.fit(Z, y).best_estimator_
        else:
            Xp, yp = self._windows(point_df)
            self.point = self.point.fit(self.pca.transform(self.scale.transform(Xp))[:, self.keep], yp).best_estimator_
        q = dict(n_estimators=200, max_depth=5, learning_rate=0.05, min_samples_split=5, min_samples_leaf=2,
                 loss="quantile", random_state=self.seed)
        self.lo = GradientBoostingRegressor(alpha=self.alpha_lo, **q).fit(Z, y)
        self.hi = GradientBoostingRegressor(alpha=1 - self.alpha_hi, **q).fit(Z, y)
        Xc, yc = self._windows(calib_df)
        Zc = self.pca.transform(self.scale.transform(Xc))[:, self.keep]
        self.q_lo = _conformal_q(self.lo.predict(Zc) - yc, 1 - self.alpha_lo)
        self.q_hi = _conformal_q(yc - self.hi.predict(Zc), 1 - self.alpha_hi)
        return self

    def predict_last(self, df: pd.DataFrame):
        """(point, lower, upper) for the final window of every engine in df, in engine order."""
        X, _ = self._windows(df, last_only=True)
        Z = self.pca.transform(self.scale.transform(X))[:, self.keep]
        cap = CFG.data.rul_cap
        p = np.clip(self.point.predict(Z), 0, cap)
        lo = np.clip(self.lo.predict(Z) - self.q_lo, 0, cap)
        hi = np.clip(self.hi.predict(Z) + self.q_hi, 0, cap)
        return p, np.minimum(lo, p), np.maximum(hi, p)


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
