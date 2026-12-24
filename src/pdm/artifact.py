"""Training bundle: fitted model + monitor statistics + gate thresholds (one versioned file)."""
from __future__ import annotations

import os
import shutil
import time
from dataclasses import dataclass, field
from pathlib import Path

import joblib
import numpy as np
from sklearn.inspection import permutation_importance

from .config import CFG
from .data import split_engines
from .features import SENSORS, build_matrix
from .model import GBRCQR
from .regimes import Regimes
from .validation import Consistency, engine_deltas, fit_channel_stats, fit_consistency


@dataclass
class Bundle:
    model: GBRCQR
    stats: dict
    critical: list
    width_max: float
    risk_lb: float
    risk_persist: int
    sensors: list
    versions: dict
    consistency: Consistency | None = None
    split: dict = field(default_factory=dict)
    train_ref: dict = field(default_factory=dict)   # per-channel consistency residuals: drift reference
    meta: dict = field(default_factory=dict)
    regimes: Regimes | None = None                   # operating conditions (set by train_bundle and load)

    def save(self, path):
        """Write the bundle, keeping the one it replaces in archive/ so it can be rolled back."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists():
            keep = path.parent / "archive" / f"{path.stem}-{time.strftime('%Y%m%d-%H%M%S', time.localtime(path.stat().st_mtime))}{path.suffix}"
            keep.parent.mkdir(exist_ok=True)
            shutil.copy2(path, keep)
        part = path.with_name(path.name + ".part")     # a stop mid-write must not leave half a bundle
        joblib.dump(self, part, compress=3)
        os.replace(part, path)

    @staticmethod
    def load(path) -> "Bundle":
        b = joblib.load(path)
        if b.versions.get("preprocessing") != CFG.project.preprocessing_version:
            raise ValueError(f"bundle was built with preprocessing '{b.versions.get('preprocessing')}' but the code is "
                             f"'{CFG.project.preprocessing_version}': retrain with `python -m scripts.train`")
        if b.regimes is None:                        # saved before operating conditions were handled: an FD001 model
            b.regimes = Regimes.single(CFG.regimes.single)
            b.versions.setdefault("dataset", "FD001")
        return b

    def convert(self, df):
        """A copy of df with the sensor columns on the model's scale (unchanged for single-condition bundles)."""
        return self.regimes.convert(df, self.sensors)


def freeze_gate(model: GBRCQR) -> float:
    """width_max is derived from CALIBRATION widths only (never from test data)."""
    return float(np.quantile(model.cal["widths"], CFG.gate.width_quantile))


def critical_channels(model: GBRCQR, X, y, sensors, k: int, seed: int = 0) -> list[str]:
    """Top-k channels by permutation importance, aggregated over the 5 engineered views of a sensor."""
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(X), size=min(3000, len(X)), replace=False)
    r = permutation_importance(model.point_, X[idx], y[idx], n_repeats=3, random_state=seed,
                               scoring="neg_root_mean_squared_error")
    n = len(sensors)
    imp = np.zeros(n)
    for v in range(5):
        imp += r.importances_mean[v * n:(v + 1) * n]
    order = np.argsort(-imp)[:k]
    return [sensors[i] for i in order]


def train_bundle(train_df, seed: int = 0, split=None, sensors=SENSORS, kind: str = "full",
                 compare: bool = False, dataset: str = "FD001") -> Bundle:
    """train_df: labelled training frame of one set (`dataset`). Engines are split train/calibration/holdout by seed.

    With several operating conditions, the conditions and their sensor statistics come from the fit engines only,
    and everything downstream is fitted on the converted values."""
    t0 = time.time()
    ids = train_df["engine_id"].unique()
    tr, ca, ho = split or split_engines(ids, seed)
    dtr, dca = train_df[train_df.engine_id.isin(tr)], train_df[train_df.engine_id.isin(ca)]
    k = getattr(CFG.regimes.k, dataset)
    regimes = Regimes.fit(dtr, sensors, k, seed) if k > 1 else Regimes.single(CFG.regimes.single)
    dtr, dca = regimes.convert(dtr, sensors), regimes.convert(dca, sensors)
    Xtr, ytr, _ = build_matrix(dtr, sensors, kind=kind)
    Xca, yca, _ = build_matrix(dca, sensors, kind=kind)
    r = getattr(CFG.model.asymmetry_r_by_set, dataset)
    model = GBRCQR(seed=seed, compare=compare, r=r).fit(Xtr, ytr).calibrate(Xca, yca)
    stats = fit_channel_stats(dtr, sensors)
    cons = fit_consistency(dtr, dca, list(sensors))
    crit = critical_channels(model, Xtr, ytr, sensors, CFG.sensor_monitor.n_critical_channels, seed) if kind == "full" else list(sensors[:5])
    versions = {"model": CFG.project.model_version, "preprocessing": CFG.project.preprocessing_version,
                "calibration": f"cal-{seed}-n{model.cal['n']}", "dataset": dataset}
    res = cons.residual(engine_deltas(dca, list(sensors)))
    ref = {c: res[:, i] for i, c in enumerate(sensors)}
    return Bundle(model=model, stats=stats, critical=crit, width_max=freeze_gate(model),
                  risk_lb=float(CFG.gate.risk_lower_bound), risk_persist=int(CFG.gate.risk_persistence),
                  sensors=list(sensors), versions=versions, consistency=cons,
                  split={"train": np.asarray(tr).tolist(), "calib": np.asarray(ca).tolist(),
                         "holdout": np.asarray(ho).tolist(), "seed": seed},
                  train_ref=ref, meta={"fit_seconds": round(time.time() - t0, 2), "n_train_rows": int(len(Xtr)),
                                       "n_calib_rows": int(len(Xca)), "calibrated_at": time.time()},
                  regimes=regimes)
