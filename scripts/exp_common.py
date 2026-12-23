"""Shared helpers for the experiment scripts."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import joblib
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

RES = ROOT / "results"
FIG = RES / "figures"
RES.mkdir(exist_ok=True)
FIG.mkdir(exist_ok=True)

import matplotlib                                  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt                    # noqa: E402

plt.rcParams.update({"figure.dpi": 130, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.alpha": 0.25, "font.size": 9, "axes.titlesize": 10})
C = {"blue": "#2b6cb0", "orange": "#dd6b20", "green": "#2f855a", "red": "#c53030", "grey": "#718096",
     "purple": "#6b46c1"}


def save_json(name: str, obj):
    def conv(o):
        if isinstance(o, (np.floating,)):
            return float(o)
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        raise TypeError(type(o))
    (RES / f"{name}.json").write_text(json.dumps(obj, indent=2, default=conv), encoding="utf-8")


def load_json(name: str):
    return json.loads((RES / f"{name}.json").read_text(encoding="utf-8"))


def make_record(row, sensors, ts=None):
    if ts is None:
        ts = row["ts"] if "ts" in row else row["cycle"] * 3600
    return {"engine_id": int(row["engine_id"]), "cycle": int(row["cycle"]),
            "timestamp": float(ts), "units": "cmapss_native",
            "schema_version": "cmapss-v1", "sensors": {s: (None if np.isnan(row[s]) else float(row[s])) for s in sensors}}


_BUNDLES: dict = {}


def _train(train_df, seed: int, kind: str):
    """Train one bundle. PDM_BUNDLE_CACHE=<folder> reuses bundles between experiment runs."""
    from pdm.artifact import train_bundle
    cache = os.environ.get("PDM_BUNDLE_CACHE")
    path = Path(cache) / f"bundle-{seed}-{kind}.joblib" if cache else None
    if path and path.exists():
        from pdm.artifact import freeze_gate
        from pdm.config import CFG
        b = joblib.load(path)          # gate thresholds always follow the current config
        b.width_max, b.risk_lb, b.risk_persist = freeze_gate(b.model), float(CFG.gate.risk_lower_bound), int(CFG.gate.risk_persistence)
        return b
    b = train_bundle(train_df, seed=seed, kind=kind, compare=(kind == "full"))
    if path:
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(b, path, compress=3)
    return b


def get_bundle(seed: int, train_df, kind: str = "full"):
    key = (seed, kind)
    if key not in _BUNDLES:
        _BUNDLES[key] = _train(train_df, seed, kind)
    return _BUNDLES[key]


def prefetch(train_df, seeds, kinds=("full", "raw"), jobs: int = 2):
    """Train the bundles the experiments share, two at a time (8 GB machine)."""
    keys = [(s, k) for s in seeds for k in kinds if (s, k) not in _BUNDLES]
    for key, b in zip(keys, joblib.Parallel(n_jobs=jobs)(joblib.delayed(_train)(train_df, *key) for key in keys)):
        _BUNDLES[key] = b


def load_all():
    from pdm.data import label_test, label_train, load_fd001
    tr, te, rul = load_fd001()
    return label_train(tr), label_test(te, rul), rul
