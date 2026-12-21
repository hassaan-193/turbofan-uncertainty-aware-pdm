"""C-MAPSS FD001 loading, RUL labelling and engine-level splitting."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .config import CFG, ROOT

COLS = ["engine_id", "cycle", "op1", "op2", "op3"] + [f"s{i}" for i in range(1, 22)]


def raw_dir() -> Path:
    return ROOT / CFG.data.raw_dir


def _read(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Run `python -m scripts.download_data` (see README, section Data)."
        )
    df = pd.read_csv(path, sep=r"\s+", header=None, names=COLS)
    df[COLS[2:]] = df[COLS[2:]].astype(float)      # integer-valued sensors must accept NaN / fault injection
    return df


def load_fd001(directory: Path | None = None):
    d = Path(directory) if directory else raw_dir()
    name = CFG.data.dataset
    train = _read(d / f"train_{name}.txt")
    test = _read(d / f"test_{name}.txt")
    rul_final = pd.read_csv(d / f"RUL_{name}.txt", header=None, names=["rul"])["rul"]
    rul_final.index = np.arange(1, len(rul_final) + 1)  # engine ids are 1-based
    return train, test, rul_final


def label_train(df: pd.DataFrame, cap: int | None = None) -> pd.DataFrame:
    """Run-to-failure labelling: rul = last_cycle - cycle ; rul_cap = min(rul, cap)."""
    cap = cap or CFG.data.rul_cap
    out = df.copy()
    last = out.groupby("engine_id")["cycle"].transform("max")
    out["rul"] = last - out["cycle"]
    out["rul_cap"] = out["rul"].clip(upper=cap)
    out["life"] = last
    return out


def label_test(df: pd.DataFrame, rul_final: pd.Series, cap: int | None = None) -> pd.DataFrame:
    """Every test cycle gets a ground-truth RUL: rul_final(engine) + (last_cycle - cycle)."""
    cap = cap or CFG.data.rul_cap
    out = df.copy()
    last = out.groupby("engine_id")["cycle"].transform("max")
    out["rul"] = out["engine_id"].map(rul_final) + (last - out["cycle"])
    out["rul_cap"] = out["rul"].clip(upper=cap)
    out["life"] = last + out["engine_id"].map(rul_final)
    return out


def split_engines(ids, seed: int, n_train: int | None = None, n_calib: int | None = None,
                  n_holdout: int | None = None):
    """Engine-level split: windows of one engine can never straddle two partitions."""
    n_train = n_train or CFG.split.n_train
    n_calib = n_calib or CFG.split.n_calib
    n_holdout = n_holdout or CFG.split.n_holdout
    ids = np.array(sorted(ids))
    assert n_train + n_calib + n_holdout <= len(ids)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(ids)
    tr = np.sort(perm[:n_train])
    ca = np.sort(perm[n_train:n_train + n_calib])
    ho = np.sort(perm[n_train + n_calib:n_train + n_calib + n_holdout])
    assert not (set(tr) & set(ca)) and not (set(tr) & set(ho)) and not (set(ca) & set(ho))
    return tr, ca, ho


def last_cycle_rows(df: pd.DataFrame) -> pd.DataFrame:
    """Official C-MAPSS evaluation points: the final observed cycle of each test engine."""
    return df.loc[df.groupby("engine_id")["cycle"].idxmax()]
