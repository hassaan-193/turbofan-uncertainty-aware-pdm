"""Bundles of the four-set evaluation (docs/protocol.md): FD001-FD004, seeds 0-4, two at a time.

    python -m scripts.train_multi            # bundles that already exist are skipped, so a run can be resumed
    python -m scripts.train_multi --smoke    # 10 engines per set, 10 trees, seed 0, into a new temporary folder

Every bundle goes to models/archive/multi/ (git-ignored); the seed-0 bundles of FD002-FD004 also to models/.
models/pdm_bundle.joblib, the committed FD001 model, is never written. Only the training files are read.
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import joblib

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pdm.artifact import Bundle, train_bundle                          # noqa: E402
from pdm.config import CFG                                             # noqa: E402
from pdm.data import _read, label_train, raw_dir, split_engines        # noqa: E402

SETS = ("FD004", "FD002", "FD003", "FD001")       # largest first
JOBS = 2                                          # 8 GB machine
SMOKE_ENGINES, SMOKE_TREES = 10, 10


def bundle_path(models: Path, name: str, seed: int) -> Path:
    return models / "archive" / "multi" / f"pdm_bundle_{name.lower()}_seed{seed}.joblib"


def git_commit() -> str:
    """The commit a run was made from, marked -dirty when the code or settings differ from it (untracked files too)."""
    def git(*args):
        return subprocess.run(["git", "-C", str(ROOT), *args], capture_output=True, text=True, check=True).stdout.strip()

    try:
        dirty = git("status", "--porcelain", "--", "src", "scripts", "config.yaml")
        return git("rev-parse", "--short", "HEAD") + ("-dirty" if dirty else "")
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def set_trees(n: int) -> None:
    """Smoke runs only: very small models. Call it in the process that does the fitting."""
    from pdm.config import CFG as settings        # that process's own settings, not a copy sent with the job
    settings.model.point.n_estimators = settings.model.quantile.n_estimators = n


def read_train(name: str):
    """The labelled training file of one set. The test files are left to scripts/eval_multi.py."""
    return label_train(_read(raw_dir() / f"train_{name}.txt"))


def train_one(name: str, seed: int, path: Path, commit: str, smoke: bool) -> None:
    if path.exists():
        print(f"{name} seed {seed}: exists, skipped", flush=True)
        return
    train = read_train(name)
    if smoke:
        set_trees(SMOKE_TREES)
        train = train[train.engine_id <= SMOKE_ENGINES]
    b = train_bundle(train, seed=seed, split=split_engines(train.engine_id.unique(), seed), dataset=name)
    b.meta["git_commit"] = commit
    part = path.with_suffix(".part")
    part.unlink(missing_ok=True)
    b.save(part)
    os.replace(part, path)      # so a bundle file that exists is complete
    print(f"{name} seed {seed}: fitted in {b.meta['fit_seconds']:.0f} s on commit {commit}", flush=True)


def train_all(models: Path, smoke: bool = False) -> None:
    seeds = [0] if smoke else CFG.split.seeds
    commit = git_commit()
    joblib.Parallel(n_jobs=JOBS)(joblib.delayed(train_one)(name, seed, bundle_path(models, name, seed), commit, smoke)
                                 for seed in seeds for name in SETS)
    for name in ("FD002", "FD003", "FD004"):                     # the seed-0 bundles the service loads
        src, dst = bundle_path(models, name, 0), models / f"pdm_bundle_{name.lower()}.joblib"
        if not dst.exists() or src.stat().st_mtime > dst.stat().st_mtime:
            Bundle.load(src).save(dst)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--smoke", action="store_true", help="a quick end-to-end check in a temporary folder")
    smoke = p.parse_args().smoke
    models = Path(tempfile.mkdtemp(prefix="pdm-smoke-")) if smoke else ROOT / "models"
    train_all(models, smoke)
    print(f"bundles in {models}")


if __name__ == "__main__":
    main()
