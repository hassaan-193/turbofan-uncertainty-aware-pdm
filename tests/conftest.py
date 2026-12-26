"""Shared fixtures. Tests use the real FD001 data when present; otherwise they are skipped."""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pdm import rbac                           # noqa: E402
from pdm.artifact import Bundle                # noqa: E402
from pdm.data import label_test, label_train, load_fd001, raw_dir  # noqa: E402

pytestmark = pytest.mark.skipif(not (raw_dir() / "train_FD001.txt").exists(), reason="FD001 not downloaded")


@pytest.fixture(autouse=True)
def restricted(monkeypatch):
    """The tests of access control check the restrictions by role, which the app has switched off by default."""
    monkeypatch.setattr(rbac, "OPEN_ACCESS", False)


@pytest.fixture(scope="session")
def data():
    if not (raw_dir() / "train_FD001.txt").exists():
        pytest.skip("FD001 not downloaded: run python -m scripts.download_data")
    tr, te, rul = load_fd001()
    return label_train(tr), label_test(te, rul), rul


@pytest.fixture(scope="session")
def bundle():
    """The committed model, so the tests check what a download actually runs and train nothing."""
    return Bundle.load(ROOT / "models" / "pdm_bundle.joblib")


def make_record(row, sensors, engine_id=None, ts=None):
    if ts is None:
        ts = row["ts"] if "ts" in row else row["cycle"] * 3600
    return {"engine_id": int(row["engine_id"] if engine_id is None else engine_id), "cycle": int(row["cycle"]),
            "timestamp": float(ts), "units": "cmapss_native",
            "schema_version": "cmapss-v1", "sensors": {s: float(row[s]) for s in sensors}}
