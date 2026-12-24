"""Operator maintenance tasks. Stop the dashboard and API first.

python -m scripts.ops rollback                 put the previous model bundle back
python -m scripts.ops purge-audit [days]       apply the audit retention period to runtime/*/audit.jsonl
"""
from __future__ import annotations

import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pdm.artifact import Bundle                  # noqa: E402
from pdm.audit import AuditLog, lock_folder      # noqa: E402
from pdm.config import CFG                       # noqa: E402

MODEL = ROOT / "models" / "pdm_bundle.joblib"


def rollback():
    old = sorted((MODEL.parent / "archive").glob("*.joblib"))
    if not old:
        sys.exit("Nothing to roll back to: models/archive is empty.")
    Bundle.load(old[-1])                          # refuses a bundle the current code cannot use
    shutil.move(MODEL, MODEL.parent / "archive" / f"rolled-back-{time.strftime('%Y%m%d-%H%M%S')}.joblib.bad")
    shutil.copy2(old[-1], MODEL)
    print(f"restored {old[-1].name}; run the tests before putting it back into use: python -m pytest -q")


def purge_audit(days: float | None = None):
    days = float(days or CFG.service.audit_retention_days)
    for path in (ROOT / "runtime").glob("*/audit.jsonl"):
        if lock_folder(path.parent) is None:
            print(f"{path}: in use by a running app, skipped")
            continue
        n = AuditLog(path).purge(time.time() - days * 86400)
        print(f"{path}: removed {n} records older than {days:.0f} days")


if __name__ == "__main__":
    cmd = {"rollback": rollback, "purge-audit": purge_audit}
    if len(sys.argv) < 2 or sys.argv[1] not in cmd:
        sys.exit(__doc__)
    cmd[sys.argv[1]](*sys.argv[2:])
