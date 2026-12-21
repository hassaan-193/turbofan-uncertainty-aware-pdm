"""Train the production bundle (seed 0 split) -> models/pdm_bundle.joblib."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pdm.artifact import train_bundle          # noqa: E402
from pdm.data import label_train, load_fd001   # noqa: E402


def main(seed: int = 0):
    train, _, _ = load_fd001()
    b = train_bundle(label_train(train), seed=int(seed))
    out = ROOT / "models" / "pdm_bundle.joblib"
    b.save(out)
    print(json.dumps({"saved": str(out), "versions": b.versions, "critical_channels": b.critical,
                      "width_max": round(b.width_max, 2), "meta": b.meta}, indent=2))


if __name__ == "__main__":
    main(*sys.argv[1:])
