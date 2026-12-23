"""Run all experiments:  python -m scripts.run_experiments [e1 e3 e4 e5 e6 e7]  (default: all).

Most of the time goes on training (several model sets) and the record-by-record replays; allow well over
half an hour on a laptop CPU. Set PDM_BUNDLE_CACHE=<folder> to reuse trained bundles between runs.
Outputs: results/*.json, results/*.csv, results/figures/*.png, results/summary.md
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))      # allow `import exp_common`

import numpy as np                                            # noqa: E402

from exp_common import load_all                               # noqa: E402


def main(which=None):
    which = [w.lower() for w in (which or ["e1", "e3", "e4", "e5", "e6", "e7"])]
    np.random.seed(0)
    train, test, _ = load_all()
    t0 = time.time()
    if "e1" in which:
        import exp_model
        exp_model.run_e1_e2_e8(train, test); print(f"E1/E2/E8 done {time.time()-t0:.0f}s", flush=True)
    if "e3" in which:
        import exp_sensors
        exp_sensors.run_e3(train, test); print(f"E3 done {time.time()-t0:.0f}s", flush=True)
    if "e5" in which:
        import exp_policy
        exp_policy.run_e5(train); print(f"E5 done {time.time()-t0:.0f}s", flush=True)
    if "e4" in which:
        import exp_system
        exp_system.run_e4(train, test); print(f"E4 done {time.time()-t0:.0f}s", flush=True)
    if "e6" in which:
        import exp_ops
        exp_ops.run_e6(train, test); print(f"E6 done {time.time()-t0:.0f}s", flush=True)
    if "e7" in which:
        import exp_ops
        exp_ops.run_e7(train, test); print(f"E7 done {time.time()-t0:.0f}s", flush=True)
    import summarize
    summarize.write_summary()
    print("summary written", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:] or None)
