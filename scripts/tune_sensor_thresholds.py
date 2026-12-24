"""Sensor thresholds of the FD002-FD004 bundles (docs/protocol.md, "Sensor checks").

The rule of E3 (scripts/exp_sensors.py): for each threshold, with the others as configured, the smallest value on the
same grid that flags at most 0.5 % of the clean records of the seed-0 calibration engines. Where no value of a grid
passes, the configured value stays, and what stands in the way is recorded: the flags under the configured thresholds
and under the loosest value of every grid at once. The three values are kept in bundle.meta["sensor_monitor"], which
the service reads, the account of the choice in bundle.meta["sensor_threshold_choice"], and the bundle is saved (the
file it replaces goes to models/archive/). FD001 is not touched. Only the training files are read.

    python -m scripts.tune_sensor_thresholds
"""
from __future__ import annotations

import sys
import time
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent))      # allow `import exp_common`, `import train_multi`

from exp_common import ROOT, load_bundle, monitor_inputs       # noqa: E402
from exp_sensors import CLEAN_LIMIT                           # noqa: E402
from train_multi import read_train                            # noqa: E402
from pdm.config import CFG                                    # noqa: E402
from pdm.validation import SensorMonitor                      # noqa: E402

SETS = ("FD002", "FD003", "FD004")
GRIDS = {"spike_z": (4.0, 5.0, 6.0, 7.0, 8.0), "stuck_k": (3, 4, 5, 6, 8, 10),       # as in exp_sensors.run_e3
         "bias_z": (1.5, 2.0, 2.5, 3.0, 3.5)}


def clean_flags(b, engines, rules: dict, stop_above: float = 1.0):
    """(share of clean records with any flag, records flagged per "sensor:check") under the configured rules changed by
    `rules`. The share is None as soon as it is sure to exceed `stop_above`: a setting that fails needs no full pass."""
    cfg = SimpleNamespace(**{**vars(CFG.sensor_monitor), **rules})
    total = sum(len(records) for records in engines)
    flagged, by = 0, Counter()
    for records in engines:
        mon = SensorMonitor(b.stats, b.critical, cfg, b.consistency)
        for i, (values, raw) in enumerate(records):
            faults = mon.check(1, values, i * 3600.0, raw=raw)[0]
            flagged += bool(faults)
            by.update({f"{f.channel}:{f.rule}" for f in faults})
        if flagged > stop_above * total:
            return None, by
    return flagged / total, by


def choose(b, engines):
    """(thresholds that pass the rule, the clean flag share of every value tried; None = over the limit)."""
    chosen, tried = {}, {}
    for name, grid in GRIDS.items():
        tried[name] = {}
        for value in grid:                  # ascending: a smaller value is more sensitive
            share = tried[name][str(value)] = clean_flags(b, engines, {name: value}, CLEAN_LIMIT)[0]
            if share is not None and share <= CLEAN_LIMIT:
                chosen[name] = value
                break
    return chosen, tried


def main():
    for name in SETS:
        t0 = time.time()
        b = load_bundle(name)
        if b.versions.get("dataset") != name or b.split["seed"] != 0:
            raise SystemExit(f"the {name} bundle is not the seed-0 bundle of {name}")
        train = read_train(name)
        calib = train[train.engine_id.isin(b.split["calib"])]
        engines = [monitor_inputs(b, g.sort_values("cycle")) for _, g in calib.groupby("engine_id")]
        chosen, tried = choose(b, engines)
        none = [n for n in GRIDS if n not in chosen]
        used = {n: chosen.get(n, getattr(CFG.sensor_monitor, n)) for n in GRIDS}
        note = {"rule": f"smallest value on the grid flagging at most {CLEAN_LIMIT:.1%} of clean calibration records",
                "calibration_engines": len(engines), "calibration_records": int(len(calib)),
                "clean_flag_share_by_value": tried, "chosen_by_rule": chosen, "no_value_passed": none}
        note["clean_flag_share_with_thresholds_used"], by = clean_flags(b, engines, used)
        note["flags_with_thresholds_used"] = dict(by.most_common(8))
        if none:                            # is there any point of the grids that meets the limit?
            loosest = {n: grid[-1] for n, grid in GRIDS.items()}
            note["clean_flag_share_with_loosest_values"], by = clean_flags(b, engines, loosest)
            note["flags_with_loosest_values"] = dict(by.most_common(8))
        b.meta["sensor_monitor"] = used
        b.meta["sensor_threshold_choice"] = note
        b.save(ROOT / "models" / f"pdm_bundle_{name.lower()}.joblib")
        print(f"{name}: used {used}; passing the rule: {chosen or 'none'}; they flag "
              f"{note['clean_flag_share_with_thresholds_used']:.3%} of {len(calib)} calibration records "
              f"({time.time() - t0:.0f} s)", flush=True)
        for n, values in tried.items():
            print(f"    {n}: " + ", ".join(f"{v}: {'> limit' if s is None else f'{s:.3%}'}" for v, s in values.items()),
                  flush=True)
        if none:
            print(f"    loosest value of every grid at once: {note['clean_flag_share_with_loosest_values']:.3%}; "
                  f"flags {note['flags_with_loosest_values']}", flush=True)


if __name__ == "__main__":
    main()
