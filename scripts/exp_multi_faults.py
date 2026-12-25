"""E10: sensor faults and system checks on FD001-FD004 (docs/protocol.md). Writes results/e10_faults_multi.json and
results/e10_summary.md.

Each set runs all five seeds' bundles as the service loads them: seed 0 is the committed bundle, seeds 1-4 come from
models/archive/multi/ (python -m scripts.train_multi). The protocol judges the criteria on five-seed means; the detailed
tables are seed 0's. The sensor thresholds are those a bundle holds, else the configured ones (the same values). Only
the training files are read: the faults go into the raw readings of each bundle's hold-out engines, late in life (true
RUL at the onset at most 125), sized in per-condition standard deviations. Nothing is tuned here.

    python -m scripts.exp_multi_faults             # all four sets
    python -m scripts.exp_multi_faults --smoke     # 2 engines per set, written to a new temporary folder
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import sys
import tempfile
import time
from collections import Counter
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))      # allow `import exp_common`, `import train_multi`

from exp_common import RES, load_bundle, make_record, monitor_config, monitor_inputs     # noqa: E402
from exp_system import CRITICAL_KINDS, EARLIEST                                          # noqa: E402
from train_multi import bundle_path, git_commit, read_train                              # noqa: E402
from pdm.artifact import Bundle                                                            # noqa: E402
from pdm.config import CFG, ROOT                                                         # noqa: E402
from pdm.data import load_set                                                            # noqa: E402
from pdm.faults import (ALL_TYPES, CYCLE_S, FAULT_TYPES, apply_episodes, critical_scenario,   # noqa: E402
                        make_episodes, raw_scale)
from pdm.regimes import SETTINGS                                                         # noqa: E402
from pdm.service import FALLBACK, REVIEW, PdmService                                     # noqa: E402
from pdm.validation import SensorMonitor                                                 # noqa: E402

SETS = ("FD001", "FD002", "FD003", "FD004")
# Fault sizes, fixed before the first run: FD001's (E3/E4, in sensor-noise sds) in per-condition sds. On the FD001 fit
# engines the noise sd is 0.45 of a sensor's sd (median over the sensors).
NOISE_TO_SD = 0.45
SPIKE_SD, BIAS_SD, CRITICAL_BIAS_SD = [(round(a * NOISE_TO_SD, 2), round(b * NOISE_TO_SD, 2))
                                       for a, b in ((8, 20), (4, 8), (5, 8))]      # BIAS_SD: ramp, intermittent too
BANDS = ((0, 30), (30, 60), (60, 100), (100, 125))      # true RUL; the last includes 125
BAND_NAMES = [f"{a}-{b}" for a, b in BANDS]
REPEATS = 3                     # episodes per hold-out engine and fault type, each in a different RUL band
CRITICAL = {**dict.fromkeys(CRITICAL_KINDS, 15), "critical_bias": 30}       # E4's durations
CRITICAL_REPEATS = 2
MIN_ONSET = 25                  # records before any fault, as in E3
SEED = 10


def band_of(rul: int) -> str:
    cap = CFG.data.rul_cap
    return next((f"{a}-{b}" for a, b in BANDS if a <= rul and (rul < b or rul == b == cap)), f">{cap}")


def late_onset(life: int, duration: int, band, rng):
    """(onset cycle, duration) of a fault late in life: the true RUL at the onset (life - onset) in `band` where the
    engine's life allows it, the whole fault before the last record, and MIN_ONSET records ahead of it for the rules to
    settle. None for an engine too short for any fault."""
    most = min(CFG.data.rul_cap, life - MIN_ONSET)
    if most < 0:
        return None
    duration = min(duration, most + 1)
    lo = max(band[0], duration - 1)
    hi = min(band[1] if band[1] == CFG.data.rul_cap else band[1] - 1, most)
    rul = int(rng.integers(lo, hi + 1)) if lo <= hi else min(lo, most)
    return life - rul, duration


# ------------------------------------------------------------------ fault episodes (the monitor alone)
def clean_states(b, rules, g, cycles: set) -> dict:
    """The monitor's state after each of `cycles` on the engine's clean records."""
    mon, states = SensorMonitor(b.stats, b.critical, rules, b.consistency), {}
    for cycle, (values, raw) in zip(g["cycle"], monitor_inputs(b, g)):
        mon.check(1, values, float(cycle * CYCLE_S), raw=raw)
        if cycle in cycles:
            states[int(cycle)] = copy.deepcopy(mon.states[1])
        if cycle >= max(cycles):
            break
    return states


def flags_of(b, rules, frame, state=None) -> list[set]:
    """The channels flagged on each record of `frame`, starting from the monitor state before its first record."""
    mon = SensorMonitor(b.stats, b.critical, rules, b.consistency)
    if state is not None:
        mon.states[1] = copy.deepcopy(state)
    return [{f.channel for f in mon.check(1, values, float(ts), raw=raw)[0]}
            for ts, (values, raw) in zip(frame["ts"], monitor_inputs(b, frame))]


def fault_episodes(b, rules, engines, sd, rng, repeats: int) -> list[dict]:
    """One fault per hold-out engine, type and repeat, each injected alone: is its channel flagged while it lasts? Up to
    the onset a faulty stream is the clean one, so the monitor starts from the clean stream's state (checked on the first
    engine against a replay of the whole stream)."""
    rows = []
    for i, (eid, g) in enumerate(engines):
        scale = raw_scale(g, b.sensors, b.regimes, sd)
        episodes = []
        for t, kind in enumerate(ALL_TYPES):
            for rep in range(repeats):
                made = make_episodes(g, b.sensors, b.stats, rng, n=1, kinds=(kind,), spike_mag=SPIKE_SD,
                                     bias_mag=BIAS_SD)
                at = made and late_onset(len(g), made[0].duration, BANDS[(i + t + rep) % len(BANDS)], rng)
                if at:
                    episodes.append(replace(made[0], onset=at[0], duration=at[1]))
        if not episodes:
            continue
        states = clean_states(b, rules, g, {ep.onset - 1 for ep in episodes})
        for ep in episodes:
            faulty = apply_episodes(g, [ep], b.stats, scale)[0]
            end = ep.onset + ep.duration
            flags = flags_of(b, rules, faulty[(faulty.cycle >= ep.onset) & (faulty.cycle < end)], states[ep.onset - 1])
            if i == 0:
                assert flags == flags_of(b, rules, faulty[faulty.cycle < end])[ep.onset - 1:], (eid, ep)
            hit = [k for k, channels in enumerate(flags) if ep.channel in channels]
            rows.append({"engine": eid, "type": ep.kind, "band": band_of(len(g) - ep.onset), "detected": bool(hit),
                         "delay": hit[0] if hit else None})
    return rows


# ------------------------------------------------------------------ the service
def replay_clean(b, engines) -> pd.DataFrame:
    """Every record of every hold-out engine, as one fleet."""
    svc, rows = PdmService(b), []
    for eid, g in engines:
        for rul, (_, r) in zip(range(len(g) - 1, -1, -1), g.iterrows()):
            d = svc.ingest(make_record(r, b.sensors, settings=True))
            rows.append({"engine": eid, "band": band_of(rul), "status": d.status, "reasons": d.reasons,
                         "flagged": bool(d.faults), "latency_ms": d.latency_ms})
    svc.close()
    return pd.DataFrame(rows)


def replay_moved(b, engines, rng) -> dict:
    """Every hold-out record with one operating setting (1, 2, 3 in turn) moved to 1.05-3 tolerances from its
    condition: each must come back as unseen_operating_condition, without a RUL."""
    tol, sent, flagged = np.array(CFG.regimes.tolerance), 0, 0
    svc = PdmService(b)
    for _, g in engines:
        settings = np.array(g[SETTINGS], dtype=float)       # a copy: it is changed below
        row, j = np.arange(len(g)), np.arange(len(g)) % len(SETTINGS)
        nearest = b.regimes.assign(settings)[0]
        settings[row, j] = (b.regimes.centroids[nearest, j]
                            + rng.choice([-1, 1], len(g)) * tol[j] * rng.uniform(1.05, 3.0, len(g)))
        assert not np.all(np.abs(settings[:, None, :] - b.regimes.centroids) <= tol, axis=2).any()   # outside them all
        for (_, r), s in zip(g.iterrows(), settings.tolist()):
            d = svc.ingest({**make_record(r, b.sensors), **dict(zip(SETTINGS, s))})
            sent += 1
            flagged += d.status == FALLBACK and d.reasons == ["unseen_operating_condition"] and d.rul is None
    svc.close()
    return {"moved_records": sent, "moved_flagged": int(flagged)}


def service_window(b, frame, onset: int, every_record: bool = False) -> tuple[list, bool]:
    """(the service's decisions from `onset` on, whether it was already in fallback just before). The records before the
    onset go through the state update the service runs when it restarts (same sensor checks, history and fallback state,
    the model is not asked), unless every_record."""
    svc, out, already = PdmService(b), [], False
    for _, r in frame.iterrows():
        rec = make_record(r, b.sensors, settings=True)
        if r["cycle"] >= onset:
            if not out:
                already = bool(svc.in_fallback.get(rec["engine_id"]))
            out.append(svc.ingest(rec))
        elif every_record:
            svc.ingest(rec)
        else:
            svc._update_state(rec)
    svc.close()
    return out, already


def _fallbacks(decisions):
    """What must agree between a replay with and without the model before the onset (a timeout is chance)."""
    return [(d.status == FALLBACK, d.reasons if d.status == FALLBACK else None) for d in decisions
            if "model_timeout" not in d.reasons]


def replay_critical(b, rules, engines, sd, rng, repeats: int) -> tuple[list[dict], list]:
    """E4's critical faults and its slow bias on a critical sensor, late in life, on every hold-out engine."""
    earliest = {**EARLIEST, "multi_stuck": rules.stuck_k - 2}      # records after the onset before a rule can fire
    rows, decisions = [], []
    for i, (eid, g) in enumerate(engines):
        scale = raw_scale(g, b.sensors, b.regimes, sd)
        for k, (kind, duration) in enumerate(CRITICAL.items()):
            for rep in range(repeats):
                at = late_onset(len(g), duration, BANDS[(i + k + 2 * rep) % len(BANDS)], rng)
                if not at:
                    continue
                faulty, eps = critical_scenario(g, b.sensors, b.critical, b.stats, rng, kind, onset=at[0],
                                                duration=at[1], bias_mag=CRITICAL_BIAS_SD, scale=scale)
                on, end = eps[0].onset, eps[0].onset + eps[0].duration
                frame = faulty[faulty.cycle < end]
                window, already = service_window(b, frame, on)
                if i == 0 and rep == 0:
                    full, full_already = service_window(b, frame, on, every_record=True)
                    assert (_fallbacks(window), already) == (_fallbacks(full), full_already), (eid, kind)
                decisions += window
                after = [d for d in window if kind in earliest and d.cycle >= on + earliest[kind]]
                rows.append({
                    "engine": eid, "kind": kind, "band": band_of(len(g) - on), "already_in_fallback": already,
                    "records_from_onset": len(window), "fallback_from_onset": sum(d.status == FALLBACK for d in window),
                    "records_after_detectable": len(after),
                    "fallback_after_detectable": sum(d.status == FALLBACK for d in after),
                    "numeric_rul_after_detectable": sum(d.rul is not None for d in after),
                    "first_fallback_delay": next((d.cycle - on for d in window if d.status == FALLBACK), None),
                    "missed": [{"engine": eid, "kind": kind, "channels": [e.channel for e in eps], "onset": on,
                                "cycles_after_onset": d.cycle - on, "status": d.status,
                                "flags": [f"{f['channel']}:{f['rule']}" for f in d.faults]}
                               for d in after if d.status != FALLBACK]})
    return rows, decisions


# ------------------------------------------------------------------ one set
def _share(x) -> float | None:
    return float(np.mean(x)) if len(x) else None


def _recall(rows) -> dict:
    delays = [r["delay"] for r in rows if r["detected"]]
    return {"episodes": len(rows), "detected": len(delays), "recall": len(delays) / len(rows) if rows else None,
            "median_delay": float(np.median(delays)) if delays else None}


def _covered(rows) -> dict:
    """Fallback after the earliest detectable record, over these critical faults."""
    n = sum(r["records_after_detectable"] for r in rows)
    hit = sum(r["fallback_after_detectable"] for r in rows)
    return {"faults": len(rows), "faults_fully_covered": sum(not r["missed"] for r in rows),
            "faults_already_in_fallback_at_onset": sum(r["already_in_fallback"] for r in rows),
            "records_after_detectable": n, "fallback_after_detectable": hit,
            "fallback_share_after_detectable": hit / n if n else None,
            "fallback_share_from_onset": sum(r["fallback_from_onset"] for r in rows)
            / max(sum(r["records_from_onset"] for r in rows), 1),
            "numeric_rul_after_detectable": sum(r["numeric_rul_after_detectable"] for r in rows)}


def _clean(d: pd.DataFrame) -> dict:
    return {"records": int(len(d)), "flagged_share": _share(d["flagged"]),
            "fallback_share": _share(d["status"] == FALLBACK), "review_share": _share(d["status"] == REVIEW)}


def evaluate(name: str, engines_limit: int | None, repeats: int, critical_repeats: int, seed: int = 0,
             models: Path | None = None) -> dict:
    t0 = time.time()
    b = load_bundle(name) if seed == 0 else Bundle.load(bundle_path(models, name, seed))
    if b.versions.get("dataset") != name or b.split["seed"] != seed:
        raise SystemExit(f"the {name} bundle is not the seed-{seed} bundle of {name}")
    if seed == 0 and name != "FD001" and "sensor_threshold_choice" not in b.meta:
        raise SystemExit(f"the {name} bundle has no sensor thresholds yet: run python -m scripts.tune_sensor_thresholds")
    rules = monitor_config(b)
    train = read_train(name)
    engines = [(int(e), g.sort_values("cycle").reset_index(drop=True))
               for e, g in train[train.engine_id.isin(b.split["holdout"])].groupby("engine_id")][:engines_limit]
    assert all((g["cycle"] == np.arange(1, len(g) + 1)).all() for _, g in engines)      # RUL = last cycle - cycle
    sd = None if b.regimes.multi else train[train.engine_id.isin(b.split["train"])][b.sensors].to_numpy(float).std(axis=0)
    rng = np.random.default_rng([SEED, SETS.index(name)])
    seconds = {}

    def timed(key, f, *args):
        start = time.time()
        out = f(*args)
        seconds[key] = round(time.time() - start, 1)
        print(f"  {name} seed {seed} {key}: {seconds[key]} s", flush=True)
        return out

    episodes = timed("fault episodes", fault_episodes, b, rules, engines, sd, rng, repeats)
    clean = timed("clean replay", replay_clean, b, engines)
    critical, window = timed("critical faults", replay_critical, b, rules, engines, sd, rng, critical_repeats)
    moved = timed("moved settings", replay_moved, b, engines, rng)
    test = load_set(name)[1]                     # test records: their operating settings only, no labels
    known = b.regimes.assign(test[SETTINGS].to_numpy())[1]

    latency = np.concatenate([clean["latency_ms"].to_numpy(), [d.latency_ms for d in window]])
    timeouts = int(sum("model_timeout" in r for r in clean["reasons"]) + sum("model_timeout" in d.reasons for d in window))
    fallbacks = clean[clean.status == FALLBACK]
    by_kind = {k: _covered([r for r in critical if r["kind"] == k]) for k in CRITICAL_KINDS}
    for k, v in by_kind.items():
        v["by_band"] = {band: _covered([r for r in critical if r["kind"] == k and r["band"] == band])
                        for band in BAND_NAMES}
    bias = [r for r in critical if r["kind"] == "critical_bias"]
    delays = [r["first_fallback_delay"] for r in bias if r["first_fallback_delay"] is not None]
    out = {
        "engines": len(engines), "records": int(len(clean)), "shortest_engine": min(len(g) for _, g in engines),
        "sensor_thresholds": {n: getattr(rules, n) for n in ("spike_z", "stuck_k", "bias_z")},
        "threshold_choice": b.meta.get("sensor_threshold_choice"),
        "critical_channels": list(b.critical),
        "episodes": {"all_types": _recall(episodes),
                     "six_fd001_types": _recall([r for r in episodes if r["type"] in FAULT_TYPES]),
                     "by_type": {k: _recall([r for r in episodes if r["type"] == k]) for k in ALL_TYPES},
                     "by_band": {a: _recall([r for r in episodes if r["band"] == a]) for a in BAND_NAMES},
                     "by_type_and_band": {k: {a: _recall([r for r in episodes if r["type"] == k and r["band"] == a])
                                              for a in BAND_NAMES} for k in ALL_TYPES}},
        "clean": {**_clean(clean),
                  "by_band": {a: _clean(clean[clean.band == a]) for a in BAND_NAMES + [f">{CFG.data.rul_cap}"]},
                  "fallback_reasons": dict(Counter(x for r in fallbacks["reasons"] for x in r).most_common()),
                  "engines_with_fallback": int(fallbacks["engine"].nunique())},
        "critical_faults": {**_covered([r for r in critical if r["kind"] in CRITICAL_KINDS]), "by_kind": by_kind,
                            "missed": [m for r in critical for m in r["missed"]]},
        "slow_bias": {"faults": len(bias), "detected": len(delays),
                      "already_in_fallback_at_onset": sum(r["already_in_fallback"] for r in bias),
                      "median_delay": float(np.median(delays)) if delays else None,
                      "fallback_share_from_onset": sum(r["fallback_from_onset"] for r in bias)
                      / max(sum(r["records_from_onset"] for r in bias), 1),
                      "by_band": {a: {"faults": sum(r["band"] == a for r in bias),
                                      "detected": sum(r["band"] == a and r["first_fallback_delay"] is not None
                                                      for r in bias)} for a in BAND_NAMES}},
        "unseen_condition": {**moved, "clean_records": int(len(clean)),
                             "test_records": int(len(test)), "test_flagged_unseen": int((~known).sum()),
                             "clean_flagged_unseen": int(sum("unseen_operating_condition" in r for r in clean["reasons"]))},
        "latency_ms": {"records": int(len(latency)), "p50": float(np.quantile(latency, 0.5)),
                       "p95": float(np.quantile(latency, 0.95)), "max": float(latency.max()), "model_timeouts": timeouts},
        "seconds": {**seconds, "total": round(time.time() - t0, 1)},
    }
    return out


def over_seeds(runs: list[dict]) -> dict:
    """What criteria() reads, over the seeds' runs: rates and latency are means of the seeds, counts are sums."""
    def mean(f):
        return float(np.mean([f(r) for r in runs]))

    def total(part, *keys):
        return {k: int(sum(part(r)[k] for r in runs)) for k in keys}

    return {
        "clean": {k: mean(lambda r: r["clean"][k]) for k in ("flagged_share", "fallback_share")},
        "episodes": {"all_types": {"recall": mean(lambda r: r["episodes"]["all_types"]["recall"]),
                                   **total(lambda r: r["episodes"]["all_types"], "detected", "episodes")}},
        "critical_faults": total(lambda r: r["critical_faults"], "fallback_after_detectable",
                                 "records_after_detectable", "faults_fully_covered", "faults"),
        "unseen_condition": total(lambda r: r["unseen_condition"], "moved_flagged", "moved_records",
                                  "test_flagged_unseen", "test_records"),
        "latency_ms": {"p95": mean(lambda r: r["latency_ms"]["p95"])},
    }


def criteria(name: str, s: dict) -> list[dict]:
    """The protocol's sensor, fault, operating-condition and latency criteria, pass or fail."""
    rows, eps = [], 1e-9

    def add(criterion, required, measured, ok):
        rows.append({"set": name, "criterion": criterion, "required": required, "measured": measured, "pass": bool(ok)})

    c, e, k, u, t = s["clean"], s["episodes"]["all_types"], s["critical_faults"], s["unseen_condition"], s["latency_ms"]
    add("clean records flagged", "<= 5 %", f"{c['flagged_share']:.2%}", c["flagged_share"] <= 0.05 + eps)
    add("clean fallback rate", "<= 1 %", f"{c['fallback_share']:.2%}", c["fallback_share"] <= 0.01 + eps)
    add("fault episode recall, all eight types", ">= 95 %", f"{e['recall']:.2%} ({e['detected']}/{e['episodes']})",
        e["recall"] >= 0.95 - eps)
    add("fallback on every critical fault after the earliest detectable cycle", "every record",
        f"{k['fallback_after_detectable']}/{k['records_after_detectable']} records, "
        f"{k['faults_fully_covered']}/{k['faults']} faults complete",
        k["records_after_detectable"] > 0 and k["fallback_after_detectable"] == k["records_after_detectable"])
    add("unknown condition: unseen_operating_condition", "every record",
        f"{u['moved_flagged']}/{u['moved_records']}", u["moved_flagged"] == u["moved_records"] > 0)
    add("in-range test records (settings only): unseen_operating_condition", "none",
        f"{u['test_flagged_unseen']}/{u['test_records']}", u["test_flagged_unseen"] == 0)
    add("95th percentile latency", "<= 500 ms", f"{t['p95']:.0f} ms", t["p95"] <= 500)
    return rows


# ------------------------------------------------------------------ outputs
def _pct(x, digits=1):
    return "-" if x is None else f"{100 * x:.{digits}f} %"


def summary(report: dict) -> str:
    out = ["# E10: sensor faults and system checks, FD001-FD004 (auto-generated by scripts/exp_multi_faults.py)", ""]
    if report["smoke"]:
        out += ["**Smoke run on a few engines. None of these numbers is a result.**", ""]
    seeds = ", ".join(map(str, report["model_seeds"]))
    out += [f"Success criteria: means over seeds {seeds} (docs/protocol.md), each seed's bundle on its own hold-out "
            f"engines, from the training files; counts are summed over the seeds. Code at {report['git_commit']}; "
            f"{report['seconds'] / 60:.0f} minutes. The protocol sets these criteria for FD002-FD004; FD001 is measured "
            "the same way for comparison. The tables after \"Per seed\" are seed 0, the models in the repository.", "",
            "## Success criteria", "", "| Set | Criterion | Required | Measured | Status |", "|---|---|---|---|---|"]
    out += [f"| {r['set']} | {r['criterion']} | {r['required']} | {r['measured']} | {'PASS' if r['pass'] else 'FAIL'} |"
            for r in report["criteria"]]
    out += ["", "## Per seed", "",
            "| Set | Clean records flagged | Clean fallback | Fault episode recall |", "|---|---|---|---|"]
    out += [f"| {name} | " + " | ".join(", ".join(_pct(v, d) for v in values[key]) for key, d in
                                        (("flagged_share", 2), ("fallback_share", 2), ("recall", 1))) + " |"
            for name, values in report["per_seed"].items()]
    out += ["", "## Sensor thresholds", "",
            "Rule: smallest value on E3's grid that flags at most 0.5 % of clean calibration records (seed 0).", "",
            "| Set | spike_z | stuck_k | bias_z | Passing the rule | Clean calibration records flagged | "
            "With the loosest value of every grid |", "|---|---|---|---|---|---|---|"]
    for name, s in report["sets"].items():
        th, ch = s["sensor_thresholds"], s["threshold_choice"]
        if ch is None:
            out.append(f"| {name} | {th['spike_z']} | {th['stuck_k']} | {th['bias_z']} | configured (not retuned) "
                       "| - | - |")
        else:
            loosest = ch.get("clean_flag_share_with_loosest_values")
            out.append(f"| {name} | {th['spike_z']} | {th['stuck_k']} | {th['bias_z']} | "
                       f"{', '.join(ch['chosen_by_rule']) or 'none'} | "
                       f"{_pct(ch['clean_flag_share_with_thresholds_used'], 2)} | {_pct(loosest, 2)} |")
    blocked = {n: s["threshold_choice"] for n, s in report["sets"].items()
               if s["threshold_choice"] and s["threshold_choice"]["no_value_passed"]}
    if blocked:
        out += ["", "Where no value passes, the configured one stays. Flags that remain at the loosest values: "
                + "; ".join(f"{n}: " + ", ".join(f"{k} {v}" for k, v in
                                                 list(ch["flags_with_loosest_values"].items())[:3])
                            for n, ch in blocked.items()) + "."]
    out += ["", "## Fault episode recall (the sensor checks; late-life onsets)", "",
            "Share of episodes whose sensor was flagged while the fault lasted, by the true RUL at the onset.", "",
            "| Set | Fault type | RUL " + " | RUL ".join(BAND_NAMES) + " | All | Episodes | Median delay |",
            "|---|---|" + "---|" * (len(BAND_NAMES) + 3)]
    for name, s in report["sets"].items():
        e = s["episodes"]
        for kind in ALL_TYPES:
            r = e["by_type"][kind]
            out.append(f"| {name} | {kind} | " + " | ".join(_pct(e["by_type_and_band"][kind][a]["recall"], 0)
                                                          for a in BAND_NAMES)
                       + f" | {_pct(r['recall'])} | {r['episodes']} | {r['median_delay'] if r['median_delay'] is not None else '-'} |")
        out.append(f"| {name} | **all eight** | " + " | ".join(_pct(e["by_band"][a]["recall"]) for a in BAND_NAMES)
                   + f" | **{_pct(e['all_types']['recall'], 2)}** | {e['all_types']['episodes']} | "
                     f"{e['all_types']['median_delay']} |")
        out.append(f"| {name} | the six FD001 types | - | - | - | - | {_pct(e['six_fd001_types']['recall'], 2)} | "
                   f"{e['six_fd001_types']['episodes']} | {e['six_fd001_types']['median_delay']} |")
    out += ["", "## Clean hold-out records through the service", "",
            "| Set | True RUL | Records | Flagged | Fallback | Review |", "|---|---|---|---|---|---|"]
    for name, s in report["sets"].items():
        c = s["clean"]
        for a, v in [*c["by_band"].items(), ("all", c)]:
            label = f"**{a}**" if a == "all" else a
            out.append(f"| {name} | {label} | {v['records']} | {_pct(v['flagged_share'], 2)} | "
                       f"{_pct(v['fallback_share'], 2)} | {_pct(v['review_share'])} |")
    out += ["", "Reasons of the clean fallbacks (engines affected): "
            + "; ".join(f"{n}: " + (", ".join(f"{k} {v}" for k, v in s["clean"]["fallback_reasons"].items()) or "none")
                        + f" ({s['clean']['engines_with_fallback']}/{s['engines']})"
                        for n, s in report["sets"].items()) + ".",
            "", "## Critical faults through the service", "",
            "| Set | Fault | Faults | Records after detectable | In fallback | Faults complete | "
            "In fallback from onset | Already in fallback at onset |", "|---|---|---|---|---|---|---|---|"]
    for name, s in report["sets"].items():
        for kind, v in [*s["critical_faults"]["by_kind"].items(), ("all three", s["critical_faults"])]:
            out.append(f"| {name} | {kind} | {v['faults']} | {v['records_after_detectable']} | "
                       f"{_pct(v['fallback_share_after_detectable'], 2)} | {v['faults_fully_covered']}/{v['faults']} | "
                       f"{_pct(v['fallback_share_from_onset'])} | {v['faults_already_in_fallback_at_onset']} |")
    out += ["", "Slow bias on a critical sensor (reported, not a criterion, as in E4): "
            + "; ".join(f"{n}: {b['detected']}/{b['faults']} reached fallback, median delay {b['median_delay']} cycles, "
                        f"{_pct(b['fallback_share_from_onset'])} of records from onset in fallback "
                        f"({b['already_in_fallback_at_onset']} already there at onset)"
                        for n, b in ((n, s["slow_bias"]) for n, s in report["sets"].items())) + "."]
    out += ["", "## Operating conditions and latency", "",
            "| Set | Moved settings flagged | In-range records flagged unseen | p50 | p95 | max | Model timeouts |",
            "|---|---|---|---|---|---|---|"]
    for name, s in report["sets"].items():
        u, t = s["unseen_condition"], s["latency_ms"]
        out.append(f"| {name} | {u['moved_flagged']}/{u['moved_records']} | {u['clean_flagged_unseen']}/{u['clean_records']} "
                   f"| {t['p50']:.0f} ms | {t['p95']:.0f} ms | {t['max']:.0f} ms | {t['model_timeouts']} |")
    d = report["design"]
    out += ["", "## Notes", "",
            f"- Faults are injected into raw readings. Sizes are in per-condition standard deviations of the fit engines "
            f"(FD001, FD003: one condition): spike {d['sizes_sd']['spike']}, bias, ramp and intermittent "
            f"{d['sizes_sd']['bias']}, slow critical bias {d['sizes_sd']['critical_bias']}. These are FD001's noise-unit "
            "sizes times 0.45, fixed before the first run.",
            "- Ramp: the bias grows from nothing to its full size. Intermittent: the offset is there for 2 records, gone "
            "for 2, and so on.",
            f"- Episodes: {d['repeats']} per engine and type, each alone on the stream, onset RUL rotating over the bands, "
            "the whole fault before the last record. A fault is found when its own sensor (or the timestamp) is flagged "
            "while it lasts.",
            "- Critical faults start late in life too. Earliest detectable: 2 records after onset (channel loss), 0 (four "
            "sensors missing), stuck_k - 2 (three stuck). Records before the onset are replayed through the service's "
            "restart path (same checks and state, no model call); this was checked to give the same fallbacks.",
            "- \"Moved settings\": one setting 1.05-3 tolerances from the record's condition. The in-range column counts "
            "hold-out records; the test files are read for their operating settings only (criteria table).",
            "- Latency was measured on the development PC (4 cores, 8 GB) while other jobs were running."]
    return "\n".join(out) + "\n"


def _plain(o):
    if isinstance(o, np.generic):
        return o.item()
    raise TypeError(type(o))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--smoke", action="store_true",
                        help="seed 0, 2 engines per set, one repeat, into a new temporary folder")
    parser.add_argument("--models", type=Path, default=ROOT / "models",
                        help="the folder scripts.train_multi wrote to (its archive/multi/ holds seeds 1-4)")
    args = parser.parse_args()
    smoke = args.smoke
    t0 = time.time()
    out_dir = Path(tempfile.mkdtemp(prefix="pdm-e10-smoke-")) if smoke else RES
    limit, repeats, critical_repeats = (2, 1, 1) if smoke else (None, REPEATS, CRITICAL_REPEATS)
    seeds = [0] if smoke else list(CFG.split.seeds)
    missing = [p for name in SETS for seed in seeds[1:] if not (p := bundle_path(args.models, name, seed)).is_file()]
    if missing:
        raise SystemExit(f"{len(missing)} seed bundles are missing, e.g. {missing[0]}: run python -m scripts.train_multi")
    runs = {name: [evaluate(name, limit, repeats, critical_repeats, seed, args.models) for seed in seeds]
            for name in SETS}
    sets = {name: r[0] for name, r in runs.items()}
    checks = [row for name in SETS for row in criteria(name, over_seeds(runs[name]))]
    per_seed = {name: {"flagged_share": [r["clean"]["flagged_share"] for r in rs],
                       "fallback_share": [r["clean"]["fallback_share"] for r in rs],
                       "recall": [r["episodes"]["all_types"]["recall"] for r in rs]} for name, rs in runs.items()}
    report = {"protocol": "docs/protocol.md", "smoke": smoke, "git_commit": git_commit(),
              "seconds": round(time.time() - t0), "cpus": os.cpu_count(), "model_seeds": seeds,
              "design": {"sizes_sd": {"spike": SPIKE_SD, "bias": BIAS_SD, "critical_bias": CRITICAL_BIAS_SD},
                         "noise_to_sd": NOISE_TO_SD, "rul_bands": BANDS, "repeats": repeats,
                         "critical_repeats": critical_repeats, "critical_durations": CRITICAL, "min_onset": MIN_ONSET,
                         "seed": SEED, "data": "hold-out engines of train_* (each seed's bundle)"},
              "criteria": checks, "all_criteria_pass": all(r["pass"] for r in checks), "per_seed": per_seed,
              "sets": sets}
    (out_dir / "e10_faults_multi.json").write_text(json.dumps(report, indent=2, default=_plain), encoding="utf-8")
    (out_dir / "e10_summary.md").write_text(summary(report), encoding="utf-8")
    print(f"{sum(r['pass'] for r in checks)}/{len(checks)} criteria pass; outputs in {out_dir} ({report['seconds']} s)")


if __name__ == "__main__":
    main()
