"""E3: sensor-health monitor evaluation (SR-01) + how its thresholds were chosen.

Thresholds are swept on CALIBRATION engines. The test engines are used only to report the result.
"""
from __future__ import annotations

import types

import numpy as np

from exp_common import C, FIG, get_bundle, plt, save_json
from pdm.config import CFG
from pdm.faults import FAULT_TYPES, Episode, apply_episodes, make_episodes
from pdm.features import SENSORS
from pdm.metrics import mean_sd_ci
from pdm.validation import SensorMonitor

TAIL = 10      # flags this soon after a fault ends are its echo in the smoothed checks
CLEAN_LIMIT = 0.005   # threshold rule: the most sensitive setting that flags at most this share of clean records


def run_monitor(b, df, cfg=None):
    """Return per-cycle set of flagged channels ('__timestamp__' included) for one engine frame."""
    mon = SensorMonitor(b.stats, b.critical, cfg, b.consistency)
    flagged = []
    for r in df.to_dict("records"):
        vals = {s: (None if np.isnan(r[s]) else float(r[s])) for s in SENSORS}
        f, _, _ = mon.check(1, vals, float(r.get("ts", r["cycle"] * 3600)))
        flagged.append({x.channel for x in f})
    return flagged


def _engines(df, n=None, min_len=45):
    for eid in sorted(df.engine_id.unique())[:n]:
        g = df[df.engine_id == eid].sort_values("cycle").reset_index(drop=True)
        if g["cycle"].max() >= min_len:
            yield int(eid), g


def clean_fp(b, df, cfg=None, n_engines=None):
    flags = [s for _, g in _engines(df, n_engines, 0) for s in run_monitor(b, g, cfg)]
    return sum(bool(s) for s in flags) / len(flags)


def recall_at(b, df, kind, magnitude, duration, cfg=None, seed=7):
    """One fault of this kind and size per engine: share detected, mean delay."""
    rng = np.random.default_rng(seed)
    hit, delay = [], []
    for eid, g in _engines(df, None, max(60, duration + 32)):      # room for the onset and the whole fault
        ch = str(rng.choice(SENSORS))
        on = int(rng.integers(30, g["cycle"].max() - duration - 1))
        faulty, _ = apply_episodes(g, [Episode(eid, ch, kind, on, duration, magnitude * float(rng.choice([-1, 1])))], b.stats)
        fl = run_monitor(b, faulty, cfg)
        got = [c for c in range(on, on + duration) if ch in fl[c - 1]]
        hit.append(bool(got))
        if got:
            delay.append(got[0] - on)
    return {"recall": float(np.mean(hit)), "delay": float(np.mean(delay)) if delay else None}


def run_e3(train, test):
    b = get_bundle(0, train)
    per_seed = {k: {"episode_recall": [], "latency": [], "sample_recall": []} for k in FAULT_TYPES}
    overall, fp_rate, precision, precision_tail = [], [], [], []
    for seed in CFG.split.seeds:
        rng = np.random.default_rng(100 + seed)
        hit = {k: [0, 0] for k in FAULT_TYPES}
        lat = {k: [] for k in FAULT_TYPES}
        smp = {k: [0, 0] for k in FAULT_TYPES}
        n_fp = n_rec = tp = tp_tail = flags = 0
        for _, g in _engines(test):
            eps = make_episodes(g, SENSORS, b.stats, rng, n=CFG.evaluation.fault_episodes_per_engine)
            faulty, labels = apply_episodes(g, eps, b.stats)
            fl = run_monitor(b, faulty)
            truth = {(int(c), ch) for c, ch in zip(labels["cycle"], labels["channel"])}
            near = truth | {(c + k, ch) for c, ch in truth for k in range(1, TAIL + 1)}
            for ep in eps:
                cycles = [c for c in range(ep.onset, ep.onset + ep.duration) if c - 1 < len(fl)]
                got = [c for c in cycles if ep.channel in fl[c - 1]]
                hit[ep.kind][1] += 1
                if got:
                    hit[ep.kind][0] += 1
                    lat[ep.kind].append(got[0] - ep.onset)
                smp[ep.kind][1] += len(cycles)
                smp[ep.kind][0] += len(got)
            for i, s in enumerate(fl):
                n_rec += 1
                flags += len(s)
                tp += sum((i + 1, ch) in truth for ch in s)
                tp_tail += sum((i + 1, ch) in near for ch in s)
                n_fp += any((i + 1, ch) not in near for ch in s)
        for k in FAULT_TYPES:
            per_seed[k]["episode_recall"].append(hit[k][0] / max(hit[k][1], 1))
            per_seed[k]["sample_recall"].append(smp[k][0] / max(smp[k][1], 1))
            per_seed[k]["latency"].append(float(np.mean(lat[k])) if lat[k] else float("nan"))
        overall.append(sum(h[0] for h in hit.values()) / sum(h[1] for h in hit.values()))
        fp_rate.append(n_fp / n_rec)
        precision.append(tp / flags)
        precision_tail.append(tp_tail / flags)

    clean = clean_fp(b, test)
    e3 = {"by_type": {k: {m: mean_sd_ci(v) for m, v in d.items()} for k, d in per_seed.items()},
          "overall_episode_recall": mean_sd_ci(overall),
          "precision_flag_level": mean_sd_ci(precision), "precision_allowing_10_cycle_tail": mean_sd_ci(precision_tail),
          "false_positive_record_rate_in_faulty_streams": mean_sd_ci(fp_rate),
          "clean_stream_false_positive_record_rate": clean}
    e3["sr01_pass"] = bool(np.mean(overall) >= 0.95 and clean <= 0.05)

    # ---- honest limits: detection against fault size (reported on test engines) ----------------
    e3["spike_recall_by_sigma"] = {m: recall_at(b, test, "spike", m, 1)["recall"] for m in (3, 5, 7, 10, 15, 20)}
    e3["bias_recall_by_sigma"] = {m: recall_at(b, test, "bias", m, 30) for m in (1, 2, 3, 4, 6, 8)}

    # ---- how the thresholds were chosen (CALIBRATION engines only) ------------------------------
    cal = train[train.engine_id.isin(b.split["calib"])]
    base = vars(CFG.sensor_monitor).copy()
    cfg = lambda **kw: types.SimpleNamespace(**{**base, **kw})
    just = {"spike_z": {}, "stuck_k": {}, "bias_z": {}}
    for z in (4, 5, 6, 7, 8):
        just["spike_z"][z] = {"clean_flag_rate": clean_fp(b, cal, cfg(spike_z=float(z))),
                              "recall_6sigma": recall_at(b, cal, "spike", 6, 1, cfg(spike_z=float(z)))["recall"],
                              "recall_8sigma": recall_at(b, cal, "spike", 8, 1, cfg(spike_z=float(z)))["recall"]}
    for k in (3, 4, 5, 6, 8, 10):
        just["stuck_k"][k] = {"clean_flag_rate": clean_fp(b, cal, cfg(stuck_k=k)),
                              **recall_at(b, cal, "stuck", 0, 20, cfg(stuck_k=k))}
    for z in (1.5, 2.0, 2.5, 3.0, 3.5):
        just["bias_z"][z] = {"clean_flag_rate": clean_fp(b, cal, cfg(bias_z=z)),
                             **recall_at(b, cal, "bias", 4, 30, cfg(bias_z=z))}
    e3["threshold_choice_on_calibration_engines"] = just
    # for all three settings a smaller value is more sensitive
    e3["selection_rule"] = f"smallest value flagging at most {CLEAN_LIMIT:.1%} of clean calibration records"
    e3["chosen_by_rule"] = {n: next((v for v, r in g.items() if r["clean_flag_rate"] <= CLEAN_LIMIT), None) for n, g in just.items()}
    e3["configured"] = {n: getattr(CFG.sensor_monitor, n) for n in just}
    save_json("e3_sensor_validation", e3)

    # ---- figure ---------------------------------------------------------------------------------
    fig, axs = plt.subplots(1, 3, figsize=(12.5, 3.2))
    t = list(FAULT_TYPES)
    axs[0].bar(t, [e3["by_type"][k]["episode_recall"]["mean"] for k in t], color=C["blue"])
    axs[0].axhline(0.95, color=C["red"], ls="--", lw=1); axs[0].set_ylim(0, 1.05)
    axs[0].set_title("Episode recall by fault type (SR-01 >= 0.95)")
    sw, bw = e3["spike_recall_by_sigma"], e3["bias_recall_by_sigma"]
    axs[1].plot(list(sw), list(sw.values()), "o-", color=C["orange"], label="spike")
    axs[1].plot(list(bw), [v["recall"] for v in bw.values()], "s-", color=C["purple"], label="slow bias")
    axs[1].set_xlabel("fault size (noise standard deviations)"); axs[1].set_ylabel("recall"); axs[1].legend(fontsize=7)
    axs[1].set_title("Recall against fault size")
    for (name, label, col) in (("spike_z", "spike_z", C["blue"]), ("stuck_k", "stuck_k", C["purple"]), ("bias_z", "bias_z", C["green"])):
        axs[2].plot(list(just[name]), [v["clean_flag_rate"] * 100 for v in just[name].values()], "o-", color=col, label=label)
    axs[2].set_ylim(bottom=0); axs[2].set_xlabel("threshold value"); axs[2].legend(fontsize=7)
    axs[2].set_title("Clean calibration records flagged (%)")
    fig.tight_layout(); fig.savefig(FIG / "f5_sensor_validation.png"); plt.close(fig)
    return e3
