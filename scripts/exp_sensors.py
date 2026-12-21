"""E3: sensor-health monitor evaluation (SR-01) + threshold justification (spike_z, stuck_k)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from exp_common import C, FIG, get_bundle, plt, save_json
from pdm.config import CFG
from pdm.faults import FAULT_TYPES, Episode, apply_episodes, make_episodes
from pdm.features import SENSORS
from pdm.metrics import mean_sd_ci
from pdm.validation import SensorMonitor


def run_monitor(stats, critical, df, cfg=None):
    """Return per-cycle set of flagged channels for one engine frame."""
    mon = SensorMonitor(stats, critical, cfg)
    flagged = []
    for _, r in df.iterrows():
        vals = {s: (None if np.isnan(r[s]) else float(r[s])) for s in SENSORS}
        f, _, _ = mon.check(1, vals, float(r["cycle"]))
        flagged.append({x.channel for x in f if x.channel != "__timestamp__"})
    return flagged


def clean_fp(stats, critical, test, cfg=None, n_engines=100):
    n = fp = 0
    for eid in sorted(test.engine_id.unique())[:n_engines]:
        g = test[test.engine_id == eid].sort_values("cycle")
        fl = run_monitor(stats, critical, g, cfg)
        fp += sum(1 for s in fl if s)
        n += len(fl)
    return fp / n


def run_e3(train, test):
    b = get_bundle(0, train)
    stats, crit = b.stats, b.critical
    per_seed = {k: {"episode_recall": [], "latency": [], "sample_recall": []} for k in FAULT_TYPES}
    overall_recall, fp_rate = [], []
    for seed in CFG.split.seeds:
        rng = np.random.default_rng(100 + seed)
        hit = {k: [0, 0] for k in FAULT_TYPES}
        lat = {k: [] for k in FAULT_TYPES}
        smp = {k: [0, 0] for k in FAULT_TYPES}
        n_fp = n_rec = 0
        for eid in sorted(test.engine_id.unique()):
            g = test[test.engine_id == eid].sort_values("cycle").reset_index(drop=True)
            if g["cycle"].max() < 45:
                continue
            eps = make_episodes(g, SENSORS, stats, rng, n=CFG.evaluation.fault_episodes_per_engine)
            faulty, labels = apply_episodes(g, eps, stats)
            fl = run_monitor(stats, crit, faulty)
            truth = {(int(c), ch) for c, ch in zip(labels["cycle"], labels["channel"])}
            for ep in eps:
                cycles = range(ep.onset, ep.onset + ep.duration)
                got = [c for c in cycles if c - 1 < len(fl) and ep.channel in fl[c - 1]]
                hit[ep.kind][1] += 1
                if got:
                    hit[ep.kind][0] += 1
                    lat[ep.kind].append(got[0] - ep.onset)
                for c in cycles:
                    if c - 1 < len(fl):
                        smp[ep.kind][1] += 1
                        smp[ep.kind][0] += int(ep.channel in fl[c - 1])
            # clean-cycle false positives inside the faulty stream: any flag on a channel with no injected fault
            for i, s in enumerate(fl):
                n_rec += 1
                if any((i + 1, ch) not in truth for ch in s):
                    n_fp += 1
        for k in FAULT_TYPES:
            per_seed[k]["episode_recall"].append(hit[k][0] / max(hit[k][1], 1))
            per_seed[k]["sample_recall"].append(smp[k][0] / max(smp[k][1], 1))
            per_seed[k]["latency"].append(float(np.mean(lat[k])) if lat[k] else float("nan"))
        tot = sum(h[0] for h in hit.values()), sum(h[1] for h in hit.values())
        overall_recall.append(tot[0] / tot[1])
        fp_rate.append(n_fp / n_rec)

    clean = clean_fp(stats, crit, test)
    e3 = {"by_type": {k: {m: mean_sd_ci(v) for m, v in d.items()} for k, d in per_seed.items()},
          "overall_episode_recall": mean_sd_ci(overall_recall),
          "false_positive_record_rate_in_faulty_streams": mean_sd_ci(fp_rate),
          "clean_stream_false_positive_record_rate": clean,
          "sr01_pass": bool(np.mean(overall_recall) >= 0.95 and clean <= 0.05)}

    # ---- sensitivity: spike magnitude sweep (honest limit of the rule) -----------------------
    sweep = {}
    for mag in (3, 5, 7, 10, 15, 20):
        rng = np.random.default_rng(7)
        h = n = 0
        for eid in sorted(test.engine_id.unique())[:40]:
            g = test[test.engine_id == eid].sort_values("cycle").reset_index(drop=True)
            if g["cycle"].max() < 60:
                continue
            ch = str(rng.choice(SENSORS))
            on = int(rng.integers(30, g["cycle"].max() - 5))
            ep = Episode(int(eid), ch, "spike", on, 1, float(mag))
            faulty, _ = apply_episodes(g, [ep], stats)
            fl = run_monitor(stats, crit, faulty)
            n += 1
            h += int(ch in fl[on - 1])
        sweep[mag] = h / n
    e3["spike_recall_by_sigma"] = sweep

    # ---- threshold justification: clean FP vs spike_z / stuck_k --------------------------------
    import types
    base = vars(CFG.sensor_monitor).copy()
    just = {"spike_z": {}, "stuck_k": {}}
    for z in (4, 5, 6, 7, 8):
        cfg = types.SimpleNamespace(**{**base, "spike_z": float(z)})
        just["spike_z"][z] = clean_fp(stats, crit, test, cfg, 40)
    for k in (3, 4, 5, 6, 8, 10):
        cfg = types.SimpleNamespace(**{**base, "stuck_k": k})
        just["stuck_k"][k] = clean_fp(stats, crit, test, cfg, 40)
    e3["threshold_justification_clean_fp"] = just
    save_json("e3_sensor_validation", e3)

    # ---- figure ---------------------------------------------------------------------------------
    fig, axs = plt.subplots(1, 3, figsize=(12, 3.1))
    t = list(FAULT_TYPES)
    axs[0].bar(t, [e3["by_type"][k]["episode_recall"]["mean"] for k in t], color=C["blue"])
    axs[0].axhline(0.95, color=C["red"], ls="--", lw=1); axs[0].set_ylim(0.8, 1.02)
    axs[0].set_title("Episode recall by fault type (SR-01 >= 0.95)")
    axs[1].plot(list(sweep), list(sweep.values()), "o-", color=C["orange"])
    axs[1].set_xlabel("spike magnitude (noise sigmas)"); axs[1].set_ylabel("recall")
    axs[1].set_title("Spike sensitivity (rule threshold = 7 sigma)")
    z = just["spike_z"]; k = just["stuck_k"]
    ax2 = axs[2]
    ax2.plot(list(z), [v * 100 for v in z.values()], "o-", color=C["blue"], label="spike_z")
    ax2.plot(list(k), [v * 100 for v in k.values()], "s-", color=C["purple"], label="stuck_k")
    ax2.axhline(5, color=C["red"], ls="--", lw=1); ax2.set_yscale("symlog", linthresh=0.01)
    ax2.set_title("Clean-data false-positive % vs threshold"); ax2.legend()
    fig.tight_layout(); fig.savefig(FIG / "f5_sensor_validation.png"); plt.close(fig)
    return e3
