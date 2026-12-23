"""E5: maintenance outcome. Every alert rule gets its threshold chosen the same way on CALIBRATION engines,
then is compared on HOLD-OUT run-to-failure engines. Also records how the gate thresholds were chosen.

Selection rule: of the settings that warn at least `planning_horizon` cycles ahead for >= 95 % of engines,
take the one that wastes the least engine life.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from exp_common import C, FIG, get_bundle, plt, prefetch, save_json
from pdm.baselines import ThresholdTrendRule, fixed_schedule_policy
from pdm.config import CFG
from pdm.features import SENSORS, build_matrix

LOWER_BOUNDS = (10, 15, 20, 25, 30, 35, 40, 45, 50, 60)
PERSIST = (1, 3, 5)
POLICIES = ("system (CQR lower bound)", "point GBR only", "threshold/trend rule")


def _first_trigger(sig, thr, persist):
    run = 0
    for i, v in enumerate(sig):
        run = run + 1 if v <= thr else 0
        if run >= persist:
            return i + 1
    return None


def _signals(train, part):
    """(seed, engine, life, {policy: signal per cycle}) for every engine of a partition, all seeds."""
    for seed in CFG.split.seeds:
        b = get_bundle(seed, train)
        rule = ThresholdTrendRule(SENSORS).fit(train[train.engine_id.isin(b.split["train"])])
        for eid, g in train[train.engine_id.isin(b.split[part])].groupby("engine_id"):
            g = g.sort_values("cycle")
            X, _, _ = build_matrix(g)
            p, lo, _ = b.model.predict_all(X)
            yield seed, int(eid), int(g["cycle"].max()), dict(zip(POLICIES, (lo, p, rule.predict(g))))


def _outcome(signals, policy, thr, persist):
    lead = []
    for _, _, life, sig in signals:
        t = _first_trigger(sig[policy], thr, persist)
        lead.append(life - t if t else -1)
    lead = np.array(lead, float)
    horizon = CFG.gate.planning_horizon
    return {"warned_in_time": float(np.mean(lead >= horizon)), "lead_time_median": float(np.median(lead)),
            "lead_time_p10": float(np.quantile(lead, 0.10)), "mean_wasted_life_cycles": float(np.mean(np.clip(lead, 0, None))),
            "missed_or_late_lt5_cycles": float(np.mean(lead < 5))}


def _choose(grid):
    ok = [g for g in grid if g["warned_in_time"] >= 0.95]
    return min(ok or grid, key=lambda g: (g["mean_wasted_life_cycles"] if ok else -g["warned_in_time"], -g["persistence"]))


def run_e5(train):
    prefetch(train, CFG.split.seeds, kinds=("full",))
    cal, hold = list(_signals(train, "calib")), list(_signals(train, "holdout"))
    out = {"planning_horizon_cycles": CFG.gate.planning_horizon, "n_engine_runs": len(hold), "policies": {}, "choice_on_calibration": {}}
    for name in POLICIES:
        grid = [{"threshold": t, "persistence": k, **_outcome(cal, name, t, k)} for t in LOWER_BOUNDS for k in PERSIST]
        best = _choose(grid)
        out["choice_on_calibration"][name] = {"chosen": best, "grid": grid}
        out["policies"][name] = {"threshold": best["threshold"], "persistence": best["persistence"],
                                 **_outcome(hold, name, best["threshold"], best["persistence"])}
    L, P = CFG.gate.risk_lower_bound, CFG.gate.risk_persistence
    out["deployed_setting"] = {"threshold": L, "persistence": P, **_outcome(hold, POLICIES[0], L, P)}

    # width_max: how much review work each quantile costs, and whether wide intervals really are worse
    rows = {}
    for q in (0.80, 0.90, 0.95):
        share, wide_err, other_err = [], [], []
        for seed in CFG.split.seeds:
            b = get_bundle(seed, train)
            X, y, _ = build_matrix(train[train.engine_id.isin(b.split["calib"])])
            p, lo, hi = b.model.predict_all(X)
            wide = (hi - lo) > np.quantile(b.model.cal["widths"], q)
            share.append(wide.mean()); wide_err.append(np.abs(p - y)[wide].mean()); other_err.append(np.abs(p - y)[~wide].mean())
        rows[str(q)] = {"share_reviewed": float(np.mean(share)), "mean_abs_error_wide": float(np.mean(wide_err)),
                        "mean_abs_error_other": float(np.mean(other_err))}
    out["width_quantile_on_calibration"] = rows

    lives = np.array([life for _, _, life, _ in hold])
    sched = {}
    for q, lab in ((0.0, "no failures (min life)"), (0.05, "5% failures"), (0.10, "10% failures")):
        sched[lab] = fixed_schedule_policy(lives, int(np.floor(np.quantile(lives, q))))
    out["fixed_schedule"] = sched
    out["life_stats"] = {"min": int(lives.min()), "median": float(np.median(lives)), "max": int(lives.max())}
    save_json("e5_maintenance_outcome", out)

    fig, axs = plt.subplots(1, 2, figsize=(10.5, 3.3))
    for name, col in zip(POLICIES, (C["blue"], C["orange"], C["grey"])):
        g = [x for x in out["choice_on_calibration"][name]["grid"] if x["persistence"] == P]
        axs[0].plot([x["mean_wasted_life_cycles"] for x in g], [x["warned_in_time"] for x in g], "o-", color=col, label=name, ms=3)
    axs[0].axhline(0.95, color=C["red"], ls="--", lw=1); axs[0].set_xlabel("mean wasted life (cycles)")
    axs[0].set_ylabel(f"engines warned >= {CFG.gate.planning_horizon} cycles ahead"); axs[0].set_title("Calibration: warning against waste")
    axs[0].legend(fontsize=7)
    names = ["system", "point only", "rule", "no-failure\nschedule", "5%-failure\nschedule"]
    pol = [out["policies"][n] for n in POLICIES]
    waste = [v["mean_wasted_life_cycles"] for v in pol] + [sched[k]["mean_wasted_cycles"] for k in list(sched)[:2]]
    axs[1].bar(names, waste, color=[C["blue"], C["orange"], C["grey"], C["grey"], C["grey"]])
    for i, w in enumerate(waste):
        note = f"{pol[i]['warned_in_time']:.0%} in time" if i < 3 else f"fail {sched[list(sched)[i - 3]]['failure_rate']:.0%}"
        axs[1].text(i, w + 1, f"{w:.0f}\n{note}", ha="center", fontsize=7)
    axs[1].set_ylim(0, max(waste) * 1.25); axs[1].set_ylabel("mean wasted life (cycles)"); axs[1].set_title("Hold-out engines")
    fig.tight_layout(); fig.savefig(FIG / "f7_maintenance_outcome.png"); plt.close(fig)
    return out
