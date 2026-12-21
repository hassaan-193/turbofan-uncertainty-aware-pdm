"""E5: maintenance-outcome simulation on held-out run-to-failure engines (benefit over fixed schedule / point model)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from exp_common import C, FIG, get_bundle, plt, save_json
from pdm.baselines import ThresholdTrendRule, fixed_schedule_policy
from pdm.config import CFG
from pdm.features import SENSORS, build_matrix


def _first_trigger(sig, thr, persist):
    run = 0
    for i, v in enumerate(sig):
        run = run + 1 if v <= thr else 0
        if run >= persist:
            return i + 1
    return None


def run_e5(train):
    L, P = CFG.gate.risk_lower_bound, CFG.gate.risk_persistence
    rows = []
    for seed in CFG.split.seeds:
        b = get_bundle(seed, train)
        ho = train[train.engine_id.isin(b.split["holdout"])]
        rule = ThresholdTrendRule(SENSORS).fit(train[train.engine_id.isin(b.split["train"])])
        for eid, g in ho.groupby("engine_id"):
            g = g.sort_values("cycle")
            X, y, _ = build_matrix(g)
            p, lo, hi = b.model.predict_all(X)
            life = int(g["cycle"].max())
            rp = rule.predict(g)
            sigs = {"system (CQR lower bound)": lo, "point GBR only": p, "threshold/trend rule": rp}
            for name, sg in sigs.items():
                t = _first_trigger(sg, L, P)
                rows.append({"seed": seed, "engine": int(eid), "policy": name, "life": life,
                             "trigger": t, "lead": (life - t) if t else None})
    df = pd.DataFrame(rows)
    out = {"risk_lower_bound": L, "persistence": P, "n_engine_runs": int(df["engine"].count() / 3), "policies": {}}
    for name, d in df.groupby("policy"):
        lead = d["lead"].dropna()
        trig = d["trigger"].notna()
        out["policies"][name] = {
            "alerted_fraction": float(trig.mean()),
            "missed_or_late_lt5_cycles": float(1 - (d["lead"].fillna(-1) >= 5).mean()),
            "lead_time_median": float(lead.median()), "lead_time_p10": float(lead.quantile(0.10)),
            "lead_time_p90": float(lead.quantile(0.90)),
            "premature_gt_80_cycles": float((d["lead"].fillna(-1) > 80).mean()),
            "mean_wasted_life_cycles": float(lead.clip(lower=0).mean()),
        }
    lives = df.drop_duplicates(["seed", "engine"])["life"].to_numpy()
    sched = {}
    for q, lab in ((0.0, "no failures (min life)"), (0.05, "5% failures"), (0.10, "10% failures")):
        s = int(np.floor(np.quantile(lives, q)))
        sched[lab] = fixed_schedule_policy(lives, s)
    out["fixed_schedule"] = sched
    out["life_stats"] = {"min": int(lives.min()), "median": float(np.median(lives)), "max": int(lives.max())}
    sysd = out["policies"]["system (CQR lower bound)"]
    out["benefit"] = {
        "wasted_life_vs_no_failure_schedule_cycles": sched["no failures (min life)"]["mean_wasted_cycles"] - sysd["mean_wasted_life_cycles"],
        "relative_waste_reduction": 1 - sysd["mean_wasted_life_cycles"] / max(sched["no failures (min life)"]["mean_wasted_cycles"], 1e-9),
    }
    save_json("e5_maintenance_outcome", out)

    fig, axs = plt.subplots(1, 2, figsize=(10, 3.2))
    for name, col in (("system (CQR lower bound)", C["blue"]), ("point GBR only", C["orange"]), ("threshold/trend rule", C["grey"])):
        d = df[df.policy == name]["lead"].fillna(-5)
        axs[0].hist(d, bins=np.arange(-10, 200, 8), alpha=0.55, color=col, label=name)
    axs[0].axvline(0, color="k", lw=0.8); axs[0].set_xlabel("lead time before failure (cycles); -5 = never alerted")
    axs[0].set_ylabel("engine runs (5 seeds x 20 hold-out engines)"); axs[0].legend(fontsize=7)
    names = ["system", "no-failure\nschedule", "5%-failure\nschedule", "10%-failure\nschedule"]
    waste = [sysd["mean_wasted_life_cycles"]] + [sched[k]["mean_wasted_cycles"] for k in sched]
    fail = [0.0] + [sched[k]["failure_rate"] * 100 for k in sched]
    axs[1].bar(names, waste, color=[C["blue"], C["grey"], C["grey"], C["grey"]])
    for i, (w, f) in enumerate(zip(waste, fail)):
        axs[1].text(i, w + 1.5, f"{w:.0f}\nfail {f:.0f}%", ha="center", fontsize=7)
    axs[1].set_ylabel("mean wasted useful life (cycles)"); axs[1].set_title("Wasted life vs failures")
    fig.tight_layout(); fig.savefig(FIG / "f7_maintenance_outcome.png"); plt.close(fig)
    return out
