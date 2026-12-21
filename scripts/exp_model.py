"""E1 accuracy (MR-01), E2 uncertainty (MR-02), E8 subgroup analysis."""
from __future__ import annotations

import numpy as np
import pandas as pd

from exp_common import C, FIG, RES, get_bundle, plt, save_json
from pdm.baselines import ThresholdTrendRule
from pdm.config import CFG
from pdm.data import label_train
from pdm.features import SENSORS, build_matrix
from pdm.metrics import bootstrap_ci, interval_metrics, mae, mean_sd_ci, phm08_score, rmse

SEEDS = list(CFG.split.seeds)


def _last_mask(meta):
    return (meta.groupby("engine_id")["cycle"].transform("max") == meta["cycle"]).to_numpy()


def run_e1_e2_e8(train, test):
    Xte, yte, meta = build_matrix(test)
    Xte_raw, _, _ = build_matrix(test, kind="raw")
    last = _last_mask(meta)
    life = test.sort_values(["engine_id", "cycle"]).reset_index(drop=True)["life"].to_numpy()

    acc = {k: {"rmse_last": [], "phm_last": [], "mae_last": [], "rmse_all": []} for k in ("rule", "gbr_raw", "gbr_eng")}
    ci_last = {k: [] for k in acc}
    unc = {m: {"picp": [], "mpiw": [], "lower_violation": [], "upper_violation": [], "picp_last": [], "picp_late": [],
               "lowviol_late": []} for m in ("raw", "split_conformal", "cqr_sym", "cqr_asym", "cqr_mondrian")}
    stage_rows, life_rows = [], []
    per_seed_pred = {}

    for seed in SEEDS:
        b = get_bundle(seed, train)
        braw = get_bundle(seed, train, kind="raw")
        tr_df = train[train.engine_id.isin(b.split["train"])]
        rule = ThresholdTrendRule(SENSORS).fit(tr_df)
        # NB: the rule predicts per row of the test frame ordered like `meta`
        test_sorted = test.sort_values(["engine_id", "cycle"]).reset_index(drop=True)
        preds = {"rule": rule.predict(test_sorted), "gbr_raw": braw.model.predict(Xte_raw),
                 "gbr_eng": b.model.predict(Xte)}
        for k, p in preds.items():
            acc[k]["rmse_last"].append(rmse(yte[last], p[last]))
            acc[k]["phm_last"].append(phm08_score(yte[last], p[last]))
            acc[k]["mae_last"].append(mae(yte[last], p[last]))
            acc[k]["rmse_all"].append(rmse(yte, p))
            lo, hi = bootstrap_ci((yte[last] - p[last]) ** 2, n=CFG.evaluation.bootstrap_resamples, seed=seed)
            ci_last[k].append([float(np.sqrt(lo)), float(np.sqrt(hi))])
        p_eng, _, _ = b.model.predict_all(Xte)
        per_seed_pred[seed] = p_eng
        late = yte <= 30
        for mode in unc:
            lo, hi = b.model.interval(Xte, mode)
            lo, hi = np.minimum(lo, p_eng), np.maximum(hi, p_eng)
            m = interval_metrics(yte, lo, hi)
            for key in ("picp", "mpiw", "lower_violation", "upper_violation"):
                unc[mode][key].append(m[key])
            unc[mode]["picp_last"].append(interval_metrics(yte[last], lo[last], hi[last])["picp"])
            ml = interval_metrics(yte[late], lo[late], hi[late])
            unc[mode]["picp_late"].append(ml["picp"])
            unc[mode]["lowviol_late"].append(ml["lower_violation"])
            if mode in ("cqr_asym", "cqr_mondrian"):
                bins = [(0, 30), (30, 60), (60, 100), (100, 126)]
                for a, c_ in bins:
                    s = (yte >= a) & (yte < c_) if c_ < 126 else (yte >= a)
                    mm = interval_metrics(yte[s], lo[s], hi[s])
                    stage_rows.append({"seed": seed, "method": mode, "stage": f"{a}-{min(c_,125)}", "n": int(s.sum()),
                                       "rmse": rmse(yte[s], p_eng[s]), **mm})
                q1, q2 = np.quantile(life, [1 / 3, 2 / 3])
                for name, s in (("short-lived", life <= q1), ("medium", (life > q1) & (life <= q2)),
                                ("long-lived", life > q2)):
                    mm = interval_metrics(yte[s], lo[s], hi[s])
                    life_rows.append({"seed": seed, "method": mode, "group": name, "rmse": rmse(yte[s], p_eng[s]),
                                      "rmse_last": rmse(yte[s & last], p_eng[s & last]) if (s & last).any() else None, **mm})

    e1 = {"n_seeds": len(SEEDS), "metrics": {k: {m: mean_sd_ci(v) for m, v in d.items()} for k, d in acc.items()},
          "bootstrap_rmse_last_ci95_per_seed": ci_last,
          "mr01_ratio_per_seed": [e / r for e, r in zip(acc["gbr_eng"]["rmse_last"], acc["gbr_raw"]["rmse_last"])],
          "notes": "last = official FD001 evaluation point (final observed cycle of each of the 100 test engines); "
                   "all = every test cycle with derived ground-truth RUL. Targets use the rul_cap=125 convention."}
    e1["mr01_pass"] = bool(max(e1["mr01_ratio_per_seed"]) <= 1.05)
    save_json("e1_accuracy", e1)

    e2 = {m: {k: mean_sd_ci(v) for k, v in d.items()} for m, d in unc.items()}
    e2["mr02_pass_asym_cqr"] = bool(0.85 <= e2["cqr_asym"]["picp"]["mean"] <= 0.95 and
                                    all(0.85 <= v <= 0.95 for v in unc["cqr_asym"]["picp"]))
    save_json("e2_uncertainty", e2)

    sdf, ldf = pd.DataFrame(stage_rows), pd.DataFrame(life_rows)
    st = sdf[sdf.method == "cqr_asym"].groupby("stage").mean(numeric_only=True).drop(columns=["seed"])
    lf = ldf[ldf.method == "cqr_asym"].groupby("group").mean(numeric_only=True).drop(columns=["seed"])
    st_m = sdf[sdf.method == "cqr_mondrian"].groupby("stage").mean(numeric_only=True).drop(columns=["seed"])
    lf_m = ldf[ldf.method == "cqr_mondrian"].groupby("group").mean(numeric_only=True).drop(columns=["seed"])
    st_m.to_csv(RES / "e8_by_stage_mondrian.csv"); lf_m.to_csv(RES / "e8_by_lifetime_group_mondrian.csv")
    st.to_csv(RES / "e8_by_stage.csv")
    lf.to_csv(RES / "e8_by_lifetime_group.csv")
    save_json("e8_subgroups", {"by_stage": st.round(4).to_dict("index"), "by_lifetime": lf.round(4).to_dict("index"),
                               "by_stage_mondrian": st_m.round(4).to_dict("index"), "by_lifetime_mondrian": lf_m.round(4).to_dict("index")})

    _figures(e1, e2, st, lf, test, meta, Xte, yte, get_bundle(0, train), st_m)
    return e1, e2


def _figures(e1, e2, st, lf, test, meta, Xte, yte, b0, st_m):
    # F1: RUL trajectories with calibrated intervals
    p, lo, hi = b0.model.predict_all(Xte)
    eids = [34, 81, 24, 76]
    fig, axs = plt.subplots(1, 4, figsize=(13, 3.0), sharey=True)
    for ax, e in zip(axs, eids):
        s = (meta["engine_id"] == e).to_numpy()
        cyc = meta["cycle"].to_numpy()[s]
        ax.fill_between(cyc, lo[s], hi[s], color=C["blue"], alpha=0.2, label="90% interval (asym. CQR)")
        ax.plot(cyc, p[s], color=C["blue"], lw=1.4, label="GBR point RUL")
        ax.plot(cyc, yte[s], color="k", lw=1.0, ls="--", label="true RUL (capped)")
        ax.set_title(f"test engine {e}")
        ax.set_xlabel("cycle")
    axs[0].set_ylabel("RUL (cycles)")
    axs[0].legend(loc="lower left", fontsize=7)
    fig.tight_layout(); fig.savefig(FIG / "f1_rul_trajectories.png"); plt.close(fig)

    # F2: interval method comparison
    names = {"raw": "raw quantile\n(uncalibrated)", "split_conformal": "split conformal\n(symmetric residual)",
             "cqr_sym": "CQR symmetric", "cqr_asym": "CQR asymmetric\n(system)", "cqr_mondrian": "CQR asym.\nMondrian (ext.)"}
    fig, axs = plt.subplots(1, 3, figsize=(11, 3.2))
    for ax, (key, ttl, ref) in zip(axs, (("picp", "PICP (nominal 0.90)", 0.9), ("lower_violation", "Lower-tail violation (y < lower bound)", 0.05),
                                         ("mpiw", "Mean interval width (cycles)", None))):
        vals = [e2[m][key]["mean"] for m in names]
        sds = [e2[m][key]["sd"] for m in names]
        cols = [C["grey"], C["grey"], C["grey"], C["blue"], C["green"]]
        ax.bar(range(5), vals, yerr=sds, color=cols, capsize=3)
        if ref:
            ax.axhline(ref, color=C["red"], ls="--", lw=1)
        if key == "picp":
            ax.axhspan(0.85, 0.95, color=C["green"], alpha=0.1)
            ax.set_ylim(0.75, 1.0)
        ax.set_xticks(range(5)); ax.set_xticklabels(list(names.values()), fontsize=6)
        ax.set_title(ttl)
    fig.tight_layout(); fig.savefig(FIG / "f2_interval_methods.png"); plt.close(fig)

    # F3: accuracy comparison
    fig, ax = plt.subplots(figsize=(5.2, 3.2))
    lab = {"rule": "threshold/trend rule\n(non-AI)", "gbr_raw": "GBR, raw snapshot\n(reproduced baseline)",
           "gbr_eng": "GBR + engineered\nfeatures (system)"}
    v = [e1["metrics"][k]["rmse_last"]["mean"] for k in lab]
    s = [e1["metrics"][k]["rmse_last"]["sd"] for k in lab]
    ax.bar(range(3), v, yerr=s, color=[C["grey"], C["orange"], C["blue"]], capsize=3)
    for i, x in enumerate(v):
        ax.text(i, x + 0.6, f"{x:.1f}", ha="center", fontsize=8)
    ax.set_xticks(range(3)); ax.set_xticklabels(list(lab.values()), fontsize=7)
    ax.set_ylabel("RMSE at final test cycle (5 seeds)")
    fig.tight_layout(); fig.savefig(FIG / "f3_accuracy_baselines.png"); plt.close(fig)

    # F4: coverage by life stage
    fig, ax = plt.subplots(1, 2, figsize=(8, 3))
    w = 0.38; xs = np.arange(len(st))
    ax[0].bar(xs - w / 2, st["picp"], w, color=C["blue"], label="asym. CQR (system)")
    ax[0].bar(xs + w / 2, st_m.loc[st.index, "picp"], w, color=C["green"], label="Mondrian extension")
    ax[0].set_xticks(xs); ax[0].set_xticklabels(st.index); ax[0].legend(fontsize=7)
    ax[0].axhline(0.9, color=C["red"], ls="--", lw=1)
    ax[0].set_ylim(0.7, 1.0); ax[0].set_title("PICP by true-RUL stage"); ax[0].set_xlabel("true RUL range (cycles)")
    ax[1].bar(xs, st["rmse"], color=C["orange"]); ax[1].set_xticks(xs); ax[1].set_xticklabels(st.index); ax[1].set_title("RMSE by true-RUL stage"); ax[1].set_xlabel("true RUL range (cycles)")
    fig.tight_layout(); fig.savefig(FIG / "f4_coverage_by_stage.png"); plt.close(fig)
