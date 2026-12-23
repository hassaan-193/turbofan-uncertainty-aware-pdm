"""E1 accuracy (MR-01), E2 uncertainty (MR-02), E8 subgroup analysis."""
from __future__ import annotations

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from exp_common import C, FIG, RES, get_bundle, plt, prefetch, save_json
from pdm.baselines import PaperBaseline, ThresholdTrendRule
from pdm.config import CFG
from pdm.features import SENSORS, build_matrix
from pdm.metrics import bootstrap_ci, interval_metrics, mae, mean_sd_ci, phm08_score, rmse
from pdm.model import GBRCQR

SEEDS = list(CFG.split.seeds)
PUBLISHED = {"source": "Robinson, IJPHM 17(1), 2026, FD001", "rmse": 13.26, "phm08": 301.1, "picp": 0.92, "mpiw": 47.6}
MODES = ("raw", "split_conformal", "cqr_sym", "cqr_equal", "cqr_asym", "cqr_mondrian")


def _last_mask(meta):
    return (meta.groupby("engine_id")["cycle"].transform("max") == meta["cycle"]).to_numpy()


def _paper(seed, train, test, split, full_point):
    tr_df = train[train.engine_id.isin(split["train"])]
    ca_df = train[train.engine_id.isin(split["calib"])]
    m = PaperBaseline(SENSORS, seed).fit(tr_df, ca_df, point_df=train if full_point else None)
    return m.predict_last(test)


def _pinball(y, p, q):
    d = y - p
    return float(np.mean(np.maximum(q * d, (q - 1) * d)))


def run_e1_e2_e8(train, test):
    prefetch(train, SEEDS)
    Xte, yte, meta = build_matrix(test)
    Xte_raw, _, _ = build_matrix(test, kind="raw")
    last = _last_mask(meta)
    ordered = test.sort_values(["engine_id", "cycle"]).reset_index(drop=True)
    life, yun = ordered["life"].to_numpy(), ordered["rul"].to_numpy(float)

    names = ("rule", "gbr_raw", "paper", "paper_full", "gbr_eng")
    acc = {k: {"rmse_last": [], "rmse_last_uncapped": [], "phm_last": [], "mae_last": [], "rmse_all": [],
               "picp_last": [], "mpiw_last": [], "lower_violation_last": []} for k in names}
    ci_last = {k: [] for k in names}
    keys = ("picp", "mpiw", "lower_violation", "upper_violation", "picp_last", "picp_nonplateau", "picp_uncapped",
            "picp_late", "lowviol_late", "upper_near_failure", "width_near_failure")
    unc = {m: {k: [] for k in keys} for m in MODES}
    stage_rows, life_rows = [], []

    print("  [E1] reproducing the published baseline", flush=True)
    splits = {s: get_bundle(s, train).split for s in SEEDS}
    paper = dict(zip([(s, f) for s in SEEDS for f in (False, True)], joblib.Parallel(n_jobs=2)(
        joblib.delayed(_paper)(s, train, test, splits[s], f) for s in SEEDS for f in (False, True))))

    for seed in SEEDS:
        b = get_bundle(seed, train)
        braw = get_bundle(seed, train, kind="raw")
        rule = ThresholdTrendRule(SENSORS).fit(train[train.engine_id.isin(b.split["train"])])
        preds = {"rule": rule.predict(ordered), "gbr_raw": braw.model.predict(Xte_raw), "gbr_eng": b.model.predict(Xte)}
        intervals = {"gbr_raw": braw.model.predict_all(Xte_raw)[1:], "gbr_eng": b.model.predict_all(Xte)[1:]}
        for k in names:
            if k.startswith("paper"):
                p, lo, hi = paper[(seed, k == "paper_full")]        # already final cycle only
                ytl, yul = yte[last], yun[last]
                iv = (lo, hi)
            else:
                p, ytl, yul = preds[k][last], yte[last], yun[last]
                iv = (intervals[k][0][last], intervals[k][1][last]) if k in intervals else None
                acc[k]["rmse_all"].append(rmse(yte, preds[k]))
            acc[k]["rmse_last"].append(rmse(ytl, p))
            acc[k]["rmse_last_uncapped"].append(rmse(yul, p))
            acc[k]["phm_last"].append(phm08_score(ytl, p))
            acc[k]["mae_last"].append(mae(ytl, p))
            if iv:
                im = interval_metrics(ytl, *iv)
                acc[k]["picp_last"].append(im["picp"])
                acc[k]["mpiw_last"].append(im["mpiw"])
                acc[k]["lower_violation_last"].append(im["lower_violation"])
            a, c_ = bootstrap_ci((ytl - p) ** 2, n=CFG.evaluation.bootstrap_resamples, seed=seed)
            ci_last[k].append([float(np.sqrt(a)), float(np.sqrt(c_))])

        p_eng = b.model.predict(Xte)
        late, rising, near = yte <= 30, yun < CFG.data.rul_cap, yte <= 20
        for mode in MODES:
            lo, hi = b.model.interval(Xte, mode)
            lo, hi = np.minimum(lo, p_eng), np.maximum(hi, p_eng)
            m = interval_metrics(yte, lo, hi)
            for key in ("picp", "mpiw", "lower_violation", "upper_violation"):
                unc[mode][key].append(m[key])
            unc[mode]["picp_last"].append(interval_metrics(yte[last], lo[last], hi[last])["picp"])
            unc[mode]["picp_nonplateau"].append(interval_metrics(yte[rising], lo[rising], hi[rising])["picp"])
            unc[mode]["picp_uncapped"].append(interval_metrics(yun, lo, hi)["picp"])
            ml = interval_metrics(yte[late], lo[late], hi[late])
            unc[mode]["picp_late"].append(ml["picp"])
            unc[mode]["lowviol_late"].append(ml["lower_violation"])
            unc[mode]["upper_near_failure"].append(float(np.median(hi[near])))
            unc[mode]["width_near_failure"].append(float(np.median((hi - lo)[near])))
            if mode in ("cqr_asym", "cqr_mondrian"):
                for a, c_ in [(0, 30), (30, 60), (60, 100), (100, 126)]:
                    s = (yte >= a) & (yte < c_) if c_ < 126 else (yte >= a)
                    mm = interval_metrics(yte[s], lo[s], hi[s])
                    stage_rows.append({"seed": seed, "method": mode, "stage": f"{a}-{min(c_,125)}", "n": int(s.sum()),
                                       "rmse": rmse(yte[s], p_eng[s]), **mm})
                q1, q2 = np.quantile(life, [1 / 3, 2 / 3])
                for name, s in (("short-lived", life <= q1), ("medium", (life > q1) & (life <= q2)), ("long-lived", life > q2)):
                    mm = interval_metrics(yte[s], lo[s], hi[s])
                    life_rows.append({"seed": seed, "method": mode, "group": name, "rmse": rmse(yte[s], p_eng[s]),
                                      "rmse_last": rmse(yte[s & last], p_eng[s & last]) if (s & last).any() else None, **mm})

    stat = lambda d: {m: mean_sd_ci(v) for m, v in d.items() if v}
    e1 = {"n_seeds": len(SEEDS), "metrics": {k: stat(d) for k, d in acc.items()}, "published": PUBLISHED,
          "bootstrap_rmse_last_ci95_per_seed": ci_last,
          "mr01_ratio_per_seed": [e / r for e, r in zip(acc["gbr_eng"]["rmse_last"], acc["paper"]["rmse_last"])],
          "mr01_ratio_to_published": max(acc["gbr_eng"]["rmse_last"]) / PUBLISHED["rmse"],
          "notes": "gbr_raw = our GBR without engineered features (component ablation); paper = re-implemented "
                   "published method on our engine split; paper_full = the same with the point model on all 100 "
                   "training engines, as published. 'last' = final observed cycle of the 100 test engines; targets "
                   "capped at 125 unless 'uncapped'."}
    e1["mr01_pass"] = bool(max(e1["mr01_ratio_per_seed"]) <= 1.05 and e1["mr01_ratio_to_published"] <= 1.05)
    save_json("e1_accuracy", e1)

    e2 = {m: stat(d) for m, d in unc.items()}
    e2["mr02_pass_asym_cqr"] = bool(all(0.85 <= v <= 0.95 for v in unc["cqr_asym"]["picp"]))
    e2.update(_holdout_studies(train))
    save_json("e2_uncertainty", e2)

    sdf, ldf = pd.DataFrame(stage_rows), pd.DataFrame(life_rows)
    pick = lambda df, mode, by: df[df.method == mode].groupby(by).mean(numeric_only=True).drop(columns=["seed"])
    st, lf = pick(sdf, "cqr_asym", "stage"), pick(ldf, "cqr_asym", "group")
    st_m, lf_m = pick(sdf, "cqr_mondrian", "stage"), pick(ldf, "cqr_mondrian", "group")
    st_m.to_csv(RES / "e8_by_stage_mondrian.csv"); lf_m.to_csv(RES / "e8_by_lifetime_group_mondrian.csv")
    st.to_csv(RES / "e8_by_stage.csv")
    lf.to_csv(RES / "e8_by_lifetime_group.csv")
    save_json("e8_subgroups", {"by_stage": st.round(4).to_dict("index"), "by_lifetime": lf.round(4).to_dict("index"),
                               "by_stage_mondrian": st_m.round(4).to_dict("index"), "by_lifetime_mondrian": lf_m.round(4).to_dict("index")})

    _figures(e1, e2, st, test, meta, Xte, yte, get_bundle(0, train), st_m)
    return e1, e2


def _fit_r(r, X, y, Xc, yc):
    return GBRCQR(seed=0, r=r).fit(X, y).calibrate(Xc, yc)


def _holdout_studies(train):
    """Design choices, judged on hold-out engines of the seed-0 split (never on the test set)."""
    b = get_bundle(0, train)
    X, y, _ = build_matrix(train[train.engine_id.isin(b.split["train"])])
    Xc, yc, _ = build_matrix(train[train.engine_id.isin(b.split["calib"])])
    Xh, yh, _ = build_matrix(train[train.engine_id.isin(b.split["holdout"])])
    near = yh <= 20

    def row(lo, hi):
        m = interval_metrics(yh, lo, hi)
        return {**m, "upper_near_failure": float(np.median(hi[near])), "width_near_failure": float(np.median((hi - lo)[near]))}

    models = dict(zip((3, 4), joblib.Parallel(n_jobs=2)(joblib.delayed(_fit_r)(r, X, y, Xc, yc) for r in (3, 4))))
    sens = {"1": row(*b.model.interval(Xh, "cqr_equal")), "2": row(*b.model.interval(Xh, "cqr_asym"))}
    sens.update({str(r): row(*m.interval(Xh)) for r, m in models.items()})

    # the learner: histogram boosting (first version of this project) against classic gradient boosting
    old = dict(max_iter=250, learning_rate=0.06, max_leaf_nodes=15, min_samples_leaf=40, l2_regularization=1.0,
               random_state=0, early_stopping=False, loss="quantile")
    qs = (b.model.alpha_lo, 1 - b.model.alpha_hi)
    learners = {}
    for name, (lo, hi) in (("HistGradientBoosting", [HistGradientBoostingRegressor(quantile=q, **old).fit(X, y).predict(Xh) for q in qs]),
                           ("GradientBoosting (used)", (b.model.q_lo_.predict(Xh), b.model.q_hi_.predict(Xh)))):
        learners[name] = {"pinball_lower": _pinball(yh, lo, qs[0]), "pinball_upper": _pinball(yh, hi, qs[1]),
                          "upper_near_failure": float(np.median(hi[near]))}
    return {"asymmetry_sensitivity_holdout": sens, "learner_comparison_holdout": learners}


def _figures(e1, e2, st, test, meta, Xte, yte, b0, st_m):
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
    names = {"raw": "raw quantiles\n(uncalibrated)", "split_conformal": "split\nconformal", "cqr_sym": "CQR\nsymmetric",
             "cqr_equal": "CQR equal\ntails", "cqr_asym": "CQR asym.\nr=2 (system)", "cqr_mondrian": "asym.\nMondrian"}
    fig, axs = plt.subplots(1, 3, figsize=(12.5, 3.2))
    for ax, (key, ttl, ref) in zip(axs, (("picp", "PICP (nominal 0.90)", 0.9),
                                         ("lower_violation", "Lower-tail violation (truth below lower bound)", 0.1 / 3),
                                         ("mpiw", "Mean interval width (cycles)", None))):
        vals = [e2[m][key]["mean"] for m in names]
        sds = [e2[m][key]["sd"] for m in names]
        ax.bar(range(len(names)), vals, yerr=sds, color=[C["grey"]] * 4 + [C["blue"], C["green"]], capsize=3)
        if ref:
            ax.axhline(ref, color=C["red"], ls="--", lw=1)
        if key == "picp":
            ax.axhspan(0.85, 0.95, color=C["green"], alpha=0.1)
            ax.set_ylim(0.6, 1.0)
        ax.set_xticks(range(len(names))); ax.set_xticklabels(list(names.values()), fontsize=6)
        ax.set_title(ttl)
    fig.tight_layout(); fig.savefig(FIG / "f2_interval_methods.png"); plt.close(fig)

    # F3: accuracy comparison
    fig, ax = plt.subplots(figsize=(6.4, 3.3))
    lab = {"rule": "threshold/trend\nrule (non-AI)", "gbr_raw": "GBR without\nfeatures",
           "paper": "published method\nre-implemented", "gbr_eng": "GBR + engineered\nfeatures (system)"}
    v = [e1["metrics"][k]["rmse_last"]["mean"] for k in lab]
    s = [e1["metrics"][k]["rmse_last"]["sd"] for k in lab]
    ax.bar(range(4), v, yerr=s, color=[C["grey"], C["grey"], C["orange"], C["blue"]], capsize=3)
    for i, x in enumerate(v):
        ax.text(i, x + 0.6, f"{x:.1f}", ha="center", fontsize=8)
    ax.axhline(e1["published"]["rmse"], color=C["red"], ls="--", lw=1)
    ax.text(3.4, e1["published"]["rmse"] + 0.4, "published 13.26", ha="right", fontsize=7, color=C["red"])
    ax.set_xticks(range(4)); ax.set_xticklabels(list(lab.values()), fontsize=7)
    ax.set_ylabel("RMSE at final test cycle (5 seeds)")
    fig.tight_layout(); fig.savefig(FIG / "f3_accuracy_baselines.png"); plt.close(fig)

    # F4: coverage by life stage
    fig, ax = plt.subplots(1, 2, figsize=(8, 3))
    w = 0.38; xs = np.arange(len(st))
    ax[0].bar(xs - w / 2, st["picp"], w, color=C["blue"], label="asym. CQR (system)")
    ax[0].bar(xs + w / 2, st_m.loc[st.index, "picp"], w, color=C["green"], label="Mondrian extension")
    ax[0].set_xticks(xs); ax[0].set_xticklabels(st.index); ax[0].legend(fontsize=7)
    ax[0].axhline(0.9, color=C["red"], ls="--", lw=1)
    ax[0].set_ylim(0.6, 1.0); ax[0].set_title("PICP by true-RUL stage"); ax[0].set_xlabel("true RUL range (cycles)")
    ax[1].bar(xs, st["rmse"], color=C["orange"]); ax[1].set_xticks(xs); ax[1].set_xticklabels(st.index); ax[1].set_title("RMSE by true-RUL stage"); ax[1].set_xlabel("true RUL range (cycles)")
    fig.tight_layout(); fig.savefig(FIG / "f4_coverage_by_stage.png"); plt.close(fig)
