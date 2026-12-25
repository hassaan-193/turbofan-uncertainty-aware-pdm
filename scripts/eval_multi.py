"""E9: accuracy and uncertainty on FD001-FD004 (docs/protocol.md). Writes results/e9_multi_condition.json,
results/e9_summary.md and results/figures/e9_multi_condition.png.

    python -m scripts.eval_multi            # after scripts.train_multi; the test sets are read here
    python -m scripts.eval_multi --smoke    # trains 10-tree bundles and scores them, all in a new temporary folder

A smoke run does not read test_* or RUL_* (protocol, data rule 1): its "test set" is training engines it did not
use, each cut part-way through its life.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import tempfile
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))      # allow `import exp_common`, `import train_multi`

from exp_common import C, FIG, RES, ROOT, plt                                                   # noqa: E402
from train_multi import (JOBS, SETS as BY_SIZE, SMOKE_ENGINES, SMOKE_TREES, bundle_path,       # noqa: E402
                         git_commit, read_train, set_trees, train_all)
from pdm.artifact import Bundle                                                                 # noqa: E402
from pdm.baselines import PaperBaseline, ThresholdTrendRule                                     # noqa: E402
from pdm.config import CFG                                                                      # noqa: E402
from pdm.data import COLS, label_test, label_train, load_set                                    # noqa: E402
from pdm.features import build_matrix                                                           # noqa: E402
from pdm.metrics import bootstrap_ci, interval_metrics, mae, mean_sd_ci, phm08_score, rmse      # noqa: E402
from pdm.model import GBRCQR                                                                    # noqa: E402

SETS = tuple(sorted(BY_SIZE))
SMOKE_TEST_ENGINES = 8
PUBLISHED = {"FD001": {"rmse": 13.26, "phm08": 301.1, "picp": 0.92, "mpiw": 47.6},       # Robinson, IJPHM 17(1), 2026,
             "FD002": {"rmse": 15.37, "phm08": 1151.6, "picp": 0.91, "mpiw": 50.7},      # tables 4 and 5
             "FD003": {"rmse": 13.73, "phm08": 343.15, "picp": 0.88, "mpiw": 42.2},
             "FD004": {"rmse": 16.85, "phm08": 1920.5, "picp": 0.92, "mpiw": 58.5}}
RMSE_LIMIT = {"FD002": 17.7, "FD003": 15.8, "FD004": 19.4}       # the protocol's table: 1.15 x published
LABELS = {"system": "this system", "no_age": "this system without age", "raw": "GBR on raw readings + age",
          "paper": "published method re-implemented", "paper_full": "published method, point model on all engines",
          "rule": "threshold/trend rule", "age_only": "age only", "mean_rul": "mean training RUL",
          "fd001_model": "FD001 model unchanged"}
BANDS = ((0, 30), (30, 60), (60, 100), (100, 125))               # true RUL, capped; the last band includes the cap
VIEWS = {"final": "final test cycle", "all": "all test records", "below_cap": "test records below the cap",
         "holdout": "hold-out engines, whole lives", **{f"rul_{a}_{b}": f"true RUL {a}-{b}" for a, b in BANDS}}
INTERVAL_KEYS = ("picp", "mpiw", "lower_violation", "upper_violation")


# ------------------------------------------------------------------ one set and seed
def coverage(y, lo, hi, mask):
    """Coverage, width and both tail violations of the records in mask (None if there are none)."""
    return {**interval_metrics(y[mask], lo[mask], hi[mask]), "n": int(mask.sum())} if mask.any() else None


def views(y, y_uncapped, lo, hi, last):
    """The protocol's views of one interval model on the test records."""
    out = {"final": coverage(y, lo, hi, last), "all": coverage(y, lo, hi, np.ones(len(y), bool)),
           "below_cap": coverage(y, lo, hi, y_uncapped < CFG.data.rul_cap)}
    for a, b in BANDS:
        out[f"rul_{a}_{b}"] = coverage(y, lo, hi, (y >= a) & ((y < b) | (b == CFG.data.rul_cap)))
    return out


def pseudo_test(train, ids):
    """A test-like set for smoke runs: each of these training engines is cut part-way through its life, the first one
    after 19 cycles (fewer than the 30-cycle window of the published method)."""
    parts, rul = [], {}
    for i, e in enumerate(ids):
        g = train[train.engine_id == e]
        n = 19 if i == 0 else int(len(g) * (0.35 + 0.6 * i / len(ids)))
        parts.append(g[COLS].head(n))
        rul[e] = len(g) - n
    return label_test(pd.concat(parts), pd.Series(rul))


def score(name: str, seed: int, b: Bundle, fd001: Bundle | None, train, test, trees: int | None = None) -> dict:
    """Score the bundle and the protocol's comparisons on `test`. The comparisons are fitted here, on the bundle's own
    fit and calibration engines. train and test are labelled frames; fd001 is the FD001 bundle of the same seed
    (None for FD001 itself); trees shrinks the published method (smoke runs)."""
    fit, cal, hold = (train[train.engine_id.isin(b.split[k])] for k in ("train", "calib", "holdout"))
    test = test.sort_values(["engine_id", "cycle"]).reset_index(drop=True)
    last = (test.groupby("engine_id")["cycle"].transform("max") == test["cycle"]).to_numpy()
    converted = [b.convert(d) for d in (fit, cal, hold, test)]
    (X, y), (Xc, yc), (Xh, yh), (Xt, yt) = [build_matrix(d, b.sensors)[:2] for d in converted]
    y_uncapped = test["rul"].to_numpy(float)
    r = getattr(CFG.model.asymmetry_r_by_set, name)
    models, seconds = {}, {}

    def fitted(Xfit, Xcal):
        return GBRCQR(seed=seed, r=r).fit(Xfit, y).calibrate(Xcal, yc)

    def interval_model(key, make, Xhold, Xtest):
        t0 = time.time()
        m = make()
        p, lo, hi = m.predict_all(Xtest)
        _, lo_h, hi_h = m.predict_all(Xhold)
        cov = views(yt, y_uncapped, lo, hi, last)
        cov["holdout"] = coverage(yh, lo_h, hi_h, np.ones(len(yh), bool))
        models[key] = {"pred": p[last], "coverage": cov}
        seconds[key] = time.time() - t0

    interval_model("system", lambda: b.model, Xh, Xt)
    # the last feature column is the cycle number
    interval_model("no_age", lambda: fitted(X[:, :-1], Xc[:, :-1]), Xh[:, :-1], Xt[:, :-1])
    raw = [build_matrix(d, b.sensors, kind="raw")[0] for d in (fit, cal, hold, test)]      # before any scaling
    interval_model("raw", lambda: fitted(raw[0], raw[1]), raw[2], raw[3])

    def paper_model(key, fitting):              # the published method predicts the final cycle only
        t0 = time.time()
        m = fitting()
        p, lo, hi = m.predict_last(test)
        models[key] = {"pred": p, "coverage": {"final": coverage(yt[last], lo, hi, np.ones(len(p), bool))}}
        seconds[key] = time.time() - t0
        return m

    paper = paper_model("paper", lambda: PaperBaseline(
        b.sensors, seed, r=r, conditions=getattr(CFG.regimes.k, name), group_cv=True, trees=trees).fit(fit, cal))
    paper_model("paper_full", lambda: paper.refit_point(train))

    t0 = time.time()
    rule = ThresholdTrendRule(b.sensors).fit(converted[0])
    models["rule"] = {"pred": rule.predict(converted[3])[last]}
    seconds["rule"] = time.time() - t0
    interval_model("age_only", lambda: fitted(X[:, -1:], Xc[:, -1:]), Xh[:, -1:], Xt[:, -1:])
    models["mean_rul"] = {"pred": np.full(int(last.sum()), y.mean())}
    if fd001 is not None:
        Xh1, Xt1 = (build_matrix(fd001.convert(d), fd001.sensors)[0] for d in (hold, test))
        interval_model("fd001_model", lambda: fd001.model, Xh1, Xt1)

    return {"set": name, "seed": seed, "test_records": len(test), "y": yt[last], "y_uncapped": y_uncapped[last],
            "engines": {"fit": len(b.split["train"]), "calibration": len(b.split["calib"]),
                        "holdout": len(b.split["holdout"]), "test": int(last.sum())},
            "bundle": {k: b.meta.get(k) for k in ("fit_seconds", "git_commit", "n_train_rows", "n_calib_rows")},
            "models": {k: models[k] for k in LABELS if k in models}, "seconds": seconds}


def score_key(*bundles: Path) -> str:
    """Changes with the bundles or the scoring code, so that a saved score is never stale."""
    h = hashlib.sha256(repr([p.stat().st_mtime_ns for p in bundles]).encode())
    modules = ("artifact", "baselines", "data", "features", "metrics", "model", "regimes")
    for f in (Path(__file__), ROOT / "config.yaml", *(ROOT / "src" / "pdm" / f"{m}.py" for m in modules)):
        h.update(f.read_bytes())
    return h.hexdigest()


def evaluate_one(name: str, seed: int, models_dir: Path, smoke: bool) -> dict:
    path = bundle_path(models_dir, name, seed)
    done = path.with_name(f"score_{name.lower()}_seed{seed}.joblib")       # a run that stopped resumes from these
    key = score_key(path, bundle_path(models_dir, "FD001", seed))
    if done.exists():
        saved = joblib.load(done)
        if saved["key"] == key:
            print(f"{name} seed {seed}: already scored", flush=True)
            return saved["out"]
    b = Bundle.load(path)
    fd001 = None if name == "FD001" else Bundle.load(bundle_path(models_dir, "FD001", seed))
    if smoke:
        set_trees(SMOKE_TREES)
        train = read_train(name)
        ids = sorted(train.engine_id.unique())
        test = pseudo_test(train, ids[SMOKE_ENGINES:SMOKE_ENGINES + SMOKE_TEST_ENGINES])
        train = train[train.engine_id <= SMOKE_ENGINES]
    else:
        train, test, rul_final = load_set(name)                      # the only place a test set is read
        train, test = label_train(train), label_test(test, rul_final)
    used = set(b.split["train"]) | set(b.split["calib"]) | set(b.split["holdout"])
    if b.versions.get("dataset") != name or b.split["seed"] != seed or used != set(train.engine_id):
        raise ValueError(f"{path} is not the {name} bundle of seed {seed} on these engines: delete it and retrain")
    out = score(name, seed, b, fd001, train, test, SMOKE_TREES if smoke else None)
    if seed == 0 and name != "FD001":       # the committed model itself, to compare with the protocol's known figures
        old = Bundle.load(ROOT / "models" / "pdm_bundle.joblib")
        X, y, meta = build_matrix(old.convert(test), old.sensors)
        end = (meta.groupby("engine_id")["cycle"].transform("max") == meta["cycle"]).to_numpy()
        out["committed_fd001_rmse"] = rmse(y[end], old.model.predict(X[end]))
    part = done.with_suffix(".part")
    joblib.dump({"key": key, "out": out}, part)
    os.replace(part, done)
    print(f"{name} seed {seed}: scored", flush=True)
    return out


# ------------------------------------------------------------------ five seeds
def seed_mean_ci(y, preds, metric):
    """95 % bootstrap interval, over test engines, of the mean over seeds of metric(truth, prediction)."""
    def stat(i):
        i = i.astype(int)
        return np.mean([metric(y[i], p[i]) for p in preds])
    return list(bootstrap_ci(np.arange(len(y)), stat, n=CFG.evaluation.bootstrap_resamples))


def combine(rows: list[dict]) -> dict:
    """The five-seed statistics of one set."""
    out = {"engines": rows[0]["engines"], "test_records": rows[0]["test_records"],
           "bundles": [{"seed": r["seed"], **r["bundle"]} for r in rows], "models": {},
           "seconds_per_seed": {k: float(np.mean([r["seconds"][k] for r in rows])) for k in rows[0]["seconds"]}}
    for key, first in rows[0]["models"].items():
        preds = [r["models"][key]["pred"] for r in rows]
        final = {}
        for suffix, truth in (("", rows[0]["y"]), ("_uncapped", rows[0]["y_uncapped"])):
            for metric in (rmse, phm08_score, mae):
                final[metric.__name__.removesuffix("_score") + suffix] = {
                    **mean_sd_ci([metric(truth, p) for p in preds]), "ci95": seed_mean_ci(truth, preds, metric)}
        cov = {}
        for view in first.get("coverage", {}):
            seen = [r["models"][key]["coverage"][view] for r in rows if r["models"][key]["coverage"][view]]
            if seen:
                cov[view] = {k: mean_sd_ci([s[k] for s in seen]) for k in INTERVAL_KEYS}
                cov[view]["n"] = float(np.mean([s["n"] for s in seen]))
        out["models"][key] = {"label": LABELS[key], "final": final, "coverage": cov}
    values = lambda key: out["models"][key]["final"]["rmse"]["values"]
    out["mr01_ratio_per_seed"] = [a / b for a, b in zip(values("system"), values("paper"))]
    out["mr01_ratio_all_engines_per_seed"] = [a / b for a, b in zip(values("system"), values("paper_full"))]
    if "committed_fd001_rmse" in rows[0]:
        out["committed_fd001_rmse"] = rows[0]["committed_fd001_rmse"]
    return out


def criteria(sets: dict) -> list[dict]:
    """The accuracy and coverage success criteria of the protocol, pass or fail."""
    rows, eps = [], 1e-9             # a five-seed mean that lands on a limit must not fail by rounding

    def add(name, criterion, required, measured, ok):
        rows.append({"set": name, "criterion": criterion, "required": required, "measured": measured, "pass": bool(ok)})

    for name, limit in RMSE_LIMIT.items():
        system = sets[name]["models"]["system"]
        error = system["final"]["rmse"]["mean"]
        add(name, "final-cycle RMSE, capped (1.15 x published)", f"<= {limit}", f"{error:.2f}", error <= limit + eps)
        low = system["coverage"]["final"]["lower_violation"]["mean"]
        most = 2 * CFG.model.alpha / (1 + getattr(CFG.model.asymmetry_r_by_set, name))
        add(name, "truth below the lower bound at the final cycle (2 x alpha/(1+r))", f"<= {most:.1%}", f"{low:.1%}",
            low <= most + eps)
        ratio = max(sets[name]["mr01_ratio_per_seed"])
        add(name, "MR-01: RMSE / re-implemented published method, every seed", "<= 1.05", f"largest {ratio:.3f}",
            ratio <= 1.05 + eps)
        for view in ("final", "all"):
            v = system["coverage"][view]["picp"]
            add(name, f"MR-02: coverage, {VIEWS[view]}", "0.85-0.95, no seed below 0.80",
                f"{v['mean']:.3f} (lowest seed {v['min']:.3f})",
                0.85 - eps <= v["mean"] <= 0.95 + eps and v["min"] >= 0.80 - eps)
        v = system["coverage"]["holdout"]["picp"]
        add(name, "MR-02: coverage, hold-out whole lives", ">= 0.80",
            f"{v['mean']:.3f} (lowest seed {v['min']:.3f})", v["mean"] >= 0.80 - eps)
    system = sets["FD001"]["models"]["system"]
    error, cover = system["final"]["rmse"]["mean"], system["coverage"]["all"]["picp"]["mean"]
    add("FD001", "unchanged: final-cycle RMSE", "12.20 +/- 0.1", f"{error:.3f}", abs(error - 12.20) <= 0.1 + eps)
    add("FD001", "unchanged: coverage, all test records", "0.915 +/- 0.005", f"{cover:.4f}",
        abs(cover - 0.915) <= 0.005 + eps)
    return rows


# ------------------------------------------------------------------ outputs
def _sd(s, digits=2):
    return f"{s['mean']:.{digits}f} +/- {s['sd']:.{digits}f}"


def _ci(s, digits=2):
    return f"{_sd(s, digits)} [{s['ci95'][0]:.{digits}f}, {s['ci95'][1]:.{digits}f}]"


def _interval_cells(v):
    return (f"{_sd(v['picp'], 3)} | {_sd(v['mpiw'], 1)} | {v['lower_violation']['mean']:.1%} | "
            f"{v['upper_violation']['mean']:.1%}")


def summary(report: dict) -> str:
    out = ["# E9: FD001-FD004 (auto-generated by scripts/eval_multi.py)", ""]
    if report["smoke"]:
        out += ["**Smoke run: 10-tree models and a stand-in test set. None of these numbers is a result.**", ""]
    out += [f"Protocol: docs/protocol.md. Seeds {', '.join(map(str, report['seeds']))}; values are means over seeds "
            "+/- standard deviation, [95 % bootstrap interval over test engines]. Final cycle = the last observed cycle "
            "of each test engine. RUL is capped at 125 unless marked uncapped.", "",
            "## Success criteria (accuracy and coverage)", "",
            "| Set | Criterion | Required | Measured | Status |", "|---|---|---|---|---|"]
    out += [f"| {c['set']} | {c['criterion']} | {c['required']} | {c['measured']} | {'PASS' if c['pass'] else 'FAIL'} |"
            for c in report["criteria"]]
    out += ["", "The sensor, fault, operating-condition and latency criteria are in results/e10_summary.md."]
    for name, s in report["sets"].items():
        n, pub = s["engines"], PUBLISHED[name]
        out += ["", f"## {name}: {n['fit']} fit, {n['calibration']} calibration, {n['holdout']} hold-out, "
                    f"{n['test']} test engines", "", "Final test cycle:", "",
                "| Method | RMSE | PHM08 | MAE | RMSE uncapped | PHM08 uncapped | MAE uncapped |",
                "|---|---|---|---|---|---|---|"]
        for m in s["models"].values():
            f = m["final"]
            out.append(f"| {m['label']} | {_ci(f['rmse'])} | {_ci(f['phm08'], 0)} | {_ci(f['mae'])} | "
                       f"{_sd(f['rmse_uncapped'])} | {_sd(f['phm08_uncapped'], 0)} | {_sd(f['mae_uncapped'])} |")
        out += [f"| published (Robinson 2026) | {pub['rmse']} | {pub['phm08']} | - | - | - | - |", "",
                "90 % intervals at the final test cycle:", "",
                "| Method | Coverage | Width | Below lower bound | Above upper bound |", "|---|---|---|---|---|"]
        out += [f"| {m['label']} | {_interval_cells(m['coverage']['final'])} |"
                for m in s["models"].values() if m["coverage"]]
        out += [f"| published (Robinson 2026) | {pub['picp']} | {pub['mpiw']} | - | - |", "",
                "This system's intervals in every view:", "",
                "| View | Coverage | Width | Below lower bound | Above upper bound | Records |", "|---|---|---|---|---|---|"]
        cov = s["models"]["system"]["coverage"]
        out += [f"| {title} | {_interval_cells(cov[view])} | {cov[view]['n']:.0f} |"
                for view, title in VIEWS.items() if view in cov]
    old = ", ".join(f"{name} {s['committed_fd001_rmse']:.1f}" for name, s in report["sets"].items()
                    if "committed_fd001_rmse" in s)
    out += ["", "## Notes", "",
            "- Published method re-implemented: its own normalisation, cross-validation grouped by engine (so its FD001 "
            "figures can differ from E1, which did not group), point model on the fit engines unless stated. MR-01 is "
            "judged against that version. \"On all engines\" keeps the settings chosen on the fit engines.",
            "- GBR on raw readings + age: sensor values before any per-condition scaling, no engineered features.",
            "- FD001 model unchanged: the FD001 bundles of the same seeds, applied to another set. The committed model "
            f"itself (seed 0) has final-cycle RMSE {old}."]
    return "\n".join(out) + "\n"


def figure(report: dict, path: Path):
    sets = report["sets"]
    keys = [k for k in LABELS if any(k in s["models"] for s in sets.values())]
    fig = plt.figure(figsize=(13, 7.2), layout="constrained")
    upper, lower = fig.subfigures(2, 1, height_ratios=[1.35, 1])     # each row lays out its own labels
    axes = upper.subplots(1, len(SETS), sharey=True)
    top = max(m["final"]["rmse"]["max"] for s in sets.values() for m in s["models"].values())
    for name, ax in zip(SETS, axes):
        for row, key in enumerate(keys):
            if key not in sets[name]["models"]:
                continue
            v = sets[name]["models"][key]["final"]["rmse"]
            ax.barh(row, v["mean"], xerr=v["sd"], height=0.62, color=C["blue"] if key == "system" else C["grey"],
                    error_kw={"lw": 0.8, "capsize": 2})
            if key in ("system", "paper"):
                ax.text(v["mean"] + v["sd"] + 0.015 * top, row, f"{v['mean']:.1f}", va="center", fontsize=8)
        ax.axvline(PUBLISHED[name]["rmse"], color=C["red"], ls="--", lw=1.2, label="published (Robinson 2026)")
        if name in RMSE_LIMIT:
            ax.axvline(RMSE_LIMIT[name], color="#1a202c", ls=":", lw=1.4, label="success limit (1.15 x published)")
        ax.set_xlim(0, 1.12 * top)
        ax.grid(axis="y", visible=False)
        limit = f", limit {RMSE_LIMIT[name]}" if name in RMSE_LIMIT else ""
        ax.set_title(f"{name}: published {PUBLISHED[name]['rmse']:.1f}{limit}")
        ax.set_xlabel("RMSE at the final cycle (cycles)")
    axes[0].set_yticks(range(len(keys)), [LABELS[k] for k in keys])
    axes[0].invert_yaxis()

    ax, right = lower.subplots(1, 2, width_ratios=[3, 1])
    ax.axhspan(0.85, 0.95, color=C["green"], alpha=0.08, lw=0)
    ax.axhline(0.90, color=C["grey"], ls="--", lw=1)
    lowest = 1.0
    # three hues checked for colour-blind separation; the marker shape repeats the identity
    for view, marker, colour, dx in (("final", "o", "#2b6cb0", -0.18), ("all", "s", "#c05621", 0.0),
                                     ("holdout", "D", "#38a169", 0.18)):
        v = [sets[name]["models"]["system"]["coverage"][view]["picp"] for name in SETS]
        ax.errorbar(np.arange(len(SETS)) + dx, [a["mean"] for a in v], yerr=[a["sd"] for a in v], fmt=marker, ms=8,
                    color=colour, capsize=3, lw=1, label=VIEWS[view])
        lowest = min([lowest] + [a["mean"] - a["sd"] for a in v])
    ax.set_xticks(range(len(SETS)), SETS)
    ax.set_xlim(-0.5, len(SETS) - 0.5)
    ax.set_ylim(min(0.7, lowest - 0.08), 1.02)
    ax.set_title("Coverage of this system's 90 % intervals (dashed: 0.90, shaded: 0.85-0.95)")
    ax.legend(loc="lower left", ncol=3, fontsize=8)

    highest = 0.0
    for i, name in enumerate(SETS):
        v = sets[name]["models"]["system"]["coverage"]["final"]["lower_violation"]
        right.bar(i, 100 * v["mean"], yerr=100 * v["sd"], width=0.5, color=C["blue"],
                  error_kw={"lw": 0.8, "capsize": 2})
        right.text(i + 0.27, 100 * v["mean"], f"{100 * v['mean']:.1f}", va="bottom", fontsize=8)
        highest = max(highest, 100 * (v["mean"] + v["sd"]))
        if name in RMSE_LIMIT:
            most = 200 * CFG.model.alpha / (1 + getattr(CFG.model.asymmetry_r_by_set, name))
            right.hlines(most, i - 0.4, i + 0.4, color="#1a202c", ls=":", lw=1.8)
            highest = max(highest, most)
    right.plot([], [], color="#1a202c", ls=":", lw=1.8, label="limit 2 x alpha/(1+r)")
    right.set_xticks(range(len(SETS)), SETS)
    right.set_ylim(0, 1.35 * highest)
    right.set_title("Below the lower bound at the final cycle (%)")
    right.legend(loc="upper left", fontsize=7)

    handles, labels = axes[1].get_legend_handles_labels()
    upper.legend(handles, labels, loc="outside upper right", ncol=2, fontsize=8, frameon=False)
    upper.suptitle("SMOKE RUN, not results" if report["smoke"] else "Four C-MAPSS sets, mean and sd over five seeds",
                   x=0.01, ha="left", color=C["red"] if report["smoke"] else "black")
    fig.savefig(path)
    plt.close(fig)


def _plain(o):
    if isinstance(o, np.generic):
        return o.item()
    raise TypeError(type(o))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--smoke", action="store_true", help="train and score tiny models in a temporary folder")
    smoke = parser.parse_args().smoke
    t0 = time.time()
    if smoke:
        out = Path(tempfile.mkdtemp(prefix="pdm-eval-smoke-"))
        models_dir, figures = out / "models", out / "figures"
        figures.mkdir()
        train_all(models_dir, smoke=True)
    else:
        out, models_dir, figures = RES, ROOT / "models", FIG
    seeds = [0] if smoke else CFG.split.seeds
    jobs = [(name, seed) for seed in seeds for name in BY_SIZE]
    missing = [str(bundle_path(models_dir, *job)) for job in jobs if not bundle_path(models_dir, *job).exists()]
    if missing:
        raise SystemExit(f"{len(missing)} bundle(s) missing, e.g. {missing[0]}: run python -m scripts.train_multi")
    rows = joblib.Parallel(n_jobs=JOBS)(joblib.delayed(evaluate_one)(*job, models_dir, smoke) for job in jobs)

    sets = {name: combine(sorted((r for r in rows if r["set"] == name), key=lambda r: r["seed"])) for name in SETS}
    checks = criteria(sets)
    report = {"protocol": "docs/protocol.md", "smoke": smoke, "git_commit": git_commit(), "seeds": list(seeds),
              "seconds": round(time.time() - t0), "published": PUBLISHED, "criteria": checks,
              "accuracy_coverage_pass": all(c["pass"] for c in checks), "sets": sets}
    (out / "e9_multi_condition.json").write_text(json.dumps(report, indent=2, default=_plain), encoding="utf-8")
    (out / "e9_summary.md").write_text(summary(report), encoding="utf-8")
    figure(report, figures / "e9_multi_condition.png")
    passed = sum(c["pass"] for c in checks)
    print(f"{passed}/{len(checks)} accuracy and coverage criteria pass; outputs in {out} ({report['seconds']} s)")


if __name__ == "__main__":
    main()
