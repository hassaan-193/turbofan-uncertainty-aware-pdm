# Uncertainty-aware predictive maintenance for turbofan RUL

CMPL044 AI Systems Engineering - Part 2 (Group 3). Implements the Part 1 design:
**gradient-boosted regression (GBR) + asymmetric conformalised quantile regression (CQR)** wrapped in an assurance
layer - schema validation, sensor-health monitor, decision gate, safe fallback, human review queue, hash-chained audit
log, login and role-based access, and operational monitoring - evaluated on NASA C-MAPSS **FD001** against a
standalone model, a re-implemented published method and non-AI rules, then trained and evaluated on **FD002-FD004**
(several operating conditions, two fault modes).

> Decision support only. All C-MAPSS data are simulated and every sensor fault is injected. Nothing here
> demonstrates real-fleet performance or aircraft safety.

![architecture](docs/architecture.png)

## What is where

| Path | Purpose |
|---|---|
| `src/pdm/` | the system: `data`, `features`, `regimes` (scaling per operating condition), `model` (GBR-CQR), `validation` (schema + sensor monitor), `service` (pipeline, gate, fallback), `state` (restart journal), `review`, `rbac`, `auth`, `audit`, `api`, `monitor`, `artifact`; plus `faults` and `baselines` for evaluation |
| `app/dashboard.py` | operator dashboard: login, fleet overview, engine replay with injected faults, upload of your own engine records, review queue, monitoring and review thresholds, results |
| `scripts/` | `download_data`, `train`, `run_experiments` (E1-E8, FD001), `train_multi` and `eval_multi` (E9, FD001-FD004), `tune_sensor_thresholds` and `exp_multi_faults` (E10), `make_samples`, `create_users`, `serve` (API), `ops` (rollback, retention), `make_architecture` |
| `models/` | trained models: `pdm_bundle.joblib` (FD001), `pdm_bundle_fd002/3/4.joblib` |
| `samples/` | small engine files to try on the upload screen (any user) |
| `tests/` | component, integration, system and dashboard tests |
| `results/` | JSON/CSV results, figures, `summary.md` (requirement traceability) |
| `docs/` | architecture, `protocol.md` (evaluation plan fixed before the FD002-FD004 results), `walkthrough.md` (engineer walkthrough, not yet run; answered on the dashboard's Walkthrough page) |
| `config.yaml` | thresholds, seeds and hyper-parameters |

## Install (Python 3.12+; tested on 3.14.8, Windows 11, CPU only)

Run these one at a time in the folder that holds this file:

```powershell
python --version
```

It must show **3.12 or newer**. Then:

```powershell
python -m venv .venv --clear
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m scripts.create_users --demo
.venv\Scripts\streamlit run app/dashboard.py
```

The first start takes about 2 minutes on a blank page. Every account's password is `password`.

**Always start it with `.venv\Scripts\streamlit`, not just `streamlit`.** Plain `streamlit` can use an older Python on your
PC, and the dashboard then stops with `TypeError: __cinit__() takes exactly 3 positional arguments`. If that happens,
press `Ctrl+C` and run the commands above again.

Linux/macOS: replace `.venv\Scripts\` with `.venv/bin/`.

**Data note.** The C-MAPSS files of all four sets are included in `data/raw/`, so nothing needs downloading. They are NASA's
C-MAPSS simulated turbofan data (Saxena, Goebel, Simon and Eklund, PHM 2008, <https://doi.org/10.1109/PHM.2008.4711414>).
NASA's portal gives no explicit open licence for them, so credit that source and check the terms before reusing them.
They are included so that the project runs without a separate download.
If the files are missing, `download_data` fetches them again (12.4 MB) from
`https://data.nasa.gov/docs/legacy/CMAPSSData.zip`
(sha256 `74bef434a34db25c7bf72e668ea4cd52afe5f2cf8e44367c55a82bfd91a5a34f`).

## Run

```powershell
.venv\Scripts\python -m scripts.create_users --demo       # one account per role, all with the password: password
.venv\Scripts\streamlit run app/dashboard.py              # dashboard (log in with an account from above)
.venv\Scripts\python -m pytest -q                         # tests, using the committed models (about 2 minutes)
.venv\Scripts\python -m scripts.serve 8766                # the JSON API on its own (the dashboard serves it on 8765)
```

The trained models and results are committed. Rebuilding them takes hours on a laptop CPU:

```powershell
.venv\Scripts\python -m scripts.train                     # FD001 model -> models/pdm_bundle.joblib
.venv\Scripts\python -m scripts.run_experiments           # E1-E8 -> results/ (about 2.5 hours; or name a subset: e1 e3)
.venv\Scripts\python -m scripts.train_multi               # FD001-FD004, five seeds (about 2 hours)
.venv\Scripts\python -m scripts.eval_multi                # E9 -> results/ (several hours)
.venv\Scripts\python -m scripts.tune_sensor_thresholds    # sensor-check thresholds of the FD002-FD004 models
.venv\Scripts\python -m scripts.exp_multi_faults          # E10 -> results/ (about 55 minutes; needs train_multi first)
```

**Access:** every account may take every action (`OPEN_ACCESS = True` in `src/pdm/rbac.py`); log-in and the audit log stay.
The roles named below apply with it set to `False`, which is how the SR-06 results were measured.

The user names are `viewer`, `maintenance_engineer`, `data_engineer`, `ml_engineer`, `safety_officer` and `reviewer`
(for the engineer walkthrough).
`--demo` gives all six the password `password`, for local demonstration only; run `create_users` without it to choose your own.
Accounts are kept, hashed, in `runtime/users.json` (ignored by git). A locked account opens again after a restart.
Streamlit also lets other computers on the same network open the dashboard, so on a shared network choose your own
passwords.

### API

| Request | Who | Purpose |
|---|---|---|
| `GET /health` | anyone | service and model versions |
| `POST /ingest` | data engineer | one telemetry record in, one decision out |
| `GET /engines/<id>` | any role | current status; a result that is stale, stamped too far ahead or made by another model is withheld |
| `GET /cases`, `GET /metrics` | any role | review queue; operational metrics and alerts |
| `POST /cases/<id>/action` | maintenance engineer, safety officer | `acknowledge`, `request_inspection`, `refer_safety`; `close_case` safety officer only |
| `POST /cases/<id>/override` | safety officer | record a different decision, with a written reason |
| `POST /thresholds` | safety officer | change a gate threshold (logged) |
| `POST /labels` | maintenance engineer, data engineer, safety officer | record the true RUL of an earlier estimate, once per engine and cycle |
| `POST /reset` | safety officer | forget one engine's history, with a written reason (logged) |

Every `POST` must send `Content-Type: application/json`, and requests use HTTP Basic login. The API listens on this
machine only. Request bodies:

- action `{"action": "acknowledge", "note": "seen"}`; override `{"decision": "keep in service", "reason": "..."}`
- thresholds `{"name": "risk_lb", "value": 40}`, where the name is `width_max`, `risk_lb` or `risk_persist`
- labels `{"engine_id": 1, "cycle": 1, "true_rul": 100}`; reset `{"engine_id": 1, "reason": "..."}`

A record looks like this (all 14 sensors are required keys; a missing reading is `null`):

```json
{"engine_id": 1, "cycle": 1, "timestamp": 3600.0, "units": "cmapss_native", "schema_version": "cmapss-v1",
 "op1": -0.0007, "op2": -0.0004, "op3": 100.0,
 "sensors": {"s2": 641.82, "s3": 1589.7, "s4": 1400.6, "s7": 554.36, "s8": 2388.06, "s9": 9046.19, "s11": 47.47,
             "s12": 521.66, "s13": 2388.02, "s14": 8138.62, "s15": 8.4195, "s17": 392, "s20": 39.06, "s21": 23.419}}
```

`op1`-`op3` are the operating settings. A model of several operating conditions needs all three; a model of one
condition also takes a record with none of them. A status is judged against the clock, so the record above, stamped
3600, reads back as `stale_data`; add `?now=3600` to `GET /engines/1` when replaying recorded data.

In-process use, from the repository root:

```python
import sys; sys.path.insert(0, "src")
from pdm.artifact import Bundle
from pdm.service import PdmService
svc = PdmService(Bundle.load("models/pdm_bundle.joblib"), state_dir="runtime/demo")
d = svc.ingest(record)                      # record: a dict like the JSON above
print(d.status, d.rul, d.lo, d.hi, d.reasons)   # NORMAL | REVIEW | FALLBACK | QUARANTINED | DUPLICATE
```

## How it behaves

| Situation | Behaviour |
|---|---|
| malformed record, unknown units or schema, out of order | quarantined and logged |
| same cycle sent again | identical: suppressed; different content: quarantined and sent for review |
| critical sensor lost, stuck or biased; several sensors faulty; model timeout or error | RUL withheld ("unavailable - inspection required") |
| history does not start within the engine's first 10 cycles | RUL withheld: there is no healthy baseline to compare with |
| wide interval, low lower bound, suspect sensor, gap in history | shown, and queued for a person |
| operating settings partly missing, or a condition the model was not trained on | RUL withheld |
| restart | engine histories, review cases, audit log and unsent events are reloaded from `state_dir` |
| no new data for 2 hours, or a result made by another model | the last RUL is no longer shown as current |
| maintenance interface down | events are kept and delivered later |

Operations: `python -m scripts.ops rollback` restores the previous model (every `train` keeps the one it replaces);
`python -m scripts.ops purge-audit 365` applies audit retention without breaking the hash chain.

## Reproducibility

* Seeds `0-4` drive the engine-level split (60 train / 20 calibration / 20 hold-out of the training engines for FD001
  and FD003, 156/52/52 for FD002, 149/50/50 for FD004), model initialisation and fault injection. The official test
  engines are not used to train or calibrate.
* `docs/protocol.md` fixed the FD002-FD004 splits, comparisons and pass criteria before any model was fitted on those
  sets; later changes are listed at its end.
* Splits are by engine (tested), and features only look backwards (streaming equals batch, tested).
* Environment: `requirements.txt` (pinned). The hardware behind the timing figures is recorded in
  `results/e6_performance_scalability.json`.

### Where each threshold comes from

| Setting | Value | Basis |
|---|---|---|
| nominal coverage, tail asymmetry r | 90 %, 2 | Part 1 requirement MR-02; Robinson (IJPHM 2026) value for FD001. Sensitivity to r in `e2_uncertainty.json` |
| RUL cap | 125 cycles | usual C-MAPSS practice |
| `spike_z`, `bias_z`, `stuck_k` | 5, 2.0, 8 | smallest value that flags at most 0.5 % of clean **calibration** records (`e3_sensor_validation.json`); no value met this on FD002-FD004, so the same ones are used (`e10_summary.md`) |
| `width_quantile` | 0.90 | review workload: the widest tenth of calibration intervals (`e5_maintenance_outcome.json`) |
| `risk_lower_bound`, `risk_persistence` | 30, 3 | deliberately earlier than the setting that wastes least life (25, 5); both are compared in E5 |
| `planning_horizon` (20 cycles), stale limit (2 h), audit retention (365 days), calibration age (180 days) | | **assumptions**; an operator or domain expert must confirm them |
| drift: PSI 0.10 / 0.25, at least 20 engines | | conventional PSI levels; groups of 10 clean hold-out engines crossed the warning level too often |

**Disclosure.** Not every setting was fixed before test results were seen. `spike_z` and `bias_z` were 7 and 2.5 in an
earlier run and were changed by the rule above; the cross-sensor check, the drift method, the model settings and the
100-engine replay were also added or changed after earlier test results were known. Read the test figures as evaluation
of a design that was improved iteratively, not as a single blind test.

## Changes from the Part 1 design

* **Cross-sensor consistency check** added: rules on single sensors cannot see a slow, small bias.
* **Persisted service state** added: without it a restart loses each engine's healthy baseline.
* **Operating conditions**: on FD002 and FD004 each sensor is scaled within the condition it was recorded in
  (k-means on the three settings, fitted on training engines).
* **Upload screen, delayed outcomes and sample files** added, so the system can be tried on your own records. The
  dashboard also serves the API while it runs.
* **Drift is measured on cross-sensor residuals**, not raw readings, which change with normal wear.
* **Published baseline** re-implemented without TSFresh (hand-written equivalents of its features).
* **API** uses the Python standard library (no new framework), over plain HTTP on this machine only.

## Results

`results/summary.md` (generated by `scripts/summarize.py`) lists every requirement with its acceptance criterion,
measured value, status and the caveats; the figures are in `results/figures/`.

| Measure | Result |
|---|---|
| RMSE, 100 official test engines, capped RUL (5 seeds) | 12.20 ± 0.86; published method 13.26; our re-implementation of it 16.18 on the same split (15.75 fitted on all engines; 15.88 and 15.20 with its search grouped by engine, `results/e9_summary.md`) |
| 90 % interval coverage (PICP), mean width | 0.915 ± 0.021 over all test records (0.872 at the final cycle), 30 cycles |
| sensor-fault detection / clean records flagged | 99.9 % of episodes (spikes of 8-20 and biases of 4-8 noise standard deviations) / 0.14 % |
| latency p95, in the service / over HTTP | 19 ms / 38 ms; 20 ms / 47 ms on the final code (`results/e6_rerun.json`) |

Unsafe outputs (RUL optimistic by more than 20 cycles, or truth below the lower bound) inside injected fault windows,
96 of the 100 official test engines (the other four are too short for a fault):

| Scenario | standalone model | system, all records | system, only records that show a RUL | records that show a RUL |
|---|---|---|---|---|
| mixed faults | 5.1 % | 2.1 % | 3.5 % | 59 % |
| critical-sensor faults | 10.1 % | 2.3 % | 9.4 % | 24 % |
| slow sensor bias | 8.5 % | 0.5 % | 5.8 % | 9 % |

Accuracy on all four sets (E9: final test cycle, RUL capped at 125, five seeds, criteria fixed in
`docs/protocol.md` before fitting; `results/e9_summary.md`). All 20 accuracy and coverage criteria pass.

| Set (conditions / faults) | RMSE | without engine age | re-implemented published method | published | 90 % coverage, all records / hold-out lives |
|---|---|---|---|---|---|
| FD001 (1 / HPC) | 12.20 | 14.59 | 15.88 | 13.26 | 0.915 / 0.857 |
| FD002 (6 / HPC) | 12.18 | 13.79 | 14.79 | 15.37 | 0.921 / 0.914 |
| FD003 (1 / HPC, fan) | 12.30 | 15.61 | 15.83 | 13.73 | 0.907 / 0.884 |
| FD004 (6 / HPC, fan) | 13.47 | 15.43 | 17.08 | 16.85 | 0.937 / 0.909 |

Against uncapped RUL the RMSE on FD002 and FD004 is 24.7 and 25.8: 22 % and 27 % of their test engines have more
than 125 cycles left.

Sensor faults and system checks on all four sets (E10: hold-out engines, means over the five seeds as the protocol
requires, `results/e10_summary.md`; 24 of 28 criteria pass):

| Set | clean records flagged (limit 5 %) | clean records without RUL (limit 1 %) | fault episodes detected (at least 95 %) | critical faults withheld once detectable |
|---|---|---|---|---|
| FD001 | 0.40 % | 0.15 % | 98.7 % | 100 % |
| FD002 | **5.46 % (fails)** | 0.16 % | 96.1 % | 100 % |
| FD003 | **5.46 % (fails)** | **4.25 % (fails)** | 99.1 % | 100 % |
| FD004 | 4.69 % | **1.13 % (fails)** | 98.9 % | 100 % |

**Known limitations**

* Part of the accuracy comes from using the engine's age: without it the RMSE on FD001 and FD003 is higher than the
  published figure.
* Coverage is weaker in mid-life; on FD003 it is 0.77 for true RUL 60-100.
* FD002 and FD003 flag more than 5 % of clean records, and FD003 and FD004 fail the clean-fallback criterion. The
  withheld records come mainly from the sensor-bias check
  firing on healthy sensors, and the recovery period after it. Nothing was retuned on these results.
* On FD002-FD004, 12-21 % of clean records in the last 30 cycles of life are flagged for a sensor (seed 0).

* The safety gain comes mainly from **withholding** the RUL: values still shown are often unsafe themselves (9.4 % under
  critical faults; the standalone column covers all records, so the two are not like for like). In the ablation, sensor replacement and the bias check
  lower RMSE but do not lower the unsafe rate (slow bias: 8.5 % standalone, 10.2 % with both, 0.5 % once fallback is added).
* On clean data the system shows as many unsafe outputs as the model alone (4.7 %); review flags cover only part of them.
* The review gate catches high-risk records (all with true RUL of 20 or less), but only 20 % of predictions wrong by
  more than 20 cycles. It routes 30 % of records on run-to-failure engines to a person.
* The interval-based maintenance rule is **no better at timing maintenance** than a point model or a simple trend rule
  when each is tuned the same way; all three beat a fixed schedule.
* On FD001 coverage is met on capped RUL (0.88 even below the cap), but is 0.34 against uncapped RUL and 0.86 on whole
  hold-out lives (five seeds).
* Fallback is complete after a fault is detected (100 %), but 82 % counted from fault onset.
* The published baseline was not reproduced (15.75 against 13.26; 15.20 with a grouped search), so no improvement percentage over it is claimed.
* Monitoring: the drift check raises a warning (never an alert) on 24 % of clean 20-engine windows, and the
  delayed-label coverage monitor did not fire when four sensors were biased.

## Honest scope

Demonstrated: the pipeline running on one workstation (ingest, validate, infer, gate, review, audit, monitor) under
injected faults, outages, restarts and drift.

Not done: no walkthrough or study with maintenance engineers or other domain experts has been held (the protocol and
the Walkthrough page are ready, see `docs/walkthrough.md`); no validation on real engine data; no TLS, identity
provider, backup or maintenance-system integration; no certification evidence.

## Version

Code and results: commit `3e4b48adc3a76560de27081956cd39a45863bac4` (the commit after it only adds this line).
Release tag and final commit ID: see the report appendix.
