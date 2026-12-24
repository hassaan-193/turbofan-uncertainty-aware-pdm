# Uncertainty-aware predictive maintenance for turbofan RUL

CMPL044 AI Systems Engineering - Part 2 (Group 3). Implements the Part 1 design:
**gradient-boosted regression (GBR) + asymmetric conformalised quantile regression (CQR)** wrapped in an assurance
layer - schema validation, sensor-health monitor, decision gate, safe fallback, human review queue, hash-chained audit
log, login and role-based access, and operational monitoring - evaluated on NASA C-MAPSS **FD001** against a
standalone model, a re-implemented published method and non-AI rules.

> Decision support only. FD001 is simulated, single operating condition / single fault mode, and every sensor fault
> is injected. Nothing here demonstrates real-fleet performance or aircraft safety.

![architecture](docs/architecture.png)

## What is where

| Path | Purpose |
|---|---|
| `src/pdm/` | the system: `data`, `features`, `model` (GBR-CQR), `validation` (schema + sensor monitor), `service` (pipeline, gate, fallback), `state` (restart journal), `review`, `rbac`, `auth`, `audit`, `api`, `monitor`, `artifact`; plus `faults` and `baselines` for evaluation |
| `app/dashboard.py` | operator dashboard: login, fleet overview, engine replay with injected faults, review queue, monitoring and review thresholds, results |
| `scripts/` | `download_data`, `train`, `run_experiments` (E1-E8), `create_users`, `serve` (API), `ops` (rollback, retention), `make_architecture` |
| `tests/` | component, integration and system tests |
| `results/` | JSON/CSV results, figures, `summary.md` (requirement traceability) |
| `config.yaml` | thresholds, seeds and hyper-parameters |

## Install (Python 3.12+; tested on 3.14.8, Windows 11, CPU only)

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
```

Linux/macOS: replace `.venv\Scripts\python` with `.venv/bin/python`.

**Data note.** The three FD001 files are included in `data/raw/`, so nothing needs downloading. They are NASA's
C-MAPSS simulated turbofan data (Saxena, Goebel, Simon and Eklund, PHM 2008, <https://doi.org/10.1109/PHM.2008.4711414>).
NASA's portal gives no explicit open licence for them, so credit that source and check the terms before reusing them.
If the files are missing, `download_data` fetches them again (12.4 MB) from
`https://data.nasa.gov/docs/legacy/CMAPSSData.zip`
(sha256 `74bef434a34db25c7bf72e668ea4cd52afe5f2cf8e44367c55a82bfd91a5a34f`).

## Run

```powershell
.venv\Scripts\python -m pytest -q                         # tests; trains one model first (several minutes)
.venv\Scripts\python -m scripts.train                     # production model -> models/pdm_bundle.joblib
.venv\Scripts\python -m scripts.run_experiments           # all experiments -> results/ (allow 2.5 hours on a laptop CPU)
.venv\Scripts\python -m scripts.run_experiments e1 e3     # or a subset
.venv\Scripts\python -m scripts.create_users --demo       # one account per role, all with the password: password
.venv\Scripts\streamlit run app/dashboard.py              # dashboard (log in with an account from above)
.venv\Scripts\python -m scripts.serve                     # JSON API on http://127.0.0.1:8765
```

The user names are `viewer`, `maintenance_engineer`, `data_engineer`, `ml_engineer` and `safety_officer`. `--demo`
gives all five the password `password`, for local demonstration only; run `create_users` without it to choose your own.
Accounts are kept, hashed, in `runtime/users.json` (ignored by git). A locked account opens again after a restart.

### API

| Request | Who | Purpose |
|---|---|---|
| `GET /health` | anyone | service and model versions |
| `POST /ingest` | data engineer | one telemetry record in, one decision out |
| `GET /engines/<id>` | any role | current status; a result older than the stale limit is withheld |
| `GET /cases`, `GET /metrics` | any role | review queue; operational metrics and alerts |
| `POST /cases/<id>/action` | maintenance engineer, safety officer | `acknowledge`, `request_inspection`, `refer_safety`; `close_case` safety officer only |
| `POST /cases/<id>/override` | safety officer | record a different decision, with a written reason |
| `POST /thresholds` | safety officer | change a gate threshold (logged) |

A record looks like this (all 14 sensors are required keys; a missing reading is `null`):

```json
{"engine_id": 1, "cycle": 1, "timestamp": 3600.0, "units": "cmapss_native", "schema_version": "cmapss-v1",
 "sensors": {"s2": 641.82, "s3": 1589.7, "s4": 1400.6, "s7": 554.36, "s8": 2388.06, "s9": 9046.19, "s11": 47.47,
             "s12": 521.66, "s13": 2388.02, "s14": 8138.62, "s15": 8.4195, "s17": 392, "s20": 39.06, "s21": 23.419}}
```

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
| restart | engine histories, review cases, audit log and unsent events are reloaded from `state_dir` |
| no new data for 2 hours | the last RUL is no longer shown as current |
| maintenance interface down | events are kept and delivered later |

Operations: `python -m scripts.ops rollback` restores the previous model (every `train` keeps the one it replaces);
`python -m scripts.ops purge-audit 365` applies audit retention without breaking the hash chain.

## Reproducibility

* Seeds `0-4` drive the engine-level split (60 train / 20 calibration / 20 hold-out of the 100 FD001 training engines),
  model initialisation and fault injection. The 100 official test engines are not used to train or calibrate.
* Splits are by engine (tested), and features only look backwards (streaming equals batch, tested).
* Environment: `requirements.txt` (pinned). The hardware behind the timing figures is recorded in
  `results/e6_performance_scalability.json`.

### Where each threshold comes from

| Setting | Value | Basis |
|---|---|---|
| nominal coverage, tail asymmetry r | 90 %, 2 | Part 1 requirement MR-02; Robinson (IJPHM 2026) value for FD001. Sensitivity to r in `e2_uncertainty.json` |
| RUL cap | 125 cycles | usual C-MAPSS practice |
| `spike_z`, `bias_z`, `stuck_k` | 5, 2.0, 8 | smallest value that flags at most 0.5 % of clean **calibration** records (`e3_sensor_validation.json`) |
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
* **Drift is measured on cross-sensor residuals**, not raw readings, which change with normal wear.
* **Published baseline** re-implemented without TSFresh (hand-written equivalents of its features).
* **API** uses the Python standard library (no new framework), over plain HTTP on this machine only.

## Results

`results/summary.md` (generated by `scripts/summarize.py`) lists every requirement with its acceptance criterion,
measured value, status and the caveats; the figures are in `results/figures/`.

| Measure | Result |
|---|---|
| RMSE, 100 official test engines, capped RUL (5 seeds) | 12.20 ± 0.86; published method 13.26, our re-implementation of it 15.75 |
| 90 % interval coverage (PICP), mean width | 0.915 ± 0.021, 30 cycles |
| sensor-fault detection / clean records flagged | 99.9 % of episodes / 0.14 % |
| latency p95, in the service / over HTTP | 19 ms / 38 ms |

Unsafe outputs (RUL optimistic by more than 20 cycles, or truth below the lower bound) inside injected fault windows,
100 hold-out engines:

| Scenario | standalone model | system, all records | system, only records that show a RUL | records that show a RUL |
|---|---|---|---|---|
| mixed faults | 5.1 % | 2.1 % | 3.5 % | 59 % |
| critical-sensor faults | 10.1 % | 2.3 % | 9.4 % | 24 % |
| slow sensor bias | 8.5 % | 0.5 % | 5.8 % | 9 % |

**Known limitations**

* The safety gain comes mainly from **withholding** the RUL; among the values still shown it is much smaller. In the ablation, sensor replacement and the bias check
  lower RMSE but do not lower the unsafe rate (slow bias: 8.5 % standalone, 10.2 % with both, 0.5 % once fallback is added).
* On clean data the system shows as many unsafe outputs as the model alone (4.7 %); review flags cover only part of them.
* The review gate catches high-risk records (all with true RUL of 20 or less), but only 20 % of predictions wrong by
  more than 20 cycles. It routes 30 % of records on run-to-failure engines to a person.
* The interval-based maintenance rule is **no better at timing maintenance** than a point model or a simple trend rule
  when each is tuned the same way; all three beat a fixed schedule.
* Coverage is met on capped RUL (0.88 even below the cap), but is 0.34 against uncapped RUL and 0.83 on whole hold-out
  lives (one seed).
* Fallback is complete after a fault is detected (100 %), but 82 % counted from fault onset.
* The published baseline was not reproduced (15.75 against 13.26), so no improvement percentage over it is claimed.
* Monitoring: the drift check raises a warning (never an alert) on 24 % of clean 20-engine windows, and the
  delayed-label coverage monitor did not fire when four sensors were biased.

## Honest scope

Demonstrated: the pipeline running on one workstation (ingest, validate, infer, gate, review, audit, monitor) under
injected faults, outages, restarts and drift.

Not done: no walkthrough or study with maintenance engineers or other domain experts has been held; no validation on
real engine data; no TLS, identity provider, backup or maintenance-system integration; no certification evidence.

## Version

Commit / tag: recorded at submission (see report appendix).
