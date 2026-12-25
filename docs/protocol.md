# Evaluation protocol for FD002-FD004

Written and committed on 25 December 2026, before any model was fitted for FD002-FD004. Changes made after results are seen are listed at the end as post-hoc.

## Data rules

1. Design and development use the training files only. `test_*` and `RUL_*` of FD002-FD004 are read by the final evaluation.
2. Misses are reported, not retuned.
3. Already known: the FD001 model, unchanged, was run on these test sets (RMSE 48.1 / 22.0 / 48.2). That is a baseline only.

## Split

Per set and per seed 0-4, by engine: 60 % fit, 20 % calibration, 20 % hold-out (FD002 156/52/52, FD003 60/20/20, FD004 149/50/50). The official test file is the test set. Engine numbers are never pooled across sets.

## Operating conditions

- FD001 and FD003 have one condition: sensor values are used as they are. The committed FD001 model and its results do not change.
- FD002 and FD004: k-means (k = 6, `random_state = seed`) on the three operating settings of the fit engines; per condition, each sensor's mean and standard deviation from the fit engines; sensors are converted to z-scores.
- Same 14 sensors, same 71 features, one function for training and service.
- Hyperparameters as in `config.yaml`, no search. Asymmetry r = 2 (FD001, FD003) and r = 3 (FD002, FD004), the published values.

## Sensor checks

- A record farther than 0.5 (setting 1), 0.02 (setting 2) or 1 (setting 3) from every known condition is answered with FALLBACK `unseen_operating_condition`; the sensor rules are not applied to it.
- The stuck rule works on raw readings. Range, spike, bias, cross-sensor and last-good replacement work on converted values.
- Thresholds are chosen per model by the existing rule (smallest value on the same grid that flags at most 0.5 % of clean calibration records, seed 0).
- The drift reference is the cross-sensor residual on calibration engines, as in the committed FD001 model (out of sample; it affects monitoring only).
- Faults are injected in raw units, sized in per-condition standard deviations, with late-life onsets on hold-out engines.

## Metrics

Five-seed mean and standard deviation, per set: RMSE, PHM08 and MAE at the final cycle (capped at 125 and uncapped) with a bootstrap interval over engines; coverage, interval width and both tail violations on the final cycle, all records, hold-out lives, below the cap and by RUL band; detection recall and false positives; clean fallback rate; latency.

## Comparisons

Mean training RUL; age only; threshold/trend rule on converted values; gradient boosting on raw values plus age; this system without age; the published method re-implemented with its own normalisation and engine-grouped cross-validation; the FD001 model unchanged; the published figures.

## What counts as success (five-seed means)

| Criterion | FD002 | FD003 | FD004 |
|---|---|---|---|
| Final-cycle RMSE, capped, at most 1.15 x published | 17.7 | 15.8 | 19.4 |
| Truth below the lower bound at the final cycle, at most 2 x alpha/(1+r) | 5.0 % | 6.7 % | 5.0 % |

All three sets must also meet:

- RMSE at most 1.05 x the re-implemented published method, in every seed (MR-01).
- Coverage between 0.85 and 0.95 on the final cycle and on all records, no seed below 0.80; hold-out whole-life coverage at least 0.80 (MR-02).
- Clean records flagged at most 5 %, clean fallback at most 1 %, fault episode recall at least 95 %.
- Fallback on every critical fault after the earliest detectable cycle.
- `unseen_operating_condition` for every record from an unknown condition and for none of the in-range test records.
- 95th percentile latency at most 500 ms.
- FD001 unchanged: RMSE 12.20 within 0.1, coverage 0.915 within 0.005.

## Uploaded data

The model is chosen from the data: one operating condition uses the FD003 model, several use the FD004 model (both were trained on two fault types). The user can override the choice.

## Post-hoc changes

- Sensor-check thresholds: no value on the grid flags at most 0.5 % of clean calibration records on FD002-FD004
  (4.4 %, 2.4 % and 4.9 % with the configured values), so the FD001 values (5, 8, 2.0) are used for all sets.
- Re-implemented published method: test records shorter than the window are now zero-padded, so their frequency
  features use the training bins (a code fault found by review while the evaluation was running, before any E9
  result was read). Only FD002 and FD004 have such records.
