# Fresh confirmation of ChaosSplat on all ten systems (FROZEN)

**Status: frozen (amendment 1)**, at the commit titled
"RE-FREEZE (amendment 1)" (the **freeze commit**). `METHOD` in `run_fresh.py`, the method files and this protocol may
not change from there on; the Kaggle notebooks refuse to run if any method file differs from the freeze commit. Every
result is reported, whatever it shows.

**Amendment 1, made before any fresh data existed.** The first freeze (`1f0fa43`) was put on hold (`d0c0be5`) after a
fairness audit, before any notebook ran or any IC 7-8 trajectory was generated, and is superseded. The method is
unchanged. The comparison was made stricter, and the report extended:
- the baselines get every input view ChaosSplat may use, with the same selection and averaging rule (Comparisons);
- claims use the common test set t >= 80, with paired moving-block bootstrap intervals and a "not resolved" label
  fixed in advance (Data and metrics, Claims);
- each seed's model alone and the ablation ladder (v1, v2, v3, final) are reported (not used for claims);
- two engineering guards for the baselines' neighbourhood search (k capped at the training-set size; inside the view
  search, at four times each method's largest grid value), found in development checks where the search crashed or
  became impractically slow; the baselines' own-window search is unchanged;
- seven Kaggle sessions instead of five, for the added jobs.
Development evidence for the amendment: `../FAIRNESS_SECTION.md` ("Development check of the fairness amendment"),
`../cheat_tests.py` and `../cheat_results/`.

## Why all ten systems, and why fresh initial conditions

The changed method adds colour channels (forecast horizons) to every window model, so it differs from frozen
ChaosSplat v2 (FINAL_PROTOCOL.md) on every system, the eight kinked maps included. Every system is confirmed at both
sizes on two fresh initial conditions: 38 units (Rossler at n = 10^4 only, as in FINAL_PROTOCOL.md).

ICs 5-6 are not used again:
- v3's kink-gate threshold was checked on their training data (`probes/chaossplat_v3.py` docstring).
- Their test results have been seen.

ICs 7 and 8 have not been generated or used by anything in this work: no file in the repository's history mentions
them. `precheck` verifies that they come from offsets 7 and 8, and that ICs 2 and 3, whose retries could reach those
offsets, did not take them.

## Method (frozen at the freeze commit: `METHOD` in `run_fresh.py`)

`probes/chaossplat_v3.py: fit_v3` as committed at `b07d623`, with:
1. **Window cap 8:** `gscn.M_SEARCH_MAX = 8` (was 16). This bounds the proxy window search and the full-fit window
   checks. Rossler: ~5x faster, the same choice. Below window 8 nothing changes.
2. **SVD candidate grid:** L in {15, 20, 25, 30, 40, 50} x k in {4, 5}, 12 candidates. L stops at 50 because the
   rollout metric (`run_learning_curve.evaluate`) keeps 50 values of history.
3. **No neural kink patch** (`chaossplat_v2.PATCH_MAX_SHARE = -1`). In v2's final runs it was kept on 3 of 36 units
   (all lozi), effect 0.997-1.050. The method is fully closed-form.
4. **Colour channels** (`../channels_v3.py`, no guard). Each window model becomes the per-point median of three
   forecasters: v3's own (h = 1), and models whose splats are trained on the next 2 and next 4 values, with the same
   splat budget, refitted on the one-step target and hinged like v3's. Everything else in v3 is unchanged.
5. **Multi-view averaging on the long-window path** (`../multiview_v3.py`). Candidates: the base model, the SVD
   candidates and lagged delay views (m, tau) with span <= 48. The prediction is the mean of every closed-loop-stable
   candidate within 1/0.8 of the best validation MSE (the project's margin). On series3 only the base model qualifies,
   so series3 is unchanged by construction.

Every choice uses training or validation data only.

**Two reported variants (both are reported).** *ChaosSplat* is the method above (median over seeds 0, 1, 2).
*ChaosSplat one seed* is the same method with seed 0 only: on the short-window path it is the seed-0 composite of the
same fit (bit-identical to a separate seeds = (0,) fit; checked on development data), with its fit time measured to
the end of seed 0; on the long-window path no seed median is used, so the two coincide. One seed costs ~1/4 of the
fit time; the seed median buys robustness (development: lozi n = 10^4 IC 0 2.7e-15 with three seeds vs 5.9e-9 with
one). Each seed's model alone (seeds 1 and 2; seed 0 is the one-seed variant) is also scored from the same fit, to
show the seed spread on fresh data; these rows are reported, not used for claims.

## Development evidence (ICs 0-1; `../PILOTS.md` sections 21-22, `../v3_recheck/`)

| Change | Evidence |
|---|---|
| Window cap 8 | Rossler 5x faster, identical choice; series3 and kinked maps unaffected (windows <= 8). |
| 12-candidate grid | Rossler 13-14% better than the original grid; k = 6, 7 never chosen alone. |
| Colour channels, n = 10^4 | 16 kinked units: no win lost, two gained (bcnf IC 1, bentlogistic IC 1); 16/16 wins vs 14/16. Median MSE / previous 0.20. Cost: bcnf IC 0 1,500x worse from one unsupported test point (still a win). Fit time ~2x. |
| Colour channels, n = 10^5 | curvedtent IC 0 15x better (9.5e-15 -> 6.5e-16), series5 IC 0 7x, series6 IC 0 1.4x, bcnf IC 0 0.78x (2.2e-16 -> 2.8e-16); every win kept; worst-point errors 10-10,000x smaller. Fit time ~2x (2.3-2.9 h). |
| Channel-disagreement guard | Rejected: falls back exactly where channels gain (series5 IC 0: 3.5e-15 -> 3.7e-12). |
| Multi-view (12-grid) | Rossler IC 0: 2.18e-14 vs 2.25e-14, IC 1: 2.17e-14 vs 2.33e-14; 20-step error 33-38% lower; 24-27% faster. series3 bit-identical. |

## Comparisons

- S-map and Farmer-Sidorowich local polynomial, each **with every input view ChaosSplat may use** (fairness
  amendment, below): their own validated window (`run_heldout.own_window`, m = 1..16), each SVD embedding of the
  12-candidate grid and each lagged delay view, hyperparameters validated by their own adaptive search at each view,
  then ChaosSplat's own selection rule (closed-loop-stable candidates, mean of those within 1/0.8 of the best
  validation MSE). Offered on every system, with no window gate. The own-window-only result is also reported.
- Why these two: on these systems they are the strongest competitors by orders of magnitude in the paper's
  held-out benchmark (NG-RC ~1e-3, ESN ~1e-6 to 1e-8, RBF network, global polynomial; `results/results_heldout_v3_*.json`),
  which the paper cites for the other families.
- **Ablation ladder** (the authors' request; reported, not used for claims), each fitted in its own job on the same data:
  - v1: the paper's ChaosSplat (`gscn.train`, `GSCN_CONFIG`, seed 0);
  - v2: frozen ChaosSplat v2 (FINAL_PROTOCOL.md), on every system but Rossler, where it does not finish within a
    12-hour session (reported as missing, not rerun); also the reference for the keep-the-wins rule;
  - v3: `fit_v3` with the final settings (window cap 8, 12-candidate grid, no neural patch) but without colour
    channels and multi-view;
  - final: the method above, with its one-seed variant and each seed alone.

## Data and metrics

- Data: as FINAL_PROTOCOL.md. Training on the first n points; validation on the first max(250, n/4) points of the
  validation segment; the paper's test segment.
- Metrics: as FINAL_PROTOCOL.md (one-step MSE, median, 99.9% quantile, maximum; 1 - cumulative R^2 over 5 and 20
  closed-loop steps; fit time), with one correction. Test points start at max(32, m - 1) instead of 32, because
  `run_final.py`'s windows wrap to the end of the series for m > 33. **Claims use the MSE on the common test set
  t >= 80** (`mse_from80`), on which every method's window fits, so every method is scored on exactly the same test
  points; the per-method-start MSE is reported too. Per-point squared errors are saved for every method.

## Claims the results can support (decided now)

- **Win** on a system at a size: ChaosSplat's one-step MSE on the common test set is below both baselines' (with
  views) on both ICs 7 and 8.
- Both variants are judged by the same win rule and reported side by side with their fit times; neither result is
  used to choose between them after the fact.
- **Keeps v2's win** on a system at a size: the changed method wins there whenever v2 does. Its MSE relative to v2's
  is reported for every unit.
- The paper's state-of-the-art statement per size counts wins over the ten systems, all from this protocol (ICs 7-8).
- Where one or a few test points dominate a unit's MSE, the per-point error distribution is reported next to it
  (development: bcnf n = 10^4 IC 0, one unsupported point in an attractor gap).
- Rollouts are reported separately. Beyond the predictability horizon, differences count as neither wins nor losses.
- Every unit is reported. No unit is rerun or dropped. A failed or timed-out run is reported as such.

## Fairness (amendment before any fresh run; recorded so reviewers can check it)

| Question | Answer in this protocol |
|---|---|
| Same data? | Every method gets the same training, validation and test segments, loaded by the same function. |
| Test data used in fitting? | No method sees the test segment before scoring (`job`: `te` is used only in `score`). |
| Validation used for fitting? | No method fits on validation; all use it only for choices (ChaosSplat: windows, hinges, combination, views; baselines: window, hyperparameters, ridge, views). |
| Same input information? | Amendment: the baselines get every input view ChaosSplat may use (own window up to m = 16 vs ChaosSplat's cap 8, SVD embeddings L <= 50, lagged views span <= 48) and the same view-averaging rule, on every system. Before it, ChaosSplat's long-window path could use 50 past values while the baselines saw at most 16. |
| Same test points? | Amendment: claims use the common test set t >= 80 for every method (before it, each method started at its own window). |
| Tuning budget? | Baselines: adaptive grid search past every grid edge (`fit_validated_adaptive`), validated window search to m = 16, view search. ChaosSplat: its fixed procedure. Seeds fixed at 0, 1, 2, not chosen. |
| Development asymmetry? | ChaosSplat was developed on ICs 0-1 (every variant tried is listed with its outcome in `../PILOTS.md`, rejected ones included); the claims come only from ICs 7-8, unseen until this frozen run. |
| Variants chosen after the fact? | No: both seed variants and every unit are reported; the protocol and code are frozen before the run (commit timestamps on GitHub). |
| Compute? | Reported for every method (wall, CPU, per stage, prediction per query, memory); ChaosSplat costs more to train, the baselines more per query (`../COMPLEXITY.md`). |

## Timing and complexity

Every job records per-stage wall and CPU clocks, fit, prediction and closed-loop evaluation times, peak memory and
model size for every method (`../COMPLEXITY.md`, section 5). These are measurements only; they decide nothing.

## Environment

Kaggle CPU sessions, the same CPU image as the final runs (v2 changes with the BLAS kernel; series5: 3.7e-15 to
3.0e-12). Every result file records Python, NumPy, SciPy, scikit-learn and PyTorch versions, the CPU model, the BLAS
build and architecture, and the commit. 38 units in 150 jobs (final model, v3, v2, baselines with v1) over seven
independent sessions (`make_kaggle_notebook.py`, a run helper not kept in this public repository): series3 n = 10^5; four pairs of kinked maps at n = 10^5; the
kinked maps at n = 10^4; series3 and Rossler at n = 10^4.


## Stop considered and withdrawn (2026-11-02, the authors' decision)

The authors stopped this confirmation about 1 hour 15 minutes after the seven Kaggle sessions started, with 14 of 150
jobs finished, to improve the method's handling of outliers and its seed sensitivity. What had been seen:
- series4 n = 10^4 IC 7, complete: final model 2.10e-14 vs best baseline (S-map) 3.69e-12, a resolved win (ratio
  0.0057 [0.0017, 0.0125]), but 9x worse than v2/v3 (2.40e-15); post-hoc diagnosis (`../PILOTS.md` section 24): its
  error is carried by 10 points on the kink x = 0.5, where at least two of three seeds fail;
- partial units: series4 IC 8, series3 ICs 7-8, Rossler ICs 7-8 (method / v3 / v2 parts only).
Every result produced is kept in `results/` and will be reported as "first confirmation, stopped". Because these
results motivated the change, **ICs 7-8 cannot confirm the changed method**: its confirmation needs new initial
conditions under a new frozen protocol. `HOLD` in `run_fresh.py` is set so no session restarts.

**Withdrawn.** Minutes later, before any session was cancelled, the authors decided to let the confirmation run to the
end unchanged. `run_fresh.py` was restored byte-for-byte to the freeze commit (`HOLD = ""`), so sessions can still be
rerun. The frozen model is evaluated exactly as pre-registered, and every unit is reported. The post-hoc diagnosis
(series4 IC 7) informs the development of a later version only; that version cannot be confirmed on ICs 7-8 and needs
new initial conditions under its own frozen protocol.

## Result (all 150 jobs, 38 units; `REPORT.txt`, `results/`)

- ChaosSplat (final, three seeds): 36/38 unit wins over the best baseline, every win resolved (95% block-bootstrap
  interval below 1); losses series3 n = 10^4 IC 7 (resolved, ratio 1.07 [1.06, 1.08], at the float32 floor) and
  series4 n = 10^5 IC 7 (not resolved, 1.09 [0.26, 2.2]). Protocol rule (both ICs): 17 of 19 system-size pairs.
- One seed: 36/38 (losses series3 n = 10^4 IC 7, series6 n = 10^4 IC 8).
- Ablation: v3 36/38 (losses bcnf n = 10^4 IC 7, series6 n = 10^5 IC 8), v2 34/36 (same two; not run on Rossler),
  v1 11/38. The final model and v3 lose different units (channels hurt on a smooth map and at a kink outlier; they help
  where v3 loses), which motivates the next version (`../PILOTS.md` sections 24-32), to be confirmed on new ICs.
