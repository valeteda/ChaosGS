# ChaosSplat v2: final confirmation on untouched data (fixed and committed before any run)

Status: binding from the commit that introduced this sentence (the freeze commit), made before any run of
`probes/run_final.py`; the Kaggle notebook checks the method files against it. At the freeze, 28 of the 38
development-scorecard units (`probes/run_dev_scorecard.py`, ICs 0-1) were done (27 one-step wins; the loss, BCNF
n = 10^4 ic1, is three test points outside the training and validation coverage); the other 10 (lozi, bentlogistic,
rossler, one series3 unit) finish afterwards, are reported as development results and cannot change the method. Initial conditions 5 and 6
have not been generated or used by anything in this work (`budget_data.load` derives them from starting values
x0 + 5 x 0.001 and x0 + 6 x 0.001, used by no earlier IC).

## Method (frozen: `probes/chaossplat_v2.py: fit_v2` at the freeze commit)

Every choice uses training or validation data only.
1. Three composites (`probes/probe_composite.fit_composite`), seeds 0, 1, 2: ChaosSplat with full-fit window checks,
   window models at m* and its neighbours, hinges (validation, then training CV) with the one-sided rule, orphan
   splats skipped, per-region window gate, gated vs median of windows by validation.
2. Their median, per query.
3. Neural kink patch where the kink region holds at most 10% of the training windows, used only if it lowers the
   validation MSE inside the region.
4. If the base window m* >= 5: ChaosSplat on SVD embeddings (L in {15, 20, 25, 30}, k in {4, 5}) as further
   candidates; among all candidates, closed-loop stable on validation, then the lowest one-step validation MSE.

## Baselines and references

S-map and Farmer-Sidorowich local polynomial on their own validated windows (`run_heldout.own_window`); the paper's
ChaosSplat (v1: `gscn.train`, `GSCN_CONFIG`, seed 0). Ablation rows are earlier stages of the same v2 fit (seed-0
composite, seed median, seed median + patch, best SVD candidate); they are reported, not used for claims.

## Data

The ten budget-study systems, initial conditions 5 and 6; n = 10^5 (rossler: 10^4) and n = 10^4; validation
max(250, n/4) points; the paper's test segment. 38 units. (n = 9 x 10^5 is not part of this protocol: its cost with
three seeds was not established before the freeze; it may be added only by an amendment written before any of its
runs.)

## Metrics

Per unit: (a) one-step MSE over every test point (targets from index 32), median, 99.9% quantile and maximum
squared error; (b) 1 - cumulative R^2 over 5 and 20 closed-loop steps on the paper's 3,000 test windows; fit time.
Per-point squared errors are saved for the coverage analysis.

## Claims the results can support (decided now)

- **Win** on a system at a size: ChaosSplat v2's metric (a) below both baselines' on both initial conditions.
- **State of the art at a size** is claimed for the systems where it wins, reported with every loss beside it; the
  paper states the claim only at sizes where ChaosSplat v2 wins on a majority of the ten systems.
- Rollouts (b) are reported separately; beyond the predictability horizon (where the true map run on the float32
  readings does no better) differences are not counted as wins or losses.
- Every unit is reported; no unit is rerun or dropped. A failed run is reported as failed.

## Amendment 1: seed repeats (written before any of these runs)

Written when 31 of the 38 units had finished; nothing above is changed. Added: the frozen method with two other seed
sets, {3, 4, 5} and {6, 7, 8} (`chaossplat_v2.SEEDS`; everything else as frozen), at n = 10^4 on all ten systems,
initial conditions 5 and 6 -- 40 fits (`probes/run_seed_repeats.py`, Kaggle parts 1 and 2). They are reported as the
run-to-run spread of ChaosSplat v2 (three independent runs per unit with the frozen seed set); the claims above are
made on seed set {0, 1, 2} alone and are not changed by them.

## Amendment 2: seed repeats at n = 10^5 (written before any of these runs)

Written when 36 of the 38 units and 36 of the 40 amendment-1 fits had finished; nothing above is changed. Added: the
frozen method with seed sets {3, 4, 5} and {6, 7, 8} at n = 10^5 for the four kinked systems (lozi, bcnf, quadtent,
curvedtent), initial conditions 5 and 6 -- 16 fits (`probes/run_seed_repeats_1e5.py`, Kaggle parts 1-4, one per
system). Reported, like amendment 1, as run-to-run spread; the claims are made on seed set {0, 1, 2} alone.
