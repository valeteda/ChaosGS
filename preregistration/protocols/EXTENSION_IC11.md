# Extension of the v4 confirmation: a third fresh initial condition (IC 11)

**Status: declared before any IC 11 data exist.** This file is committed and pushed by the server runner
(`highdim/server/ld_ic11.py` on the HD-CGS branch) before it generates any IC 11 series, so its commit precedes every
IC 11 result on this branch. Added at the authors' request (2026-11-06: a third initial condition, so that the headline
claim does not rest on two trajectories per system).

## What does not change

- **Method:** ChaosSplat v4 as frozen at the freeze commit `d1225e6` (PROTOCOL_V4.md). Before it runs, the runner checks
  that no method file (the list in `make_kaggle_notebook_v4.py`, a run helper not kept in this public repository; every code file at the freeze commit is listed with its hash in `provenance/d1225e6.txt`) differs from the freeze commit, and stops if one does.
- **Runner and scoring:** `run_fresh_v4.py` itself, imported unchanged. Only two module constants are set from outside:
  `ICS = (11,)` and the output directory `results_ic11/`. Same data lengths, common test set t >= 80, paired
  moving-block bootstrap (blocks of 500, 2,000 resamples, seed 0), the same "not resolved" label and the same win rule.
- **Baselines:** the same S-map and Farmer-Sidorowich local polynomial with every input view, as in ICs 9-10.

## Freshness

`budget_data` starts IC i at offset i and retries at i + 5j. IC 11 can therefore collide only with ICs whose offsets
are 1 mod 5. Among the ICs used before, those are IC 1 (development) and IC 6. IC 0 is the paper's own trajectory, and
ICs 2-5 and 7-10 have other residues. The data are fresh exactly when ICs 1 and 6 kept offsets 1 and 6. The runner's
precheck verifies this for every system and records the offsets in `results_ic11/precheck.json`, reading only the
recorded offsets, never the series. A retry of IC 11 itself (offset 16, 21, ...) is still fresh and is recorded. If the
precheck fails, nothing runs.

## Units and parts

All ten systems at n = 10^4 first, then n = 10^5 (no Rossler at 10^5): 19 units, as for ICs 9 and 10. Parts: `method`
and `baselines`, the two the claims use. The `v2` part (ablation and keep-the-wins reference only) is not run.

## Reporting

Every IC 11 result is reported, whatever it shows. The ICs 9-10 claims stand as pre-registered and are not replaced.
IC 11 is reported as the extension's third initial condition (C). Win counts and median ratios over ICs 9-11 are
reported in addition to, not instead of, those for ICs 9-10.

## Environment

The authors' server, not Kaggle: one BLAS thread per job, several jobs in parallel. Each job records its CPU and library
versions, as on Kaggle. There is no 12-hour limit, so no job is split.
