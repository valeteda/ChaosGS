# Fresh confirmation of ChaosSplat v4 on all ten systems (FROZEN)

**Status: frozen** at the commit titled "FREEZE v4" (the **freeze commit**), made with the authors' approval
(2026-11-02). From there on, `METHOD` in `run_fresh_v4.py`, the method files and this protocol may not change; the Kaggle
notebooks refuse to run if any method file differs from the freeze commit. Every result is reported, whatever it shows.

**Freeze record.** The floating-point environment benchmark (Robustness, below) had 27 of its 32 fits at the freeze. Its
remaining fits are reported after the freeze in a separate section. They can confirm or question the method, but not
change it.

## Why a v4, and why new initial conditions

The fresh confirmation of the previous final model (`../fresh_confirmation/PROTOCOL.md`, ICs 7-8) ended with 36/38
unit wins, all resolved. Its two losses are series3 n = 10^4 IC 7 (smooth map) and series4 n = 10^5 IC 7 (a kink
outlier). v3, scored from the same runs, also won 36/38, but lost on different units: bcnf n = 10^4 IC 7 and
series6 n = 10^5 IC 8. On the kinked maps, each loss comes from a few test points next to a kink, where single
models put the kink on the wrong side. Development showed that at these points the per-seed models behave almost like
coin flips, and models on the wrong branch can agree with each other (`../PILOTS.md` sections 24-32). v4 is designed
to remove that failure mode without losing the gains of the colour channels.

**Disclosure:** v4 was designed after the ICs 7-8 results were seen (and its combination rule made robust on the development units afterwards); the diagnosis of their losses is in `../PILOTS.md`
sections 24 and 28. ICs 7-8 are therefore development data for v4, and none of v4's claims use them. v4's claims come
only from **ICs 9 and 10**, which have not been generated or used by anything in this work. Their data are fresh
exactly when ICs 4 and 5 kept offsets 4 and 5: the generator starts IC i at offset i and retries at i + 5j, and IC 0
is the paper's own trajectory, so among the ICs used before only ICs 4 and 5 can reach offsets 9 + 5j and 10 + 5j.
`precheck` verifies this and records the offsets of ICs 9 and 10 (a retry of their own would still be fresh).

## Method (frozen at the freeze commit: `METHOD` in `run_fresh_v4.py`; `../v4_model.py: fit_v4`)

The previous final model's settings, unchanged: `probes/chaossplat_v3.py: fit_v3` with window cap 8, the 12-candidate
SVD grid, no neural patch, colour channels (`../channels_v3.py`) and multi-view averaging on the long-window path
(`../multiview_v3.py`). Three changes:

1. **Channels only on kinked maps.** v3's own kink diagnostic (training data only) decides. On a smooth map, v4 is v3
   exactly (series3 at ICs 7-8: channels changed nothing there, and on the smooth map the channel members only add
   cost).
2. **Six per-seed models on kinked maps (short-window path).** v3 without channels and v3 with channels, each with
   seeds 0, 1, 2. The three v3 models are built from the channel model's own window fits and hinge searches, which
   they share (`v4_model._Reuse`). This changes no number (checked bit for bit, below), and it makes v4 cost the same
   as the previous final model plus the referee.
3. **Point-by-point combination of the six:**
   - **Where the members split, the network referee decides** (`../network_referee.py`). The training windows (at
     seed 0's base window from v3's own window search) form a k-nearest-neighbour graph. Its two-scale residual
     4r(h) - r(2h) locates kinks from the training series alone, with no system name used (`../v4_candidates.py:
     network_kinks`): a heat-kernel band-pass of the target on the graph, followed by an edge filter and
     connected-component clustering. Each kink offset is refined by continuity, by bisection on where the two
     one-sided models meet, with its uncertainty (SE of the gap between the sides / slope jump). The graph is then
     cut at the kinks. A query that, together with its graph neighbourhood, lies on both sides of a kink hyperplane sees
     only training windows on its own side (beyond a guard band of z times the offset's uncertainty), fitted by a local
     quadratic with heat-kernel edge weights exp(-(d/h)^2); the two one-sided predictions are combined by the kink's
     shape (min for a peak, max for a valley). Elsewhere the referee is the same weighted local quadratic on the query's
     graph neighbourhood. Each answer carries its own prediction interval z * se_q, where se_q =
     sigma_loc sqrt(1 + leverage) and z = sqrt(2 ln n), the largest residual expected among n training windows.
     Neighbourhood sizes are chosen by leave-one-out error on training windows. **No setting is a fixed multiplier;
     all come from the data.**
     Where some members are inside the interval and some outside, the member closest to the referee is output. Where
     none is inside (gap points, where all splat models fail), the referee's own value is output.
   - **Everywhere else, the medoid of the six with a density tie-break.** For an even number of members, the two
     middle ones are exactly equally close to the median, so rounding would decide between them. Instead, the one
     whose nearest other member is closer is output (the denser side).
   - Both rules depend only on clear gaps, never on exact ties or near-threshold distances, so v4's choice does not
     move with the floating-point environment (Robustness, below). The referee keeps the training windows, as the
     kernel baselines do, and is evaluated only where the members split (0.67% of test points in development).
   - On the long-window path (Rossler), v4 is the multi-view model of the previous final model.

Every choice uses training or validation data only. Seeds are fixed at 0, 1, 2. Nothing is chosen on the test set.

**Reported variants and stages (both one seed and several seeds are reported):**
- *ChaosSplat v4*: the method above. This is the claims' model.
- *ChaosSplat one seed*: the channel model's seed 0 alone, from the same fit, with its fit time measured to the end of
  seed 0. This is the same one-seed variant as in the previous confirmation (v4's combination needs several seeds).
- *Network model alone* (ablation): the network referee used as a predictor everywhere, with no splats. It shows how
  much of v4 comes from the kink handling and how much from the splat members.
- Stages from the same fit: *v3* (the three models without channels, seed median) and *final (channels)* (the
  previous final model's method, seed median). Also each channel seed alone. The six members' signed test residuals
  are saved (`_members.npz`). Reported, not used for claims.

## Development evidence (ICs 0-1 and the diagnosis on ICs 7-8; `../PILOTS.md` sections 24-32)

| Check | Result |
|---|---|
| 16 kinked units, n = 10^4 (ICs 0-1), offline on saved per-seed predictions (one thread) | Adopted rule (network referee): 16/16 wins, 15/16 within 1.5x of the oracle (median 0.98x), bcnf IC 1 4.8e-14 (best baseline 1.16e-8). Robust rule without the network referee: 16/16, 11/16 within 1.5x. First draft (referee within 3 sigma_r, plain medoid): 15/16, median MSE 0.078 of v3, worst 1.19x v3. Previous final: 16/16, worst 1,480x (bcnf IC 0: one test point in an attractor gap). v3: 14/16. |
| Oracle floor (true map on the float32 data; `../robustness/oracle_floor.py`) | v4: 15/16 units within 1.5x, median 0.98x; the network model alone 1.1-1.4x on 14 units, 650-900x on bcnf; standard baselines 10-10^8x. |
| Rules tried and rejected on the same batch | median of 6 (15/16, worst 370x); consensus cluster vote, weighted medians, coherence gates (13-15/16, worst up to 1,480x); referee, else final (16/16, but worst 1,480x); validation-arbitrated deferral, network judge, undecided referee, shared kink geometry, time-directed delay paths (`../PILOTS.md` 26-31). |
| n = 10^5, development IC 0 (per-seed runs) | Adopted rule: series5 1.95e-15 (best baseline 9.84e-14), series6 3.14e-15 (2.13e-13), curvedtent 6.74e-16 (1.09e-14), bcnf 2.94e-16 (2.41e-11). 4/4 wins, all below the oracle (0.51-0.90x); worst 1.34x v3 (bcnf, 2.94e-16 vs 2.20e-16). |
| v4 as one fitted model (`fit_v4`) | First draft: bcnf IC 0 4.592e-16, lozi IC 1 3.866e-15, identical to the offline evaluation. Adopted rule: `V4Model.predict` (with `network_referee.py`) identical to the pilot rule on all 16 units. |
| Reuse of the shared window fits and hinges | All six members' test predictions bit for bit equal to separate fits (bcnf IC 0, lozi IC 1, n = 10^4; one BLAS thread); fit time -40 to -44%. |
| Smooth map and long-window path | series3: v4 = v3 = channel model (4.292e-16, no second fit). Rossler: multi-view model (5.0e-14 at n = 2,000). |

**Robustness to the floating-point environment (`../robustness/`, `../PILOTS.md` section 33).** The 16 kinked development units were refitted in three
environments: one BLAS thread with the default kernel (the runners' setting), the Haswell kernel (Kaggle-like) and four
threads. Each combination rule was judged on its worst environment. The first v4 draft (referee only when one member is
within 3 sigma_r, else the plain medoid of six) failed twice. On bcnf IC 0 with four threads it gave 2.05e-10 instead of
4.6e-16: the medoid's rounding tie picked the wrong one of the two middle members at one gap point. On lozi IC 0 with
the Haswell kernel it gave 2.2e-10 instead of 3e-15: five of six members were on the wrong branch, and the right one was
7.5 sigma_r from the referee. The members change between environments, but the referee does not (identical kinks and
coefficients in every environment). Two steps fix both failures:
- the density tie-break;
- the network referee with data-driven settings, which also took the remaining excess near kinks down to the oracle
  floor (`../PILOTS.md` sections 34-35).

Worst environment per unit (MSE / oracle; the oracle is the true map applied to the float32 data):

| Unit (n = 10^4) | Environments at the freeze | first v4 draft | v4 robust (pooled referee) | **v4 (frozen)** |
|---|---|---|---|---|
| series4 IC 0 / IC 1 | 2 / 1 | 0.93 / 0.74 | 0.94 / 0.76 | **0.94 / 0.75** |
| series5 IC 0 / IC 1 | 3 / 3 | 0.95 / 1.02 | 0.84 / 0.98 | **0.84 / 0.98** |
| series6 IC 0 / IC 1 | 3 / 3 | 0.85 / 0.74 | 0.86 / 0.72 | **0.86 / 0.71** |
| quadtent IC 0 / IC 1 | 1 / 1 | 0.98 / 1.31 | 0.98 / 1.05 | **0.98 / 0.90** |
| curvedtent IC 0 / IC 1 | 1 / 1 | 1.06 / 1.04 | 1.08 / 1.04 | **1.03 / 1.04** |
| bentlogistic IC 0 / IC 1 | 1 / 1 | 2.52 / 2.66 | 3.27 / 2.79 | **0.89 / 0.97** |
| lozi IC 0 / IC 1 | 3 / 3 | 1.9e5 / 69 | 2.94 / 3.15 | **0.87 / 0.82** |
| bcnf IC 0 / IC 1 | 3 / 3 | 4.6e5 / 6.2e7 (loss) | 1.04 / 5.2e6 | **1.03 / 116** |

Units in all three environments at the freeze: the first draft won 7 of 8 in every environment, with environment
spread up to 449,000x. v4 (frozen) won 8 of 8, with spread at most 2.6x. Over all 33 unit-environment pairs, v4 (frozen)
won 33 of 33. n = 10^5 (4 units, one thread): 0.51-0.90x the oracle, 4/4 wins.

With one thread the adopted method wins all 16 units, bcnf IC 1 included (v2, v3 and the first v4 draft lose it), so no
development win of the previous final model is lost. The combination rule and the referee were designed on these
development units, and ICs 7-8 were seen before v4 was designed. Both are disclosed, and they are the reason v4's claims
come only from ICs 9-10.

## Comparisons (as in the previous confirmation)

- S-map and Farmer-Sidorowich local polynomial, each **with every input view ChaosSplat may use**: their own
  validated window (m = 1..16), each SVD embedding of the 12-candidate grid and each lagged delay view. Their
  hyperparameters are validated by their own adaptive search at each view, then ChaosSplat's own selection rule is
  applied. The own-window-only result is also reported. The two engineering guards on their neighbourhood search
  (k <= training size; inside the view search, k <= 4x the grid maximum) are unchanged.
- **Ablation ladder** (reported, not used for claims):
  - v1: the paper's ChaosSplat (baselines job);
  - v2: frozen ChaosSplat v2, on every system but Rossler, where it does not finish within a 12-hour session; also
    the keep-the-wins reference;
  - v3, final (channels), v4 and one seed: from the method job's single fit.

## Data and metrics

As in the previous confirmation:
- Training on the first n points.
- Validation on the first max(250, n/4) points of the validation segment.
- The paper's test segment.
- One-step MSE, median, 99.9% quantile, maximum.
- 1 - cumulative R^2 over 5 and 20 closed-loop steps.
- Fit, prediction and rollout times.

**Claims use the MSE on the common test set t >= 80** (`mse_from80`), with paired moving-block bootstrap intervals of
the MSE ratio (block 500, 2,000 resamples, seed 0), labelled resolved win / resolved loss / not resolved. Per-point
squared errors are saved for every method.

## Claims the results can support (decided now)

- **Win** on a system at a size: v4's MSE on the common test set is below both baselines' (with views) on both ICs 9
  and 10. Unit wins (system, size, IC) are reported with their bootstrap labels.
- The one-seed variant is judged by the same rule and reported side by side, with its fit time.
- **Keeps v2's win:** v4 wins wherever v2 does. Its MSE relative to v2's, v3's and the previous final model's is
  reported for every unit.
- v4's state-of-the-art statement counts wins over the ten systems from ICs 9-10 only. The previous final model's
  ICs 7-8 result stays reported as its own confirmation, and is not pooled with v4's.
- Where a few test points dominate a unit's MSE, the per-point error distribution is reported next to it.
- Rollouts are reported separately. Beyond the predictability horizon, differences count as neither wins nor losses.
- Every unit is reported. No unit is rerun or dropped. A failed or timed-out job is reported as such.

## Fairness (carried over; additions for v4)

Every row of the previous protocol's fairness table holds unchanged: same data and loader; test segment used only in
scoring; validation used only for choices; the baselines get every input view and the same selection rule; the
common test set; adaptive tuning for the baselines; compute reported. Cheat tests on the method:
`../cheat_tests.py`, `../FAIRNESS_SECTION.md`. For v4:

| Question | Answer |
|---|---|
| Does the referee see test data? | No. Kinks, hinge coefficients, sigma_r and the neighbourhood radius come from the training series; at test time it is a fixed function of the query window. |
| Is the system's identity used? | No. The referee's window is seed 0's base window from v3's window search; kink locations come from the data. |
| Are seeds or members chosen on results? | No. The six members are the method's fixed seeds; the combination rule is fixed before the run. |
| Development asymmetry? | v4 was designed on ICs 0-1 and after seeing ICs 7-8; every rule tried is in `../PILOTS.md`, the rejected ones included; claims come only from ICs 9-10. |

## Timing and complexity

Every job records per-stage wall and CPU clocks (now including the referee), fit, prediction and rollout times, peak
memory, model size, and the reuse counts (window fits and hinge searches computed vs reused). See `../COMPLEXITY.md`.
These are measurements only; they decide nothing.

## Environment and sessions

Kaggle CPU sessions with the same CPU image as the previous runs. Every result file records the software versions,
the CPU, the BLAS build and the commit. 38 units in 112 jobs (method, v2 and baselines with v1) over seven independent
sessions (`make_kaggle_notebook_v4.py`, a run helper not kept in this public repository):
1. series3 n = 10^5;
2-4. three pairs of kinked maps at n = 10^5;
5. lozi n = 10^5;
6. the kinked maps at n = 10^4;
7. bcnf n = 10^5 together with series3 and Rossler at n = 10^4.

Lozi and BCNF at n = 10^5 are in different sessions because together they took about 11.4 h of Kaggle's 12-hour limit
in the previous confirmation.

## Post-freeze record: the robustness benchmark completed (2026-11-02, after the freeze; changes nothing in the method)

All 32 environment fits finished after the freeze commit (`../robustness/final_eval_final.txt`). Each of the 16
development units was refitted in three floating-point environments: one BLAS thread with the default kernel, the
Haswell kernel, and four threads. Results with the frozen method, judged on each unit's worst environment:
- 48/48 unit-environment wins, and 16/16 units won in every environment;
- median 0.95x the oracle; 15 of 16 units within 1.5x of it, every one of them at most 1.04x;
- the exception is bcnf IC 1 (gap points, 116x);
- environment spread median 1.01, at most 2.6x (bcnf IC 1);
- the 8 units that were open at the freeze: series4 IC 1 0.97x, quadtent IC 1 0.90x, curvedtent 1.03x / 1.04x,
  bentlogistic 0.89x / 0.97x (spread at most 1.5x).

For comparison, the first v4 draft: 45/48 wins, median 1.27x, 9 of 16 units within 1.5x, spread up to 4.5e5.


## Result (Kaggle, 2026-11-02 21:53 UTC to 2026-11-03 09:53 UTC; 110 of 112 jobs finished, 1 killed, 1 timed out)

Scored by the frozen report (`run_fresh_v4.py report`; tables `../overleaf/make_v4_tables.py`). Every unit is listed
in the paper's Table `tab:fresh910` with its bootstrap interval; the ladder in `tab:ladder910`.

**Claims (v4 vs the better of S-map and local polynomial, each with every input view):**
- 37 of 37 finished units won, every one a resolved win (95% moving-block bootstrap interval of the MSE ratio below 1);
  18 of 18 (system, size) pairs with both ICs finished won on both. Rossler n = 10^4 IC 10 is a resolved win (0.81).
- **Rossler n = 10^4 IC 9: timed out.** Its baselines job (S-map and local polynomial with every view, and v1) was
  still running when session 7 reached Kaggle's 12-hour limit (about 09:53 UTC); the IC 10 baselines job, started at
  the same time, finished in about 3.5 h. Per the protocol it is reported as timed out and not rerun: the unit enters
  no count and Rossler (one IC left) enters no system count. v4's own result on it exists (2.2e-14).
- One-seed variant: 35 of 37 units won (resolved); not resolved on bcnf 10^5 IC 9 and series5 10^4 IC 9, so 17 of 18
  pairs.
- Keeps v2's wins: v2 won 34 of the 35 units it finished (it lost series4 10^5 IC 10); v4 won all 34.
- Ratios v4 / best baseline: from 8.5e-9 (bcnf 10^4 IC 9) to 0.81 (Rossler IC 10).

**Ablation ladder (reported, not claims), wins over the best baseline:** v1 15/37, v2 34/35, v3 36/37, v3 with
channels ("final") 37/37, v4 37/37, one seed 35/37, the network model alone 29/32 (kinked maps).
- v4 against the channel model from the same fit, on the 32 kinked units where they differ: better on 13, worse on 19,
  geometric-mean ratio 0.51. The five largest errors of the channel model are removed (factors 5.5 to 3,600:
  bcnf 10^4 IC 10 2.2e-8 -> 6.2e-12, bcnf 10^5 IC 10 2.8e-14 -> 2.1e-16, series4 10^4 IC 10, quadtent 10^4 IC 10,
  lozi 10^4 IC 10); the losses are at most 1.42x (lozi 10^5 IC 10). This is the trade the combination was designed for
  (robustness to seeds and the floating-point environment), not a uniform improvement.
- Series 3 at n = 10^4, the previous final model's resolved loss on ICs 7-8 (channel bias), is now a resolved win
  (0.30 on both ICs): channels are built on kinked maps only.

**Per-point errors (protocol: reported where a few points dominate):** the best baseline's MSE is carried by its 50
largest errors (0.1% of the test points) on 27 of the 37 finished units, v4's on one (bcnf 10^4 IC 10); v4's median
squared error is below the best baseline's on all 37; `tab:pointdist910`.

**Post-hoc diagnosis (no claim rests on it; `own_value_audit.py`):** on the 32 kinked units the referee was consulted
(members split by more than z se_min) at 61% of test predictions and changed the output from the medoid at 3.9%. It
output its own value at 232 of 1,598,944 predictions, closer to the truth than the medoid at 222. On bcnf 10^4 IC 10
it rescued six gap points (members off by ~1e-2, referee by ~1e-7; MSE 3.0e-8 -> 6.2e-12), but at ten nearby points
its interval was too narrow and its own value (off by up to 3e-4) replaced members within 1e-5: those ten points carry
all of v4's MSE on that unit. A better interval next to gap points is for a later version, judged on new data.

**Failed jobs:** series3 10^5 IC 9 v2 (ablation only) ended without output and with an empty log when session 1
finished; most likely killed for memory (the IC 10 v2 job peaked at 17.5 GB; both ran at once with the method jobs
on a 30 GB machine). Reported as killed in the ladder table.

**Cost (medians over the 37 finished units, one thread):** v4 fit 24 min at 10^4 and 3.1 h at 10^5, against 33 min and
2.4 h for the two baselines with all their views (their own-window searches alone: 12 s and 2 min); prediction
318 us per query at 10^4 (441 us at 10^5) against 12-13 us for the baselines.

**Cheat tests on the frozen v4** (`../cheat_tests.py --v4`, `../cheat_results/*_v4.json`; series5, rossler, lozi,
development IC 0, n = 2000): every verdict passes (no data file opened; predictions bit-identical when every other
batch row is replaced, the referee deciding 3% / 55% of them on series5 / lozi; shuffled series MSE/var 1.00; no test
stretch in training or validation).

## Amendment after the run: completing the timed-out Rossler IC 9 baselines job

Written before the completion runs. The authors asked to complete the one job that timed out.
- **Why it timed out (diagnosed with the frozen code, `complete_job.py` docstring):** the baselines job runs its
  stages in sequence and starts with ChaosSplat v1 (ablation ladder only). v1's window search goes up to m = 16 and stops
  after two windows in a row fail to improve; each window costs about twice the previous one (IC 9: 46, 72, 114, 218,
  432, 1075 s for m = 6..11). On ICs 7, 8 and 10 it stopped at m = 9-10; on IC 9 the m = 11 window improved again
  (7.5e-14 vs 1.08e-13), so the search went on into windows of hours each and the S-map and the local polynomial never
  started. Their own searches cost the same on IC 9 as on IC 10 (S-map 5 min; local polynomial window search 4 min,
  the same model chosen).
- **How it is completed:** `complete_job.py` with the same frozen code; only the schedule differs (S-map, local
  polynomial and v1 in parallel processes; v1 with gscn's own checkpointing so another session can resume it). Checked
  locally to give bit-identical results to the frozen sequential job (lozi n = 2000 IC 9: every per-point error,
  metric, selected model and view; a resumed v1 identical too), and checked in the Kaggle session itself by rerunning
  Rossler IC 10's baselines the same way against their official result.
- **How it is reported:** whichever way it goes. The unit then counts in the claims, marked as completed after the
  timeout; Rossler at n = 10^4 enters the system count if both ICs are then complete. If v1 does not finish, only its
  ladder cell stays open (resumable).
- **Observed in the completion session (2026-11-03, first push 16:22 UTC):** Kaggle assigned a different CPU
  (Xeon @ 2.20 GHz; OpenBLAS selects its Haswell kernel) from the one the 37 other units ran on (Xeon @ 2.00 GHz,
  SkylakeX kernel), so the strict bit-identity check cannot pass for hardware reasons. On the rerun of Rossler IC 10 in
  that session the S-map chose the same model (theta = 8, k = 40, ridge 1e-12, window 9) and views, its MSE agrees to
  six digits (ratio 1.000000), and its per-point squared errors are identical at the median and differ by at most
  5e-5 (relative) at any point. The local polynomial's check follows. The locally tested reordering itself is
  bit-identical (same machine).
- **The same variation exists across the original sessions:** Kaggle assigns the CPU per session, and the confirmation
  itself ran on both types: sessions 1-5 (the n = 10^5 units except BCNF, 47 jobs) on the Xeon @ 2.20 GHz with the
  Haswell kernel, sessions 6-7 (63 jobs) on the Xeon @ 2.00 GHz with the SkylakeX kernel, recorded per job. Within a
  unit the method and baselines jobs shared a session, except Rossler IC 9 (v4 on SkylakeX, baselines completed on
  Haswell); the IC 10 rerun bounds that effect at the rounding level. The development robustness benchmark covered
  the same two kernels (v4's error spread at most 2.6x).

## Completion result (Rossler IC 9 baselines, Kaggle, pushed 2026-11-03 17:53 UTC)

- **Rossler n = 10^4 IC 9:** v4 2.15e-14 against the local polynomial with views 5.37e-14 (own window 4.06e-14) and
  the S-map 4.9e-13: ratio 0.401 [0.272, 0.639], a resolved win. Rossler is won on both ICs (IC 10: 0.81).
- **Final count:** 38 of 38 units won, all resolved; 19 of 19 (system, size) pairs; one seed 36 of 38; median error
  ratio 0.014 (72x lower). The completion is marked in the unit table (dagger) and described in the paper.
- **Same-session check on Rossler IC 10** (other CPU type, Haswell kernel): S-map and local polynomial chose the same
  models, windows and views as the official run; MSE ratios 1.000000 (S-map), 1.000002 (local polynomial, own window)
  and 1.000000 (local polynomial with views); per-point squared errors differ at the rounding level (medians
  0 to 8e-5 relative). The strict bit-identity flag is false for hardware reasons only.
- v1 (ablation ladder only) was still running in the completion session when the tables were made; resumable from
  its checkpoints (results/checkpoints_rossler_10000_ic9).
- **Rollouts (reported, not claimed; no interval was pre-registered for them):** v4's 1 - R^2_cum over 5 and over
  20 closed-loop steps is lower than both baselines' (with views) on 38 of 38 units at each horizon. At 20 steps the
  margins on series 5 and 6 are small (every method near its predictability horizon: 1 - R^2_cum 0.39-0.81). Now in
  the paper (fresh section, abstract, introduction; macros f910.roll5/roll20).
