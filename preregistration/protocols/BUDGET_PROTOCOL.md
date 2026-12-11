# Budget study: protocol

Written before the study's runs, as the held-out tests were (HELDOUT_PROTOCOL.md, HELDOUT2_PROTOCOL.md). It answers
the question put by Prof. Odemir Bruno: **does ChaosSplat reach the local polynomial's accuracy with less memory and
a cheaper prediction, enough to repay its more expensive construction?** Everything below (systems, sizes,
repetitions, methods, budgets, selection rules, accuracy targets, measurements, analyses and figures) is fixed here
before any result of the study exists. The code is `run_budget_study.py` and `budget_data.py` at the freeze named in
RESULTS_FREEZE.md (v4.0); any later deviation is reported with its reason.

Before this protocol was committed, seven units were run in the cloud container only to test the code and measure
its cost (series 4 at n = 10^3, 10^5 and 9 x 10^5; series 3 at 10^5 from initial condition 2 with seed 2; Lozi at
10^4 from initial condition 1 with seed 1; BCNF at 10^4 from initial condition 3; Rossler at 10^4). Their results are
not used: every unit runs on Kaggle under the freeze. Two choices were made after those runs, and are part of the
design below: the local methods also get prefix libraries (the cheapest way to store points, which the first version
lacked), and the primary time per prediction is the batch time (one-window calls turned out to cost ~0.1 ms for every
method, the Python call itself).

## Systems and data

| group | systems |
|---|---|
| kinked maps of Valle and Bruno | series 4, 5, 6 (folded logistic) |
| held-out kinked scalar maps (second test) | quadtent, curvedtent, bentlogistic |
| kinked two-dimensional maps (first test) | Lozi, border-collision normal form (BCNF) |
| smooth control | series 3 (logistic map, r = 4) |
| flow, one coordinate observed | Rossler x |

Each system is generated from **five independent initial conditions** (`budget_data.py`). Initial condition 0 is the
paper's series itself. Initial condition i = 1-4 runs the same generator in the same extended precision, with the
same transient, from the paper's initial value plus i x 10^-3 in the first coordinate; after the transient the
orbits are unrelated. An orbit that leaves the paper's range by more than a tenth of its span, or collapses (fewer
than 10^5 distinct float32 values in its first 2 x 10^5 points), is replaced by the start i + 5j (j = 1, 2, ...)
x 10^-3; the start used is recorded next to the cached series. Every series has 10^6 points, split 90/5/5 and cast to
float32 as in the paper.

**Sizes.** n = 10^3, 10^4, 10^5 and 9 x 10^5 training points: the first n points of the training segment. The
validation set is the first max(250, n/4) points of the validation segment (at most 5 x 10^4), the test set the
5 x 10^4-point test segment: three disjoint segments, as in the paper.

**Repetitions.** Each (system, n, initial condition) is trained with three seeds (0, 1, 2). The seed sets ChaosSplat's
randomness (the k-means initialisation of its transition network and its split directions; seed 0 reproduces the
paper's code path exactly, `gscn.SEED`), the k-means ablation's initialisation, and the subset selections of the
local methods; the full local libraries are deterministic. All methods of one run see exactly the same training,
validation and test data. A run's cost grows with n and with the delay window the local methods choose (Rossler:
15 values; series 3: 7), so the runs come in two stages:

* **Stage A (the study)**: every system at n = 10^3 and 10^4, and every map at 10^5, with 5 initial conditions x 3
  seeds; Rossler x at 10^5 and the eight kinked maps at 9 x 10^5 with seed 0 (5 initial conditions). About 240
  CPU hours.
* **Stage B (if the Kaggle time allows)**: seeds 1 and 2 of the kinked maps at 9 x 10^5, and series 3 at
  9 x 10^5 with seed 0. About 210 CPU hours.

Rossler x is not run at 9 x 10^5 (one local-polynomial window search alone took 6.6 h there in the paper's runs),
nor with seeds 1 and 2 at 10^5 (a run takes about 7 h). The analyses state which repetitions each result rests on.

## Methods (one run = one unit of `run_budget_study.py`)

* **ChaosSplat**: `gscn.train` with the paper's configuration. Every validated round of every full fit (the
  candidates the training compares, at the selected delay window and at the next one when the window refinement
  runs) is recorded, and two more schedules of the selected trend and solver start from 16 and 64 splats (a
  transition network of as many nodes), so that small budgets have candidates. **At each budget the model is chosen
  as ChaosSplat chooses among its candidates**: for every schedule the round with the lowest validation MSE that fits
  the budget, then the closed-loop stability filter on validation (`_stability_filter`), then the lowest validation
  MSE. The model of the paper's configuration (no budget) is kept as "ChaosSplat (full)".
* **k-means splats (ablation)**: for every budget's ChaosSplat model, a model with the same number of splats placed at
  the k-means centres of the training windows, with the same window, trend, solver, local-ridge path and outlier-guard
  choice on validation, fitted once without density control.
* **Local polynomial (Farmer-Sidorowich) and S-map**: the full library on a delay window of the method's own
  (`run_heldout.own_window`, the paper's rule), tuned as in the paper (`classical_candidates`, self-extending grid,
  whole validation segment). At every budget below the full library's size, a smaller library on the method's window:
  * **prefix**: the first values of the training series, stored as a series (the learning-curve library, and the
    cheapest to store: one number per pair);

  or delay pairs (window and target, m + 1 numbers each) drawn from the training pairs
  * **random**: uniformly;
  * **coverage**: one pair, at random, from each occupied cell of the coarsest regular grid (equal cells per axis
    over the training range) with at least as many occupied cells as the budget allows, and that many cells at
    random when there are more;
  * **error**: a quarter at random, the method tuned on them, then three rounds that each add the pairs the current
    library predicts worst among 2 x 10^5 training pairs it does not hold;

  each library tuned on the whole validation segment like the full one.

Selection uses only training and validation data; the test set is read only to score the selected models.

## Memory

* **Serialized**: the numbers an inference-only file must hold, at the precision the code uses, plus 64 bytes of
  hyperparameters. ChaosSplat and k-means splats: float64 centres, coefficients, trend coefficients and
  standardisation, output bounds and guard threshold (the splat scales and the k-d tree are rebuilt from the
  centres). Local methods: float32 training values: the training series itself (n numbers) for a full library or a
  prefix, window-and-target pairs (m + 1 numbers each) for the other subsets. These saved arrays are the models the timing phase
  loads, and loading them reproduces every saved model's predictions bit for bit (checked by a hash).
* **Runtime**: the arrays the loaded model holds: float64 library or centres, coefficients, scales, the k-d tree's
  nodes and index. The working memory of one prediction and of a batch of 3,000 is recorded too (tracemalloc peak).

**Budgets**: 1, 2, 4, ..., 1024 KiB of serialized memory (the advisor's 8-512 KiB extended at both ends: ChaosSplat's
models are 1-60 KiB at these sizes, and a full local library reaches 3.5 MiB at 9 x 10^5).

## Accuracy

On the paper's 3,000 test windows: the one-step MSE and the unexplained fraction 1 - R^2 of the cumulative R^2 over
20 closed-loop steps (float32 feedback), exactly as in the learning curves. The evaluation unit is the run (one
trajectory of one initial condition): the windows of one test segment overlap and are not independent observations,
so no interval is computed over windows.

## Accuracy targets (fixed on validation before the test set is read)

For every run, targets are t x the **full local polynomial's validation MSE**, t = 1.1, 1.25, 1.5. For every method
(ChaosSplat; k-means splats; each local method full and with each selection), the configuration with the smallest
serialized memory whose validation MSE meets the target is chosen. A method none of whose configurations meets a
target is flagged as failing it. The chosen configuration is then scored on test, with the check whether its test
MSE is within t x the full local polynomial's test MSE.

## Timing

The models chosen at the targets, and the three full models, are saved and timed in a separate phase at the end of
each Kaggle session, one model at a time with nothing else running, one thread, on the machine that trained them:
* initialisation: loading the saved arrays and building the model (k-d trees included), median of 3;
* **time per prediction (primary)**: the 3,000 test windows in one call, per prediction, median of 3: the cost the
  algorithms themselves incur;
* one window per call: median over 200 calls (after a warm-up); in Python this is dominated by the call itself
  (~0.1 ms for every method), so it is reported but not used for the gains;
* recursive trajectory: 100 closed-loop steps from one window, per step, median of 3.

**Construction cost** (wall-clock and CPU seconds, recorded during the runs, four single-threaded runs at a time on
the Kaggle machine): ChaosSplat (full) = `gscn.train`, including the window search, every candidate fit and the
closed-loop filter; a ChaosSplat budget model adds the two extra schedules and the per-budget selection. Full local
library = the own-window search with its tuning; a subset adds its selection and tuning to the window search.

## Analyses and figures

Summaries over the repetitions of one (system, n): median and a two-level bootstrap interval (initial conditions,
then seeds within them; 10,000 resamples, 2.5-97.5 percentiles), and the range. With five initial conditions the
intervals are coarse, and are reported as such.

1. **Graph 1, error against memory**: x = budget (KiB, log), y = test error (log), one curve per method and
   selection (ChaosSplat; local polynomial prefix / random / coverage / error; the same for the S-map), median and
   interval over repetitions; full local polynomial and full S-map as reference points at their size, ChaosSplat
   (full) as a point; panels for one-step MSE and 20-step 1 - R^2. A panel with ChaosSplat against k-means splats
   is the ablation. Main text: series 4, Lozi, series 3 and Rossler x at n = 10^5; supplement: every system and size.
2. **Graph 2, cost at equal accuracy**: for each system and target at n = 10^5 (other sizes in the supplement),
   the serialized memory (KiB) and the time per prediction (us) of each method's chosen configuration, with the test
   error it reaches; failures flagged.
3. **Graph 3, construction against prediction**: T_total(Q) = T_build + Q t_pred for ChaosSplat and for the full
   local polynomial (and the best local configuration at the target), with the break-even
   Q* = (T_build,CS - T_build,LP) / (t_pred,LP - t_pred,CS): ChaosSplat repays its construction after Q*
   predictions when it is dearer to build and faster per prediction; "never" when it is dearer and not faster;
   "always" when it is neither dearer nor slower; ahead only until Q* when it is cheaper to build but slower.
   Main text: series 4 and Lozi at n = 10^5 and
   9 x 10^5, target 1.1.
4. **Graph 4, stability**: distributions over all runs of G_M = memory(local) / memory(ChaosSplat) and
   G_T = t_pred(local) / t_pred(ChaosSplat) at each target, where both meet it, against the full local polynomial
   and against the cheapest local configuration (any local method and selection) that meets it; and the fraction of
   runs in which each method meets each target, on validation and on test.

Primary statements, reported whatever their outcome: per system and size, the median and interval of G_M and G_T at
target 1.1 against the cheapest local configuration, and the fraction of runs in which ChaosSplat meets each target.
ChaosSplat is said to need less memory (or a faster prediction) on a system and size when the interval of log G_M
(log G_T) lies above 0, more when it lies below 0, and neither otherwise.

## Second machine

The cloud container (a different CPU from Kaggle's) repeats, for the runs of initial condition 0 and seed 0 at
n = 10^4 and 10^5 (every system): (a) the saved models are loaded, their predictions compared with the Kaggle hash,
and timed; (b) the runs are retrained and reselected from scratch, and the selections (window, splats, validation
errors) and test errors compared.

## Deviations (added after the runs)

* **Runs not completed.** 554 of the 565 planned runs completed (469 of stage A's 480; all 85 of stage B).
  Missing: Rossler x at n = 10^5 with initial conditions 0-3 (each ChaosSplat window search alone outlasted a
  Kaggle session; the resumable stages of v4.1/v4.2 were not enough within the sessions run), four Rossler runs at
  n = 10^4 and two map runs at n = 10^5 (bentlogistic, initial condition 4, seed 0; Lozi, initial condition 0,
  seed 2) that the sessions did not reach, and one run that failed: curvedtent, n = 10^3, initial condition 3,
  seed 2, where ChaosSplat's global solve met an exactly singular matrix (a training failure of the method, kept
  as such).
* **Timing.** 531 of the 554 runs were timed; the others finished in sessions that ended (Colab disconnects) before
  their timing phase, and their saved models were lost with the session.
* **Figures.** Graph 1 shows Rossler x at n = 10^4 instead of 10^5 (one run completed at 10^5). To keep the
  figures readable, Graph 1 shows each local method at the selection chosen on validation at each budget; the four
  selections are drawn separately for the four representative systems only, and for every system and size the paper
  shows the one-step error (both metrics are in Graph 1's main figure and in the result files). Graph 2 is drawn at n = 10^5; the other
  sizes are in the tables. Graph 4's gains against the full local polynomial and at the targets 1.25 and 1.5 are
  given as medians in a table, the per-run distributions only against the cheapest local model at target 1.1.
* **Second machine.** Part (a) was done in the cloud container (probes/budget_second_machine.py,
  results/budget/second_machine.json): the exported models of initial condition 0, seed 0 at n = 10^4 and 10^5
  were reloaded, their test errors compared with Kaggle's and timed. Part (b) was done after the first analysis,
  on two machines (probes/budget_second_retrain.py, kaggle/budget_second_retrain_colab.ipynb, a notebook not kept in this public repository): the 19 runs of initial
  condition 0, seed 0 at n = 10^4 and 10^5 (Rossler x at 10^4 only) were retrained from scratch on Colab (Kaggle's
  numpy 2.1.3; results/budget_retrain, second_machine_retrain.json) and in the cloud container (numpy 1.26.4;
  results/budget_retrain_cloud, second_machine_retrain_cloud.json).
