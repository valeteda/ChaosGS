# Code freeze for the paper's results (v3)

Frozen at commit `d20bb28` (d20bb28, "Window refinement ..."): stable least-squares solvers (linsolve.py),
self-extending hyperparameter searches, NG-RC under ChaosSplat's trend cost budget, window refinement for
ChaosSplat and the local methods. After this commit only bug fixes may change result-producing code, and a
fix requires rerunning every result it touches.

Result-producing code (a result counts as official only if these files are identical to the freeze, or the
difference provably does not affect it): gscn.py, polyprop_lite.py, linsolve.py, hard_baselines.py,
baselines_local.py, bench_common.py, the run_*.py scripts and ngrc_closed_loop.py.

Jobs started before the freeze (13 Oct, from commits fa7a316/53ab2ab) differ from it only in gscn.train()
(window refinement) and run_local_reservoir_baselines.py (--own-embedding refinement):
- local methods on ChaosSplat's embedding, NG-RC, ESN, Lorenz-63/96 (fit_state_map*, not train()): unaffected;
- own-embedding entries: re-checked under the rule (window_rule field), redone where it triggers;
- the window probe (validation only) is not used in any table.
Every later job logs its start commit to .queue/provenance; scripts/verify_results.py checks all of this.

Kaggle parts 1 and 2 (started 13 Oct 21:50 UTC) both cloned commit c275bf9, whose result-producing files are
identical to the freeze (the notebook asserts this before running). Both appended to one
results/kaggle_provenance.log, so their pushes overwrote each other's lines; later runs write one file per part.

## v3.2 (14 Oct, commit `02d77bc`): validation parity of the local baselines

A comparison with pyEDM, the reference S-map of Sugihara's group (probes/check_pyedm_smap.py), confirmed our
S-map (same model, same points: 8.201e-15 against pyEDM's 8.202e-15 on map 4) but showed that its selected
sharpness was far from the best on the validation series. The cause was a protocol difference, not the method:
run_local_reservoir_baselines.py selected the classical local methods on the first 20,000 of the 50,000
validation points (the own-window proxy on the first 5,000), while ChaosSplat's selection uses all of them.
The fix (02d77bc) differs from d20bb28 only in run_local_reservoir_baselines.py and run_benchmark_series.py:
- every classical local entry (local polynomial, S-map, RBF network; ChaosSplat's window and own window) is
  selected on the whole validation segment and marked `validation: "full"`; entries without the marker are
  set aside by the runner and ignored by the tables, the audit and the verification;
- the rows "on ChaosSplat's window" use the window of ChaosSplat's final (v3) refit (map 4: m = 2, earlier 1),
  stored per entry (`m`);
- run_benchmark_series.py's classical path (not used by any v3 result: the H\'enon job skips it) likewise.
NG-RC, the ESN, the global polynomial and ChaosSplat run identical code under both freezes, so their results
from jobs started at d20bb28 stand. FREEZE_COMMITS lists both freezes for the checks.

## v3.3 (14 Oct, commit `3067015`): output options only

run_santafe_competition.py and run_santafe_baselines_v2.py gained an `--out` option, so that ChaosSplat's
Santa Fe refit and the baselines at its window run in sequence into results_santafe_v3.json (Kaggle part 5)
while no other job writes that file. Defaults and computations are unchanged; the diff to 02d77bc is these two
argument parsers. Kaggle part 5 also reruns, with the frozen code, the parts of the paper whose results predated
the freeze: dysts (results_dysts_v3.json), the Lorenz-96 stencil model (results_lorenz96_stencil_v3.json) and
the solver ablation (results_ablation_solver.json). The component ablations wait for ChaosSplat's final windows.

## v3.4 (14 Oct, commit `29766df`): SVD fallback in the local methods

The local polynomial's own-window search on map 3 stopped on Kaggle with "SVD did not converge" (LAPACK's
gesdd, one of 50,000 validation neighbourhoods at m = 6). baselines_local._svd now decomposes a stack on
which gesdd fails matrix by matrix, the failing matrices with gesvd; a stack on which gesdd converges takes the
unchanged path, so every local result computed under 02d77bc/3067015 stands (they ran to completion, i.e.
never met the failure). Forced failures agree with gesdd to ~1e-15 relative. Map 3's own-window entries are
redone in Kaggle part 5 (results_local_v3_kaggle_own3.json).

## v3.5 (14 Oct, commit `be461ca`): held-out kinked systems

Adds heldout_data.py and run_heldout.py for the pre-registered test of HELDOUT_PROTOCOL.md (committed in the same
commit, before any method was run on those systems). No existing result-producing file changed.

## v3.6 (14 Oct, commit `24e04a4`): atomic data saves, resuming map runner

Data loaders save generated series to a temporary file renamed into place (Kaggle part 4's map 1 refit read
series1.npy while another job was writing it and stopped); run_benchmark.py with --out skips series already in its
file. No computation changes; the map 1 refit is redone in Kaggle part 7.

## v4.0 (22 Oct, commit `2a3a662`): budget study

For the budget study (BUDGET_PROTOCOL.md, committed with it): run_budget_study.py and budget_data.py are new, and
three files gain options whose defaults leave every computation unchanged:
- gscn.py: `SEED` (the k-means initialisation of the transition network and the split directions; at the default 0
  the code paths are the earlier ones) and `ROUND_HOOK` (called with each validated round; None by default). With
  the defaults, series 4 and Lozi trained at n = 10^4 give the same splats, coefficients and test predictions bit for
  bit as at 24e04a4;
- heldout_data.iterate and chaos_data_flows.generate: an optional initial value `x0`; without it they reproduce the
  stored series exactly (checked on Lozi, quadtent and Rossler).
Every earlier result stands. The budget-study notebook (kaggle/budget_study_kaggle.ipynb; not kept in this public repository) asserted this freeze, with
the data generators added to the checked files.

## v4.1 (22 Oct, commit `b034bfc`): resumable budget-study runs

Kaggle runs about 1.7 times slower than the cloud container the cost estimates came from, so a Rossler run at
n = 10^5 can outlast a 12-hour session, and a run stopped at the limit restarted from scratch. run_budget_study.py now
splits a run into stages (ChaosSplat; each local method's full library; each of its selections). With
BUDGET_CHECKPOINTS set (the notebook sets it from this version on), a run that has taken over 30 minutes saves each
stage as it ends, under results/budget/checkpoints (pushed with the results), and a re-run loads the saved stages
instead of recomputing them; the checkpoints are deleted when the run completes. Without the variable nothing is
saved or loaded. The computations are unchanged: one run (series 4, n = 10^4, initial condition 1) gave the same
results and the same saved models, bit for bit, under 2a3a662, under this commit, and under this commit stopped
after seven stages and resumed. The seven Kaggle sessions started under v4.0 pull this code at their next push and
run their later units with it, without checkpoints; their provenance lines name the commit the session started from.

## v4.2 (22 Oct, commit `ae58213`): resumable window search

Rossler x at n = 10^5 spent over 4.7 h on Kaggle in ChaosSplat's window search alone (m = 6 ... 13 and still
improving), so its ChaosSplat stage may not fit in one session even when the run is resumed. With BUDGET_CHECKPOINTS
set, gscn's own checkpoint of the window search (gscn._checkpoint, tag "msearch": each window's proxy validation MSE and
closed-loop R^2, as JSON) is now kept under results/budget/checkpoints/<run>/msearch, so a re-run scores only the
windows not yet scored; gscn's model checkpoints stay off (the fits' rounds must be recorded). The same run as for
v4.1, stopped after two windows had been scored and run again, gave results identical to 2a3a662's.
