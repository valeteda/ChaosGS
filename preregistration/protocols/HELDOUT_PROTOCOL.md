# Held-out kinked systems: pre-registered protocol

Written and committed **before any forecasting method was run on these systems**. The code that produces the results
(`heldout_data.py`, `run_heldout.py` and every file the freeze covers) is fixed by the commit that adds this file;
after it, changes are allowed only to fix bugs, each recorded below as an amendment with every affected cell rerun.
All cells are reported whatever their outcome.

## Why

On the six maps of Valle and Bruno, the paper's three kinked series (continuous maps whose derivative jumps at a
fold) were the benchmark on which ChaosSplat was developed and its configuration chosen. Two of its claims rest on
them: (i) with all the data it reaches the precision of the exact map, as do the tuned local methods, while every
global model is orders of magnitude worse; (ii) with less data its closed-loop forecasts are the most accurate of all
methods. This test checks both on kinked maps that played no part in the development.

## Systems (`heldout_data.py`)

All three are continuous with a derivative that jumps on a line, chaotic and bounded (Lyapunov exponents computed
from the true maps before any method was run: 0.610, 0.471 and 0.403 per step).

| Name | Map | Observed | Parameters |
|---|---|---|---|
| skew tent | x' = x/a (x < a), (1 - x)/(1 - a) (x >= a) | x | a = 0.7 (the implementation checks used a = 0.4) |
| Lozi | x' = 1 - A\|x\| + y, y' = B x | x only | A = 1.7, B = 0.5 |
| border-collision normal form | x' = t x + y + mu, y' = -d x; (t, d) = (tL, dL) for x <= 0, (tR, dR) for x > 0 | x only | tL = 1.4, dL = 0.2, tR = -1.6, dR = 0.3, mu = 1 (first of three pre-listed robust-chaos candidates with a bounded, chaotic orbit) |

Generation as for the Valle and Bruno series: iterated in extended precision from a fixed initial condition after a
1,000-step transient, 10^6 points stored in float32, split 90/5/5 (training, validation, test).

All three are piecewise *linear*, so a local linear fit is exact away from the kink: this favours the local methods
more than the piecewise-curved Valle and Bruno series do.

## Protocol (`run_heldout.py`)

For n = 10^3, 10^4, 10^5 and 9 x 10^5: training on the first n points of the training segment, validation on the
next max(250, n/4) points of the validation segment, scoring on the same 3,000 test windows (one-step MSE of the
first step of every window; cumulative R^2 over 20 closed-loop steps with float32 feedback), exactly the learning-curve
protocol of the paper. Methods: ChaosSplat (the paper's configuration), the exact map, the global polynomial on
ChaosSplat's window, NG-RC, the ESN (up to n = 10^5 for cost), the local polynomial and the S-map on ChaosSplat's
window and on a window of their own, and the RBF network on ChaosSplat's window, all selected on the validation
segment as in the paper (freeze v3.4 code).

## Hypotheses and how they are judged

"Fitted methods" excludes the exact map. 1-R^2 is the variance left unexplained over 20 closed-loop steps.

- **H1 (closed loop with little data).** At n = 10^3 and 10^4, ChaosSplat has the lowest 1-R^2 of all fitted
  methods in at least 4 of the 6 system x size cells.
- **H2 (precision with all the data).** At n = 9 x 10^5, ChaosSplat's one-step MSE is within a factor of 3 of the best
  fitted method on every system, and within a factor of 3 of the exact map's (or below it).
- **H3 (global models).** At n = 9 x 10^5, the best global model (global polynomial, NG-RC) has a one-step MSE at
  least 10^3 times ChaosSplat's on every system.

Not a hypothesis, reported as found: one-step errors at n <= 10^5, and every other comparison. If H1 or H2 fails,
the paper says so and the claims built on the Valle and Bruno kinked series are weakened accordingly.

## Commands

    python heldout_data.py                       # data and Lyapunov exponents
    python run_heldout.py --system skewtent      # results/results_heldout_v3_skewtent.json
    python run_heldout.py --system lozi          # results/results_heldout_v3_lozi.json
    python run_heldout.py --system bcnf          # results/results_heldout_v3_bcnf.json

(Kaggle: launcher cell with `PART = 6`.)

## Amendments

- **A1 (14 Oct, freeze v3.6).** `heldout_data.load` writes the generated series atomically (temporary file renamed
  into place), as every data loader now does after two jobs on one Kaggle machine read a series another was still
  writing (map 1). The generated values are unchanged; no held-out cell is affected (each system's series is written
  by its own job only).

- **A2 (15 Oct).** `heldout_data.py` gains the maps of a second, separately pre-registered test
  (HELDOUT2_PROTOCOL.md: scalar kinked maps with curved pieces). The code paths of this test's three maps are
  unchanged; their regenerated series are identical to the stored ones. No cell of this test is affected.
