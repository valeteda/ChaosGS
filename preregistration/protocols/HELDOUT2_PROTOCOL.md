# Second held-out test: scalar kinked maps with curved pieces (pre-registered)

Written and committed **before any forecasting method was run on these systems**. The code that produces the results
(`heldout_data.py`, `run_heldout.py` and every file freeze v3.6 covers) is fixed by the commit that adds this file;
after it, changes are allowed only to fix bugs, each recorded below as an amendment with every affected cell rerun.
All cells are reported whatever their outcome.

## Why

The first held-out test (HELDOUT_PROTOCOL.md) gave a mixed result: ChaosSplat's closed-loop advantage with little
data (H1) held on the scalar skew tent but not on the Lozi and border-collision maps, observed through one
coordinate, where the S-map was better. An exploratory diagnosis after that test (probes/kink_diagnostic.py) located
the losses at the kink lines: in a two-dimensional delay space a kink is a line, which a field of smooth splats
resolves only with many small splats, while in a scalar map it is a point; and both two-dimensional maps were
piecewise linear, so a local linear fit is exact on either side of the kink. Together with Valle and Bruno's kinked
series 4--6 (scalar, curved pieces), on which ChaosSplat had the lowest closed-loop error at every training size,
this predicts that ChaosSplat's advantage with little data holds on **scalar kinked maps, in particular with curved
pieces**. This test checks that prediction on three maps that played no part in the development or the diagnosis.

## Systems (`heldout_data.py`, second set)

All three are scalar, continuous with a derivative that jumps at one point, chaotic and bounded, with curved pieces.
Each family's parameters are the first of three candidates listed in advance (`CANDIDATES2`) that passes the check
of `params2`: orbit inside the unit interval ([-1, 1] for quadtent), Lyapunov exponent above 0.05 per step and over
10^5 distinct float32 values in 2 x 10^5 steps (no collapse onto a periodic orbit or fixed point). The check uses the
true maps only. A power-of-tent family, x' = T(x)^p, was considered first and dropped because every orbit collapses
onto the fixed point 0, where its slope is 0.

| Name | Map | Kink | Parameters (first passing candidate) | Lyapunov exponent |
|---|---|---|---|---|
| quadtent | x' = 1 - a\|x\| - b x^2 on [-1, 1] | at the maximum, x = 0 | a = 1.0, b = 0.9 | 0.606 |
| curvedtent | x' = (T + b T^2) / (1 + b), T(x) = x/s (x < s), (1 - x)/(1 - s) | at the maximum, x = s | s = 0.6, b = 0.5 | 0.526 |
| bentlogistic | x' = 4 B (1 - B), B piecewise linear through (0, 0), (c, bc), (1, 1) | inside the rising branch, x = c | c = 0.3, bc = 0.4 | 0.688 |

Generation as for the first set: iterated in extended precision from x0 = 0.123456789 after a 1,000-step transient,
10^6 points stored in float32, split 90/5/5. The exact map applied to the float32 test inputs has a one-step MSE of
1.1e-15, 8.9e-16 and 1.2e-15 (a check of the reference, computed before any method was run).

## Protocol (`run_heldout.py`, unchanged)

Exactly as in the first test: for n = 10^3, 10^4, 10^5 and 9 x 10^5, training on the first n points of the training
segment, validation on the next max(250, n/4) points of the validation segment, scoring on the same 3,000 test
windows (one-step MSE of the first step of every window; cumulative R^2 over 20 closed-loop steps with float32
feedback). Methods: ChaosSplat (the paper's configuration), the exact map, the global polynomial on ChaosSplat's
window, NG-RC, the ESN (up to n = 10^5), the local polynomial and the S-map on ChaosSplat's window and on a window of
their own, and the RBF network on ChaosSplat's window, all selected on the validation segment as in the paper.

## Hypotheses and how they are judged

"Fitted methods" excludes the exact map. 1-R^2 is the variance left unexplained over 20 closed-loop steps.

- **H1' (closed loop with little data; the prediction this test exists for).** At n = 10^3 and 10^4, ChaosSplat has
  the lowest 1-R^2 of all fitted methods in at least 4 of the 6 system x size cells.
- **H2' (precision with all the data).** At n = 9 x 10^5, ChaosSplat's one-step MSE is within a factor of 3 of the
  best fitted method's and within a factor of 3 of the exact map's (or below it), on every system.
- **H3' (global models).** At n = 9 x 10^5, the best global model (global polynomial, NG-RC) has a one-step MSE at
  least 10^3 times ChaosSplat's on every system.

Not a hypothesis, reported as found: one-step errors at n <= 10^5, the n = 10^5 cells, and every other comparison.
If H1' fails, the paper says so and makes no claim of an advantage with little data on any class of kinked map. The
results of this test are reported next to those of the first, never instead of them.

## Commands

    python heldout_data.py                          # data and Lyapunov exponents (both sets)
    python run_heldout.py --system quadtent         # results/results_heldout_v3_quadtent.json
    python run_heldout.py --system curvedtent       # results/results_heldout_v3_curvedtent.json
    python run_heldout.py --system bentlogistic     # results/results_heldout_v3_bentlogistic.json

(Kaggle: launcher cell with `PART = 11`.)

## Amendments

None yet.
