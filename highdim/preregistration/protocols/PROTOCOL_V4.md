# HD-CGS v4: frozen rule and confirmation protocol

**Status: FROZEN on 16 November 2026, before any reserved series below exists.** The commit that adds this file is
the freeze commit. From that commit on, the rule files listed under "Code" are not changed; `highdim/v4.py` refuses to
run a reserved unit unless this file is committed and carries the word FROZEN. Approved by the authors (16 November
2026: "send the full run server commands ... to freeze v4").

## The rule

v4 is v3 (`PROTOCOL_V3.md`, `confirm_v3.py`, unchanged) with candidates added behind v3's noise gate:

- **Gate.** A candidate is considered only where v3's validation MSE is above 1000 times the float32 rounding floor of
  the validation targets (mean of spacing(|y|)^2 / 12 over the validation targets). Where v3 sits at the floor, v4 is v3.
- **Choice.** With the gate open, the candidate with the lowest validation MSE replaces v3 only if that MSE is at
  least 5% below v3's.

Candidates, by data type:

| Data type | v3's rule | v4's candidates |
|---|---|---|
| Scalar series (maps, Mackey--Glass, one observed coordinate) | map rule (`confirm_v3.pool_v3`) | nested local method (`nested_local.py`): the local polynomial and the S-map on v3's selected delays and on the full window (full-window fits on a fixed random subsample of 2000 training rows), each with the validated grids of v2's baselines |
| Multi-site maps with every site observed (globally coupled networks) | map rule on the selected inputs (`gcm_test.hdcgs`) | reduction components (`reduction.py`, first version): mean field y_i = h(x_i) + (1/N) sum_j g(x_j), and projection y_i = H(a_i . x) |
| Real-valued stencil flows fitted through the integrator (Lorenz-96, coupled Chua chain) | v3's generator families (Lorenz-96: `confirm_v3.flow_l96`; Chua: the degree-3 polynomial of the stencil, `chua_dev.py` 'poly3') | splat vector field: the v3 family's features plus a 1-D splat field of the site's own value and hinges at kinks located by hinge search on the derivative residual (Lorenz-96: `v4.run_flow_l96`; Chua: `chua_dev.py` 'splat' and 'splat+kinks'), fitted through the integrator by the same fixed-point fit |

**Not changed (v4 = v3):** lattices (additive stencil components and the joint solve; the reduction components are not
offered there), Kuramoto--Sivashinsky (spectral integrator), the shell model (complex field), the noisy units (v3's
cleaning path) and the measured series.

## Development evidence (before the freeze; development units only, V4_PLAN.md)

- Networks (18 units: gcm_logistic, gcm_tent, rand_tent x seeds 0, 10, 11 x sites 0, 1): v4 better than v3 on 18 of
  18, by a median factor of 1.6e11 (minimum 4.6e7); mean field chosen on the logistic and tent networks, projection on
  the random network; 13 of 18 at or near the rounding floor, the others 5e-14 to 5e-11 (a few test points next to a
  kink carry most of that error).
- Chua chain (seeds 0, 1, 2; `chua_dev2.jsonl`): 'splat+kinks' chosen on validation; valid time 7.83, 7.96, 7.63
  Lyapunov times against 0.52-0.58 for v3's generator.
- Controls: Lozi and Henon d = 20, Lozi d = 100 (gate shut, v4 = v3); Lorenz-96 seed 0 (gate shut, VPT 13.44 both).
- Mackey--Glass IC 10: gate open, v3 kept (5.63e-12 both). One Lorenz-96 coordinate, seed 10: S-map on the full window
  chosen, 7.10e-3 -> 4.22e-3. Kinked delay map D = 4, starting point 0: gate open, v3 kept (3.84e-4 both); D = 3 and 5
  were still running at the freeze and are reported when they finish; they do not change the rule.
- Components left out with their screens in V4_PLAN.md: Schwarz solver (failed), reduction second version (worse),
  robust delay selection (not developed), per-splat ridge / opacity and selective coupling (no accuracy gain).

## Reserved units (generated only after this commit; V4_PLAN.md's reservations)

| Family | Units | Role |
|---|---|---|
| Globally coupled networks (gcm_logistic, gcm_tent, rand_tent) | seeds 30, 31, 32 x sites 0, 1: 18 | claims C1 |
| Coupled Chua chain | seeds 30, 31, 32: 3 | claim C2 |
| Generalised Lozi and Henon, d = 20 and 100 | ICs 40, 41: 8 | controls, claim C3 |
| Lorenz-96 (d = 40) | seeds 30, 31: 2 | controls, claim C3 |
| Mackey--Glass tau = 100 | IC 40: 1 | claim C4 |
| One coordinate of Lorenz-96 | seeds 30, 31: 2 | claim C4 |
| Kinked delay maps D = 3, 4, 5 | starting points 30, 31: 6 | claim C4 |

Baselines: on the networks, `gcm_test.py` unchanged (local polynomial, S-map, LOLIMOT and LOLIMOT-Q on v3's selected
inputs, LOLIMOT on all inputs, a validated global polynomial of all inputs, a ReLU network on all inputs), on the same
seeds; on the scalar series, the four baselines of the v3 confirmation on v3's selected delays (LP_sel, S-map_sel,
LOLIMOT, LOLIMOT-Q, `confirm_v2.baselines`); on the Chua chain, the exact solver (ceiling) and the polynomial with the
true breakpoints given (a reference, not a method). Scores as v3: one-step test MSE (maps, networks), and one-step MSE
and VPT (eps 0.5, Lyapunov time from the series) on 40 test trajectories (flows).

## Claims (decided now; every unit reported, whatever it shows)

- **C1 (networks).** (a) v4's test MSE at least 100 times below v3's on at least 15 of the 18 units; (b) v4 the most
  accurate of all methods, or within 5% of the most accurate, on at least 15 of the 18.
- **C2 (Chua).** v4's mean test VPT at least 5 times v3's on all 3 seeds.
- **C3 (controls).** v4's test MSE (VPT on Lorenz-96) within 5% of v3's on all 10 control units.
- **C4 (no harm).** v4's test MSE at most 1.05 times v3's on all 9 remaining units (Mackey--Glass, one coordinate,
  kinked delay maps); improvements are reported, not claimed.

A claim fails if its condition fails; failures are reported as such, with the units responsible.

## Code (frozen at this commit)

`highdim/v4.py`, `highdim/nested_local.py`, `highdim/reduction.py`, `highdim/chua_dev.py`, `highdim/chua.py`,
`highdim/confirm_v3.py` and what they import; runner: `highdim/server/run_all_remaining.py v4conf` (group `v4conf` of
`run_remaining.py`, 58 jobs, results in `highdim/results/server/m/`: `v4_confirm.jsonl`, `gcm_test.jsonl`).
Development results: `highdim/results/v4_dev.jsonl`.
