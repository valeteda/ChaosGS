# HD-CGS v3: frozen rule and confirmation protocol

**Status: declared before any of its data exist.** This file, `confirm_v3.py` and the runner group `v3conf`
(`highdim/server/run_remaining.py`, started with `run_all_remaining.py v3conf`) are committed and pushed before any
confirmation series listed below is generated, so this commit precedes every result of the confirmation. Requested by
the authors on 2026-11-12.

## Why v3

v2's confirmation (frozen 2026-11-07, `confirm_v2.py`, commit `99561f4`; extension `EXTENSION_V2.md`) left three
losses, all reported in the HD-CGS paper: observation noise (2 of 8 units; LOLIMOT best), Lorenz-96 (VPT 11.7-11.8
against SINDy's 12.6-12.9) and the Sabra shell model (3.6-4.4 against 5.8-7.1). v3 changes exactly two things and
nothing else.

## The rule (`highdim/confirm_v3.py`)

1. **A wide pool behind a noise gate (maps, noise and measured data).** v2's splat initialiser always uses 128 k-means
   cells (at least one splat each), so no member can have fewer than about 128 splats; under observation noise that
   is too many. v3 keeps v2's pool unchanged and, only when v2's validation MSE exceeds 1000 times the float32
   rounding floor of the validation targets, fits a second pool: K0 = 16 and 32 initial splats on min(128, K0) cells,
   seeds 0-3, cap 30, v2's hinge step and crease occlusion, members within 10x of the pool's best validation MSE,
   pointwise median. The forecast is whichever median, v2's or the wide one, has the lower validation MSE.
2. **Generators fitted through the integrator (Lorenz-96, Sabra).** v2 fitted these vector fields to 8th-order time
   differences. v3 fits them so that the integrated step reproduces the next sample, by a fixed-point iteration: the
   field is linear in its coefficients, so with the stage states of the current model's own RK4 path held fixed, the
   one-sample increment is a linear least-squares problem; solve, recompute the paths, repeat (at most 80 iterations,
   stop at the first that lowers the validation one-step MSE by less than 1%; 20,000 training pairs). Start: the
   time-difference fit; kept: the iterate (start included) with the lowest validation one-step MSE. Lorenz-96: one
   shared polynomial of the site stencil, offsets -2..1 or -2..2, degree 2 or 3 (family chosen by the same MSE);
   Sabra: v2's per-shell degree-2 polynomial of the scale stencil, radius 2, 10 RK4 substeps per sample.
   Kuramoto-Sivashinsky: v2's generator, which was already fitted through its ETDRK4 integrator, unchanged.

Everything else is v2's: delay selection (v1's dilation on Mackey-Glass), the noise and measured-data rule (state
cleaning kept only if it lowers the validation MSE, forecast inputs cleaned causally), data, splits and scoring.

## Development evidence (development data only; `results/v3_dev.jsonl`, `results/v3_flow_dev.jsonl`)

- Noise, Lozi d = 5 and 20, ICs 10-11, sigma = 0.01 and 0.001 (8 units): wide pool chosen on all 8; test MSE
  1.008-1.027 times the floor (the exact map on noisy inputs) against LOLIMOT's 1.005-1.075 and v2's 1.07-1.28.
- Noise-free maps (Lozi d = 5 and 20, Henon d = 20, IC 10): Lozi d = 5 showed why the gate is needed (validation
  preferred the wide pool, whose test MSE was 7x higher, both at the rounding floor); with the gate, v2's pool on all
  three (v2's validation MSE 5-9x the rounding floor; noisy units 3e9-3e11x).
- Lorenz-96 seed 0: VPT 13.44 (exact solver 13.50; v2 12.02), one-step MSE at the exact solver's floor.
- Sabra seed 0: VPT 12.74 after 40 iterations, still improving (exact 13.47; v2's generator 5.02).

## Confirmation units (claims)

None of these series exists on any branch (checked 2026-11-12 on the development
branches): no result row with map IC 30 or 31, or with Lorenz-96 / KS / Sabra seed 5 or 6.

| Part | Units | Compared with |
|---|---|---|
| Observation noise: Lozi and Henon, d = 5 and 20, ICs 30-31, sigma = 0.01 and 0.001 | 16 | LP_sel, S-map_sel, LOLIMOT, LOLIMOT-Q (same noisy series and delays); v2 (ablation) |
| Noise-free maps: Lozi and Henon d = 10, 20, 100; Mackey-Glass tau = 100; IC 30 | 7 | the same four baselines; v2 (ablation) |
| Flows: Lorenz-96, Sabra, KS, seeds 5-6 | 6 | SINDy (`sindy_flows.py`, strong and weak form), the exact solver, local NG-RC; v2's generator (ablation) |

Henon under noise and the noise-free maps at d = 10 and 100 and Mackey-Glass were not used in v3's development.

**Measured data (secondary; the data were seen by v2's confirmation, not by v3's development):** the Santa Fe laser
and the multi-arm pendulum (double: test runs 3-4; triple: run 3), with v2's scripts and v3's pool.

## Scoring and reporting

As v2: one-step test MSE (maps, noise against the clean next values, measured data NMSE per test run), five-step
1 - R^2_cum where v2 reports it, VPT (eps = 0.5, Lyapunov times of the exact model) for the flows. **Win rule:** within
5% of the lowest error among HD-CGS v3 and the baselines (VPT: within 5% of the highest among v3, SINDy and NG-RC);
the exact solver is a reference, not a competitor. Every unit is reported, whatever it shows, including the v2
ablation; if v3 is worse than v2 on a unit, that is reported as a v3 loss.
