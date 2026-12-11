# HD-CGS v4: development plan and seed reservations (written 14 November 2026, before any v4 screen result)

v3 stays the rule of the HD-CGS paper. v4 is developed here and confirmed separately (planned as the core of a
follow-up paper). This file fixes, before any of the screens below has finished, which data each stage may use and
what a component must show on development data to enter v4. `PROTOCOL_V4.md` will freeze the rule itself, as
`PROTOCOL_V3.md` did, before any of the confirmation data below is generated.

## Components under development (development data only)

| Component | Addresses | Development code |
|---|---|---|
| Reduction components: mean field y_i = h(x_i) + mean_j g(x_j); projection y_i = H(a_i . x) | updates that need a reduction over all sites (globally coupled networks) | `reduction.py` |
| Nested local method: the local polynomial / S-map (selected delays and full window) as a candidate of the rule | series with no sparse, local or reduction structure (one Lorenz-96 coordinate, the laser) | `nested_local.py` |
| Splat vector field: hinged splat components of the vector field, fitted through the integrator | flows with kinked vector fields (coupled Chua chain) | `chua_dev.py` (screen) |
| Schwarz splat solver: block sweeps between the local and the global coefficient solve, sweeps chosen on validation | heavily overlapping splats in high dimension, where the global solve is ill-posed | `schwarz_dev.py` (screen) |
| Robust delay selection (added 15 November 2026, after EXTENSION_V5.md's result) | weak delays (small coefficients) that v3's greedy local-linear selection misses | to write |

## Inclusion criteria (decided on development data; fixed now)

A component enters v4 only as a candidate chosen on validation data, behind a gate that leaves v3 unchanged wherever
v3's validation error is within 1000 times the float32 rounding floor of the validation targets (v3's noise gate), and
only if on development data:

- **Reduction components**: on at least two of the three development networks the component's validation MSE is
  within 100 times the rounding floor while v3's is above 1000 times it, and on the development units of the old
  families (Lozi d = 20 IC 10, flows seed 0) it is never chosen.
- **Nested local method**: chosen by the rule (validation MSE at least 5% below the v3 median's) on no development unit
  where v3 is within 1000 times the floor; its effect on the remaining development units is reported.
- **Splat vector field**: on the Chua development seeds, its mean validation valid time exceeds the polynomial
  generator's by at least 20%; on the polynomial flows' development seed 0 (KS, Lorenz-96, shell model) it is not
  chosen over the polynomial generator, or loses less than 5% when chosen.
- **Schwarz solver**: on at least one development unit its validation MSE is at least 10% below the better of the
  global and local solves, and on no development unit is the chosen solver worse on validation than v3's choice.

- **Robust delay selection** (added after EXTENSION_V5.md): on the kinked delay maps' development starting point 0
  (D = 3, 4, 5), the selected delays contain all true ones on at least two of the three maps, and on v3's development
  units (Lozi and Henon d = 20 IC 10, Mackey--Glass IC 10) the selection is v3's or lowers the pool's validation MSE.
  Starting points 1-3 (EXTENSION_V5.md's test) and 30-31 (reserved) are never used to develop it.

Components that fail are recorded with their screen results in this file and left out.

## Data reservations

| Family | Development (may be used freely) | Reserved for the v4 confirmation (not to be generated before PROTOCOL_V4.md) |
|---|---|---|
| Globally coupled networks (`gcm_test.py`) | network seeds 0, 10, 11 | seeds 30, 31, 32 (sites 0, 1) |
| Coupled Chua chain (`chua.py`) | seeds 0, 1, 2 | seeds 30, 31, 32 |
| One coordinate of Lorenz-96 (`ext3.l96_scalar`) | seed 10 | seeds 30, 31 |
| Generalised Lozi / Henon maps | ICs 10-19 (v3's development) | ICs 40, 41 at d = 20 and 100 |
| Mackey--Glass tau = 100 | ICs 10-19 | IC 40 |
| Noisy Lozi d = 20 | ICs 10, 11 | IC 40 (sigma = 1e-2, 1e-3) |
| Flows: KS, Lorenz-96, shell model | seed 0 | seeds 30, 31 |
| Kinked coupled map lattice d = 32 | seed 0 | seed 30 |
| Kinked delay maps D = 3, 4, 5 (`gen_kinkd.py`) | starting point 0 | starting points 30, 31 |

The confirmation will compare v4 with v3 and with the baselines of the v3 confirmation and its extensions on every
reserved unit, and report every unit. Measured data: no unused measured series is available; v4 will be applied to the
laser and the pendulums as secondary results, as v3 was, and labelled as such.

## Screen record (development data; appended as results arrive)

- **Reduction components, first version** (`results/server/k/reduction_dev.jsonl`, 18 units: networks gcm_logistic,
  gcm_tent, rand_tent x seeds 0, 10, 11 x sites 0, 1). Validation MSE within 100 times the rounding floor on all three
  networks (mean field: 1-23x on the logistic and tent networks; projection: 1-40x on the random network) while v3 is
  about 10^11 times above it: criterion (a) met on 3 of 3 networks (2 required). Test MSE up to 5e-11 on a few units:
  one test point next to a kink carried almost all of it. Second version with kinks represented exactly (located from
  the fitted 1-D field, refined by least squares, hinge columns): `reduction_dev2.jsonl`, pending. Criterion (b) (never
  chosen on the old families' development units) is checked when the component is wired into the rule behind v3's gate.
- **Schwarz splat solver** (`schwarz_dev.jsonl`). Lozi (window 2): local 2.7e-14, global 3.4e-8 test MSE; validation
  chose 0 sweeps for both Schwarz variants (every positive number of sweeps was worse on validation). Lorenz-96 d = 10:
  local 4.3e-12, global 7.0e-12; again 0 sweeps chosen. On neither unit was it at least 10% better than the better of the
  global and local solves on validation: **fails; left out of v4.**
- **Nested local method** (`nested_dev.jsonl`). Lozi d = 20 IC 10, Lozi d = 100 IC 11, Henon d = 20 IC 10: gate shut (v3
  within 1000x the floor), v3 unchanged, as required. One coordinate of Lorenz-96 (seed 10) and Mackey--Glass (IC 10):
  the full-window fits (windows of 45 and 106 values, 10^4 points) ran for over 15 hours and were lost when the server
  crashed; a cost cap was then added (the full-window candidates fitted on a fixed random subsample of 2000 training
  rows) and these two units rerun.
- **Splat vector field, first version** (`chua_dev.jsonl`, Chua seeds 0-2): valid time 7.2-7.6 Lyapunov times for the
  splat component against 0.52-0.58 for the polynomial generator (one-step 1e-12 against 3e-5), the exact solver
  11.3-12.0 and the polynomial with the true breakpoints given 11.2-12.0. The 20% criterion is met by a wide margin
  (measured on test valid time and validation one-step error; the screen did not record validation valid time). Its
  kink locator (peaks of the fitted field's second difference) missed the kinks at +-1. Second version: greedy hinge
  search on the derivative residual with backward elimination (a hinge stays if removing it at least doubles the
  held-out residual; factor set on seeds 0-1, where true kinks gave 13-180x and spurious ones 1.4-1.7x) finds
  -0.997/0.999, -0.997/1.000 and -1.000/0.998 on seeds 0, 1, 2; its screen: `chua_dev2.jsonl`, pending. The second
  half of the criterion (not chosen over the polynomial generator on the smooth flows' seed 0) is still to be run.
- **Reduction components, second version** (`reduction_dev2.jsonl`, kinks represented exactly). Logistic network:
  identical to the first version (no kink found). Tent network seed 0: validation 4.0e-14 against 5.9e-15, test 6.7e-15
  and 5.7e-13 against 6.3e-16 and 5.2e-14; random network seed 0: validation 2.0e-14 and 4.2e-14 against 4.9e-16 and
  4.7e-16. Worse than the first version on every kinked unit (complete screen, all 12 kinked units of seeds 0, 10, 11: validation
  error 5 to 1000 times the first version's): **rejected; the first version stays.** The first
  version's few test points next to a kink remain an open development question (the Chua screen's hinge search with
  backward elimination is the candidate fix).
- **Chua screen, second version** (`chua_dev2.jsonl`, kinks by hinge search). Kinks found at -0.997/0.999,
  -0.999/0.997, -1.000/0.997 (seeds 0, 1, 2). Valid time: splat + kinks 7.83, 7.96, 7.63; splat alone 7.64, 7.33,
  7.18; kinks only (no splats) 3.09, 3.60, 3.56; polynomial generator 0.52-0.58; polynomial with the true kinks
  11.17-12.02; exact solver 11.33-11.97. The located kinks' positions (off by 0.0005-0.003) limit it; refining them
  through the integrator is the next development step.
- **EXTENSION_V5.md (not a v4 screen; a declared test of v3)**: delay selection missed a true delay on all 9 units
  (11 at D = 3 and 4; 9 and 15 or 22 at D = 5). C1: 7 of 9 units won. C2: median advantage 1.43 (D = 3), 1.03 (D = 4),
  0.89 (D = 5), decreasing: fails. Hence the robust delay selection candidate above.
- **Local-expert splats** (15 November; `splat_local.py`, `splat_local_hd_dev.py`, `results/splat_local_hd_dev.jsonl`;
  the LD-CGS screen and the reasoning are in `audit_second_opinion/splat_local/README.md` on the LD branch). v3's map
  rule on generalised Lozi and Henon, d = 20 and 50, ICs 10-11 (8 units): per-splat ridge 0 better / 4 worse
  (geometric mean 2.92, worst 31x, Lozi d = 50 IC 11), with opacity 0 better / 4 worse (1.44, worst 3.4x); every
  loss near the rounding floor (unchanged v3 1-2e-15, worst variant ~3e-14); Henon unchanged. Fits 19-24% faster
  (one eigensolve per splat, collapsed ridge grids). Kinked lattice d = 32 seed 0: identical after 8 sweeps
  (3.600e-11 validation, 3.884e-11 test), since the joint solve re-solves every coefficient and the splat placement
  did not change. Not adopted for accuracy; the faster solver is a candidate only as an engineering change.
- **Selective coupling of correlated high-error splats** (15 November; `coupled_refine.py`, `coupled_refine_hd_dev.py`,
  `results/coupled_refine_hd_dev.jsonl`; the LD-CGS screen in `audit_second_opinion/splat_local/README.md`): after
  every plain and hinged field fit inside v3's map rule, splats above 10x the median error, linked by blend-weight
  overlap, solved jointly in groups, kept if validation improves. Lozi and Henon, d = 20 and 50, ICs 10-11: test MSE
  identical on all 8 units (6 of 144 field refinements passed validation, none changed the final model). No effect at
  the floor; not adopted. On the kinked lattice the rule already couples every coefficient (the joint solve), which is
  what takes validation from 1.8e-9 (backfitting) to 3.6e-11: additive components must be fitted together.
