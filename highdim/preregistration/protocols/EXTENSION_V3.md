# Extension of the v3 confirmation (declared 14 November 2026, before any of its runs)

The v3 rule is unchanged (`highdim/confirm_v3.py`, frozen 12 November 2026, `PROTOCOL_V3.md`). This extension adds one
baseline and two tests that the paper's limits name as untested. Nothing here was run before this file was committed;
the commit that adds it is the declaration. Every run is reported, whatever its outcome.

## 1. The parallel reservoir computer on the flows (baseline)

- **What**: the parallel reservoir computer after Pathak et al. (2018), `highdim/parallel_esn.py` as on the coupled map
  lattice: one reservoir per site, driven by its radius-r stencil, weights shared by all sites, ridge readout of the
  next value. Runner: `highdim/ext3.py esn <system> <seed> <r>`.
- **Data**: the v3 confirmation's flow seeds 5 and 6 of Kuramoto--Sivashinsky (r = 2 and r = 4, the one with the
  lower validation error reported as the reservoir's result) and of Lorenz-96 (r = 2), the same training series and
  the same 40 test trajectories that v3, SINDy and local NG-RC were scored on.
- **Selection**: spectral radius {0.3, 0.6, 0.9} x input scale {0.1, 0.5, 1.0} x leak {0.3, 1.0}, ridge on
  parallel_esn's path {1e-10, ..., 1e-2}, chosen on the one-step validation MSE over the last 10% of the training
  series (100-step washout) with 300 nodes per site; the best setting is then refitted with 1000 nodes per site and
  both are reported. Training rows subsampled to 400 000 (parallel_esn), validation rows to 100 000.
- **Scores**: one-step test MSE (teacher forced after a 100-step warm-up) and the valid prediction time (VPT, eps 0.5,
  Lyapunov times) in closed loop from step 100 of each test trajectory (the reservoir needs the warm-up; v3, SINDy
  and NG-RC start at step 0 of the same trajectories).
- **Claim rule**: the reservoir joins the set of methods compared on the flows. A flow unit's winner is then any
  method whose VPT is within 5% of the highest among v3, SINDy, local NG-RC and the reservoir (its better node count
  on validation); the exact solver remains a reference. The v3 count (32 of 33) is reported both with the original set
  and with the reservoir added.

## 2. Globally coupled networks (test of a stated limit)

- **What**: `highdim/gcm_test.py <system> <site> <seed>`, unchanged except for the seed argument: N = 16 sites, every
  site observed; Kaneko's globally coupled logistic maps (e = 0.1), the same with tent maps, and a random dense network
  of tent maps (e = 0.3, Gaussian weights). Methods on the same data: v3's map rule on the 16 inputs (greedy input
  selection, the hinged pool with occlusion, filter, median and the noise gate), the local polynomial, the S-map,
  LOLIMOT and LOLIMOT-Q on the selected inputs, LOLIMOT, a validated global polynomial and a ReLU network on all 16
  inputs, and the exact map on the float32 inputs.
- **Data**: fresh network seeds 1 and 2 (the network weights and the initial condition), sites 0 and 1: 12 runs.
  Seed 0 was run on 13 November 2026 as an exploration and is reported as such, separately.
- **Expectation stated in the paper**: the curse of dimensionality returns for dense coupling without locality or
  sparsity. No claim of a win is made; the result is reported as a limit.

## 3. One coordinate of Lorenz-96 (test of a stated limit)

- **What**: `highdim/ext3.py l96x <seed>`: x_1 of Lorenz-96 (d = 40, F = 8; extended-precision RK4 at h = 0.01,
  sampled every 0.05 time units, float32 storage; transient 100 time units, then 10^4 training, 2500 validation and
  5x10^4 test values), observed alone through delays (window L = 45). The v3 map rule as on the maps
  (confirm_v3.pool_v3 after confirm_v2's delay selection); v2's map baselines on the selected delays (local polynomial,
  S-map, LOLIMOT, LOLIMOT-Q); the local polynomial and the S-map on the full window; persistence.
- **Data**: fresh seeds 1 and 2 (initial conditions drawn from seeds 1001 and 1002): 2 runs.
- **Scores**: as for the maps: one-step test MSE (from the 60th test value) and the unexplained variance after five
  closed-loop steps. There is no exact one-step map of a single coordinate to serve as a floor.
- **Expectation stated in the paper**: no sparse delay representation, so the curse of dimensionality is expected to
  return. No claim of a win is made; the result is reported as a limit.

## Running

On the authors' server, from the branch that holds this file:
`python highdim/server/run_all_remaining.py ext3 [workers]` (group `ext3` of `run_remaining.py`; results pushed to
`highdim/results/server/k/`).
