# Second extension of the v3 confirmation (declared 14 November 2026, before any of its runs)

The v3 rule is unchanged (`highdim/confirm_v3.py`, frozen 12 November 2026, `PROTOCOL_V3.md`). After the first
extension (`EXTENSION_V3.md`), a reviewer-style reading named two gaps in the flow comparison: (i) v3's generator differs
from SINDy both in its library (local stencil against global) and in its fit (through the integrator against time
derivatives), so the flow results cannot say which matters; (ii) the parallel reservoir was small and selected on
one-step error. This extension adds three baselines on the same flow units. Nothing here was run before this file was
committed; the commit that adds it is the declaration. Every run is reported, whatever its outcome. Runner:
`highdim/ext4.py`. The units are the v3 confirmation's flow seeds 5 and 6, with the same training series, the same 40
test trajectories and the same Lyapunov exponent (`lambda_per_step` of the v3 confirmation row) as v3, SINDy and
local NG-RC.

## 1. Sparse regression fitted through the integrator (SINDy-I)

- **What**: `ext4.py sindyi <system> <seed> <library>`. Sequentially thresholded least squares (STLSQ, as
  `sindy_flows.py`: columns scaled to unit RMS, ridge alpha, threshold, unbiased refit) solved inside v3's fixed-point
  integrator-consistent fit (`confirm_v3.picard`: RK4 stage states along the model's own path held fixed, the
  one-sample increment linear in the coefficients, at most 80 iterations, stopping at the first that lowers the
  validation one-step error by less than 1%, the best iterate kept, 20 000 training pairs). Each threshold and alpha
  starts from the derivative-fitted STLSQ model with the same threshold and alpha.
- **Libraries**:
  - `global` on Lorenz-96 and the shell model: SINDy's libraries (all monomials of degree <= 2 of the full state; 861
    and 561 terms), so that SINDy-I differs from SINDy only in the fit;
  - `local` on Lorenz-96 and the shell model: v3's own stencil libraries (Lorenz-96: offsets -2..1 or -2..2, degree 2
    or 3, one model shared by all sites; shell model: degree-2 polynomial of the radius-2 scale stencil, one model per
    shell), so that SINDy-I differs from v3 only in the sparsity;
  - Kuramoto--Sivashinsky (`pdefind`): SINDy's PDE-FIND library (15 terms, local by construction) fitted through one
    ETDRK4 step by Levenberg--Marquardt on 400 training snapshots (as v2/v3's generator), the thresholding repeated
    on the scaled coefficients until the support is stable (at most 10 refits).
- **Grid and selection**: thresholds {0, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 3e-2, 1e-1} x alpha {1e-10, 1e-6} (x v3's four
  Lorenz-96 families for `local`), chosen on the validation one-step error of the integrated model (as SINDy and v3).
- **Scores**: one-step test MSE and VPT (eps 0.5, Lyapunov times) from step 0 of the 40 test trajectories, as v3.

## 2. A larger reservoir selected on closed-loop forecasts

- **What**: `ext4.py resv <ks|l96> <seed>`: a parallel reservoir computer in the form of Pathak et al. (2018): the
  lattice split into g groups of q contiguous sites, each group's reservoir driven by its q sites and l neighbours on
  each side (KS: g = 32, q = 8, l = 6; Lorenz-96: g = 20, q = 2, l = 2), a sparse random reservoir of mean degree 3,
  each node driven by one input, no leak, readout of the group's next q values from [1, inputs, states with every
  other state squared] by ridge regression; reservoir and readout shared by the groups (the lattices are
  translation-invariant and periodic).
- **Selection on closed-loop forecasts**: spectral radius {0.1, 0.4, 0.6, 0.9, 1.2} x input scale {0.1, 0.5, 1.0} x
  ridge {1e-8, 1e-6, 1e-4, 1e-2, 1}, with 2000 nodes, readout trained on the first 90% of the training series
  (100-step washout, rows subsampled to 200 000), chosen by the mean valid time of 20 closed-loop validation forecasts
  started in the last 10% (each after a 100-step warm-up, at most 20 Lyapunov times). The best setting is then
  refitted with 6000 nodes (rows subsampled to 200 000) and both node counts are reported; the one with the higher
  validation valid time is the reservoir's result.
- **Scores**: one-step test MSE (teacher forced after a 100-step warm-up) and VPT in closed loop from step 100 of the
  40 test trajectories (the reservoir needs the warm-up), as in the first extension.

## 3. TimeGS on the flows

- **What**: `ext4.py timegs <ks|l96|sabra> <seed>`: TimeGS (Wang et al., KDD 2026; github.com/yixinwang1/TimeGS at
  b794d5b), the authors' model code unchanged, every state coordinate a channel (KS 256, Lorenz-96 40, shell model 32
  real coordinates), with the configuration of the first run.py call of the authors' ETTh1 script (look-back 96,
  forecast length 96, Adam at 1e-4, their MSE-MAE loss with weight 0.5, batch 32, learning-rate schedule type1, at most
  10 epochs with early stopping, patience 3, on the validation loss) and a second forecast length, 24, otherwise
  identical. The training loop is the authors' (Exp_Long_Term_Forecast.train) re-implemented on our arrays, with at most
  8000 training windows per epoch drawn afresh at random (a compute budget), validation windows from the last 10% of
  the training series.
- **Selection**: the forecast length with the higher mean valid time of 20 closed-loop validation forecasts (as the
  reservoir's).
- **Closed loop**: blocks of the forecast length fed back as input, from step 100 of each test trajectory (the last 96
  true states as the first look-back). One-step test MSE: the first forecast value, teacher forced, every 10th step
  from step 100.
- **Scores**: as the reservoir's.

## Claim rule

None of these is a test of v3. They are reported beside it. On each flow unit the table gains SINDy-I (both libraries
where defined), the closed-loop reservoir and TimeGS; the v3 count (32 of 33) is reported with the original set of
methods and with these added (a unit won when v3's VPT is within 5% of the highest).

## Code checks before the declaration (disclosed)

Before this file was committed, the runner was smoke-tested locally on seed 5 with tiny grids (`EXT4_QUICK=1`: two
thresholds, one alpha, three Picard iterations on 2000 rows; one reservoir setting with 200/300 nodes; TimeGS with 64
windows per epoch), only to check that each part runs. Those outputs were seen (integrator-fitted SINDy on Lorenz-96
and Kuramoto--Sivashinsky reached valid times close to v3's, on the shell model, after three iterations, about half of
v3's; the tiny reservoir lasted under one Lyapunov time) and are
not results: they are not reported, and nothing in the declared settings was changed after them.

## Amendment (14 November 2026, after a failed first attempt, before any result)

The first TimeGS job (Kuramoto--Sivashinsky, seed 5, on a Kaggle T4) ran out of GPU memory in its first training
step: TimeGS is channel-independent, so a batch of 32 windows of 256 channels is 8192 series through its image
encoder. The batch of 32 windows is now processed in micro-batches (at most 1024 series per pass) whose gradients are
accumulated, each weighted by its share of the batch: the same loss, gradient and optimiser step as the declared batch.
Forecasts without gradients are chunked the same way. Nothing else changes; no result existed.

## Withdrawal of part 3 (14 November 2026, before any TimeGS result existed)

TimeGS on the flows (part 3) is withdrawn. Its only link to HD-CGS is the name Gaussian splatting, the LD-CGS paper
already reports TimeGS on the maps, and nothing in the HD-CGS paper depends on it; its first job had failed (GPU memory,
see the amendment above) and no TimeGS job had completed or produced any number when this was decided. Parts 1 and 2
continue unchanged. The TimeGS code stays in `ext4.py` but is no longer in the job lists of the server runner or the
Kaggle notebooks.

## Running

On the authors' server, from the branch that holds this file:
`python highdim/server/run_all_remaining.py ext4 [workers]` (group `ext4` of `run_remaining.py`; results pushed to
`highdim/results/server/k/`). TimeGS needs PyTorch and a clone of TimeGS at b794d5b (`TIMEGS_DIR`).
