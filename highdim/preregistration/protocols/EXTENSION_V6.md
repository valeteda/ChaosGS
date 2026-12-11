# Fourth extension of the v3 confirmation (declared 14 November 2026, before any of its runs)

The v3 rule is unchanged (`highdim/confirm_v3.py`, `PROTOCOL_V3.md`). A reviewer-style reading asked whether HD-CGS's
results hold against the current high-dimensional forecasters, not only against local methods, reservoirs and sparse
regression. This extension adds two, on HD-CGS's confirmation units, run on GPUs. Nothing here was run before this file
was committed (the runner was smoke-tested on Lorenz-96 seed 5 with a three-epoch budget, only to check that it runs;
that output is not a result). Every run is reported, whatever its outcome. Runner: `highdim/ext6.py`.

## 1. A Fourier neural operator (FNO)

- **What**: `ext6.py fno <unit> <seed>`: a 1-D periodic Fourier neural operator (Li et al., ICLR 2021): pointwise
  lifting to `width` channels, four Fourier layers (`modes` lowest modes, plus a pointwise linear path, GELU), a
  two-layer pointwise projection; it maps the state to the next state's increment (in units of the increments'
  spread). Translation-equivariant by construction, like HD-CGS's stencil models.
- **Units**: Kuramoto--Sivashinsky and Lorenz-96 seeds 5 and 6 (the v3 confirmation's flow units), and the kinked
  coupled map lattice at d = 32 and d = 64, seed 1 (the lattice confirmation's units), with the same training series,
  test trajectories and Lyapunov exponents.
- **Training and selection**: Adam (learning rate 1e-3, cosine schedule), batches of 64, at most 200 epochs with early
  stopping (patience 20) on the one-step validation MSE (last 10% of the training series), float32 on the GPU. Grid:
  width {32, 64} x modes (KS {16, 32, 64}; Lorenz-96 and d = 32 {8, 16}; d = 64 {16, 32}) x loss {one step, five
  unrolled steps}; the configuration with the highest mean valid time of 20 closed-loop validation forecasts (at most
  20 Lyapunov times) is the FNO's result.
- **Scores**: one-step test MSE and VPT (eps 0.5) from step 0 of the 40 test trajectories, as v3.

## 2. Panda, zero-shot

- **What**: `ext6.py panda <unit>`: Panda (Lai, Bao & Gilpin, ICLR 2026; github.com/abao1999/panda at c229e7c, weights
  GilpinLab/panda-72M), the pretrained forecaster for chaotic dynamics, zero-shot as its authors use it (the pipeline's
  median over samples, sliding context), every state coordinate a channel.
- **Units**: the flows (KS, Lorenz-96 and the shell model, seeds 5 and 6), the lattices (d = 32, 64, seed 1), and v3's
  noise-free map units (generalised Lozi and Henon at d = 10, 20, 100 and Mackey--Glass tau = 100, IC 30; one channel).
- **Scores**: one-step test MSE from contexts of the model's context length (about 50 positions per test trajectory
  on flows and lattices, every fifth target on the maps); on flows and lattices, the VPT of closed-loop forecasts from
  the first context (steps 0 to L-1 of each test trajectory; at most 60 Lyapunov times). Panda needs a context of L
  states, so its VPT starts at step L, while v3's starts at step 0.

## Claim rule

None of these is a test of v3; they are reported beside it, and v3's counts are reported with and without them (a
flow or lattice unit won when v3's VPT is within 5% of the highest; a map unit when its one-step MSE is within 5% of
the lowest).

## Running

Kaggle GPU notebooks (`highdim/kaggle/ext6_kaggle_A.ipynb`, `_B.ipynb`; not kept in this public repository), results pushed to
`highdim/results/server/kaggle*/ext6.jsonl`.
