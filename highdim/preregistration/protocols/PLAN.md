# HD-CGS: high-dimensional chaos Gaussian splatting

Exploratory branch, separate from the LD-CGS confirmation work. Nothing here changes a frozen method or a pre-registered result.

## Where things stand (the earlier pilot, `audit_second_opinion/highdim/`)

Kinked coupled map lattice (ring of d logistic-tent maps, series 6's map, eps = 0.3), one-step test MSE:

| d | float32 floor (exact map) | compact ChaosSplat, stencil r = 1 | local polynomial, stencil | global polynomial, stencil |
|---|---|---|---|---|
| 32 | 2.7e-15 | 3.0e-5 | **2.0e-6** | 1e-3 |
| 64 | 2.7e-15 | 2.3e-5 | **2.5e-6** | 1e-3 |

Splats beat global polynomials by 3-4 orders of magnitude but lose to the local polynomial by ~10x, and every method
is ~9 orders of magnitude above the floor. Full-mode ChaosSplat observing one site is far worse (unobserved sites).

## Why splats struggle, and the principle that fixes it

Local models need data ~ eps^-D in the input dimension D. A radius-1 stencil is 3-D, the full state 32-64-D. But
the lattice's map is a **sum of 1-D kinked functions** of the stencil entries:
x_i(t+1) = (1 - eps) f(x_i) + eps/2 (f(x_{i-1}) + f(x_{i+1})). Locally coupled physical systems are typically
low-order in their interactions: additive single-site terms plus pairwise couplings.

**ANOVA ChaosSplat**: y = sum_k g_k(x_k) + sum_{k<l} g_kl(x_k, x_l) + ..., each g a ChaosSplat field (1-D, 2-D),
shared across sites (translation invariance), with the interaction order chosen on validation (adaptive, as the
rest of ChaosSplat). The dimension each splat sees stays 1-2 whatever the lattice size; the kink machinery works in
1-D, where ChaosSplat is strongest (series 6 alone reaches 1e-15).

## Experiments

1. **Additive (main effects) on the kinked CML, d = 32, 64** -- `highdim/additive_cml.py` (backfitting of three 1-D
   fields). Target: close the 9-order gap to the floor; compare with the pilot's numbers.
2. **Pairwise interactions** where main effects leave structure (validation decides), on a lattice with a genuinely
   non-additive coupling (e.g. product coupling), to show the order selection works rather than assuming additivity.
3. **High-dimensional Hénon maps**: generalized Hénon (hyperchaotic, x_{t+1} = a - x_{t-d+2}^2 - b x_{t-d+1}) observed
   through one variable: the map depends on 2 of d delays -> sparse delay selection + additive splats; and coupled
   Hénon lattices.
4. **Plasma-physics models**: the Chirikov standard map and coupled standard maps (Hamiltonian, the canonical
   plasma/accelerator map; area-preserving, no attractor -- tests the method off dissipative attractors), the
   tokamap (magnetic field lines in a tokamak), and Hasegawa-Mima / Hasegawa-Wakatani drift-wave turbulence on a
   grid (quadratic Poisson-bracket nonlinearity -> pairwise interaction splats on a stencil), Kuramoto-Sivashinsky
   as the standard high-dimensional benchmark (with Pathak et al.'s parallel reservoirs as the strong baseline).
5. **Shadowing-based state cleaning** (Farmer & Sidorowich 1991): use the fitted model's Jacobian (stable/unstable
   directions) to adjust a float32-rounded input window toward an exactly consistent trajectory before forecasting;
   targets the multi-step horizon, which rounding of the initial state limits.

Baselines everywhere: local polynomial and S-map on the same stencil, global polynomial, parallel reservoir computing
(for KS), and the exact map on float32 inputs (the floor).

## Development results (Lozi IC 0 and the d=32 lattice; development data only)

Rule frozen for confirmation ("HD-CGS v0"):
1. Greedy lag selection (local linear validation scoring).
2. Pool of hinged splat fields on the selected lags: min points per splat P in {20, 30, 40} x 4 seeds.
3. Keep fits whose validation MSE is within 10x of the pool's best; predict with the pointwise median of the kept fits.
4. Lattice: additive components, 8 backfitting sweeps, then the joint least-squares solve.

| system | HD-CGS | best fair baseline (LP/S-map on selected inputs) |
|---|---|---|
| Lozi d=5, n=1e4 (seed median) | 3.5e-10 | 1.8e-6 |
| Lozi d=10, n=1e4 (validation-filtered median) | 1.4e-15 | 1.1e-6 |
| Lozi d=20, n=1e4 (validation-filtered median) | 4.8e-15 | 2.1e-6 |
| Lozi d=20, n=1e5 (single hinged) | 1.1e-15 | 6.2e-8 |
| CML d=32 (additive + joint solve) | 3.9e-11 | 2.0e-6 |

Findings:
- Single fits are bimodal (exact or ~1e-6), and exact validation can hide a test failure in a rare region.
  Different fits fail in different places, so a validation-filtered median removes the failures.
- The unfiltered median fails at d=20 (fewer than half the fits are exact), so the filter step is needed.
- P = 50 always fails, and P = 20 to 40 is the useful range at d = 10 and 20.

Next: confirm the frozen rule on untouched ICs 1 and 2 (Lozi d = 5, 10, 20, and Hénon d = 5, 10, 20); then plasma models.
