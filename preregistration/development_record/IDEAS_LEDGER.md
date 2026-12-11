# Idea ledger: every idea, its status and its evidence (before the v4 freeze)

Legend:
- ADOPTED: in the method being confirmed.
- REJECTED: tested, with the evidence.
- MIXED: some gain, not adopted.
- COVERED: what the idea aims at is already achieved by another component.
- OPEN: not tested, with an assessment.

Section numbers refer to `PILOTS.md`.

**Yardstick (new, section 34).** The *oracle* is the true map applied to the float32 observations. It is the error a
model would have if it knew the map exactly. On development data (16 kinked units, n = 10^4) v4 with the network referee
is within 1.5x of it on 15 of 16 units (the robust rule without the network referee: 11 of 16). Its median ratio to the oracle is 0.98: it is below the oracle where its 2- and
3-value windows partly undo the input rounding. The one exception, bcnf IC 1, comes from attractor-gap points. So an idea
can now only improve the result in three places:
- the few points near kinks and in gaps;
- robustness;
- cost.

On the bulk of the test points every unit is already at the floor. Each open idea below is judged against that.

## A. The representation (splats)

| # | Idea | Status | Evidence |
|---|---|---|---|
| A1 | Gaussian splats with densification and pruning (3DGS primitives) | ADOPTED (v1) | the paper |
| A2 | Transition-network placement of splats (visits, stretching) | ADOPTED (v1) | the paper |
| A3 | Kinked splats: hinges chosen on validation, one-sided rule | ADOPTED (v2) | KINKED_PROTOCOL, FINAL_PROTOCOL |
| A4 | Anisotropic splats (covariance-shaped kernels) | REJECTED | 5: no gain (bcnf 4x on validation, none on test) |
| A5 | Dynamics-shaped (Jacobian) splats | REJECTED | 11: no gain |
| A6 | Per-splat dimension from the local fractal dimension | COVERED / OPEN | 5: three forms exist (per-region window, active directions, linear splats). The rank-from-correlation-dimension variant is untested. Only relevant for windows of 3 or more (Rossler, series3); the kinked maps are at the floor. |
| A7 | Kaplan-Yorke level of detail (splat budget from D_KY) | REJECTED (inert) | 12: the cap never binds |
| A8 | Ridge re-selection after densification | REJECTED (no change) | 12 |
| A9 | Network coupling of splats (co-activation graph penalty) | MIXED | 1: helped curvedtent and series6 IC 0, hurt series6 IC 1; selection noise |
| A10 | Training globally and locally at once; hybrid global + local fit | REJECTED | 8, 14 |
| A11 | Neural kink patch | REJECTED (removed) | 15: kept on 3 of 36 units, effect 0.997-1.050 |
| A12 | Gap splats interpolating across holes (FSGS-style) | COVERED | 26: gap points are irreducible from the model's side; the network referee's smooth extrapolation handles them better than any splat rule (section 34, bcnf IC 1) |

## B. Views and windows (embedding)

| # | Idea | Status | Evidence |
|---|---|---|---|
| B1 | Window cap 8 | ADOPTED | 21: Rossler 5x faster, same choice |
| B2 | SVD-embedding candidates, 12-candidate grid | ADOPTED | 21 |
| B3 | Delay lag as a point of view | ADOPTED (inside multi-view) | 16, 18 |
| B4 | Multi-view averaging on the long-window path | ADOPTED | 18, 21: Rossler 2.18e-14 vs 2.25e-14 |
| B5 | Multi-view consistency weighting | REJECTED (no effect) | 17 |
| B6 | Triangulation: minimum-variance combination of views | MIXED / OPEN | 19: best combiner (-3.6%, -7.6% on Rossler), validation ranks it first; not adopted (about 1% over the mean). A candidate for a later version (flows only). |
| B7 | Invariance across views as a training objective (penalty; null space) | REJECTED (no gain beyond averaging) | 20 |
| B8 | Kaplan-Yorke window bound 2 D_KY + 1 | COVERED | the cap of 8 was set empirically and agrees with it (improvement list 4c) |

## C. Colour channels (forecast horizons)

| # | Idea | Status | Evidence |
|---|---|---|---|
| C1 | Colour channels = horizons h = 1, 2, 4, median per window model | ADOPTED (kinked maps only) | 6, 6b, 22 |
| C2 | Channel-disagreement guard | REJECTED | 22: falls back exactly where channels gain |
| C3 | Channels chosen by closed-loop validation | MIXED | 9 note: no loss, one gain only |
| C4 | Kink-consistent channels: deferral / shared kink geometry | MIXED / REJECTED | 27: deferral better on 3 of 4; shared geometry 340-47,000x worse |
| C5 | Channels on smooth maps | REJECTED | 28: a small bias at the floor (series3 IC 7 loss); v4 builds channels only on kinked maps |
| C6 | 3DGS-style self-supervision across horizons | COVERED | the channels are trained on multi-step targets (h = 2, 4) and refitted on the one-step target. Whole-trajectory self-supervision would target rollouts, which are not claimed. |

## D. Seeds, selection and robustness

| # | Idea | Status | Evidence |
|---|---|---|---|
| D1 | Seed median over 3 seeds | ADOPTED | 15: >20% better on 6 units, wins 11 -> 14 |
| D2 | 5 seeds | REJECTED | 7 |
| D3 | Tie-tolerant selection at every validation choice; median-default variant | REJECTED | 9: lost a win (series6 IC 1); the variant lost it too |
| D4 | Seed co-regularisation (CoR-GS) | REJECTED (little beyond the ensemble) | 13 |
| D5 | Six per-seed members (v3 x3, channels x3) combined point by point | ADOPTED (v4) | 32 |
| D6 | Medoid of six with a density tie-break (no rounding ties) | ADOPTED (v4, robust) | 33: the plain medoid of an even number is a rounding coin flip (bcnf IC 0: 2.05e-10 with 4 BLAS threads) |
| D7 | Floating-point environment benchmark (3 environments, judged on the worst) | ADOPTED (as a test) | 33 |
| D8 | Rotation invariance with the channels, for seed resistance | COVERED | the six-member consensus and the network referee give seed and environment resistance at the output; making each member rotation-invariant would not remove kink misplacement, the actual cause of seed spread (24, 32) |
| D9 | A deterministic single model (seed-free) | REJECTED by argument | 28: a single model inherits single-seed fragility; the consensus is what makes v4 robust |
| D10 | Parallel seeds (engineering) | OPEN | wall time /3 with identical predictions; not needed for the confirmation (sessions fit in 12 h) |

## E. Outliers: kinks and gaps

| # | Idea | Status | Evidence |
|---|---|---|---|
| E1 | Out-of-coverage fallback to S-map | REJECTED | 3: bcnf IC 0 2,400x worse |
| E2 | Analog-envelope clamp | REJECTED | 10 |
| E3 | Gap consensus (pseudo-points) | REJECTED | 12 |
| E4 | Time-directed delay paths for gap points | REJECTED | 26: the path still passes through the gap state; no information gain |
| E5 | Network kink locator: two-scale graph residual 4 r(h) - r(2h) (heat kernel to a Dirac delta) | ADOPTED | 25: 96-100% of flagged points within 0.01 of the true kink, model-free and seed-free |
| E6 | Gaussian spectrum of a kink (a disputed point as a spectrum of Gaussians) | COVERED / OPEN | 29: the peak-height exponent -1 is the delta signature. It detects and classifies kinks; the continuity refinement (E11) now locates them better (bentlogistic 0.30000024 vs 0.2999). Use as a kink-validity test: open, low value. |
| E7 | Network kink judge (side votes) | REJECTED (mixed) | 30 |
| E8 | Referee of the one-step model's own kink placement | REJECTED | 31: kink placement does not decide which member is right |
| E9 | Validation-arbitrated deferral | REJECTED | 31: too few kink points in validation |
| E10 | Offline combination rules: median of 6, cluster vote, weighted medians, coherence gates, referee else final | REJECTED | 32 |
| E11 | **Network referee: kNN graph cut at the data kinks, heat-kernel edge weights, kink offsets refined by continuity, smooth local model away from kinks** (edge weights and spectral structure under-used) | ADOPTED (v4) | 34: precision about 2e-8 (the coarse pooled referee: 1e-6 to 1e-3); 15/16 development units within 1.5x of the oracle (v4 robust: 11/16), 27/27 wins over the environments available so far |
| E12 | Referee's own prediction where no member is inside its prediction interval (gap points; first version: beyond 1000 sigma) | ADOPTED (v4) | 34: bcnf IC 1 2.15e-9 -> 4.8e-14 (best baseline 1.16e-8); 3 of 799,472 development predictions; thresholds 30-1000 sigma all give 16/16, the most conservative was taken |
| E13 | Transition-network branch detection; branch-aware treatment of flagged queries | COVERED by E5, E11 | improvement list 4, 4b |

## F. Network and spectral ideas

| # | Idea | Status | Assessment |
|---|---|---|---|
| F1 | Recurrence-network coherence for the embedding dimension | ADOPTED (v1, `choose_dim`) | the paper |
| F2 | Co-activation network of splats (coupling) | MIXED | A9 |
| F3 | Heat kernel at two scales as a kink detector | ADOPTED | E5 |
| F4 | Edge weights as local regression weights; graph cut at kinks | ADOPTED (v4) | E11: this is where the network was under-used; v4 is now within 1.5x of the oracle on 15 of 16 development units |
| F5 | Graph Laplacian eigenvectors (diffusion maps) as intrinsic coordinates | OPEN, low value here | on the kinked maps the bulk is at the oracle floor, and coordinates cannot lower the rounding floor. Relevant only where the attractor is curved in a long window (Rossler); a later version. |
| F6 | Spectrum of the directed transition network (Perron-Frobenius / Koopman operator) | OPEN, for rollouts | gives invariant measure, almost-invariant sets and multi-step structure. One-step forecasts are at the floor, so value is for rollouts and uncertainty, which are not claimed. |
| F7 | Network-based uncertainty: flag queries in gaps or at splits as "risky forecasts" | OPEN, reporting value | the referee's spread test already computes this flag; it could be reported per forecast at no extra fitting cost |

## G. Efficiency

| # | Idea | Status | Evidence |
|---|---|---|---|
| G1 | Window cap, 12-candidate grid, no neural patch | ADOPTED | 15, 21 |
| G2 | Reuse of the channel model's window fits and hinges for the v3 members | ADOPTED | 32: bit-identical, fit time -40 to -44% |
| G3 | One-seed variant reported next to three seeds | ADOPTED (reporting) | 23 |
| G4 | Referee only at points where members split | ADOPTED | asked where the members spread beyond z x the referee's best precision |
| G5 | Data-driven settings for the referee: per-query prediction intervals, z = sqrt(2 ln n), straddle-based kink region, guard from the refined offset's uncertainty, neighbourhood sizes by leave-one-out | ADOPTED | 35: with the exact sandwich variance (SVD of the weighted design), every unit at or below 1.04x the oracle in its worst environment except bcnf IC 1 (gap points, 116x); fixed thresholds: up to 1.77x on lozi, 178x on bcnf IC 1 |

## Open items before the freeze

1. Done: E11 and E12 are in `v4_model.py` and `network_referee.py`, identical to the pilot on the 16 units, and checked
   at n = 10^5 (4/4 wins, all below the oracle). The network model alone is scored as an ablation row in the runner.
2. Running: the environment benchmark's last units (the rule judged on its worst environment), and the runner smoke
   test with the final code.

Everything else is either done, rejected with evidence, covered, or aimed at targets that are already at the floor
(F5, F6) or not claimed (rollouts).
