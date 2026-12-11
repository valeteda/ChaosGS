# Improvement pilots (development ICs only; none is part of the method)

## 1. Network coupling of splats (`pilot_graph_penalty.py`)

The splats form a co-activation network: two splats are linked where they blend the same point. The fit adds
lambda * sum_x sum_{i<j} a_i a_j (P_i(x) - P_j(x))^2, the disagreement between linked splats on shared points. It stays
closed-form, and lambda is chosen on validation.

The pilot refits the coefficients of the paper's ChaosSplat (v1) at n = 10^4, IC 0 (bcnf and series6 also IC 1).
**Caveat:** the refit with lambda = 0 reproduces the original only on bcnf and quadtent.
- On global-solver units, the tiny stabilising ridge (1e-12 of the diagonal) changes these badly conditioned systems.
- On lozi, rank-deficient local blocks (5-9 points for 6 coefficients) are solved differently from the original
  eigenvalue cutoff.

So each penalty is compared with the pilot's own lambda = 0 refit.

| Unit | Best lambda > 0 vs own lambda = 0: validation / test | Verdict |
|---|---|---|
| curvedtent IC 0 | 8x better / 300x better (6.5e-12; v2 reaches 7.8e-16 here) | helps |
| series6 IC 0 | 25x better / 3x better | helps |
| series6 IC 1 | 1.4% better / **2.2x worse** | hurts |
| bcnf IC 0, IC 1; quadtent IC 0 | worse on validation, so lambda = 0 is kept | neutral |
| lozi IC 0 | (refit lambda = 0 vs original: validation 1.5% better, **test 166x worse**) | warning |
| series3 IC 0 | the local ridge switched every splat off (trend only); nothing to couple | n/a |

Verdict: **promising on some units but not consistent.** It does not reach the thin-data losses (bcnf). On kinked maps,
v2's hinges already do far more than this penalty does for v1. To matter, it would need integrating into v2 and a
full development re-test, then a fresh confirmation. Not for this submission.

**The more important lesson:** both damaging switches (series6 IC 1, lozi) were chosen on validation gains of
1.4-1.5%. Every switch with a validation gain above about 20% helped on test. This is the same failure that makes v2
machine-dependent: choices made on validation differences below the noise. A rule "switch from the simpler or default
candidate only if validation improves by more than a margin" would have kept every gain and avoided both losses here.
That is 8 units with a threshold chosen afterwards, so it is illustrative, not proof. It is the paper's own suggestion
in its Conclusion, and the most valuable next improvement (see the list below).

## 2. Stray points: where v2's error and its losses come from (the authors' point that outliers need special care)

**Final runs (36 units, per-point errors saved by `run_final.py`; analysis for reporting only):**
- On almost every unit, the worst 10 of about 50,000 test points carry most of the MSE, often over 90% and up to
  100%, for v2 and the baselines alike.
- v2 beats the best baseline on 32 units by MSE, on 34 once each method's 10 worst points are left out, and on 35 by
  median error (best baseline chosen by MSE).
- **All four v2 losses are stray-point losses** (bcnf n=10^4 IC 5, series6 n=10^4 IC 6, curvedtent n=10^5 IC 6,
  quadtent n=10^5 IC 6). Their 10 worst points carry 76-100% of v2's error, and v2's median error is lower in all four.
- Against the baseline with the best median, v2 loses the median only on series5 n=10^4 (by 3-6%), while winning
  there on MSE by about 1,000x.

**Are stray points detectable at prediction time? (development units, model-free, training data only)**
- **Not by distance to the training data.** The worst-10 test points are spread across all distance percentiles, and
  the 0.1% of test points farthest from the training windows hold about 0% of the MSE (bcnf, series5, series3,
  n=10^4 IC 0).
- **Yes, by branch misfit**: the RMS misfit of one local quadratic over a query's 60 nearest training windows, high
  where the map kinks or branches. **All 10 worst points lie in the top 2%** (bcnf: 98.4-99.8th percentile; series5:
  97.9-99.3th, against 3,000 random test points).

So the points that decide the protocol's MSE comparison are the kink and branch queries. A model can flag them from
training data alone, without leakage. That makes "special care for outliers" a concrete design target (list item 4b).

For the paper: report median and 99.9% quantile beside MSE (the protocol already records them), with this
decomposition. The pre-registered win rule stays on MSE; this is added analysis, not a new rule.

## 3. Out-of-coverage fallback: rejected (`pilot_stray_rule.py`)

Rule tested: a query whose nearest training window is farther than the 99.9th percentile of the training windows' own
leave-one-out nearest distances (a training-only threshold) is predicted by the S-map (R4), or by the median of v2,
S-map and local polynomial (R5). Branch-region rules (R1-R3: the local polynomial, a median or a mean on
branch-flagged queries) were tested alongside. All rules were fixed in advance; nothing was tuned on test.

| Development unit | v2 | R4 S-map on far | R5 median on far | R1-R3 on branch-flagged | Best baseline |
|---|---|---|---|---|---|
| bcnf n=10^4 IC 1 (v2's development loss) | 4.16e-8 | **1.14e-8** (8/10 worst flagged) | **1.14e-8** | 4.17-4.20e-8 | 1.16e-8 |
| bcnf n=10^4 IC 0 | 1.24e-13 | **3.0e-10 (2,400x worse)** | 3.0e-10 | 2.1-8.4e-10 | 5.9e-10 |

- The fallback flips the one development loss but destroys a large win. On the 0.06% of points it flags on IC 0, v2
  extrapolates well and the local methods badly. **Rejected**, by the authors' keep-the-wins rule.
- Branch-region rules make things worse wherever tested: v2 is already the best method near kinks.
- This is the same reason the earlier extrapolation guard was rejected. On rare out-of-coverage points, neither
  validation nor a fixed rule can tell which method extrapolates better.
- The six remaining development units were stopped once the counterexample appeared.

What stays useful: v2's losses are stray-point losses (section 2), which belongs in the paper as analysis. Branch
misfit and coverage distance are cheap, training-only diagnostics a user can compute to know when a forecast is risky.

## 4. Where the stray points lie (analyse them mathematically)

Far test points (nearest training window beyond the 99.9th percentile of training leave-one-out distances), split by
whether they lie outside the training data's bounding box or in an interior gap. Mean squared error by method:

| Unit | Outside the box | Interior gaps |
|---|---|---|
| bcnf n=10^4 IC 0 | 3 points: v2 9.6e-16, S-map 9.4e-12, LP 2.3e-15 | 27 points: v2 9.6e-15 (best on 22), S-map 5.5e-7, LP 9.6e-7 |
| bcnf n=10^4 IC 1 (v2's loss) | 35 points: v2 5.0e-16 (best on 24), S-map 2.0e-9, LP 2.9e-9 | 184 points: **v2 1.1e-5** (best on 143), S-map 3.1e-6, LP 23 |
| series5 n=10^4 IC 0 | none | 132 points: v2 3.8e-15, S-map 9.0e-14, LP 2.5e-15 |

- **Beyond the edge of the data, v2 extrapolates best** (5e-16 to 1e-15). Edges are not the problem.
- **The losses come from a few interior gaps**: regions 10-100 typical spacings wide inside the attractor with no
  training data. On bcnf IC 1, v2 is best on most gap points, but a handful get errors around 1e-3 and dominate.
- Interpretation: in a border-collision map, a kink line can cross such a gap. The data on either side cannot place
  the kink inside it, so every method guesses. v2's hinged quadratics sometimes guess far wrong; S-map's linear guess
  is smoother.
- A neural patch cannot help here, because no points exist in the gap to train or validate it. Deferring to another
  method failed (section 3).

**Result: the gap guard is rejected.** On bcnf IC 1, the unit it was built for, it makes v2 12x worse
(4.16e-8 -> 5.05e-7). Inside a gap each splat extrapolates from its own side, so the median of their predictions
picks one side's guess, while the blend at least averages the two. The two remaining runs were stopped. The
interior-gap losses look intrinsically ambiguous: the kink's position inside an unobserved gap is not identifiable from
the data. Three rules (fallback to S-map, median with local methods, forced guard) have now failed there.

Candidate that was tested, inside ChaosSplat's own logic (`gap_guard.py`). The outlier guard replaces the blended
prediction by the median of the individual splats' predictions where they disagree. It is chosen on validation, which
holds almost no gap queries. Forcing it on for queries more than 3 splat widths from any supported splat centre
(fixed in advance; training-only) targets exactly the gap queries and leaves everything else unchanged. Testing on
bcnf IC 0 and IC 1 and series5 IC 0 first.

## 5. Anisotropic splats (`pilot_anisotropic.py`; 3DGS's core primitive)

Each splat's blending kernel is shaped by the covariance of the training points it covers (volume-preserving, mixed
with the identity by alpha, which is chosen on validation; alpha = 1 reproduces the original exactly). On v1 at
n = 10^4; it applies only for windows of 2 or more.

| Unit | alpha = 1 (original) test | chosen alpha | test | Verdict |
|---|---|---|---|---|
| bcnf IC 0 | 2.23e-8 | 0.5 (validation 4x better) | 2.27e-8 | no gain |
| bcnf IC 1 | 1.23e-6 | 1 | 1.23e-6 | neutral |
| lozi IC 0 | 5.30e-6 | 1 (anisotropy worse on validation) | 5.30e-6 | neutral |
| lozi IC 1 | 2.31e-7 | 1 | 2.31e-7 | neutral |
| series3 IC 0 | trend-only model | - | - | n/a |

Not adopted. On bcnf IC 0 a 4x validation gain, well beyond any 20% margin, did not carry over to test, because that
unit's test error is dominated by gap points.

**Per-splat dimension (the authors' idea: each splat adapts to the local fractal geometry).** It already exists in three
forms: per-region delay window (in v2), active directions per splat (`set_local_dims`, probed on Rossler: no gain),
and linear splats where data are thin (`lin_support`, in v2). Untested: each splat's active rank set from its local
pointwise (correlation) dimension, estimated from training points. That is a geometric rule with no validation choice,
so it is immune to the selection noise behind today's failures. The expected effect is modest, and only where the
attractor is thin inside a window of 3 or more (Rossler, series3). It is the next pilot after the tie-tolerance and
seed decisions, or future work.

## 6. Colour channels as forecast horizons (`pilot_channels.py`)

The splat field at v1's window is refitted with h output channels, x(t+1) ... x(t+h), sharing one geometry.
Densification and selection run on all channels together; channel 1 is the one-step forecaster. h is chosen on
channel-1 validation with the 0.8 margin (stay at h = 1 unless clearly better). "geom" variants keep the multi-channel
geometry and refit channel 1 alone. h = 1 reproduces v1 exactly on every unit.

| Unit (v1 base, n = 10^4) | v1 test | validation choice | test after the choice |
|---|---|---|---|
| series4 IC 0 | 2.32e-8 | h = 2 | **3.52e-12 (6,600x better)** |
| series4 IC 1 | 5.21e-8 | h = 2 | **3.12e-13 (170,000x better)** |
| curvedtent IC 0 | 2.78e-9 | h = 2 | **1.70e-12 (1,600x)** |
| quadtent IC 1 | 3.38e-10 | h = 2 | **1.18e-12 (290x)** |
| quadtent IC 0 | 9.44e-12 | h = 4, geometry only | **7.68e-14 (120x)** |
| lozi IC 0, IC 1 | 5.30e-6, 2.31e-7 | h = 2 | 2.82e-6, 2.22e-7 (1.9x, 1.04x) |
| bcnf IC 0, IC 1; curvedtent IC 1; series3 IC 0; series6 IC 0; bentlogistic IC 0, IC 1 | | h = 1 | unchanged |
| series5 IC 0, IC 1 | 2.91e-11, 5.34e-10 | h = 2 (geometry only / full) | **4.60e-10, 4.57e-9 (16x, 9x worse)** |
| series6 IC 1 | 1.75e-11 | h = 2 | **1.30e-6 (74,000x worse)** |

Tally over 17 units: 7 gains (several of 100-170,000x), 3 losses (up to 74,000x), 7 unchanged.

Verdict: **large gains and large losses**. Validation chose more channels exactly where test then failed. That is
the validation-noise problem again, so as it stands the idea breaks the keep-the-wins rule and is not adopted for this
submission. The gains are too large to dismiss. The next question is the selection signal: the second channel
encodes multi-step consistency, so choosing h on closed-loop (multi-step) validation, or with the tie-tolerant rule,
is the natural follow-up. It must also be tested inside v3, not only v1.

### 6b. Channels with "train broadly, select on the target" and a splat budget

Diagnosis of the series6 IC 1 loss: the h = 2 fit densified to 999 splats (v1: 305). Validation was 1,400x better,
test 16,000x worse: the extra, data-starved splats explode at a few gap points absent from validation. Two fixes,
fixed in advance:
1. Internal selection (round, solver, guard) on channel 1 only (`gscn._val_scores` wrapped); densification still
   follows the error summed over channels.
2. The multi-channel fit's splat budget capped at the h = 1 model's count: the same hands, better placed.

On series6 IC 1 the fixes remove the loss (validation now correctly keeps h = 1). Over 17 units, choosing on
channel-1 validation with the 0.8 margin:
- **2 gains**: series4 IC 1 45,000x, lozi IC 0 14x.
- **2 losses**: series5 IC 0 5.2x, IC 1 3.5x.
- Everything else unchanged.

"Always h = 2" would help 8 units (2-1,200x) and hurt 7 (6-1,800x): there is no universal setting. Adding the
closed-loop check keeps h = 1 everywhere (no gains, no losses). Validation cannot yet separate the units where
channels help. Next: selection-free combinations, the mean of the h = 1 and capped h = 2 models and the median of
h = 1, 2, 4.

**Selection-free combinations (17 units, v1 base):**

| Combination | Gains | Losses |
|---|---|---|
| mean of h = 1 and capped h = 2 | 8 | 8 |
| **median of h = 1, 2, 4** (capped, channel-1 selection) | **10**: series4 IC 1 95,000x, quadtent IC 1 14,000x, series4 IC 0 1,600x, curvedtent IC 0 40x, lozi IC 0 26x, bcnf 5-13x, series6 IC 0 7x, series5 2-4x | **5**: bentlogistic 3-20x, curvedtent IC 1 6x, quadtent IC 0 6x, series6 IC 1 3x |

Against the baselines, the median gains 3 wins v1 lacked (quadtent IC 1, lozi IC 0, series5 IC 0) and loses 2 that v1
had (bentlogistic IC 0, IC 1): it still breaks the keep-the-wins rule. These are improvements to v1. v2 is far
ahead on most of these units (series4 IC 1: 4.7e-15 vs the median's 5.5e-13), except quadtent IC 1, where the median
(2.4e-14) beats v2 (1.6e-13).

**Verdict for this paper:** not adopted. **For a follow-up**, this is the strongest lead: the horizon median inside v3,
with the budget cap and channel-1 selection, judged against v2 itself.

## 7. Larger seed median (5 seeds): rejected

5 seeds instead of 3 (`--seeds=5`): neutral on series5 IC 0 (2.61e-12 vs 2.95e-12) and series6 IC 0 (identical).
**bcnf IC 0 went from a large win to a loss** (about 2 x 10^6 times worse). It breaks the keep-the-wins rule.

## 8. Training splats globally and locally at once (`pilot_local_global.py`)

Hybrid coefficient fit, minimise E_global + lambda E_local (closed-form; lambda = 0 global, lambda = inf local), on the
geometry of v1's final model. lambda is chosen on validation with the 0.8 margin against the original model.

| Unit (v1 base, n = 10^4) | Original test | Chosen | Test |
|---|---|---|---|
| series4 IC 1 | 5.21e-8 | lambda = 1e-3 | **1.73e-12 (30,000x better)** |
| curvedtent IC 0 | 2.78e-9 | lambda = 1e-2 | **8.26e-12 (340x)** |
| series6 IC 0 | 1.04e-9 | lambda = 1 | **4.76e-11 (22x)** |
| series5 IC 0 / IC 1; bcnf IC 0; series6 IC 1 | | various | 1.01-2.1x better |
| 8 other units | | original | unchanged |
| **lozi IC 0** | 5.30e-6 | lambda = 1 (validation 2.4x better) | **9.36e-4 (177x worse)** |

The new combination is the global run's geometry with local or hybrid coefficients; ChaosSplat's automatic solver
choice compares two complete pipelines and never considers it. **Not adoptable as it stands**: lozi IC 0 loses 177x
despite a validation gain beyond the margin. The likely cause is identifiable: rank-deficient splat blocks (5-9 points
for 6 coefficients) solved by the pilot's sparse solve instead of ChaosSplat's eigenvalue cutoff, so a few splats get wild
coefficients that only stray test points reach. Follow-up: a solve that keeps the cutoff, then a test inside v3. With
channels (section 6), this is the most promising lead for a follow-up paper.

## 9. Tie-tolerant selection: fails the keep-the-wins rule (development, partial)

`tie_tolerant.py` (0.8 margin at every validation choice; among near-ties the simplest), with cap + wide grid, on
development units with both OpenBLAS kernels. 5 units complete at the time of the decision:
- series5 IC 0: machine spread 45x -> 7% (1.65 -> 0.03 decades), and 48x lower MSE than the reference here.
- bcnf IC 1: unchanged (gap-point loss).
- **series6 IC 1: a win lost.** 1.44e-11 vs the reference's 2.98e-14; the best baseline is 3.39e-12. Seed 0's
  combination switched from median to gated, the option ranked "simpler", and fewer hinges were kept. The median
  was the right choice here.

Not adopted for the submission. Follow-up: a variant with the median as the default (more robust, not simpler), and
the remaining units.

**Channels with closed-loop selection** (section 6 rerun): choosing h only when closed-loop validation also improves
by more than 20% avoids all three losses on the 17 units, but keeps only one gain (quadtent IC 1, 290x). It is the
first channel rule that loses nothing there; it is tested on v1 only.

## 10. How other methods handle stray points, and an analog-envelope clamp (rejected)

Other families do not fix stray points. Analog / nearest-neighbour forecasts stay inside the range of observed
successors. S-map extrapolates linearly, so it degrades gracefully. Local polynomials can blow up. Gaussian processes
revert to the prior mean and report large uncertainty. Reservoirs and neural networks have no special mechanism.
Papers often evaluate with valid prediction time or median and quantile errors.

Test of the analog idea (saved v2 predictions, no refit; fixed in advance). For gap queries, clamp v2's prediction to
the range of the successors of the 10 nearest training windows, widened by 50%:

| Unit | v2 | clamped | best baseline |
|---|---|---|---|
| bcnf IC 0 | 1.24e-13 | 1.39e-9 (11,000x worse; win lost) | 5.86e-10 |
| bcnf IC 1 | 4.16e-8 | 1.39e-7 (3x worse) | 1.16e-8 |
| series5 IC 0 | 2.95e-12 | 5.46e-11 (18x worse; win lost) | 1.85e-11 |

Rejected. In a gap the true next value often lies outside the range of the nearest states' successors, because the
map stretches distances, so v2's out-of-envelope predictions are usually right. Boundedness is the wrong cure for
chaos. What transfers from other families is reporting uncertainty: the training-only branch-misfit and
coverage-distance flags (section 2) can be offered as a "risky forecast" diagnostic.

## 11. Dynamics-shaped splats (`pilot_dynshape.py`): no gain

Kernels narrowed along the stretching directions of the delay map's Jacobian (numerical gradient of the fitted map
at each splat centre; volume-preserving; alpha chosen on validation with the 0.8 margin; alpha = 1 reproduces the
original exactly). v1 base, windows of 2.

| Unit | Original test | Choice | Test |
|---|---|---|---|
| bcnf IC 0 | 2.23e-8 | alpha = 0.25 (validation 33% better) | 2.34e-8 (5% worse) |
| bcnf IC 1 | 1.23e-6 | original | unchanged (alpha = 0.25 would test 1.4x better but validates worse) |
| lozi IC 0, IC 1 | | original | unchanged |

Not adopted. Neither point-cloud shapes (section 5) nor dynamics shapes help on the 2-D kinked maps.

## 12. Kaplan-Yorke level of detail, ridge re-selection, gap consensus

- **Kaplan-Yorke splat budget: inert.** The cap Kmax = 6000 never binds: at most 2,512 splats in any run, 175-507
  for v1 at n = 10^4. Densification stops on validation first. A dimension-based budget could only lower the cap
  below what validation chooses. Useful as a justification in the paper, not as a lever.
- **Ridge re-selection after densification: no change** on 8 local-solver units. All picked ridge 0 at round 0, and
  no other ridge improves validation by 20% on the final splats.
- **Gap consensus** (`pilot_gap_consensus.py`; FSGS-style: overlapping splats must agree at pseudo-points in the data
  gaps). series4 IC 1: 5.21e-8 -> 1.54e-12 (34,000x); curvedtent IC 0: 2.78e-9 -> 6.09e-12 (460x); bcnf IC 0,
  series5 IC 0, series6 IC 1: 1.01-2.2x better; quadtent IC 1 and bcnf IC 1 unchanged. **lozi IC 0 (local solver):
  222x worse.**

**Common finding across sections 1, 8 and 12.** On global-solver models, every added regulariser helps on the same
units (series4, curvedtent, series6): the network penalty, the hybrid local term, gap consensus, and even the tiny
stabilising ridge of the refits, which alone improved series5 and series6 2-7x. ChaosSplat's global solve is
under-regularised at n = 10^4: overlapping splats leave directions the data do not pin down. The losses are
always the local-solver lozi model, where the sparse refit mishandles rank-deficient blocks. One fix covers these ideas:
a regularised global solve with its strength chosen on validation, global-solver models only. That is the hybrid now
under test inside v3 (`hybrid.py`); gap consensus and seed co-regularisation are alternative regularisers for the
same weakness.

## 13. Seed co-regularisation (`pilot_coreg.py`; CoR-GS analogue): little beyond the ensemble

Two seed fields fitted jointly, with their disagreement at gap pseudo-points penalised; the prediction is their mean.

| Unit | v1 (seed 0) | plain 2-seed mean | co-regularised (lambda on validation) |
|---|---|---|---|
| series6 IC 0 | 1.04e-9 | 6.60e-11 | = plain |
| series4 IC 1 | 5.21e-8 | 1.33e-8 | = plain |
| curvedtent IC 0 | 2.78e-9 | 1.30e-9 | = plain |
| series6 IC 1 | 1.75e-11 | 4.24e-11 | **1.06e-11** (lambda = 1e-3) |
| series5 IC 0 | 2.91e-11 | 2.01e-10 | = plain |
| bcnf IC 0 | 2.23e-8 | 3.15e-8 | = plain |
| quadtent IC 1 | 3.38e-10 | 2.43e-11 | **1.61e-11** (lambda = 0.1) |
| lozi IC 0 | 5.30e-6 | 2.22e-4 | = plain |

The penalty is chosen on 2 of 8 units and helps there. The plain ensemble is mixed against v1 (4 better, 4 worse).
v2 already uses a 3-seed median, so this is largely covered. Not adopted.

## 14. Hybrid global+local fit inside v3 (`hybrid.py`): rejected

**Final verdict:** curvedtent IC 0 lost its win, from 8.21e-16 (reference on this machine) to 6.50e-10, 790,000x
worse; the best baseline is 1.98e-11. series4 IC 0 was 33x worse (still a win). series5 IC 0, series6 IC 1 and series4
IC 1 were 2-9x better. On v1 the hybrid helped curvedtent; inside v3 with hinges, validation chose it where it
destroys accuracy. The run queue was stopped.

**Median-default tie rule (`--tt-median`): rejected.** It also loses series6 IC 1 (Haswell kernel), and the machine
spread is unchanged (median 0.43 decades, as the reference).

First results, kept for the record:

First results (default kernel; reference = v2 on this machine):

| Unit | Reference | v3 + hybrid | Best baseline |
|---|---|---|---|
| series5 IC 0 | 2.95e-12 | **3.39e-13 (8.7x better)** | 1.85e-11 |
| series6 IC 1 | 2.98e-14 | **5.36e-15 (5.6x better)** | 3.39e-12 |
| series6 IC 0 | 1.54e-11 | 1.54e-11 (not chosen; identical) | 1.38e-10 |
| curvedtent IC 0; series4 IC 0, IC 1 | (reference on this machine pending) | 6.50e-10; 8.17e-14; 2.40e-15 | |

## 15. Efficiency: which components earn their cost (efficiency reduces clutter)

From the ablation stages that v2's final protocol records from the same fits (ICs 5-6; these no longer confirm a
changed method, so using them to simplify is legitimate if disclosed):

| Component | Evidence (15 final units with all stages) | Verdict |
|---|---|---|
| 3-seed median vs seed 0 alone | >20% better on 6 units, >25% worse on 2; unit wins 11 -> 14 | keep |
| Neural kink patch | trained on 15 of 36 units (12 networks each), kept on only 3 (all lozi); effect 0.997-1.050 (lozi n=10^4 IC 6: 5% worse) | **remove** |

**Dropping the neural patch** (`chaossplat_v2.PATCH_MAX_SHARE = -1`, read by v3 at call time):
- Predictions are identical on 33 of 36 final units and within 5% on 3 lozi units, whose margins are 10^3-10^5x.
  No win changes.
- On the kinked maps the method then equals the **"seed median" ablation stage already recorded** by FINAL_PROTOCOL.md
  on ICs 5-6, so the carry-over of the kinked maps' final results still holds.
- It removes all network training: the method becomes fully closed-form and gradient-free, as the paper describes
  ChaosSplat. PyTorch is still imported by `probes/probe_nn_patch.py` but never used.

## 16. Point of view: the delay lag (`pilot_lag.py`; does the camera view matter?)

ChaosSplat's quadratic local models are view-independent under linear maps, but its round kernels, k-means placement
and Euclidean neighbourhoods are not: stretching or skewing the point cloud changes the fit. The SVD candidates are
already a change of view (the cloud's principal axes), and that view is what wins on Rossler. The classic untested
view is the delay lag tau: ChaosSplat uses consecutive values, which for a finely sampled flow puts the attractor
near the diagonal of delay space.

One splat field (`gscn.fit_splat_field`, the paper's configuration), fixed window m, lag tau:

| Rossler, n = 10^4 | tau = 1 | tau = 2 | tau = 4 | tau = 8 | fit time |
|---|---|---|---|---|---|
| IC 0, m = 5 | 1.62e-13 | 6.12e-14 | 3.90e-14 | **2.96e-14** | ~45 s |
| IC 1, m = 5 | 1.55e-13 | 6.05e-14 | 3.95e-14 | **2.94e-14** | ~45 s |
| IC 0, m = 4 | 3.19e-13 | 8.86e-14 | 4.74e-14 | **3.56e-14** | ~30 s |

At tau = 8 the 20-step error is ~3e-15, against ~1e-10 at tau = 1. Validation improves in step with test. One lagged
field beats the best baseline (local polynomial 4.07e-14 / 4.12e-14) by ~28% in under a minute. That is ~50x faster
than v3 + cap + wide grid (2.25e-14 / 2.33e-14 in ~40 min), though not yet as accurate. tau = 8 was the edge of the
grid. **Wider grid, complete** (m = 3-7, tau in {1, 6, 8, 10, 12, 16, 24}, span <= 49). The validation-best view is
**m = 7, tau = 8 on both ICs**: test 2.603e-14 and 2.602e-14, with 20-step error ~2e-15. The same view wins on both
ICs, so the choice is stable. That is within ~15% of the SVD route at ~1/30 of its cost, and ~35% better than the
best baseline. Both best views span 48-49 steps, at the rollout metric's 50-value ceiling (as the SVD grid's L = 50
did). The SVD route stays the most accurate; a lagged view is the efficient alternative for flows.

## 17. Multi-view consistency weighting (`consistency.py`): no effect

The window models are combined by their agreement with the per-point consensus, adopted only if it beats v2's own
gated/median choice by 20% on validation. **Identical to the reference on all 16 kinked development units**:
validation never preferred it. Not adopted (it would add a choice without a gain).

**Machine spread, full reference set (16 kinked units, default vs Haswell OpenBLAS kernel):** median 0.01 decades
(about 2%). The large spreads are concentrated in a few units: series5 IC 0 (45x), bcnf IC 0 (3x), series6 (2-3x). On
this machine the reference wins 14 of 16 development units; bcnf IC 1 (gap points) and bentlogistic IC 1 lose.

## 18. Multi-view averaging on Rossler (`pilot_multiview.py`) and point-of-view invariance

Selection-free means of views, fixed in advance (test from index 49, where every view applies):

| Rossler | v3 (best single view) | lagged view (m 7, tau 8) | mean(v3, lag) | mean(top-3 SVD) | **mean(top-3 SVD, lag)** | local polynomial |
|---|---|---|---|---|---|---|
| IC 0 | 2.246e-14 | 2.603e-14 | 2.198e-14 | 2.192e-14 | **2.137e-14 (5% better)** | 4.07e-14 |
| IC 1 | 2.331e-14 | 2.602e-14 | 2.215e-14 | 2.217e-14 | **2.146e-14 (8% better)** | 4.12e-14 |

**Point of view.** The true map is view-invariant: by Takens, every valid embedding is a smooth
relabelling of the attractor, so the ideal forecaster should not depend on the view. A finite learner does: its round
kernels, neighbourhoods and data density differ per view, so each view's model makes view-specific errors (lag 1 vs
lag 8: 5x). Averaging views helps consistently, so the differences between views are mostly error, partly independent,
and an average over views approximates the view-invariant estimator. It is the 3DGS logic: the scene is
view-independent, each camera sees it imperfectly, and multi-view consistency recovers it.

Candidate inside v3 (`multiview_v3.py`, running): on the long-window path, average every stable candidate (base model,
SVD views, lagged views) whose validation is within 1.25x of the best, instead of picking one. Views far worse on
validation never enter, so series3 (SVD views ~0.12 vs base ~4e-16) is unchanged by construction.

## 19. How to combine views ("triangulation"; `pilot_triangulate.py`)

Views: the 12 SVD candidates of the final grid and 8 lagged views. The band holds closed-loop-stable views within
1.25x of the best validation MSE. All weights are estimated on validation only; test from index 49.

| Rossler | best single | mean | inverse-MSE | **minimum-variance** | median | trimmed | consensus |
|---|---|---|---|---|---|---|---|
| IC 0 (band of 11) | 2.246e-14 | 2.184e-14 | 2.178e-14 | **2.166e-14 (-3.6%)** | 2.181e-14 | 2.178e-14 | 2.189e-14 |
| IC 1 (band of 9) | 2.331e-14 | 2.170e-14 | 2.165e-14 | **2.155e-14 (-7.6%)** | 2.182e-14 | 2.162e-14 | 2.195e-14 |

- Every combiner beats the single best view on both ICs.
- **Minimum-variance (optimal linear triangulation) is best on both, and validation ranks it first too**, so it
  can be chosen without the selection failures seen elsewhere.
- The combiners differ by ~1%. The minimum-variance weights are fairly even (0.06-0.16), so the views' errors are
  only weakly correlated: the gain comes from diverse views more than from weighting.
- 20-step error ~2e-15 vs 3e-15 for the single best view; ~47% below the best baseline.

Optics reading: the views are tomographic projections of the attractor; the minimum-variance combination is
the tomographic estimate; the attractor's gaps are its missing wedge.

## 20. Invariance as a training objective (`pilot_invariance.py`)

Four views (SVD L=50 k=5, L=40 k=5; lag m=7 tau=8, m=5 tau=12) with their coefficients fitted jointly:
minimise sum_v E_v + lambda sum_t sum_{v<w} (f_v(x_t) - f_w(x_t))^2 at training states (closed-form KKT-type solve).

**Penalty version (Rossler IC 1; IC 0 needed a guarded solve and is rerunning).** Agreement is enforced, with
disagreement 2.43e-15 -> 1.25e-15 at lambda = 10, but the mean's test error does not improve beyond plain averaging:
2.170e-14 at best (lambda = 0.1) vs 2.172e-14 at lambda = 0. Stronger agreement makes every view worse (2.233e-14 at
lambda = 10), and validation correctly keeps lambda = 0. As a penalty that trades against the training fit, invariance
adds nothing beyond averaging.

**Null-space version (running).** The authors' refinement: open parameters must not alter the model's qualities.
Each view keeps its own fitted coefficients c*; only directions its training data leave undetermined (eigenvalues of
G_v below tol x the largest) are open, and are set to minimise disagreement. This is the Lagrange / KKT solution in
eliminated form, and replaces the pseudo-inverse's minimum-norm choice (ChaosSplat's current default) with a
physical criterion, view agreement. Reported: training-error change per view (should be x1.0000), test.

First corrected run (Rossler IC 1) was invalid, an audit bug: training error x90-128 and an unchanged gap
disagreement (3.94e-7) at every tolerance. Cause: the splat field's outlier guard. At flagged queries (most gap
pseudo-states, ~0.1% of training states) the prediction is the median of per-splat predictions, which the
blended-prediction null space does not hold fixed. Rerunning with the guard off on both sides (`invariance_ns3_*`).

**Guard off (both ICs, tol 1e-14): rejected, and the reason is now verified.** Training error still x80-127, mean
test 6.1e-13 / 6.7e-13 vs 2.16e-14 / 2.17e-14 with the fitted coefficients, and the gap disagreement unchanged to
three digits (2.91e-7, 3.94e-7). Direct check on one view (lag m=5 tau=12, IC 1): moving the coefficients by a unit
eigenvector of G changes the training predictions by exactly |D q| (3.65e-8 both ways), so the scoring is
consistent. What it shows:
- about a third of the coefficient directions (1,479 of 4,494) have eigenvalues at round-off level (1e-14 relative,
  some negative); exact zeros (unused splats) are only 21. True null and merely tiny cannot be told apart at the
  precision ChaosSplat fits to (training MSE ~1e-15), and the agreement solve takes large steps that amplify them;
- the gap disagreement is not in the span of the open directions at all: unbounded steps leave it unchanged. Where
  the views disagree, the prediction comes entirely from data-determined splats.
Conclusion: there is no free parameter where the views differ; invariance cannot be had from open parameters. With
the penalty version (no gain beyond averaging) the idea is answered: averaging the views (section 21) is the way to
use view invariance. (IC 1 at tol >= 1e-8 ran out of memory; not needed.)

## 21. Multi-view averaging inside v3 (`multiview_v3.py`, run_recheck `--multiview`)

(An earlier run was bypassed by a patch-order bug in run_recheck.py, results identical to the reference; moved to
results/superseded/, fixed, rerun.) 16-candidate wide grid, cap 8, development ICs:

| Unit | Multi-view | Reference (v3, cap 8, wide) | Ratio | Fit time | Views averaged |
|---|---|---|---|---|---|
| Rossler IC 0 | 2.140e-14 | 2.246e-14 | 0.953 | 3237 s vs 2549 s | 14 (9 SVD, 5 lagged) |
| Rossler IC 1 | 2.131e-14 | 2.332e-14 | 0.914 | 3169 s vs 2502 s | 12 (7 SVD, 5 lagged) |
| series3 IC 0 | 4.1279e-16 | 4.1279e-16 | 1 (bit-identical) | | composite only |

20-step rollout error also lower (IC 1: 2.33e-15 vs 2.89e-15; IC 0: 2.89e-15 vs 3.00e-15). Baselines: local
polynomial 4.1e-14, S-map 4.2-5.5e-13. **Adopted** for the long-window path. Open: the frozen draft uses
the 12-candidate grid (k in {4, 5}), and k = 6, 7 views entered the band above, so that combination was run
(`--svdgrid=wide12 --multiview`, tag w12mv), the frozen settings exactly:

| Unit | Multi-view, 12-grid | Reference | Ratio | 20-step 1-R^2 (vs reference) | Fit time (vs reference) | Views |
|---|---|---|---|---|---|---|
| Rossler IC 0 | 2.184e-14 | 2.246e-14 | 0.972 | 2.00e-15 (3.00e-15) | 1939 s (2549 s) | 11 |
| Rossler IC 1 | 2.170e-14 | 2.332e-14 | 0.931 | 1.78e-15 (2.89e-15) | 1832 s (2502 s) | 9 |

More accurate and 24-27% faster than the current best (the slow k = 6, 7 candidates are gone); the closed-loop
error drops 33-38%. Slightly behind the 16-grid version (2.14e-14, 2.13e-14) at ~60% of its time. Confirmed for
the freeze.

## 22. Colour channels inside v3 (`channels_v3.py`, run_recheck `--channels`) and the stray point

16 kinked development units, n = 10^4 (results in variants_compare.py). **All 16: no win lost, two gained** (bcnf IC 1
2.3e-9 vs baseline 1.2e-8, reference 4.2e-8; bentlogistic IC 1): 16/16 wins vs 14/16; median MSE / reference 0.20; lozi IC 0 6.7e-10 -> 2.7e-15, series6 IC 0 1.5e-11 -> 4.6e-15,
series5 IC 0 3.0e-12 -> 3.6e-15. Fit time about 2x (23 min vs 11-13 min).

**bcnf IC 0** still wins but is 1,500x worse (1.24e-13 -> 1.83e-10, baseline 5.86e-10). One test point decides it
(t = 47021, the 4th-farthest of 50,000 test points from the training data, an attractor gap): error 9.1e-6 there,
1.6e-13 for the reference; on the other 49,966 points channels are ~150x better (MSE without it 3.9e-16 vs 5.9e-14).

*Channel-disagreement guard* (`--channels-guard`, tag ch2): fall back to the h = 1 member where the members' spread
exceeds 10x its 0.999 training quantile. bcnf IC 0: 6.4e-11 (worst error 3.2e-6), only a partial fix.

*Diagnostic* (`pilot_ch_stray.py`): at the stray point nearly every one of the 27 members (9 window models x 3
channels) is wrong, errors 1e-4 to 1e-2; 2-3 happen to be right. Neither the reference nor channels has information
there: the reference routed the query to a member that happened to be right. Guard thresholds are large because
channels already disagree near kinks on training data. Conclusion: an unsupported gap point decides this unit's MSE;
report per-point errors next to MSE. **Adopted.**

*Guard rejected* (stopped after 4 units): it undoes the gains, because the channel median wins precisely where the
members disagree. series5 IC 0: the same fit scores 3.49e-15 with the guard off and 3.68e-12 with it on (reference
2.95e-12); lozi IC 0 5.47e-10 with the guard vs 2.68e-15 without (reference 6.69e-10); bcnf IC 1 5.05e-7 (reference
4.16e-8; both lose to the baseline 1.16e-8). The n = 10^5 check (4 development units, queue_big) runs plain channels.

**n = 10^5 check** (development IC 0, v3 cap 8 wide grid, with and without channels, same runner):

| Unit | Channels | Reference | Ratio | Max error (ch / ref) | Fit time (ch / ref) | Best baseline |
|---|---|---|---|---|---|---|
| curvedtent | 6.47e-16 | 9.54e-15 | 0.068 | 2.2e-14 / 3.2e-10 | 8353 / 4333 s | 1.09e-14 |
| series5 | 1.91e-15 | 1.31e-14 | 0.146 | 2.8e-12 / 2.3e-10 | 9680 / 5164 s | 9.84e-14 |
| series6 | 2.89e-15 | 4.04e-15 | 0.717 | 7.1e-14 / 1.5e-11 | 10171 / 5021 s | 2.13e-13 |
| bcnf | 2.83e-16 | 2.20e-16 | 1.29 | 5.4e-13 / 4.8e-14 | 10473 / 5362 s | 2.41e-11 |

Every win kept; curvedtent's margin over S-map grows from 1.1x to 17x. Gains are smaller than at n = 10^4 but 3 of
4 units improve, and the worst-point errors shrink 10-10,000x (channels fix the tail). bcnf's stray-point loss at
n = 10^4 does not appear at n = 10^5 (denser coverage). Cost ~2x fit time at both sizes. Decision: channels at both
sizes, no data-size threshold.

## Improvement list after the audit, in order of expected value

1. **Tie-tolerant selection** at every validation choice: hinges (a 0.8 margin already exists there), gated vs median,
   per-region windows, solver, ridge, trend, and between v3's base model and the SVD candidates. Expected effects:
   machine-independent results, fewer validation-noise switches, and less seed spread. Cost: a code change in several
   method files, a full development re-test (about 34 CPU-hours, two BLAS kernels), then a fresh confirmation.
2. **Re-selecting the local ridge after densification**, not only at round 0. Earlier notes show
   over-shrinking at small n. Same cost profile.
3. **Network coupling of splats inside v2** (pilot 1): only after item 1, since its selection suffers from the same
   problem.
4. **Transition-network branch detection** (the authors' framing of a chaotic series as a network). A kink appears as a
   transition-network node whose successors split into two groups. Cheap first check: do such nodes coincide with the
   true kink lines on lozi, bcnf and the tent maps? If not, stop there.
4b. **Branch-aware treatment of flagged queries** (top ~2% branch misfit). Candidates: branch-split fits there,
   consensus with a local method there, or the network coupling of pilot 1 applied only there. Design and select on
   development ICs. The flag is training-only, but the rule must not be tuned on validation alone, because validation
   holds too few such points; that is why the earlier extrapolation guards failed. Cheap first step: on development
   units, does any fixed candidate rule reduce the error on flagged points without touching the rest?
4c. **Kaplan-Yorke dimension as a principled window bound**. 2 D_KY + 1 from an estimated
   Lyapunov spectrum would justify the window cap (Rossler: D_KY about 2.01, bound about 5-7, close to the cap of 8).
   Expect the same time saving with a cleaner rationale, not an accuracy gain. Lyapunov spectra from 10^4 rounded
   points are noisy; for the 1-D kinked maps D_KY is about 1 and carries little information.
5. **Parallel seeds** (engineering only): v2's three seeds are independent, so running them at once cuts wall time
   about 3x with bit-identical predictions. No confirmation needed.

## 23. One-seed variant (report both one seed and three seeds)

The one-seed model is the seed-0 composite of the three-seed fit (seeds run in order). Check (series5 n = 10^4 IC 0,
channels, `--stages`): its test predictions are **bit-identical** to a separate `--seeds=1` fit (max difference 0.0;
MSE 3.591e-15 both). Fit time to the end of seed 0: 400 s (separate run 369 s); three seeds 1,153 s, MSE 3.555e-15.
So both variants come from one fit at no extra cost; the fresh confirmation reports both (`ChaosSplat one seed`).
The 16-unit one-seed comparison (variants_compare.py, "channels 1 seed") is recorded when complete.

**16-unit comparison (n = 10^4, channels, one seed vs three seeds):** one seed keeps 13 of the reference's 14 wins,
loses curvedtent IC 0 (8.3e-11 vs baseline 2.0e-11; three seeds 2.1e-15), gains bentlogistic IC 1: 14/16 wins, the
reference's count, median MSE / reference 0.95; three seeds: 16/16 wins, median 0.20. Total fit time one seed / three
seeds 0.41 (8,912 s vs 21,754 s; measured on an oversubscribed machine, so indicative). The seed median is where most
of the channel gain becomes reliable: one seed with channels is about as accurate as the previous three-seed model at
~40% of its own three-seed cost. Both are reported; the three-seed model is the main one.

**Profile** (series5 IC 0, channels, three seeds, oversubscribed machine; inclusive wall seconds): colour channels
684 s (9 calls, ~45% of the fit), base and window fits (`gscn.train`) 452 s, hinge search on window models 401 s,
full fits 364 s, proxy window search 84 s; all splat fitting 580 s over 45 calls.

## 24. Post-hoc diagnosis on fresh data: why the final model trails v2 on series4 n = 10^4 IC 7

**Post-hoc analysis of a frozen-confirmation result; it changes nothing in the confirmation.** Any remedy must be tested
on new initial conditions in a later protocol.

Fresh result: final model 2.10e-14, v2 = v3 2.40e-15, best baseline (S-map) 3.69e-12 (a resolved win for the final
model, ratio 0.0057 [0.0017, 0.0125]). Per-point errors (common test set, 49,919 points):
- the final model is better than v2 almost everywhere: median 2.44e-16 vs 3.45e-16; MSE without its 10 worst points
  1.24e-15 vs 2.39e-15;
- its 10 worst points carry 94% of its MSE, with errors 2.6e-12 to 3.2e-10 where v2 has ~1e-16; at each, at least two
  of the three seeds are wrong, so the seed median cannot recover;
- **all 10 lie at x_t = 0.4997-0.5008, the kink of series4 (folded logistic map)**, and are ordinary in coverage
  (nearest-training-window distance rank 12,126-39,229 of 49,919, 0 = farthest). They are kink points, not gap points.

Mechanism (inferred): the h = 2, 4 colour-channel models place their splats to fit multi-step targets, whose kinks lie
elsewhere (preimages of x = 0.5); refitted on the one-step target and hinged, they still blur the kink, and where two
of the three channel members are off the per-window median is off. Channels improve the smooth parts and degrade the
kink itself on a handful of points, which dominate the MSE. This likely also explains development units where channels
were slightly worse (curvedtent IC 0, bentlogistic IC 0).

Candidate remedy for a future protocol (not applied): use the channel median only away from the hinge lines, and the
h = 1 hinged model within a band around them (training-data defined), so channels cannot touch the kink.

## 25. Network kink locator: graph Laplacian at two scales (`pilot_graph_kinks.py`)

The idea: a loose point is like a Dirac delta, and the heat kernel of a network tends to a delta. A kink is a delta
in the map's curvature, and the graph Laplacian (the heat kernel's generator) is the network's second derivative, so
on a kNN graph of training windows it should spike on the kink lines, from the data alone and before any model is fit.
- Plain graph Laplacian of the targets: weak (top points spread over the domain; 6-16x enrichment at the kink).
- Two scales, 4 L(h) - L(2h): smooth curvature ~h^2 cancels, the kink (~h) stays; better on series6 but fooled by the
  attractor's edges and density jumps (first-order graph-Laplacian bias, which also scales like h).
- Two-scale residual of a Gaussian-weighted local linear fit (removes the boundary and density terms to first
  order), development IC 0, n = 10^4, top 0.5% of training points by score:

| Map | Known kink | Top points | Within 0.01 of the kink (base rate ~1%) |
|---|---|---|---|
| curvedtent | 0.6 | median 0.5996, IQR [0.5986, 0.6020] | 100% |
| series6 | 0.5 | median 0.5011, IQR [0.4987, 0.5023] | 96% |
| Lozi (m = 2) | x = 0 | median 0.0003 | 96% |
| BCNF (m = 2) | x = 0 | median -0.0006 | 96% |
| series5 | 0.5 | median 0.4990 | - |
| quadtent | 0 | median 0.0008 | - |
| bentlogistic | ~0.30 | median 0.297 (some edge points) | - |
| series4 | 0.5 | median 0.4995 | 57% (rest at the attractor's edge) |

A model-free, seed-free kink locator. Next: drop one-sided (edge) points, cluster the kink points and fit kink
hyperplanes, and give every member (all channels, all seeds) the same hinges, so kink placement cannot vary with the
seed or the channel (development only; a later version confirmed on new initial conditions).

## 26. Time-directed delay paths for gap points (`pilot_delay_paths.py`): no gain

Idea: edges in time weighted by the delay; a test window in a gap of the attractor reaches the target x(t+1) from its own
covered past (delay 2 from the window ending at t-1, delay 3 from t-2), choosing the shortest covered path (errors grow
~e^(lambda tau)). Pilot with single splat fields per delay (development, n = 10^4, m = 3): rule = one-step model where
covered, else the smallest covered delay.

| Unit | One-step MSE | Path rule | Delay 2 alone | Delay 3 alone |
|---|---|---|---|---|
| bcnf IC 0 | 2.35e-7 | 2.71e-7 (worse) | 2.96e-7 | 1.43e-6 |
| lozi IC 1 | 4.07e-7 | 4.07e-7 (same) | 4.82e-6 | 2.74e-4 |

- Poor coverage does not mean failure: most of the least-covered test points are predicted almost exactly by the
  one-step model (~1e-16), and re-routing them makes them far worse (1e-10 to 1e-3).
- Where the one-step model fails badly, the delay path also fails (bcnf 1.1e-2 vs 4.6e-3; Lozi 4.2e-3 vs 9.7e-4).
- Why it cannot work: x(t+1) = f(x(t)) with x(t) in the gap; a path from x(t-1) evaluates f(f(x(t-1))), which still
  passes through x(t) and needs f in the gap. Routing through time creates no information about an unobserved region:
  true gap points are irreducible with the data, and the paper should say so (they are rare: one clear case in 16
  development units). Outlier work continues on kink points (sections 24-25).

## 27. Kink-consistent colour channels (`channels_kink.py`): deferral works, shared geometry fails

Development, n = 10^4, the frozen settings plus each candidate (run_recheck `--channels --kinkband` / `--sharedkink`):

| Unit | Channels (frozen) | 1: deferral | 2: shared kink | v2 | Best baseline |
|---|---|---|---|---|---|
| curvedtent IC 0 | 2.06e-15 | 1.46e-15 | 6.94e-13 | 8.21e-16 | 1.98e-11 |
| lozi IC 1 | 5.43e-14 | 6.64e-15 | 2.54e-9 | 1.11e-11 | 8.05e-7 |
| series6 IC 1 | 5.90e-15 | 4.67e-15 | (stopped) | 2.98e-14 | 3.39e-12 |
| bentlogistic IC 1 | 2.74e-15 | 2.94e-15 | (stopped) | 1.33e-13 | 2.21e-14 |

- Candidate 1 (defer to the one-step hinged model where a channel disagrees about the kink side near a kink, or smooths
  over it): better on 3 of 4, equal on the fourth, every win kept; deferred on 6-26% of queries.
- Candidate 2 (each channel splat takes its nearest one-step splat's hinges): far worse (340x, 47,000x), all three
  seeds broken; the nearest-splat transfer puts kinks where the channel's splats do not need them. Rejected; runs stopped.
Pending for candidate 1: bcnf IC 0 (gap + border points) and lozi IC 0 (the largest channel gain, a check that the
rule keeps it).

## 28. Post-hoc: the final model's first loss on fresh data, series3 n = 10^4 IC 7 (smooth map, short-window path)

**Post-hoc analysis of a frozen-confirmation result; the confirmation is unchanged.** Common test set: v2 = v3 4.21e-16,
v1 4.40e-16, local polynomial 4.37e-16, final model 4.68e-16 (resolved loss, ratio 1.07 [1.06, 1.08]), one seed
4.73e-16. Everyone sits at the float32 floor, but the loss is resolved and breaks the keep-the-wins rule (v2 wins).
Cause: series3 is the smooth logistic map; on IC 7 seed 0's window search landed below 5, so the model took the
short-window path, where colour channels apply (on development data series3 always took the long-window path, so
channels on a smooth map were never tested; a gap in development coverage). Channels were designed for kinked maps;
on a smooth map at the floor their multi-step members add a small bias. Candidate rule for a later version: colour
channels only when v3's kink diagnostic finds the map kinked (training data only); smooth maps keep v3's window models.

**Deferral on all 16 kinked development units (n = 10^4):** no win lost, two gained (bcnf IC 1, bentlogistic IC 1),
median MSE / reference 0.16 (frozen channels: 0.20). Better than plain channels on bcnf IC 0 (1.8e-10 -> 5.7e-16),
lozi IC 1, curvedtent IC 0, series6 IC 1; worse on series5 IC 1 (3.5e-15 -> 5.7e-13: the one-step model was the one
wrong at the kink, and the channels had fixed it), quadtent IC 1 (1.8x) and bentlogistic IC 0 (1.4x). Seed spread
remains large (single seeds up to 8e6x apart on bcnf IC 0; the three-seed median rescues): deferral does not remove
seed fragility, so a deterministic single model would inherit it; the seed ensemble stays. Next: deferral arbitrated
on validation per window model, and channels only on kinked maps (`v4_candidates.py`).

## 29. Gaussian spectrum of a kink (`pilot_gaussian_spectrum.py`; idea: decompose a disputed point as a
## spectrum of Gaussians making up a Dirac delta)

This is scale-space singularity analysis (Mallat-Hwang modulus maxima). Local curvature at width sigma (coefficient of a
Gaussian-weighted local quadratic fit) = f''/2 on smooth parts (scale-free) + a peak ~ jump/sigma at a kink. Development
IC 0, n = 10^4, widths h0 .. 32 h0:

| Map | True kink | Finest-width peak | Extrapolated to sigma -> 0 | Peak-height exponent |
|---|---|---|---|---|
| series6 | 0.5 | 0.5000 | 0.49998 | -0.99 |
| curvedtent | 0.6 | 0.6000 | 0.59996 | -1.02 |
| quadtent | 0 | -0.0002 | 0.00008 | -1.00 |
| series4 | 0.5 | 0.4998 | 0.49952 | -1.01 |
| bentlogistic (weak) | 0.3 | 0.2999 | 0.30203 | -0.61 |

The exponent is the delta signature (-1 for a kink; ~0 smooth curvature; ~-2 a jump): a principled test that a detected
kink is real, independent of the hinge fit. The finest-width peak locates the weak bentlogistic kink better than the
pooled hinge regression (0.2999 vs 0.2984); for strong kinks the pooled regression is more precise (0.50000). Use:
the spectrum detects, classifies and seeds the location; the pooled regression refines it.

## 30. Network kink judge (`v4_candidates.py: install_net`): mixed; network referee next

Kinks located and placed from training data alone (two-scale graph locator + pooled hinge regression; on development
maps it recovers the true kinks to ~1e-5 with the right direction: 0.50000 on series4/5/6, 0.00000 on quadtent, Lozi,
BCNF, 0.59997 curvedtent, 0.2984 for the weak bentlogistic kink at 0.3). Judge: at disputed points, the median of the
members whose kink side agrees with the data kink. Development n = 10^4:

| Unit | Judge | Channels | Blind deferral | v2 |
|---|---|---|---|---|
| bcnf IC 0 | 6.1e-16 | 1.8e-10 | 5.7e-16 | 1.2e-13 |
| lozi IC 1 | 5.4e-14 | 5.4e-14 | 6.6e-15 | 1.1e-11 |
| series5 IC 1 | 1.4e-13 | 3.5e-15 | 5.7e-13 | 5.8e-13 |
| curvedtent IC 0 | 2.0e-15 | 2.1e-15 | 1.5e-15 | 8.2e-16 |
| quadtent IC 1 | 1.5e-15 | 8.5e-16 | 1.5e-15 | 1.6e-13 |
| series6 IC 1 | 5.4e-15 | 5.9e-15 | 4.7e-15 | 3.0e-14 |
| bentlogistic IC 0 | 6.8e-15 | 4.0e-15 | 5.6e-15 | 2.4e-15 |
| series4 IC 0 | 2.3e-15 | 2.3e-15 | 2.4e-15 | 2.5e-15 |

Not a clean win: the disputed region covers 10-30% of queries (the one-step model switches hinges on in many splats,
not only at true kinks) and per-point side votes are noisy. Next (variant 2, `install_ref`): use the data kink as a
referee of the one-step model's own placement: defer to it only at disputed points near a data kink where its kink
coincides with the data kink (within 0.1 of the graph bandwidth); elsewhere keep the channel median.

## 31. Network referee: no gain; fresh comparison final vs v2/v3; offline combination batch

Referee (defer to the one-step model only where its kink coincides with the data kink): deferred on very few points and
fixed nothing (bcnf IC 0 1.8e-10, series5 IC 1 5.7e-13). On series5 IC 1 the one-step model's kink sits at the data kink
and still predicts badly; on bcnf IC 0 it predicts well where its kink is off. Kink placement does not decide which
member is right; four arbitration rules (blind deferral, validation, judge, referee) are understood and set aside.

Fresh confirmation, 20 complete units (reported, frozen model unchanged): wins vs best baseline: v3 20/20, v2 18/18
(not run on Rossler), final model 18/20 (losses series3 n=10^4 IC 7, series4 n=10^5 IC 7), one seed 18/20. The final model
is more accurate than v2 on 13/18 units, often by orders of magnitude (quadtent IC 7 1.1e-15 vs 1.05e-12; series6 IC 8
4.8e-15 vs 9.0e-13), while several v3 wins are marginal. Goal for the next version: channels' accuracy with v3's
reliability.

Method change: one batch of development runs (16 kinked units) of v3 and v3 + channels, each seed's predictions saved
(`--tag=seedsA` / `seedsB`), then combination rules evaluated offline on the saved predictions, without refitting.

## 32. Offline combination of per-seed models: medoid, then decisive referee (`combine_offline.py`, `referee_offline.py`)

One batch of development runs (16 kinked units, n = 10^4): v3 and v3 + channels, each seed's test predictions saved;
combination rules evaluated offline (no refits). At the worst points (all on kinks) the six models behave almost like
independent coin flips, and wrong-branch models can agree with each other (Lozi IC 0: four models on the same wrong
branch), so no pure voting rule is reliable. Key results (wins vs best baseline / median MSE vs v3 / worst MSE vs v3):

| Rule | Wins | Median / v3 | Worst / v3 |
|---|---|---|---|
| v3 | 14/16 | 1 | 1 |
| final (channels; frozen) | 16/16 | 0.127 | 1,480 |
| median of 6 | 15/16 | 0.48 | 370 |
| medoid of 6 (member closest to the median of 6) | 15/16 | 0.254 | 1.19 |
| consensus cluster vote / weighted medians / coherence gates | 13-15/16 | 0.2-0.5 | up to 1,480 |
| decisive referee, else final | 16/16 | 0.084 | 1,480 |
| **decisive referee, else medoid** | **15/16** | **0.078** | **1.19** |

Referee: near a kink found from training data (network locator), a pooled local hinge model on the 1,000 nearest
training windows predicts the target coarsely (|error| 1e-8 to 1e-6 on strong kinks), enough to tell branches apart; the
member closest to it is output, only where the referee is decisive (one member within 3 sigma_r, another beyond 30
sigma_r; sigma_r = the referee's own training residual), so it never acts on weak kinks it cannot resolve (curvedtent,
bentlogistic: 0 decisive points). v4 candidate: kink-only channels; long-window path unchanged (multi-view); on kinked
maps the six per-seed models combined by decisive referee, else medoid. The one miss, bcnf IC 1, is lost by v2/v3 too.
Next: the n = 10^5 per-seed runs (4 development units), then a frozen v4 and a confirmation on new ICs.

**n = 10^5 check of the v4 candidate (development IC 0, per-seed runs, no neural patch):**

| Unit | v3 | final (channels) | medoid | **decisive referee, else medoid** | best baseline |
|---|---|---|---|---|---|
| series6 | 4.04e-15 | 2.89e-15 | 3.22e-15 | 3.19e-15 | 2.13e-13 |
| bcnf | 2.20e-16 | 2.83e-16 | 2.40e-16 | 2.38e-16 | 2.41e-11 |

Both wins kept; worst 1.08x v3; differences small at n = 10^5, as for the channels before. curvedtent and series5 pending.

**v4 as one fitted model (`v4_model.py`, run_recheck method `v4`):** the referee's window is taken from the data (seed 0's
base window from v3's window search), not from the system's name. Verification, development n = 10^4: bcnf IC 0
4.592e-16, lozi IC 1 3.866e-15, identical to the offline evaluation (m_ref = 2 chosen on both; kinks found at x = 0;
51 and 242 decisive test points). Fit time 35-39 min (v3 plus the channel model, one process).

**Reuse of the shared window fits and hinge searches (`v4_model._Reuse`).** The three v3 members have the channel
model's seeds, windows and hinges; only the channel members and the validation combination differ. They are now built
from the channel model's own gscn.train results and hinge searches (12 window fits and 12 hinge searches reused per
unit; every random draw in gscn is seeded explicitly). Check, development n = 10^4, one BLAS thread as in every runner:
all six members' test predictions bit for bit equal to the separate fits (max |difference| 0.0) on bcnf IC 0 and lozi
IC 1; v4 4.59e-16 and 3.87e-15 as before. Fit time 1,182 s and 1,413 s vs 2,093 s and 2,353 s without reuse
(-40 to -44%; the container's load differed): v4 now costs about what the channel model costs, plus the referee.
Smoke test of the confirmation runner with reuse (series5, n = 2,000): every number unchanged.

**Software-environment sensitivity, one more instance.** The first run of that check forgot to pin BLAS to one thread
(the runners all do). Multi-threaded BLAS changes the order of floating-point sums, and on bcnf n = 10^4 IC 0 even the
channel half, which reuse does not touch, moved: one test prediction by up to 2e-3, and v4's MSE from 4.59e-16 to
2.05e-10 (still a win over the baselines' 5.86e-10). The baselines are not affected this way. This is why every
confirmation job runs with one BLAS thread on one Kaggle image, and why results from different environments are not
pooled.

## 33. Robustness to the floating-point environment

**Benchmark** (`robustness/`): v4 on the 16 kinked development units (n = 10^4) in three environments, one BLAS thread
with the default kernel (t1, the runners' setting), one thread with the Haswell kernel (hsw, Kaggle-like) and four threads
(t4); every member's test predictions saved; each combination rule judged on its worst environment (`env_eval.py`).

**Root cause of v4's environment failure (bcnf IC 0, t4: 2.05e-10 vs 4.59e-16 with t1; `diagnose.py`).** The whole MSE
is one test point (t = 47,021, an attractor gap next to the kink). Member errors there: -0.11, +0.033, -3.9e-7 (A seed 2),
-7.1e-5, +0.018, +3.2e-3 (B seed 2). The referee (error +3.7e-7, sigma_r 1.8e-7) was not decisive: the closest member
was 4.2 sigma_r away (threshold 3). So the medoid decided, and **the medoid of an even number of members is a tie**: the
median of six is the midpoint of the 3rd and 4th values, so both are exactly equally close to it, and rounding picks
one. With one thread it picked the right member, with four threads the wrong one (B seed 2, 3e-3 off). Every other
median in the method has an odd count (3 seeds, 3 windows, 3 channels).

**Fix: break the tie by density, not by rounding** (`env_eval.medoid_dense`). Of the two middle members, output the
one whose nearest other member is closer, so the denser side wins. It needs no threshold, depends only on the sorted
gaps, and is the median member itself for an odd count. At t = 47,021 it picks A seed 2 (nearest other 7e-5 away,
against 3e-3). At the "split" points of all 16 units (middle members > 1e-6 apart) where it differs from the medoid,
its summed squared error is lower on 7 units and higher on 3. Excluding bcnf IC 1, it is 3x lower overall (6.5e-10 vs
2.1e-9).

**Shortest half** (middle member of the tightest 3 of 6) also removes the tie, but costs accuracy at ordinary points:
bentlogistic 1.5-1.8x and lozi IC 1 1.4x worse with t1. There, the tightest triple can be members that share a bias.

First results, worst environment (16 units with t1, bcnf IC 0 in all three; the full table follows when the benchmark
ends): v4 with the density tie-break ("v4d") gives bcnf IC 0 4.59 / 4.57 / 4.64e-16 (t1 / hsw / t4), against
4.59 / 4.57e-16 / 2.05e-10 for v4. With t1 it is within -18% to +30% of v4 on every unit, and keeps the same 15/16 wins.

**n = 10^5 check complete (4 development units, IC 0, t1):** every rule wins 4/4. v4: series5 1.95e-15 (best baseline
9.84e-14), series6 3.19e-15 (2.13e-13), curvedtent 1.23e-15 (1.09e-14), bcnf 2.38e-16 (2.41e-11); median 0.47 of v3,
worst 1.08x. With the density tie-break: 1.95e-15, 3.14e-15, 6.79e-16, 2.45e-16; median 0.46, worst 1.11x (bcnf,
2.45e-16 vs v3's 2.20e-16).

## 34. The oracle floor, and a network referee that uses the graph's edge weights

**How much room is left? The oracle floor** (`robustness/oracle_floor.py`). The oracle is the true map applied to the
float32 observations: the error a model would have if it knew the map exactly, given rounded data. It is not a strict
lower bound. A model with 2- and 3-value windows can partly undo the rounding of x_t through x_{t-1}, and v4 is 0.7-0.95x
the oracle on several units. On the 16 kinked development units (n = 10^4, one BLAS thread), v4 robust (section 33) is
within 1.5x of it on 11. The excess on the other units:
- lozi 2.8-3.2x;
- bentlogistic 2.8-3.3x;
- bcnf IC 1 about 5e6x (gap points).

On lozi and bentlogistic the median squared error is below the oracle's. The top 0.1% of test points carry 60-73% of the
MSE, and all of bentlogistic's excess lies within 1e-3 of the kink (0.13% of points). At those points a member at the
floor usually exists: bentlogistic IC 0's A seed 0 is about 1e-8 off where the others are 2-5e-6 off. The pooled
referee (section 32) cannot find it: its precision is 1e-3 on the weak bentlogistic kink and 1-2e-6 on lozi. On lozi its
own bias (about 3e-6) even makes it pick wrong members.

**The network referee** (`network_referee.py`; pilot `robustness/precise_referee.py`):
- the kNN graph of training windows is cut at the kinks it locates itself (two-scale residual, section 25);
- each kink offset is refined by continuity: bisection on where the one-sided models meet;
- near a kink, a query sees only training windows on its own side, fitted by a local quadratic with heat-kernel edge
  weights exp(-(d/h)^2) beyond a guard band of 2h; the two sides are combined by the kink's shape (min for a peak, max
  for a valley);
- away from kinks, the same weighted local quadratic on the query's graph neighbourhood;
- sigma = leave-one-out error of the same predictor on training windows.

Training data only, and no threshold decides the side.

Results:
- **Kink locations from data:** bentlogistic 0.29818 -> 0.30000024 (true 0.3); series6 0.5000000054; curvedtent
  0.59999997; lozi within 5e-8.
- **Precision:** 2-8e-8, and 1.2e-7 on series6, the rounding floor of its steep branch. The pooled referee had 1e-3 to
  1e-6.
- **Fixed along the way:** a kink is a hyperplane, not a cluster. On lozi, deciding "near a kink" by the distance to the
  cluster centre gave 54-93x the oracle, because points near the kink line got the straddling smooth model.

**Rule** (`v4_model.V4Model.predict`):
- where the six members split by more than 30 sigma, the network referee picks the closest member;
- where every member is more than 1000 sigma from it (gap points), it answers with its own prediction: 3 test points
  in 16 units;
- elsewhere, the medoid with the density tie-break.

Development n = 10^4, one thread (MSE / oracle):

| Unit | v4 draft | v4 robust | **v4 + network referee** | network model alone |
|---|---|---|---|---|
| series4-6, quadtent, curvedtent (10 units) | 0.72-1.31 | 0.69-1.08 | **0.69-1.05** | 1.1 |
| bentlogistic IC 0 / IC 1 | 2.52 / 2.66 | 3.27 / 2.79 | **0.90 / 0.98** | 1.1 / 1.1 |
| lozi IC 0 / IC 1 | 2.78 / 3.42 | 2.78 / 3.15 | **1.01 / 1.10** | 1.4 / 1.2 |
| bcnf IC 0 | 1.03 | 1.03 | **1.00** | 915 |
| bcnf IC 1 (gap points) | 3.7e7 (loss) | 4.8e6 | **105 (4.8e-14; best baseline 1.16e-8)** | 654 |

- **16/16 wins.**
- Within 1.5x of the oracle: 15/16 (v4 robust 11/16).
- Median 0.98x the oracle.
- The referee acted on 0.67% of test points.
- The integrated model is identical to the pilot on all 16 units.

Over the floating-point environments available so far (27 unit-environment pairs, the pilot rule without the own
prediction): 27/27 wins, 23/27 within 1.5x of the oracle (v4 robust 16/27).

**Honest reading.** The network model alone, a kink-cut local quadratic, is a strong predictor here: 1.1-1.4x the
oracle on 14 units, where the standard local polynomial is 10 to 70,000x. Most of ChaosSplat's advantage over the
baselines on kinked maps therefore comes from handling kinks, which the network does well. v4 is better than the network
model on every unit: 5-30% at the floor through its multi-window members, and by orders of magnitude on bcnf. It is
reported as its own ablation row ("Network model alone") in the v4 confirmation. The referee keeps the training windows,
as the kernel baselines do (COMPLEXITY.md).

## 35. Data-driven settings for the network referee

Every fixed multiplier of section 34 is replaced by a quantity the data determine (`robustness/dynamic_referee.py`,
then `network_referee.py`):

| Fixed (section 34) | Data-driven (adopted) |
|---|---|
| one global sigma (leave-one-out) | per-query prediction interval of the weighted local quadratic, se_q = sigma_loc sqrt(1 + leverage_q) (sandwich variance); it grows where the query is far from its neighbours |
| consult at 30 sigma, own value at 1000 sigma | one rule with z = sqrt(2 ln n), the largest residual expected among n training windows (4.29 at n = 10^4, 4.80 at 10^5): members inside z se_q are consistent; some consistent -> the closest member; none -> the referee's own value |
| near a kink = within 10 h | the query and its graph neighbourhood together lie on both sides of a kink hyperplane |
| guard band 2 h | z x the refined kink offset's uncertainty (SE of the gap between the sides / slope jump): about 2e-6 on lozi and bentlogistic, 2e-7 on series6 (2 h was about 1.5e-3) |
| K = 40 (sides), 30 (smooth) | leave-one-out error on training windows over (20, 30, 40, 60): 40-60 on kink sides, 20-30 elsewhere |

The only fixed choices left are the form of the model (a local quadratic with a Gaussian heat kernel), the grids, and
the network locator's own construction (section 25).

**A logic fix found on the way.** At first the kink region used only the query's neighbourhood (does it straddle the
kink?). On bcnf IC 1 two gap queries lie beyond the kink with all their neighbours on the near side. The referee then
extrapolated the wrong branch, agreed with a wrong member, and the unit went to 2e7x the oracle. Including the query in
the straddle test fixed it.

**Result, worst environment (16 kinked units, n = 10^4; MSE / oracle):**

| | Fixed thresholds | Data-driven |
|---|---|---|
| wins (unit-environment pairs available) | 32/32 | 32/32 |
| median over units | 0.98 | **0.92** |
| within 1.5x of the oracle | 14/16 | **15/16** |
| worst unit (bcnf IC 1, gap points) | 178 | **118** |
| lozi IC 0 / IC 1 | 1.77 / 1.13 | **0.87 / 0.82** |
| quadtent IC 1 | 1.05 | **0.90** |
| bcnf IC 0 | 1.05 | 1.47 |

Every other unit is equal or better by up to 2%.

**bcnf IC 0, the one regression, understood.** At a few points the referee is confidently wrong (error 3e-6, interval
4e-7) while five of six members are right and agree. BCNF's observed series has a second kink along the previous value
(x_{t-1} = 0, from d switching sign), which the locator does not separate from the first. Near it the local fit is
biased without knowing it. A rule trusting agreeing majorities would fix this point but break others: on bcnf IC 1 and
lozi IC 0, three or four wrong-branch members agree and the referee is right. Not tuned further, to avoid fitting the
development data.

**Two statistical fixes before adoption (n = 10^5 check, bcnf IC 0).** The data-driven referee first gave bcnf at
n = 10^5 7.2e-14, against 2.4e-16 for v3. All six members were within 9e-8, but the referee overrode them with an error
of 6e-5. Cause: the query's 30 nearest training windows lay on a thin patch of the attractor (0.002 x 0.001; locally
almost a line in the two-value window), and the query was 2-3 patch-widths off it. A 2-D quadratic cannot determine the
direction across the line. The prediction interval was computed from pinv(A_w^T A_w), whose squared condition number
dropped exactly that direction, so it reported 3e-7. Fixed by computing the exact sandwich variance from the SVD of the
weighted design itself (beta = pinv(A_w) yw, Var(beta) = sigma^2 M diag(w) M^T); an undetermined direction now means no
answer. Result: bcnf n = 10^5 2.44e-16 (0.55x the oracle), with no own-value overrides, and the n = 10^4 bcnf IC 0
regression is gone as well (1.47x -> 1.03x). Also adopted: where the query is farther from a kink than z times the
offset's uncertainty, the referee uses the query's own side (geometry); the min/max continuity rule applies only within
that band, with the kink's shape taken from the refined side fits.

**Final data-driven referee, worst environment (8 units in all 3 environments so far, plus the other 8 with one thread):**
- 33/33 wins;
- every unit at or below 1.04x the oracle, except bcnf IC 1 (gap points: 116x, still 220,000x better than the best
  baseline);
- median 0.87x;
- environment spread at most 2.6x.

n = 10^5 (4 units): 0.51-0.90x the oracle, worst 1.11x v3.

**Benchmark complete (all 16 units in all 3 environments, frozen method; `robustness/final_eval_final.txt`):** 48/48
wins and 16/16 units won in every environment; worst-environment median 0.95x the oracle; 15/16 within 1.5x (each at
most 1.04x; bcnf IC 1 116x); environment spread at most 2.6x. The first draft gave 45/48 wins, a median of 1.27x and a
spread of up to 4.5e5.

