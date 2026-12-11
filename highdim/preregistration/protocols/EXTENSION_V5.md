# Third extension of the v3 confirmation (declared 14 November 2026, before any of its runs)

The v3 rule is unchanged (`highdim/confirm_v3.py`, frozen 12 November 2026, `PROTOCOL_V3.md`). This extension tests a
prediction of the paper's own theory (Proposition 2, the kink-band rate): at a kink, a local polynomial's one-step error
falls only as n^(-3/D) in the number D of inputs the map depends on, while hinged splats can reach the rounding floor,
so HD-CGS's advantage over the local methods should grow with D. The maps of the confirmations so far all have D = 2
and piecewise-affine pieces, the case most favourable to hinges; the maps here have curved pieces and an oblique kink.
Nothing here was run before this file was committed, and no forecaster was run on these maps during their design;
every run is reported, whatever its outcome.

## Maps

`highdim/gen_kinkd.py`: x_{t+1} = 1 - a|s_t| - c s_t^2 + b sum_{j>=1} x_{t-tau_j} - e x_{t-tau_1}^2 with
s_t = x_t + kappa x_{t-tau_1}, (a, c, kappa, b, e) = (1.2, 0.3, 0.2, 0.05, 0.05); active delays D = 3: (0, 5, 11),
D = 4: (0, 5, 11, 17), D = 5: (0, 4, 9, 15, 22), inside the window of the last 25 values. The parameters were chosen
only so that the orbits stay bounded and chaotic for all three D (largest Lyapunov exponent about 0.40 per step),
checked by iterating the maps from development starting points; no forecaster was run on them. Extended-precision
iteration, float32 storage, 10^6 values after a transient of 10^4, split 9 x 10^5 / 5 x 10^4 / 5 x 10^4 as the
generalised maps.

## Units, methods and scores

- **Units**: D = 3, 4, 5 x fresh starting points 1, 2, 3 (`gen_kinkd.load(D, ic)`): 9 units, n = 10^4 training and
  2500 validation values, as the v2/v3 map confirmations.
- **HD-CGS**: the frozen v3 map rule (`confirm_v2.lags_for` delay selection from the window of 25, then
  `confirm_v3.pool_v3`), unchanged. Whether the selected delays contain the true ones is recorded.
- **Baselines**: v2's map baselines on HD-CGS's selected delays (local polynomial, S-map, LOLIMOT, LOLIMOT-Q;
  `confirm_v2.baselines`), and the local polynomial and the S-map on the full window of 25 values.
- **Scores**: one-step test MSE (from the 40th test value), the unexplained variance after five closed-loop steps,
  and the exact map's one-step error on the float32 history (the rounding floor's reference).

## Claims

- **C1** (per unit, as every map confirmation): HD-CGS wins a unit when its one-step test MSE is within 5% of the
  lowest among HD-CGS and the six baselines. Reported as a count over the 9 units.
- **C2** (the theory's prediction): the median over the three starting points of (best baseline's MSE / HD-CGS's MSE)
  increases from D = 3 to D = 5.

Both are reported whatever their outcome. Runner: `highdim/ext5.py <D> <ic>`; server group `ext5` of
`run_remaining.py` (results in `highdim/results/server/k/`).
