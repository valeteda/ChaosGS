# Extension of the HD-CGS v2 confirmation

**Status: declared before any of its data exist.** This file is committed and pushed before the server runner
(`highdim/server/run_all_remaining.py v2ext`, group `v2ext` of `run_remaining.py`) generates any series listed below,
so its commit precedes every result of the extension. Requested by the authors on 2026-11-09: the HD-CGS paper reports
v2 only, so v2 has to run on the systems the paper reports that its confirmation did not cover.

## What does not change

- **The rule:** HD-CGS v2 as frozen on 2026-11-07, `highdim/confirm_v2.py`. Its map rule (`lags_for`, `pool_v2`,
  `run_map`, `baselines`) has not changed since the freeze commit `99561f4`; the only later change (`e3057ac`) added the
  laser part. The new units run through `confirm_v2.py map <kind> <d> <ic>` itself, unchanged.
- **Data and scoring:** as in the confirmation: n = 10^4 training values, 2,500 validation values, the stored test
  series, `ladder.score` (one-step MSE from the 40th test value, 1 - R^2_cum over five steps), and the four baselines on
  v2's delays (LP_sel, S-map_sel, LOLIMOT, LOLIMOT-Q).

## New confirmation units (claims)

Initial conditions 20, 21 and 22, generated on first use by `gen_maps.load` / `gen_mg.load`. No result file on any
branch contains these units (checked on 2026-11-09 across the development branches).

| System | Units |
|---|---|
| Generalised Lozi and Hénon maps, d = 10, 100, 200 | 18 |
| Mackey-Glass, tau = 30 (v2 uses v1's delay dilation on Mackey-Glass, as for tau = 100) | 3 |

## References and baselines added after the freeze (reported, not claims)

| What | Script | Runs |
|---|---|---|
| The exact solver on the flow seeds 3 and 4 (one-step MSE and VPT, scored as `run_flow`) | `confirm_v2_ext.py flowexact` | 4 |
| LP_sel, S-map_sel, LOLIMOT and LOLIMOT-Q on the noise units (same noisy series, delays and scoring as `run_noise`) | `confirm_v2_ext.py noisebase` | 4 (8 rows) |
| The ablation with v2's occlusion step, Lozi d = 20, ICs 20-22 (data already used by the confirmation) | `ablation.py 20 <ic>` | 3 |
| The neural-network baseline on v2's 21 map and Mackey-Glass units (group `v2nn`, run only when asked for) | `nn_gpu.py <unit> nn_v2.jsonl` | 21 |
| SINDy on the flows reported with v2: KS and Lorenz-96 seeds 3-4, and the Sabra shell model of Navier-Stokes turbulence seeds 1-2 (v2's generator mode, run after the freeze with the rule unchanged, `shell_hd.py`); strong and weak form, standard libraries, every choice on validation (group `v2add`; added 2026-11-09, before any of its runs) | `sindy_flows.py <system> <seed>` | 6 |

## Experimental data: the multi-arm pendulum (claims, declared 2026-11-09 before any model saw runs 2-4)

v2 on measured chaotic data, applied exactly as its frozen laser part (`confirm_v2.run_laser`): the map rule, with state
cleaning kept only when it lowers the validation MSE and the forecast inputs cleaned causally.

- **Data:** the free-swing runs of the experimental multi-arm pendulum (Kaheman, Fasel, Bramburger, Strom, Kutz &
  Brunton 2022; Zenodo record 6633719, CC-BY-4.0; cart fixed, encoder measurements), prepared by `pendulum_data.py`
  (source files and SHA-256 checksums stored with the series).
- **Series:** the outer arm's angular velocity, every 10th sample of the double pendulum (1 ms -> 10 ms) and every
  100th of the triple pendulum (0.1 ms -> 10 ms); no filtering; scaled by the training run's mean and standard deviation.
- **Split by run:** training run 1, validation run 2, test runs 3 and 4 (double) or run 3 (triple); each run's first 40
  values are history only. Before this declaration only run 1 was looked at (its length, ranges and decay, to fix the
  series); runs 2-4 enter no choice.
- **Scores per test run:** one-step MSE and NMSE (MSE over the test run's variance) of v2, v2 without occlusion (v0),
  LP_sel, S-map_sel, LOLIMOT, LOLIMOT-Q (v2's delays) and persistence; the five-step 1 - R^2_cum for models forecasting
  from raw inputs.
- **Runs:** `confirm_v2_ext.py pendulum double` and `... triple` (group `v2add`, with the SINDy runs).
- **Development check of the code (run 1 alone, chronological 60/20/20 split; reported, not a result):** NMSE of v2
  1.69e-3 against the best baseline's 1.37e-3 (double) and 1.226e-3 against 1.224e-3 (triple); cleaning not chosen.

## Reporting

Every result is reported, whatever it shows. Win rule as in the confirmation's tables: within 5% of the best is a
tie. When a unit has been run more than once, the first completed run counts, and a run on the authors' server is
preferred over any other machine; every copy stays in the repository.

## Not covered

The coupled map lattice, the standard map and the coupled standard maps: v2 defines no rule for them. Whether v2
leaves their rules unchanged or extends crease occlusion to them (development, freeze, confirmation) is still open.

## Environment

The authors' server, one BLAS thread per job, several jobs in parallel. Results are written to
`highdim/results/server/g/` (`v2ext`), `server/h/` (`v2nn`) and `server/i/` (`v2add`), which marks them as server runs.
