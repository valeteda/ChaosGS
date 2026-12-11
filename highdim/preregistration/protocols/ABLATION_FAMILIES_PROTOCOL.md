# Ablation on further map families (for the Chaos, Solitons & Fractals revision)

Committed before any of its runs. A pre-submission review asked which mechanism does the work in which family: delay
selection, hinges, the integrator fit. The integrator fit (flows, Table v3flows), the located hinges (Chua chain,
Table v4chua) and the aggregate components (networks, Table v4gcm) are already compared with and without in stored
results; the steps of the map rule are ablated only on the Lozi maps (Table D.6). This study runs the same ablation on
two further map families.

## Design

- **Units.** The generalised H\'enon map, d = 20 (quadratic, no kink), and the Mackey--Glass equation, tau = 30 (smooth,
  with more than two selected delays), each on the confirmation's fresh initial conditions 20, 21, 22: six units.
  Data, window and delay selection exactly as in the confirmation (`confirm_v2.setup_map`, `load_map`, `lags_for`, with
  the Mackey--Glass delay dilation); n = 10^4 training and 2500 validation values.
- **Rows** (each adds one element, as in Table D.6 and `ablation.py`): the local polynomial on the full window (no
  selection); one splat field on the selected delays; + hinges; + support cap P = 30; + pool of 12 fits, median of all;
  + validation filter; + crease occlusion (the rule's map part; the final rule gives the same forecast on these maps).
- **Score.** One-step test MSE on the stored test series, as in the confirmation.
- **Code.** `highdim/ablation_family.py`, frozen at the commit that adds this file. Results:
  `highdim/results/ablation_family/<kind><d>_ic<ic>.json`, each with its start and end time and machine.

## Hypotheses (stated before the runs; each is reported whether it holds or not)

- **A1, selection does most of the work.** On every unit, the step from the full-window local polynomial to one splat
  field on the selected delays lowers the one-step MSE by a larger factor than any later step.
- **A2, kink-specific steps do little where there is no kink.** On every H\'enon unit, adding hinges and adding crease
  occlusion each change the one-step MSE by less than a factor of 2 (up or down).
- **A3, occlusion does not help a smooth map.** On every Mackey--Glass unit, the last row (+ crease occlusion) is not
  more than 10% below the row before it.

## Disclosure

The stored confirmation results (the rule, the local methods and the local model networks on these units) and the Lozi
ablation (Table D.6) were known when the hypotheses were written; in particular, on two Mackey--Glass units at tau = 100
the rule without occlusion was more accurate. No run of this ablation on these units was made before this file was
committed; the code was checked only by importing it and loading the data.
