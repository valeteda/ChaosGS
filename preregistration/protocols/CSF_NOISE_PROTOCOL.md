# Noise-transition study (for the Chaos, Solitons & Fractals revision)

Committed before any of its jobs ran. The question, from a pre-submission review: where does the one-step error of
compact CGS and of the local methods stop being set by the approximation (the model's resolution of the map and of
its kink) and start being set by observation noise, and how does that transition depend on the sample size and on the
kink?

## Design

- **Systems.** Valle and Bruno's series 2 (smooth logistic, the control) and 4--6 (logistic--tent, kink at
  x = 0.5); the held-out Lozi map and border-collision normal form, observed through x (kink on the line x_t = 0 in
  delay space). Data generated as in the paper (`run_benchmark.load_series`, `heldout_data.load`).
- **Grid.** Training size n in {10^3, 10^4, 10^5} (the first n training values; validation the next max(250, n/4));
  noise level eps in {0, 10^-7, 10^-6, 10^-5, 10^-4, 10^-3, 10^-2}. 6 x 3 x 7 = 126 jobs, one noise realisation each
  (seeded by system, n and eps).
- **Noise.** Gaussian, standard deviation eps times the clean training series' standard deviation, added to every
  observation (training, validation and test) before the float32 cast, as in `probes/probe_noise.py`.
- **Methods.** Compact CGS with the paper's configuration; the local polynomial (Farmer--Sidorowich) and the S-map on
  CGS's selected window, tuned as in the paper; the exact map applied to the noisy delay vector. Every model is selected
  on the noisy validation data and scored against the clean series from noisy inputs. Full mode is not run (its cost per
  unit is hours; the study is about where the error comes from, which compact mode and the local methods show).
- **Scores.** On the paper's 3,000 evenly spaced test windows: one-step MSE against the clean next value; 1 - R^2_cum
  over 20 closed-loop steps; the step at which R^2_cum reaches 0 (up to 150). Per-point one-step squared errors and the
  clean current value of every window are stored.
- **Code.** `audit_second_opinion/csf_noise/run_noise_transition.py` (one job) and `worker.py` (shares the jobs between
  machines through the results branch `ld-cgs-noise`), frozen at the commit that adds this file. Each result records its
  start and end time and the machine.

## Definitions

- **Transition level** eps*(system, n, method): the smallest eps of the grid at which the method's one-step MSE exceeds
  twice its noise-free MSE (none if no level does).
- **Kink share**: the fraction of a method's one-step squared error carried by the 1% of test windows whose clean
  current value is nearest the kink (series 4--6: x = 0.5; Lozi and border collision: x = 0), as in
  `paper_figures/kink_band.py`.
- **Better local method**: the lower one-step MSE of the local polynomial and the S-map.

## Hypotheses (stated before the runs; each is reported whether it holds or not)

- **H1, noise sets a common floor.** At eps >= 10^-3, on every system and n, compact CGS's one-step MSE is within a
  factor of 1.5 of the better local method's.
- **H2, more data moves the transition to lower noise.** For compact CGS on each of the five kinked systems,
  eps*(n = 10^5) <= eps*(n = 10^3).
- **H3, the kink localises the error only while the approximation dominates.** On the five kinked systems at
  n = 10^4: at eps = 0 the better local method's kink share exceeds compact CGS's on at least four systems; at
  eps = 10^-3 every method's kink share is below 10% on every kinked system.

Everything else (the transition levels of each method, error against eps for each n, the closed-loop scores, the exact
map's error under noise) is reported as description, not as a test.

## Disclosure

Before this file was committed, two jobs (Lozi, n = 10^3, eps = 10^-4; series 4, n = 10^3, eps = 0) were run once to
test the code, and the worker was tested on six n = 10^3 jobs against a local copy of the repository; their outputs
were deleted and are not part of the study. The noise-free and noisy results of `probes/probe_noise.py` at n = 10^5 on
series 2 and 4--6 (in the paper) were known when the hypotheses were written.
