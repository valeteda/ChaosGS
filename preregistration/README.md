# Pre-registration record of the first paper

This folder holds the record behind the pre-registered tests of *Chaos Gaussian Splatting: Polynomial Regression with
Gaussian Splats for Forecasting Chaotic Maps with Gradient Discontinuities* (D. O. Valete, G. Travieso, O. M. Bruno,
2026): the protocols, the code as frozen, the record of every variant tried during development, and a script that
compares the frozen code with the code in this repository.

The paper was developed in a separate, private repository, where every protocol, freeze and result was committed and
pushed to GitHub as it happened. That repository's history, with the commits cited below, is available from the
authors on request. Everything in this folder can be checked without it, except the dates, which come from that history.

## Timeline of the confirmation (Section 5 of the paper)

| Event | Development commit | Date (UTC) |
|---|---|---|
| Confirmation protocol drafted (`protocols/PROTOCOL_V4.md`) | `a83c4f8` | 2026-11-02 12:40 |
| **Freeze**: method, settings, units and claim rules fixed (the commit the paper cites) | `d1225e6` | 2026-11-02 19:28 |
| First result of the confirmation (initial conditions A and B; data generated inside the job) | `2ee4bf8` | 2026-11-03 00:53 |
| Extension to a third initial condition, C, declared (`protocols/EXTENSION_IC11.md`) | `2a26d13` | 2026-11-06 16:40 |
| Check that C's data are fresh passed | `6856a96` | 2026-11-06 16:42 |
| First result for C | `beb063e` | 2026-11-06 17:16 |
| Noise-transition study: protocol and code committed, before any of its 126 jobs (`protocols/CSF_NOISE_PROTOCOL.md`) | `4b03edc` | 2026-11-25 01:35 |

The confirmation runner refused to start if any method file differed from the freeze commit, and every result file
records the commit it ran from.

## Contents

| Path | What |
|---|---|
| `protocols/PROTOCOL_V4.md` | the frozen protocol of the fresh confirmation (Section 5): method, units, claim rules |
| `protocols/EXTENSION_IC11.md` | the declaration of the third initial condition, C, made before C's data existed |
| `protocols/PROTOCOL_PREDECESSOR.md` | the protocol of the predecessor's confirmation, on two earlier fresh initial conditions |
| `protocols/HELDOUT_PROTOCOL.md`, `HELDOUT2_PROTOCOL.md` | the two held-out tests on kinked maps |
| `protocols/BUDGET_PROTOCOL.md` | the memory-and-speed study at equal accuracy |
| `protocols/CSF_NOISE_PROTOCOL.md` | the noise-transition study, with its three hypotheses |
| `protocols/FINAL_PROTOCOL.md`, `RESULTS_FREEZE.md` | earlier freezes of the development code |
| `development_record/IDEAS_LEDGER.md` | every idea tried before the freeze, with its status (adopted, rejected, mixed) and evidence |
| `development_record/PILOTS.md` | the pilot studies behind the ledger (development initial conditions only) |
| `frozen_code/` | the 43 code files of the freeze commit `d1225e6` that this record keeps, byte for byte, under their paths at the freeze |
| `provenance/d1225e6.txt` | the git blob hash (the hash of a file's content) of every code file at the freeze commit |
| `provenance/moves.txt` | where the development repository's files moved (the protocols use the old paths) |
| `provenance/verify_freeze.py` | the hash check of the curated development snapshot (kept as it was used there) |
| `compare_with_frozen.py` | the check described below |

The protocols are reproduced without development notes (development branch names and who requested or approved each
step); their rules, claims, numbers and dates are unchanged. They give file paths as they were in the development
repository; `provenance/moves.txt` maps them to the current folders.

## Checking the code against the freeze

```bash
python preregistration/compare_with_frozen.py
```

The script checks, first, that every file in `frozen_code/` has exactly the blob hash that `provenance/d1225e6.txt`
records for the freeze commit (`git hash-object` computes it), and second, that each frozen file has the same code as
its counterpart in this repository, once comments, docstrings and the lines that put folders on Python's path are
removed and the modules renamed for publication are mapped (`channels_v3` → `channels`, `chaossplat_v2` →
`splat_composite`, `chaossplat_v3` → `splat_gated`, `v4_model` → `cgs_model`, `v4_candidates` → `model_parts`,
`multiview_v3` → `multiview`).

Result: all 43 frozen files match the freeze hashes. 27 have the same code in this repository, the model
(`experiments/cgs_model.py`, `model_parts.py`, `network_referee.py`, `channels.py`, `channels_kink.py`, `multiview.py`,
`tie_tolerant.py`, `src/gscn.py`, `src/linsolve.py`) and the data generators among them. The others:

* **Different code, three files.** `src/bench_common.py` and `src/hard_data.py` gained one line,
  `HERE = os.path.dirname(HERE)`, because they moved one folder down. `src/baselines_local.py`, a baseline and not the
  method, gained one condition in the search over neighbour counts, `getattr(c, 'k', 0) <= len(X)`, which skips
  candidates with more neighbours than training points. To rerun the confirmation exactly, use `frozen_code/`.
* **Not in this repository, 13 files.** The confirmation runner (`frozen_code/audit_second_opinion/fresh_v4/run_fresh_v4.py`),
  development scripts and side studies; this repository runs the models through `experiments/run/run_models.py`.
* **Not covered by the freeze hashes.** The hash list covers the code files of the development repository's main
  folders, not its `probes/` and `prototypes/` folders, so five modules the model imports cannot be checked against the
  freeze from this record: `src/splat_gated.py`, `src/splat_composite.py`, `src/kinked_splats.py`,
  `src/probe_composite.py` and `src/probe_candidate.py`. Their code is the same as in the curated snapshot of the
  development repository (29 November 2026); the development history shows them at the freeze.
* **Changed after the freeze, not included.** `audit_second_opinion/cheat_tests.py`, the tests for hidden information,
  was changed on 3 November 2026, after the freeze; it tests the method and is not part of it.
