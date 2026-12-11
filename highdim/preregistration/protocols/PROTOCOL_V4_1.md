# HD-CGS v4.1: the v4 confirmation rerun on fresh units after a crash

**Status: FROZEN on 16 November 2026, before any reserved series below exists.** The commit that adds this file is
the freeze commit. From that commit on, the rule files listed under "Code" are not changed; `highdim/v4.py` refuses to
run a reserved unit unless this file is committed and carries the word FROZEN. Approved by the authors (16 November
2026: "Let's just run everything again then").

## Why a rerun

The v4.0 confirmation (`PROTOCOL_V4.md`, frozen earlier the same day) could not finish. On the coupled Chua chain,
`chua_dev.hinge_search` calls `reduction.refine_kink`. The development runs (`chua_dev2.jsonl`, 15 November) used
`reduction.py` as it stood at commit f26b1a78, which had that function. Before the freeze, `reduction.py` was restored to
its first version (its second version was rejected on development data and kept as `reduction_v2_rejected.py`), and the
restored file lacks `refine_kink`. The Chua path of `v4.py` was not run end to end after the restore, so the frozen
code crashed with `AttributeError` on all three reserved Chua seeds (on the server and in the cloud).

**The fix.** `refine_kink` is copied into `chua_dev.py`, byte for byte as development used it (identical in f26b1a78's
`reduction.py` and in `reduction_v2_rejected.py`). Nothing else in the rule changes: same gate, same margin, same
candidates, same baselines, same scores, same claims. Before this freeze, the fixed Chua path was run end to end on
development seed 0 (`highdim/results/v4_1_dev_chua0.jsonl`).

**Why fresh units, not a patch.** The crash came after part of the Chua computation had printed results on reserved
seeds 30-32: the exact solver, v3's generator (valid time 0.57, 0.55, 0.62 Lyapunov times) and the 'splat' candidate
alone (7.16, 7.82, 8.90), but not 'splat+kinks' and not v4's choice. Those numbers were seen before the fix. To keep the
confirmation clean, every claim is retested on new reserved units, generated only after this commit.

## The v4.0 attempt (reported, not claimed)

Results in `highdim/results/server/m/v4_confirm.jsonl` (37 of 40 v4 rows; 18 network baseline rows in `gcm_test.jsonl`):
C1(a) 18/18 and C1(b) 18/18 on the networks, C3 10/10 controls, C4 9/9 (one coordinate of Lorenz-96 seed 30 improved,
0.556 times v3's MSE; the rest equal); C2 not decided (crash). The paper reports this attempt beside v4.1's.

## The rule

Unchanged from `PROTOCOL_V4.md` ("The rule"): v3 plus the nested local method (scalar series), the reduction components
(globally coupled networks) and the splat vector field (Lorenz-96, Chua chain), each behind v3's noise gate (validation
MSE above 1000 times the float32 rounding floor), a candidate replacing v3 only if its validation MSE is at least 5%
below v3's. Not changed (v4 = v3): lattices, Kuramoto--Sivashinsky, the shell model, noisy units, measured series.

## Reserved units (fresh; no result anywhere in the repository uses them)

| Family | Units | Role |
|---|---|---|
| Globally coupled networks (gcm_logistic, gcm_tent, rand_tent) | seeds 50, 51, 52 x sites 0, 1: 18 | claims C1 |
| Coupled Chua chain | seeds 50, 51, 52: 3 | claim C2 |
| Generalised Lozi and Henon, d = 20 and 100 | ICs 50, 51: 8 | controls, claim C3 |
| Lorenz-96 (d = 40) | seeds 50, 51: 2 | controls, claim C3 |
| Mackey--Glass tau = 100 | IC 50: 1 | claim C4 |
| One coordinate of Lorenz-96 | seeds 50, 51: 2 | claim C4 |
| Kinked delay maps D = 3, 4, 5 | starting points 50, 51: 6 | claim C4 |

Baselines and scores: as `PROTOCOL_V4.md`.

## Claims (unchanged from PROTOCOL_V4.md; every unit reported, whatever it shows)

- **C1 (networks).** (a) v4's test MSE at least 100 times below v3's on at least 15 of the 18 units; (b) v4 the most
  accurate of all methods, or within 5% of the most accurate, on at least 15 of the 18.
- **C2 (Chua).** v4's mean test VPT at least 5 times v3's on all 3 seeds.
- **C3 (controls).** v4's test MSE (VPT on Lorenz-96) within 5% of v3's on all 10 control units.
- **C4 (no harm).** v4's test MSE at most 1.05 times v3's on all 9 remaining units; improvements are reported, not
  claimed.

A claim fails if its condition fails; failures are reported as such, with the units responsible. If a job crashes
again, the crash is reported, and no claim is made from a patched rerun on the same units.

## Code (frozen at this commit)

`highdim/v4.py` (reserved units and protocol name changed, nothing else), `highdim/chua_dev.py` (`refine_kink` copied
in), and unchanged: `highdim/nested_local.py`, `highdim/reduction.py`, `highdim/chua.py`, `highdim/confirm_v3.py` and
what they import. Runner: `highdim/server/run_all_remaining.py v41conf` (group `v41conf` of `run_remaining.py`, 58 jobs,
results in `highdim/results/server/o/`: `v4_1_confirm.jsonl`, `gcm_test.jsonl`).

Records: the crash logs of the cloud attempt on seeds 30-32 (`highdim/results/v4_0_chua_crash/`, which show the
numbers seen before the crash), and the development check of the fixed path (`highdim/results/v4_1_dev_chua0.jsonl`
and `.log`: chosen 'splat+kinks', kinks located at -0.997 and 0.999, VPT 7.83 against 0.52 for v3, the same as the
development run of 15 November).
