# Pre-registration record of the second paper

This folder holds the record behind the frozen rules and pre-registered tests of *Chaos Gaussian splatting for
forecasting high-dimensional chaotic maps* (D. O. Valete, G. Travieso, O. M. Bruno, 2026): the plans and protocols,
the declared extensions, the code as it was at each freeze commit, and a script that compares the frozen code with
the code in this repository. The first paper's record is in `preregistration/` at the repository root.

The paper was developed in a separate, private repository, where every protocol was committed before its runs and
every result was pushed to GitHub as its job finished. That repository's history, with the commits cited below, the
run logs and every variant tried, is available from the authors on request. Everything in this folder can be checked
without it, except the dates, which come from that history.

## Freezes and declarations

In the code the three stages of the rule are `v2` (first), `v3` (second) and `v4` (final; `v4.1` after a crash), as in
the file names below.

| Event | File | Development commit | Date (UTC) |
|---|---|---|---|
| **First rule frozen** (cited in the paper) | `protocols/PLAN.md` | `99561f4` | 2026-11-07 05:01 |
| Extension of the first rule's confirmation declared | `protocols/EXTENSION_V2.md` | `2c22640e` | 2026-11-09 01:20 |
| **Second rule frozen** (cited in the paper) | `protocols/PROTOCOL_V3.md` | `b98a898b` | 2026-11-12 16:12 |
| First extension of the second rule's confirmation declared (parallel reservoir on the flows, globally coupled networks, one Lorenz-96 coordinate) | `protocols/EXTENSION_V3.md` | `94d74ee6` | 2026-11-14 04:07 |
| Second extension declared (sparse regression fitted through the integrator, a larger reservoir selected in closed loop; its TimeGS part withdrawn before any result) | `protocols/EXTENSION_V4.md` | `896b610f` | 2026-11-14 16:31 |
| Third extension declared (kinked delay maps, D = 3-5) | `protocols/EXTENSION_V5.md` | `4e47e71c` | 2026-11-14 20:09 |
| **Final rule frozen** (cited in the paper; its confirmation crashed on the Chua chain) | `protocols/PROTOCOL_V4.md` (plan: `protocols/V4_PLAN.md`) | `3b225990` | 2026-11-16 01:07 |
| **Final rule frozen again, unchanged, after the crash** (cited in the paper; confirmed on new units) | `protocols/PROTOCOL_V4_1.md` | `ffda1718` | 2026-11-16 18:39 |
| Ablation on further map families: protocol, three hypotheses and code committed before any of its runs | `protocols/ABLATION_FAMILIES_PROTOCOL.md` | `8b61dbb` | 2026-11-25 04:33 |

`protocols/EXTENSION_V6.md` is the fourth extension of the second rule's confirmation (two current high-dimensional forecasters on GPUs), declared on 14 November 2026 before any of its runs. The runners committed and
pushed every result as its job finished, so the development history dates each result after the freeze or
declaration it belongs to. The six runs of the ablation on further map families ran on
one machine from a checkout of `8b61dbb`, between 04:33 and 06:12 UTC the same day; the stored confirmation results
and the Lozi ablation were known when its hypotheses were written, as its protocol discloses.

The protocols are reproduced without development notes (development branch names, written as `dev-branch`, and who
requested or approved each step); their rules, claims, numbers and dates are unchanged. They give file paths as they
were in the development repository: the top-level code files are now in `src/`, `probes/probe_candidate.py` and
`prototypes/kinked_splats.py` are in `src/`, and the plans and protocols are in `protocols/` here
(`provenance/moves.txt`).

## Contents

| Path | What |
|---|---|
| `protocols/` | the plans, the frozen protocols of the three stages, the declared extensions and the ablation protocol |
| `frozen_code/<commit>/` | the code files of each freeze commit that this record keeps, byte for byte, under their paths at the freeze (61, 73, 82 and 85 files) |
| `provenance/<commit>.txt` | the git blob hash (the hash of a file's content) of every code file at each freeze commit |
| `provenance/moves.txt` | where files of the development repository moved |
| `compare_with_frozen.py` | the check described below |

## Checking the code against the freezes

```bash
python highdim/preregistration/compare_with_frozen.py ffda1718
```

(or `99561f4`, `b98a898b`, `3b225990`). The script checks, first, that every file in `frozen_code/<commit>/` has
exactly the blob hash that `provenance/<commit>.txt` records for that freeze commit (`git hash-object` computes it),
and second, that each frozen file has the same code as its counterpart in this repository, once comments, docstrings
and the lines that put folders on Python's path are removed and the modules renamed for publication are mapped:

| At the freeze | In this repository |
|---|---|
| `highdim/v4.py` | `highdim/hdcgs.py` |
| `highdim/confirm_v0.py`, `confirm_v2.py`, `confirm_v2_ext.py`, `confirm_v3.py` | `highdim/hd_select.py`, `hd_base.py`, `hd_references.py`, `hd_rule.py` |
| `highdim/ext3.py`, `ext4.py`, `ext6.py` | `highdim/baselines_esn.py`, `baselines_hd_flows.py`, `baselines_neural.py` |

Result: every frozen file of all four freezes matches its freeze hash, except the copies of `highdim/additive_cml.py`, whose
first docstring line was shortened after the freeze (a development branch name was removed; no other change);
`provenance/edits.txt` records their freeze hash and their present hash, and the script reports them as edited. Against the final rule (`ffda1718`), 58 of the 85
files have the same code in this repository, the selection, the base pool, the noise-gated pool, the references and
baselines, the data generators and the networks', lattices' and flows' components among them. The others:

* **Different code, six files.**
  * `highdim/hdcgs.py` (`v4.py` at the freeze): the code that enforced the protocol was removed (the lists of
    development and reserved units, the check that refused a reserved unit, and the `confirm` mode with its output
    file), and the second-stage rule is labelled `base` instead of `v3` in the results; the rule itself is unchanged.
  * `highdim/nested_local.py`: the same removal (the check that a unit is a development unit) and the same label.
  * `highdim/nn_gpu.py`, `highdim/additive_cml.py`: the output or data folder (`results/kaggle/` → `results/`, and the
    folder of the development repository → `highdim/data`).
  * `src/bench_common.py`, `src/hard_data.py`: one line, `HERE = os.path.dirname(HERE)`, because they moved one folder
    down.
* **Not in this repository, 21 files.** Development scripts, pilots and side studies that produced no result the paper
  reports, and the confirmation runners of the earlier stages; they are in `frozen_code/`. No code in this
  repository imports them.

To rerun a confirmation exactly as it ran, use the files in `frozen_code/<commit>/`.

The two earlier differences recorded in the development repository remain: against `99561f4`, `highdim/confirm_v2.py`
gained the Santa Fe laser part (44 lines added, none changed, 7 November 13:48, before any laser run),
`highdim/ablation.py` and `highdim/nn_gpu.py` changed in the commit that declared the extension (`2c22640e`), for its
runs, and `baselines_local.py` (10 November) skips neighbourhoods larger than the training set in a baseline's search
(footnote 4 of the paper); against `3b225990`, `highdim/chua_dev.py` and `highdim/v4.py` carry the crash fix, after
which the rule was frozen again unchanged as `ffda1718`. `frozen_code/` holds each freeze's own version of those files.
