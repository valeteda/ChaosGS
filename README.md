# CGS: chaos Gaussian splatting

Code of two papers on forecasting chaotic maps with Gaussian splat fields:

> D. O. Valete, G. Travieso, O. M. Bruno, *Chaos Gaussian Splatting: Polynomial Regression with Gaussian Splats for Forecasting Chaotic Maps with Gradient Discontinuities* (2026). Code: `experiments/`.
>
> D. O. Valete, G. Travieso, O. M. Bruno, *Chaos Gaussian splatting for forecasting high-dimensional chaotic maps* (2026). Code: `highdim/`.

Both build on the shared code in `src/`. The repository holds the models and the scripts that run them: the models,
the data generators of every system, and every baseline the papers compare against.

To cite it, use `CITATION.cff` (GitHub's "Cite this repository" button). Licence: MIT (`LICENSE`).

## Layout

| Path | What |
|---|---|
| `src/` | shared: the splat-field model (`gscn.py`) and the modules the models build on (`splat_composite.py`, `splat_gated.py`, `probe_*.py`, `kinked_splats.py`); the data generators (`chaos_data*.py`, `budget_data.py`, `heldout_data.py`, `hard_data.py`); the baselines (S-map, Farmer–Sidorowich, NG-RC, ESN, polynomial, LSTNet-style networks, PolyProp-lite) |
| `experiments/cgs_model.py` | the model of the first paper (CGS full mode), with the modules it uses (`channels*.py`, `multiview.py`, `network_referee.py`, `tie_tolerant.py`, `model_parts.py`) |
| `experiments/run/run_models.py` | runs the model and every baseline on the ten systems and scores them |
| `experiments/extra_baselines/`, `lolimot/`, `polyprop/` | further baselines: boosted trees (LightGBM / random forest), local MLP, TimeGS adapter; LOLIMOT and LOLIMOT-Q; PolyProp |
| `experiments/fast/` | the per-splat solves in C, bit-identical to the Python code (`experiments/fast/README.md`) |
| `highdim/hdcgs.py` | the model of the second paper (HD-CGS) on maps, networks, Lorenz-96 and the Chua chain |
| `highdim/hd_rule.py`, `hd_base.py`, `hd_select.py`, `hd_references.py` | its pools and rules: noisy maps, flows (Lorenz-96, Kuramoto–Sivashinsky, Sabra shell model), the Santa Fe laser and the experimental pendulum |
| `highdim/lattice_confirm.py`, `csm_hd.py`, `gcm_test.py` | coupled map lattices, coupled standard maps, globally coupled networks |
| `highdim/lolimot_hd.py`, `sindy_flows.py`, `nn_gpu.py`, `lattice_esn.py`, `baselines_*.py` | the second paper's baselines: LOLIMOT, SINDy, a GPU network, parallel reservoirs, FNO, Panda, TimeGS |
| `data/santafe/`, `highdim/data/` | the Santa Fe laser series and the multi-arm pendulum series (Kaheman et al. 2022, Zenodo 6633719, CC BY 4.0); every other series is generated on first use |
| `preregistration/` | the first paper's pre-registration record: the protocols, the code as frozen before the fresh confirmation, the record of every variant tried, and a script that compares the frozen code with this repository's (`preregistration/README.md`) |
| `highdim/preregistration/` | the second paper's pre-registration record: the protocols and declared extensions, the code as frozen at each of its four freeze commits, and a script that compares it with this repository's (`highdim/preregistration/PROVENANCE.md`) |

## Installing

```bash
pip install -r requirements.txt
sh experiments/fast/build.sh        # optional: the C kernel (gcc with OpenMP; numpy installed with pip)
```

## Running

First paper (`experiments/`):

- The model and the baselines: `python experiments/run/run_models.py precheck`, then `... run [workers]`
  (resumable) or one unit with `... job <system> <n> <ic> <part>`; `... report` prints the scores.
- Further baselines: `python experiments/extra_baselines/run_extra.py <method> <system> 10000 <ic>`;
  LOLIMOT: `python experiments/lolimot/lolimot_ld.py <system> <n> <ic>`;
  PolyProp: `python experiments/polyprop/run_polyprop.py task <system> <n> <ic>` (needs R, MPLAPACK and the authors'
  code; see the script's docstring).
- Compact mode on a series: `gscn.train(train_series, validation_series)` (`src/gscn.py`).

Second paper (`highdim/`):

- The model: `python highdim/hdcgs.py map <lozi|henon|mg|l96x|kinkd> <d> <ic>`,
  `... network <gcm_logistic|gcm_tent|rand_tent> <site> <seed>`, `... flow <l96|chua> <seed>`
  (`HDCGS_BASELINES=1` also runs the local baselines on map units).
- Noisy maps, flows, the laser and the pendulum: `python highdim/hd_rule.py noise <lozi|henon> <d> <ic>`,
  `... flow <l96|sabra|ks> <seed>`, `... laser`, `... pendulum <double|triple>`.
- Lattices and coupled standard maps: `python highdim/lattice_confirm.py ...`, `python highdim/csm_hd.py ...`
  (see each script's docstring); the baselines likewise.

Each result row records the machine, CPU, BLAS build and library versions it was produced with.

**Platform.** Most series are generated in extended precision (`np.longdouble`), which is 80-bit on x86-64 Linux.
Where long double has fewer bits (Apple silicon, Windows) a chaotic series follows another trajectory of the same
system, so generated data and refitted numbers differ slightly between platforms.
