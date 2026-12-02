# `experiments/fast/`: a C version of the per-splat solves

CGS spends much of its training time in many small weighted least-squares problems, one per splat
(`gscn.SplatField._fit_local`), where Python's per-call overhead dominates. `fit_local.c` solves them in C,
calling the same OpenBLAS and LAPACK routines that numpy calls (numpy's own `libopenblas64_`), with the same
memory layouts and summation orders, so that the models are **bit-identical** to the Python ones. Splats are
independent, so they are solved in parallel with OpenMP (`CGS_THREADS=<n>`) without changing any number. The other
stages (the hinge search, the neighbour search, the global solve) are unchanged.

```bash
sh experiments/fast/build.sh                     # builds libfitlocal.so (gcc with OpenMP; numpy installed with pip)
python - <<'PY'
import sys; sys.path[:0] = ["experiments/fast"]
import cgs_fast; cgs_fast.install()                # then train CGS as usual (gscn.train, full mode)
PY
```

## Checks

| Script | What it checks |
|---|---|
| `tests/capture.py`, `tests/test_cases.py` | recorded calls of the solver from a training run: the C output is identical to the Python output, and its speed |
| `tests/e2e.py`, `tests/run_all.sh` | full mode trained in Python and with the C kernel on one unit of each of the ten systems, $n=2000$: identical one-step predictions at every test point, and the training times |

Calls with several outputs (more than one target column) stay in Python, since the product order numpy uses there is
not reproduced.
