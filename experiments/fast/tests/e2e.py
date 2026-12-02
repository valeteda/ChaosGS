"""End-to-end check (initial condition 0): train CGS in pure Python and with the C kernel,
and compare the one-step predictions on every test point. They must be identical.

    python experiments/fast/tests/e2e.py <system> <n> <compact|full> <py|c>      -> experiments/fast/tests/out/<system>_<n>_<mode>_<impl>.npy
    python experiments/fast/tests/e2e.py compare <system> <n> <compact|full>
"""
import os as _os, sys as _sys
_sys.path += [_os.path.normpath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "../../..", _d)) for _d in ('src', 'experiments')]
import os, sys, time, json
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ[v] = "1"
HERE = os.path.dirname(os.path.abspath(__file__)); FAST = os.path.dirname(HERE); R = os.path.dirname(os.path.dirname(FAST))
E = os.path.join(R, "experiments")
sys.path[:0] = [FAST, os.path.join(E, "run"), E, R, os.path.join(R, "probes"), os.path.join(R, "prototypes")]
import numpy as np
OUT = os.path.join(HERE, "out")
if sys.argv[1] == "compare":
    s, n, mode = sys.argv[2:5]
    a, b = (np.load(os.path.join(OUT, f"{s}_{n}_{mode}_{i}.npy")) for i in ("py", "c"))
    ta, tb = (json.load(open(os.path.join(OUT, f"{s}_{n}_{mode}_{i}.json")))["train_s"] for i in ("py", "c"))
    print(f"{s} n={n} {mode}: identical {np.array_equal(a, b)} on {len(a)} test points;"
          f" train {ta:.0f} s (Python) vs {tb:.0f} s (C), {ta / tb:.2f}x")
    sys.exit(0 if np.array_equal(a, b) else 1)
system, n, mode, impl = sys.argv[1], int(sys.argv[2]), sys.argv[3], sys.argv[4]
import budget_data
tr, va, te = budget_data.load(system, 0)
tr, va, te = tr[:n].astype(float), va[:max(250, n // 4)].astype(float), te.astype(float)
if mode == "full":
    import run_models as F
    fit = F.apply_method()
else:
    import gscn
    fit = lambda tr, va: gscn.train(tr, va, log=lambda s: None)[0]
if impl == "c":
    import cgs_fast; cgs_fast.install()
t0 = time.time(); model = fit(tr, va); T = time.time() - t0
t = np.arange(80, len(te) - 1)
H = np.stack([te[t - j] for j in range(64)], 1)       # every model reads the delays it uses from the front
p = np.asarray(model.predict(H if mode == "full" else H[:, :model.m])).reshape(-1)
os.makedirs(OUT, exist_ok=True)
np.save(os.path.join(OUT, f"{system}_{n}_{mode}_{impl}.npy"), p)
json.dump(dict(train_s=T, mse=float(np.mean((p - te[t + 1]) ** 2))), open(os.path.join(OUT, f"{system}_{n}_{mode}_{impl}.json"), "w"))
print(f"{system} n={n} {mode} {impl}: train {T:.1f} s, one-step MSE {np.mean((p - te[t + 1]) ** 2):.3e}", flush=True)
