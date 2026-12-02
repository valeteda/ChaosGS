"""LOLIMOT and LOLIMOT-Q (lolimot.py) on LD-CGS's units (initial conditions 9, 10 and 11; same data, training / validation lengths and scores as
experiments/run/
run_models.py, with the one-step MSE also on the common test set t >= 80). The delay
window m is the method's own, chosen on validation: m = 1, 2, ... until the validation MSE fails to improve twice (at most 16).

    python experiments/lolimot/lolimot_ld.py SYSTEM N IC        -> experiments/lolimot/results/lolimot_ld.jsonl"""
import os as _os, sys as _sys
_sys.path += [_os.path.normpath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "../..", _d)) for _d in ('src', 'experiments')]
import os, sys, json, time
HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))   # repository root (moved from highdim/ on the HD branch)
sys.path[:0] = [HERE, REPO]
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import numpy as np
import budget_data, lolimot
from run_learning_curve import evaluate

OUT = os.path.join(HERE, "results", "lolimot_ld.jsonl")
M_TOP = 16  # windows up to 16 values, as every LD-CGS baseline (extra_baselines/run_extra.py MMAX)


def embed(s, m):
    t = np.arange(m - 1, len(s) - 1)
    return np.stack([s[t - j] for j in range(m)], 1), s[t + 1]


def fit_own_window(tr, va, degree):
    best, worse, m = None, 0, 1
    while m <= M_TOP and worse < 2:
        X, y = embed(tr, m)
        Xv, yv = embed(va, m)
        f = lolimot.Lolimot(degree=degree).fit(X, y, Xv, yv)
        if best is None or f.val_mse < best[0]:
            best, worse = (f.val_mse, f, m), 0
        else:
            worse += 1
        m += 1
    return best[1], best[2]


system, n, ic = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
tr_all, va_all, te = budget_data.load(system, ic)
tr, va, te = tr_all[:n].astype(np.float64), va_all[:max(250, n // 4)].astype(np.float64), te.astype(np.float64)
t = np.arange(32, len(te) - 1)
res = dict(system=system, n=n, ic=ic)
for deg, key in ((1, "LOLIMOT"), (2, "LOLIMOT-Q")):
    t0 = time.time()
    f, m = fit_own_window(tr, va, deg)
    fit_s = time.time() - t0
    tt = t[t >= m - 1]
    Q = np.stack([te[tt - j] for j in range(m)], 1)
    e = (f.predict(Q) - te[tt + 1]) ** 2
    ev = evaluate(lambda H: f.predict(H[:, ::-1][:, :m]), te)
    res[key] = dict(mse=float(e.mean()), mse_from80=float(e[tt >= 80].mean()), median=float(np.median(e)), max=float(e.max()), first_test_index=int(tt[0]),
                    unexpl5=1 - ev["cum_r2"][4], unexpl20=1 - ev["cum_r2"][19], m=m, models=f.n_models, capped=f.capped,
                    val=float(f.val_mse), time=fit_s)
    print(f"{key} {system} n={n} ic={ic}: m={m} M={f.n_models} mse {res[key]['mse']:.2e} unexpl5 {res[key]['unexpl5']:.2e} "
          f"({fit_s:.0f}s)", flush=True)
with open(OUT, "a") as fh:
    fh.write(json.dumps(res) + "\n")
