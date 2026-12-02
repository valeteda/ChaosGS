"""ChaosSplat-K, the candidate method, on one unit.

  The method is fit_candidate.
No test data is used for any choice. S-map and local polynomial on their own windows for reference.

    python src/probe_candidate.py <system> <n> <ic>   # -> results/improve/candidate_<system>_<n>_ic<ic>.json
"""
import os as _os, sys as _sys
_sys.path += [_os.path.normpath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", _d)) for _d in ('src', 'experiments')]
import json, os, sys, time
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO); sys.path.insert(0, os.path.join(REPO, "prototypes"))
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import numpy as np
import budget_data, gscn
from bench_common import GSCN_CONFIG
from gscn import embed
from kinked_splats import kinkify, cv_score
from run_heldout import own_window
from run_learning_curve import evaluate


FALLBACK = True  # the composite turns it off: it reverted correct kink corrections (BCNF n = 1e5 ic0, Lozi n = 1e4)


def _hinges(f, X, y, Xv, yv):
    """Hinges chosen on validation (20% margin); if none, by cross-validation on the training pairs; then the
    one-sided rule and the fallback bound."""
    km, info = kinkify(f, X, y, Xv, yv, log=lambda s: None, select="val")
    if km is f:
        km, info = kinkify(f, X, y, Xv, yv, log=lambda s: None, select="cv")
    if km is not f:
        km.clamp_hinges(X)
        if FALLBACK:
            km.set_fallback(f, X, 2.0)
    return km, info["n_on"]


def fit_candidate(tr, va, log=lambda s: None):
    """ChaosSplat-K. Returns (model, m, info)."""
    gscn.WINDOW_CHECK_DOWN = gscn.WINDOW_CHECK_UP = True
    out = {}
    for tag, lin in (("A", None), ("B", 2.0)):
        if tag == "B" and out["A"][2] != 1:
            break  # the variant choice relies on cross-validation, reliable for one-dimensional windows only
        gscn.SEED = 0
        gscn.SplatField.lin_support = lin
        f, m = gscn.train(tr, va, log=log, **GSCN_CONFIG)
        f.lin_support = lin  # carried by the model from here on
        X, y = embed(tr, m)
        Xv, yv = embed(va, m)
        km, n_on = _hinges(f, X, y, Xv, yv)
        km.lin_support = lin
        out[tag] = (cv_score(km, X, y) if m == 1 else None, km, m, n_on)
    gscn.SplatField.lin_support = None
    gscn.WINDOW_CHECK_DOWN = gscn.WINDOW_CHECK_UP = False
    pick = "A" if len(out) == 1 or None in (out["A"][0], out["B"][0]) else min(out, key=lambda k: out[k][0])
    _, km, m, n_on = out[pick]
    return km, m, dict(pick=pick, n_on=n_on, cv={k: v[0] for k, v in out.items()}, m={k: v[2] for k, v in out.items()},
                       variants={k: v[1] for k, v in out.items()})


if __name__ == "__main__":
    system, n, ic = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    tr_all, va_all, te = budget_data.load(system, ic)
    tr, va, te = tr_all[:n].astype(np.float64), va_all[:max(250, n // 4)].astype(np.float64), te.astype(np.float64)
    t = np.arange(32, len(te) - 1)
    y = te[t + 1]

    def score(predict, m):
        e = (np.asarray(predict(np.stack([te[t - j] for j in range(m)], 1))).reshape(-1) - y) ** 2
        ev = evaluate(lambda H: predict(H[:, ::-1][:, :m]), te)
        return dict(mse=float(e.mean()), median=float(np.median(e)), unexpl20=1 - ev["cum_r2"][19], m=m)

    t0 = time.time()
    km, m, info = fit_candidate(tr, va, log=lambda s: print(s, flush=True) if "window check" in s else None)
    res = dict(system=system, n=n, ic=ic, pick=info["pick"], cv=info["cv"], time=time.time() - t0)
    for k, v in info["variants"].items():
        res[f"variant {k}"] = score(v.predict, info["m"][k])
    res["candidate"] = dict(n_on=info["n_on"], **score(km.predict, m))
    for nm, short in (("S-map (Sugihara)", "S-map"), ("Farmer-Sidorowich local polynomial", "local polynomial")):
        model, mm, _ = own_window(nm, tr, va, lambda s: None)
        res[short] = score(model.predict, mm)
    print(system, n, f"ic{ic} pick {res['pick']} (cv {info['cv']})  " + "  ".join(
        f"{k}: {v['mse']:.2e} (m={v['m']}, 1-R2(20) {v['unexpl20']:.1e})" for k, v in res.items() if isinstance(v, dict) and "mse" in v), flush=True)
    json.dump(res, open(os.path.join(REPO, "results", "improve", f"candidate_{system}_{n}_ic{ic}.json"), "w"), indent=1, default=float)
