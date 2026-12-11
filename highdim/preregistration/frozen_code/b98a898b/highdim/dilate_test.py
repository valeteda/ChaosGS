"""Development test of delay dilation (candidate for HD-CGS v1): after greedy selection, add a selected delay's
neighbour (l - 1 or l + 1) while it lowers the local-linear validation error by >= 2%. Compared with v0 selection on
development data only: Mackey-Glass ICs 10, 11 (new development ICs) and Lozi d = 20 IC 0.
    python highdim/dilate_test.py mg <tau> <ic> ... | lozi <d> <ic> ..."""
import os, sys, json
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np
import ladder as L, gen_mg, gen_maps
import confirm_v0 as C
import run_learning_curve as RLC

OUT = os.path.join(HERE, "results", "dilate_dev.jsonl")


SCORER = os.environ.get("DILATE_SCORER", "linear")


def locquad_val(tr, va, lags, k=50):
    """Validation MSE of a local quadratic (k neighbours) on the given lags: resolves smaller gains than local-linear."""
    from scipy.spatial import cKDTree
    t, tv = np.arange(L.LMAX, len(tr) - 1), np.arange(L.LMAX, len(va) - 1)
    X, y, Xv, yv = L.lagged(tr, lags, t), tr[t + 1], L.lagged(va, lags, tv), va[tv + 1]
    _, nb = cKDTree(X).query(Xv, k)
    iu = np.triu_indices(X.shape[1])
    p = np.empty(len(Xv))
    for i, (q, ii) in enumerate(zip(Xv, nb)):
        U = X[ii] - q
        A = np.hstack([np.ones((k, 1)), U, (U[:, :, None] * U[:, None, :])[:, iu[0], iu[1]]])
        p[i] = np.linalg.lstsq(A, y[ii], rcond=None)[0][0]
    return float(np.mean((p - yv) ** 2))


def dilate(tr, va, lags, gain=0.98):
    score = locquad_val if SCORER == "quad" else L.loclin_val
    cur = sorted(lags)
    e = score(tr, va, cur)
    while len(cur) < 8:
        cands = sorted({l + s for l in cur for s in (-1, 1)} - set(cur))
        cands = [c for c in cands if 0 <= c < L.LMAX]
        if not cands:
            break
        tr_ = {c: score(tr, va, sorted(cur + [c])) for c in cands}
        c = min(tr_, key=tr_.get)
        if tr_[c] > gain * e:
            break
        cur, e = sorted(cur + [c]), tr_[c]
    return cur


kind, par = sys.argv[1], int(sys.argv[2])
if kind == "mg":
    L.LMAX, L.T0 = par + 6, par + 20
else:
    L.LMAX, L.T0 = max(25, par + 5), max(40, par + 20)
RLC.HIST = max(RLC.HIST, L.LMAX)
for ic in map(int, sys.argv[3:]):
    tr, va, te = gen_mg.load(par, ic) if kind == "mg" else gen_maps.load("lozi", par, ic)
    tr, va = tr[:10_000], va[:2500]
    v0 = L.select_lags(tr, va)
    v1 = dilate(tr, va, v0)
    res = dict(kind=kind, par=par, ic=ic, lags_v0=v0, lags_v1=v1, scorer=SCORER)
    f0, _ = C.hdcgs_v0(tr, va, v0)
    res["v0"] = L.score(f0, te)
    if v1 != v0:
        f1, _ = C.hdcgs_v0(tr, va, v1)
        res["v1"] = L.score(f1, te)
    else:
        res["v1"] = res["v0"]
    print(f"DILATE[{SCORER}] {kind} {par} ic={ic}: v0 {v0} {res['v0']['mse']:.2e}   v1 {v1} {res['v1']['mse']:.2e}", flush=True)
    with open(OUT, "a") as fh:
        fh.write(json.dumps(res) + "\n")
