"""LOLIMOT and LOLIMOT-Q (lolimot.py) on the high-dimensional maps, given the same selected delays as the local
polynomial and the S-map in the HD-CGS tables (rule v0: the selected delays; v1: the selected delays with dilation). Nothing is chosen on test.

    python highdim/lolimot_hd.py KIND PAR RULE IC [IC ...]     # KIND lozi|henon|mg, RULE v0|v1
    -> highdim/results/lolimot_hd.jsonl"""
import os as _os, sys as _sys
_sys.path += [_os.path.normpath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", _d)) for _d in ('src',)]
import os, sys, json, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.dirname(HERE)]
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import numpy as np
import ladder as L, gen_maps, gen_mg, lolimot
import run_learning_curve as RLC

OUT = os.path.join(HERE, "results", "lolimot_hd.jsonl")
kind, par, rule = sys.argv[1], int(sys.argv[2]), sys.argv[3]
if kind == "mg":
    L.LMAX, L.T0 = par + 6, par + 20
else:
    L.LMAX, L.T0 = max(25, par + 5), max(40, par + 20)
RLC.HIST = max(RLC.HIST, L.LMAX)

for ic in map(int, sys.argv[4:]):
    tr, va, te = gen_mg.load(par, ic) if kind == "mg" else gen_maps.load(kind, par, ic)
    tr, va = tr[:10_000], va[:2500]
    lags = L.select_lags(tr, va)
    if rule == "v1":
        from dilate_test_core import locquad_val
        cur = sorted(lags)
        e = locquad_val(tr, va, cur)
        while len(cur) < 8:
            cands = [c for c in sorted({l + s for l in cur for s in (-1, 1)} - set(cur)) if 0 <= c < L.LMAX]
            if not cands:
                break
            sc = {c: locquad_val(tr, va, sorted(cur + [c])) for c in cands}
            c = min(sc, key=sc.get)
            if sc[c] > 0.98 * e:
                break
            cur, e = sorted(cur + [c]), sc[c]
        lags = cur
    t, tv = np.arange(L.LMAX, len(tr) - 1), np.arange(L.LMAX, len(va) - 1)
    X, y, Xv, yv = L.lagged(tr, lags, t), tr[t + 1], L.lagged(va, lags, tv), va[tv + 1]
    res = dict(kind=kind, par=par, ic=ic, rule=rule, lags=lags, n=10_000)
    for deg, key in ((1, "lolimot_sel"), (2, "lolimotq_sel")):
        t0 = time.time()
        m = lolimot.Lolimot(degree=deg).fit(X, y, Xv, yv)
        res[key] = dict(L.score(L.OnLags(m, lags), te), models=m.n_models, capped=m.capped, val=float(m.val_mse), seconds=time.time() - t0)
    print(f"LOLIMOT {kind} {par} {rule} ic={ic} lags {lags}: lin {res['lolimot_sel']['mse']:.2e} ({res['lolimot_sel']['models']}) "
          f"quad {res['lolimotq_sel']['mse']:.2e} ({res['lolimotq_sel']['models']})", flush=True)
    with open(OUT, "a") as fh:
        fh.write(json.dumps(res) + "\n")
