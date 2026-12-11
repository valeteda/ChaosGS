"""The frozen HD-CGS v0 rule (confirm_v0.py) on generalised Lozi / Henon maps of dimension 50 and 100, fresh ICs.
The only change: the delay window grows to L = d + 5 (the relevant delays are d-2, d-1), and the test windows start
at L + 15. n = 10^4.     python highdim/highd_maps.py <kind> <d> <ic> [<ic> ...]"""
import os, sys, json, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np
import ladder as L, gen_maps
import confirm_v0 as C
from baselines_local import classical_candidates

kind, d = sys.argv[1], int(sys.argv[2])
L.LMAX, L.T0 = d + 5, d + 20
import run_learning_curve as RLC  # its 5-step evaluator keeps HIST past values; a model at d >= 50 needs d of them
RLC.HIST = max(RLC.HIST, L.LMAX)
OUT = os.path.join(HERE, "results", "highd_maps.jsonl")
for ic in map(int, sys.argv[3:]):
    tr, va, te = gen_maps.load(kind, d, ic)
    tr, va = tr[:10_000], va[:2500]
    t0 = time.time()
    lags = L.select_lags(tr, va)
    res = dict(kind=kind, d=d, ic=ic, n=10_000, lags=lags, select_seconds=time.time() - t0)
    t0 = time.time()
    f, k = C.hdcgs_v0(tr, va, lags)
    res["hdcgs_v0"] = dict(L.score(f, te), kept=k, seconds=time.time() - t0)
    t, tv = np.arange(L.LMAX, len(tr) - 1), np.arange(L.LMAX, len(va) - 1)
    for meth, nm in (("lp_sel", "Farmer-Sidorowich local polynomial"), ("smap_sel", "S-map (Sugihara)")):
        cands = [c for c in classical_candidates(len(lags))[nm] if getattr(c, "k", 0) < len(t) - 1]
        _, g, _ = C.fit_validated_adaptive(cands, len(lags), L.lagged(tr, lags, t), tr[t + 1], L.lagged(va, lags, tv), va[tv + 1],
                                           log=lambda s: None)
        res[meth] = dict(L.score(L.OnLags(g, lags), te))
    print(f"HIGHD {kind} d={d} ic={ic} lags {lags}: " + "  ".join(f"{m} {res[m]['mse']:.2e}/{res[m]['unexpl5']:.2e}" for m in ("hdcgs_v0", "lp_sel", "smap_sel")), flush=True)
    with open(OUT, "a") as fh:
        fh.write(json.dumps(res) + "\n")
