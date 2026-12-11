"""Frozen HD-CGS v0 (delay selection + validation-filtered median of hinged splat fields) on Mackey-Glass, vs LP_sel /
S-map_sel on the selected delays; delay window L = tau + 6. IC 0 development, ICs 1-2 fresh. n = 10^4.
    python highdim/mg_run.py <tau> <ic> [<ic> ...]"""
import os, sys, json, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np
import ladder as L, gen_mg
import confirm_v0 as C
from baselines_local import classical_candidates

tau = int(sys.argv[1])
L.LMAX, L.T0 = tau + 6, tau + 20
import run_learning_curve as RLC  # 5-step evaluator history must cover the delay window
RLC.HIST = max(RLC.HIST, L.LMAX)
OUT = os.path.join(HERE, "results", "mg.jsonl")
for ic in map(int, sys.argv[2:]):
    tr, va, te = gen_mg.load(tau, ic)
    tr, va = tr[:10_000], va[:2500]
    lags = L.select_lags(tr, va)
    res = dict(system="mackey-glass", tau=tau, ic=ic, n=10_000, lags=lags)
    t0 = time.time()
    f, k = C.hdcgs_v0(tr, va, lags)
    res["hdcgs_v0"] = dict(L.score(f, te), kept=k, seconds=time.time() - t0)
    t, tv = np.arange(L.LMAX, len(tr) - 1), np.arange(L.LMAX, len(va) - 1)
    for meth, nm in (("lp_sel", "Farmer-Sidorowich local polynomial"), ("smap_sel", "S-map (Sugihara)")):
        cands = [c for c in classical_candidates(len(lags))[nm] if getattr(c, "k", 0) < len(t) - 1]
        _, g, _ = C.fit_validated_adaptive(cands, len(lags), L.lagged(tr, lags, t), tr[t + 1], L.lagged(va, lags, tv), va[tv + 1],
                                           log=lambda s: None)
        res[meth] = dict(L.score(L.OnLags(g, lags), te))
    print(f"MG tau={tau} ic={ic} lags {lags}: " + "  ".join(f"{m} {res[m]['mse']:.2e}/{res[m]['unexpl5']:.2e}" for m in ("hdcgs_v0", "lp_sel", "smap_sel")), flush=True)
    with open(OUT, "a") as fh:
        fh.write(json.dumps(res) + "\n")
