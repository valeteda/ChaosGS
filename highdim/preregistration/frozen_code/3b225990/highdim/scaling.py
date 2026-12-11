"""Learning curve on Lozi (development IC 0, true lags) for the kink-band theory: a local polynomial's MSE should fall as
n^{-3/D} with D = 2 selected inputs (n^{-3/2}); HD-CGS v0 (frozen rule) at the small sizes.
    python highdim/scaling.py <d>"""
import os, sys, json, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np
import ladder as L, gen_maps
from confirm_v0 import hdcgs_v0  # noqa: guarded below
from baselines_local import fit_validated_adaptive, classical_candidates

OUT = os.path.join(HERE, "results", "scaling.jsonl")
d = int(sys.argv[1])
tr0, va0, te = gen_maps.load("lozi", d, 0)
lags = [d - 2, d - 1]
for n in (1000, 3000, 10_000, 30_000, 100_000, 300_000):
    tr, va = tr0[:n], va0[:max(250, n // 4)]
    t, tv = np.arange(L.LMAX, len(tr) - 1), np.arange(L.LMAX, len(va) - 1)
    res = dict(kind="lozi", d=d, n=n)
    for meth, nm in (("lp_sel", "Farmer-Sidorowich local polynomial"), ("smap_sel", "S-map (Sugihara)")):
        t0 = time.time()
        cands = [c for c in classical_candidates(2)[nm] if getattr(c, "k", 0) < len(t) - 1]
        _, g, _ = fit_validated_adaptive(cands, 2, L.lagged(tr, lags, t), tr[t + 1], L.lagged(va, lags, tv), va[tv + 1],
                                         log=lambda s: None)
        res[meth] = dict(L.score(L.OnLags(g, lags), te), seconds=time.time() - t0)
    if n <= 30_000:
        t0 = time.time()
        f, k = hdcgs_v0(tr, va, lags)
        res["hdcgs_v0"] = dict(L.score(f, te), kept=k, seconds=time.time() - t0)
    print(f"SCALING lozi d={d} n={n}: " + "  ".join(f"{m} {res[m]['mse']:.2e}" for m in ("hdcgs_v0", "lp_sel", "smap_sel") if m in res), flush=True)
    with open(OUT, "a") as fh:
        fh.write(json.dumps(res) + "\n")
