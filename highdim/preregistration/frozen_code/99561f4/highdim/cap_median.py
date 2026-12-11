"""Pointwise median over a cap x seed pool of hinged splat fields on the selected lags (Lozi, n = 10^4).
Membership is decided on validation only: keep the fits whose validation MSE is within a factor 10 of the best."""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np
import ladder as L, gen_maps

for d in map(int, sys.argv[1:]):
    tr, va, te = gen_maps.load("lozi", d, 0)
    tr, va = tr[:10_000], va[:2500]
    lags = [d - 2, d - 1]
    tv, tt = np.arange(L.LMAX, len(va) - 1), np.arange(L.T0, len(te) - 1)
    Hv, Ht = (np.stack([s[t - j] for j in range(d)], 1) for s, t in ((va, tv), (te, tt)))
    pool = []
    for P in (20, 30, 40):
        for seed in (0, 1, 2, 3):
            g, _ = L.hinge_on(tr, va, L.splat_on(tr, va, lags, seed, P))
            v = np.mean((g.predict(Hv) - va[tv + 1]) ** 2)
            pool.append((v, P, seed, g))
            print(f"d={d} P {P} seed {seed}: val {v:.2e}", flush=True)
    best = min(p[0] for p in pool)
    keep = [p for p in pool if p[0] <= 10 * best]
    for name, ms in (("best-val single", [min(pool, key=lambda p: p[0])]), ("median of kept", keep), ("median of all", pool)):
        M = L.Median([p[3] for p in ms])
        v = np.mean((M.predict(Hv) - va[tv + 1]) ** 2); e = np.mean((M.predict(Ht) - te[tt + 1]) ** 2)
        print(f"d={d} RESULT {name} ({len(ms)} fits): val {v:.2e} test {e:.2e}", flush=True)
