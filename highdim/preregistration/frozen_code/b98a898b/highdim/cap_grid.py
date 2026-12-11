"""Sensitivity of the hinged splats on the selected lags to the splat cap (min points per splat) and the seed, Lozi
n = 10^4. Validation and test (test for diagnosis only; any choice is made on validation)."""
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
    for P in (20, 30, 40, 50):
        for seed in (0, 1):
            g, n_on = L.hinge_on(tr, va, L.splat_on(tr, va, lags, seed, P))
            v = np.mean((g.predict(Hv) - va[tv + 1]) ** 2); e = np.mean((g.predict(Ht) - te[tt + 1]) ** 2)
            print(f"d={d} min_points {P} seed {seed}: val {v:.2e} test {e:.2e} splats {len(g.f.mu)} hinges {n_on}", flush=True)
