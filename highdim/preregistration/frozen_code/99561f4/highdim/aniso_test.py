"""Isotropic vs anisotropic splats on the full d-delay window of the generalized Lozi / Henon map (no lag selection),
and on the lagged pair for reference. Same splat centres; coefficients refitted. Validation and test one-step MSE.

    python highdim/aniso_test.py <henon|lozi> <d> <n> [power ...]
"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.dirname(HERE)]
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import numpy as np
import gen_maps, ladder as L
import aniso as A

kind, d, n = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
powers = [float(p) for p in sys.argv[4:]] or [0.5, 1.0]
tr, va, te = gen_maps.load(kind, d, 0)
tr, va = tr[:n], va[:max(250, n // 4)]
lags = [d - 2, d - 1] if os.environ.get("LAGS") == "true" else list(range(d))
t, tv = np.arange(L.LMAX, len(tr) - 1), np.arange(L.LMAX, len(va) - 1)
X, y, Xv, yv = L.lagged(tr, lags, t), tr[t + 1], L.lagged(va, lags, tv), va[tv + 1]
tt = np.arange(L.T0, len(te) - 1)
Xt, yt = L.lagged(te, lags, tt), te[tt + 1]
base = L.splat_on(tr, va, lags).f
ev = lambda f, Z, z: float(np.mean((np.asarray(f.predict(Z)).reshape(-1) - z) ** 2))
print(f"{kind} d={d} n={n} isotropic, full window: val {ev(base, Xv, yv):.2e} test {ev(base, Xt, yt):.2e} splats {len(base.mu)}", flush=True)
for p in powers:
    g = A.make_opg(base, X, y, power=p)
    g.fit(X, y)
    g.guard = False
    print(f"{kind} d={d} n={n} gradient-aware (power {p}): val {ev(g, Xv, yv):.2e} test {ev(g, Xt, yt):.2e}  "
          f"median axis ratio max/min {np.median(g.R.max(1) / g.R.min(1)):.1f}", flush=True)
for p in []:
    g = A.make_aniso(base, X, power=p)
    g.fit(X, y)
    g.guard = False
    print(f"{kind} d={d} n={n} anisotropic (power {p}): val {ev(g, Xv, yv):.2e} test {ev(g, Xt, yt):.2e}  "
          f"median axis ratio max/min {np.median(g.R.max(1) / g.R.min(1)):.1f}", flush=True)
