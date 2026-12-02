"""Reduction components for networks with global coupling (the globally coupled networks of gcm_test.py).

In the language of parallel computing, a lattice's update needs a halo exchange with neighbours, which HD-CGS's
stencil and additive components cover; a globally coupled network's update needs a REDUCTION over all sites, which
they do not. Two reduction components, both fitted in closed form like every splat field:

  meanfield   y_i = h(x_i) + (1/N) sum_j g(x_j): a local term plus the mean of a learned one-site function over the
              network (an all-reduce of g). h and g are 1-D splat fields on the same geometry (the splats of a 1-D
              field fitted to the pooled sites), shared by all sites; their coefficients are solved jointly by one
              least-squares problem, since the model is linear in both; the geometry is then refitted to the
              residual of the reduction and the solve repeated (SWEEPS times).
  projection  y_i = H(a_i . x): a weighted reduction (a projection of the whole state) followed by a 1-D function,
              per site. The direction comes from principal Hessian directions (Li 1992; a kink |a . x| shows as
              curvature along a) or ordinary least squares, refined by Levenberg-Marquardt on a one-hinge model
              c0 + c1 u + c2 |u - k|; H is then a hinged 1-D splat field on u.

    python highdim/reduction.py <gcm_logistic|gcm_tent|rand_tent> <site> [seed]      
"""
import os as _os, sys as _sys
_sys.path += [_os.path.normpath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", _d)) for _d in ('src',)]
import json, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path[:0] = [HERE, REPO, os.path.join(REPO, "probes"), os.path.join(REPO, "prototypes")]
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import numpy as np
from scipy import sparse

SWEEPS = 3
MAX_POOL = 60_000          # pooled (time, site) rows for the shared 1-D geometry


def _field_1d(x, y, xv, yv, seed=0):
    import gscn
    from bench_common import GSCN_CONFIG
    gscn.SEED = seed
    f = gscn.fit_splat_field(x[:, None], y, xv[:, None], yv, GSCN_CONFIG["rounds"], 2000, lambda s: None, solver="global")
    f.trend = None
    return f


def _phi(f, x):
    idx, F, a = f._local(np.asarray(x, np.float64).reshape(-1, 1))
    return f._design(idx, F, a)                                # sparse (n, K p)


class MeanField:
    """y_i(t) = Phi(x_i(t)) a + mean_j Phi(x_j(t)) c, Phi the design of a 1-D splat field."""
    def __init__(self, f, a, c):
        self.f, self.a, self.c = f, a, c

    def predict_all(self, X):                                  # X (T, N) -> (T, N)
        T, N = X.shape
        P = _phi(self.f, X.reshape(-1))
        local = (P @ self.a).reshape(T, N)
        red = (P @ self.c).reshape(T, N).mean(1, keepdims=True)
        return local + red


def _solve(f, X, Y, ridge=1e-12):
    """Joint least squares for (a, c) on all (t, i) rows of X, Y (T, N)."""
    T, N = X.shape
    P = _phi(f, X.reshape(-1)).tocsr()
    K = P.shape[1]
    # mean over sites of each time's rows: Pbar(t) = (1/N) sum_i P(t, i)
    S = sparse.kron(sparse.identity(T, format="csr"), np.ones((1, N)) / N, format="csr")
    Pm = S @ P                                                  # (T, K)
    Pbar = sparse.kron(Pm, np.ones((N, 1)), format="csr")      # repeated for each site's row
    A = sparse.hstack([P, Pbar], format="csr")
    y = Y.reshape(-1)
    G = (A.T @ A).toarray(); b = A.T @ y
    sc = np.sqrt(np.maximum(np.diag(G), 1e-300))
    Gs = G / np.outer(sc, sc)
    w = np.linalg.lstsq(Gs + ridge * np.eye(len(Gs)), b / sc, rcond=None)[0] / sc
    return w[:K], w[K:]


def fit_meanfield(X, Y, Xv, Yv, log=print):
    """X, Y (T, N): states and next states of all sites; returns (model, validation MSE per sweep)."""
    T, N = X.shape
    rng = np.random.default_rng(0)
    rows = rng.choice(T * N, min(MAX_POOL, T * N), replace=False)
    rv = rng.choice(Xv.size, min(MAX_POOL // 4, Xv.size), replace=False)
    target = Y.copy(); hist = []; best = None
    for sw in range(SWEEPS):
        tv = Yv if sw == 0 else Yv - red_v
        f = _field_1d(X.reshape(-1)[rows], target.reshape(-1)[rows], Xv.reshape(-1)[rv], tv.reshape(-1)[rv])
        a, c = _solve(f, X, Y)
        m = MeanField(f, a, c)
        v = float(np.mean((m.predict_all(Xv) - Yv) ** 2)); hist.append(v)
        log(f"    meanfield sweep {sw}: {len(f.mu)} splats, validation MSE {v:.3e}")
        if best is None or v < best[0]:
            best = (v, m)
        P = _phi(f, X.reshape(-1)); Pv = _phi(f, Xv.reshape(-1))
        red = (P @ c).reshape(T, N).mean(1, keepdims=True)
        red_v = (Pv @ c).reshape(Xv.shape).mean(1, keepdims=True)
        target = Y - red                                       # the next geometry fits the local part
    return best[1], hist


class Projection:
    def __init__(self, a, H):
        self.a, self.H = a, H

    def predict(self, X):
        return np.asarray(self.H.predict((X @ self.a)[:, None])).reshape(-1)


def fit_projection(X, y, Xv, yv, log=print):
    """Weighted reduction for one site: direction from pHd / OLS, refined on a one-hinge model, then a hinged 1-D splat
    field on the projection, chosen on validation."""
    from scipy.optimize import least_squares
    mu, sd = X.mean(0), X.std(0) + 1e-12
    Z = (X - mu) / sd
    yc = y - y.mean()
    ols = np.linalg.lstsq(Z, yc, rcond=None)[0]
    M = (Z * yc[:, None]).T @ Z / len(Z)                       # principal Hessian directions
    ev, V = np.linalg.eigh(M)
    cands = [ols / max(np.linalg.norm(ols), 1e-300)] + [V[:, i] for i in np.argsort(-np.abs(ev))[:2]]
    fits = []
    for a0 in cands:
        def resid(p):
            a = p[:-4]; u = Z @ a
            return p[-4] + p[-3] * u + p[-2] * np.abs(u - p[-1]) - y
        p0 = np.concatenate([a0, [y.mean(), 0.0, -1.0, 0.0]])
        try:
            sol = least_squares(resid, p0, method="lm", max_nfev=400)
        except Exception:
            continue
        a = sol.x[:-4] / sd                                    # direction in the original coordinates
        a /= max(np.linalg.norm(a), 1e-300)
        u, uv = X @ a, Xv @ a
        H = _field_1d(u, y, uv, yv)
        try:
            import probe_candidate, crease
            probe_candidate.FALLBACK = False
            H.mark_support(u[:, None])
            km, _ = probe_candidate._hinges(H, u[:, None], y, uv[:, None], yv)
            km.mark_support(u[:, None])
            H = crease.Occluded(km)
        except Exception as e:
            log(f"    projection: hinge step skipped ({type(e).__name__})")
        m = Projection(a, H)
        v = float(np.mean((m.predict(Xv) - yv) ** 2))
        log(f"    projection candidate: validation MSE {v:.3e}")
        fits.append((v, m))
    return min(fits, key=lambda t: t[0])


def main(system, site, seed=0):
    import gcm_test as G
    S, step = G.generate(system, seed)
    tr, va, te = S[:G.NTR + 1], S[G.NTR:G.NTR + G.NVA + 1], S[G.NTR + G.NVA:]
    X, Y, Xv, Yv, Xt, Yt = tr[:-1], tr[1:], va[:-1], va[1:], te[:-1], te[1:]
    res = dict(system=system, site=site, seed=seed, dev=True)
    res["exact"] = float(np.mean((np.asarray(step(Xt))[:, site] - Yt[:, site]) ** 2))
    t0 = time.time()
    mf, hist = fit_meanfield(X, Y, Xv, Yv)
    res["meanfield"] = dict(test=float(np.mean((mf.predict_all(Xt)[:, site] - Yt[:, site]) ** 2)), val_hist=hist,
                            seconds=time.time() - t0)
    t0 = time.time()
    vp, pr = fit_projection(X, Y[:, site], Xv, Yv[:, site])
    res["projection"] = dict(test=float(np.mean((pr.predict(Xt) - Yt[:, site]) ** 2)), val=vp, seconds=time.time() - t0)
    print("REDUCTION", json.dumps(res), flush=True)
    with open(os.path.join(HERE, "results", "reduction_dev.jsonl"), "a") as fh:
        fh.write(json.dumps(res) + "\n")


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]) if len(sys.argv) > 3 else 0)
