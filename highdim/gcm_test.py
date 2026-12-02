"""HD-CGS on globally coupled networks: dense high-dimensional chaos.

Three networks of N = 16 sites, every site observed (the state is Markov, so the inputs of site i's next value are the
N current values), from most to least structure:
  gcm_logistic  Kaneko's globally coupled logistic maps, x_i' = (1-e) f(x_i) + e/N sum_j f(x_j), f(x) = 1 - 1.95 x^2,
                e = 0.1. Dense, but a quadratic polynomial of all sites: a global polynomial represents it exactly.
  gcm_tent      the same with tent maps, f(x) = 1 - 1.9|x|: dense and kinked, but additive (a sum of one-site terms).
  rand_tent     a random dense network, x_i' = T((1-e) x_i + e sum_j W_ij x_j), T the same tent, e = 0.3, W_ij Gaussian
                with W_ii = 0 and each row scaled to sum_j |W_ij| = 1: every site depends on all others through one
                kinked function of a dense weighted sum. Not sparse, not additive, not local.
Data: float64 iteration, observed in float32; after a transient of 2000, 10^4 training, 2500 validation and 5000 test
states. Targets: sites 0 and 1.

Methods (on the same data, every choice on validation):
  exact          the true map on the float32 inputs (the floor)
  hdcgs          the noise-gated pool map rule on the N inputs: greedy input selection (local-linear validation, 10% rule, up to six
                 inputs), 12 hinged splat fields (caps 20/30/40 x seeds 0-3) with crease occlusion, filtered median, and
                 the noise gate with its wide pool
  lp, smap, lolimot, lolimotq   on HD-CGS's selected inputs
  lolimot_all    LOLIMOT on all N inputs
  poly_all       validated global polynomial of all N inputs (gscn.fit_trend: degree and ridge on validation)
  mlp_all        a ReLU network on all N inputs (sklearn, two hidden layers of 128, L-BFGS, the better of two seeds)

    python highdim/gcm_test.py <system> <site> [seed]   -> highdim/results/gcm_test.jsonl
Each seed gives the network W and the initial condition.
"""
import os as _os, sys as _sys
_sys.path += [_os.path.normpath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", _d)) for _d in ('src',)]
import os, sys, json, time
HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path[:0] = [HERE, REPO, os.path.join(REPO, "probes"), os.path.join(REPO, "prototypes")]
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import numpy as np
from scipy.spatial import cKDTree

N, TRANSIENT, NTR, NVA, NTE = 16, 2000, 10_000, 2500, 5000
OUT = os.environ.get("GCM_OUT") or os.path.join(HERE, "results", "gcm_test.jsonl")
CAPS, SEEDS = (20, 30, 40), (0, 1, 2, 3)
WIDE_K0, WIDE_CAP = (16, 32), 30


def tent(x):
    return 1 - 1.9 * np.abs(x)


def logistic(x):
    return 1 - 1.95 * x * x


def make(system, seed=0):
    rng = np.random.default_rng(seed)
    if system == "gcm_logistic":
        step = lambda x: 0.9 * logistic(x) + 0.1 * logistic(x).mean(-1, keepdims=True)
    elif system == "gcm_tent":
        step = lambda x: 0.9 * tent(x) + 0.1 * tent(x).mean(-1, keepdims=True)
    elif system == "rand_tent":
        W = rng.standard_normal((N, N)); np.fill_diagonal(W, 0); W /= np.abs(W).sum(1, keepdims=True)
        step = lambda x: tent(0.7 * x + 0.3 * x @ W.T)
    else:
        raise ValueError(system)
    return step


def generate(system, seed=0):
    step = make(system, seed)
    rng = np.random.default_rng(100 + seed)
    x = rng.uniform(-0.5, 0.5, N)
    T = TRANSIENT + NTR + NVA + NTE + 1
    S = np.empty((T, N))
    for t in range(T):
        S[t] = x; x = step(x)
    S = S[TRANSIENT:].astype(np.float32).astype(np.float64)
    return S, step


def loclin_val(X, y, Xv, yv, cols, k=20):
    _, nb = cKDTree(X[:, cols]).query(Xv[:, cols], k)
    p = np.empty(len(Xv))
    for i, ii in enumerate(nb):
        A = np.hstack([np.ones((k, 1)), X[ii][:, cols] - Xv[i, cols]])
        p[i] = np.linalg.lstsq(A, y[ii], rcond=None)[0][0]
    return float(np.mean((p - yv) ** 2))


def select_inputs(X, y, Xv, yv):
    chosen, best = [], np.inf
    while len(chosen) < 6:
        trials = {c: loclin_val(X, y, Xv, yv, chosen + [c]) for c in range(X.shape[1]) if c not in chosen}
        c = min(trials, key=trials.get)
        if trials[c] > 0.9 * best:
            break
        chosen, best = chosen + [c], trials[c]
    return sorted(chosen)


class OnCols:
    def __init__(self, f, cols):
        self.f, self.cols = f, cols

    def predict(self, X):
        return np.asarray(self.f.predict(np.atleast_2d(X)[:, self.cols])).reshape(-1)


class Median:
    def __init__(self, ms):
        self.ms = ms

    def predict(self, X):
        return np.median(np.stack([m.predict(X) for m in self.ms], 1), 1)


def hinged(X, y, Xv, yv, seed, cap, K0=None):
    import gscn, probe_candidate, crease
    from bench_common import GSCN_CONFIG
    orig = gscn.transition_network_init
    if K0 is not None:
        gscn.transition_network_init = lambda X_, y_, n_nodes=None, K0_=None, seed=None, **kw: orig(
            X_, y_, n_nodes=min(128, K0), K0=K0, seed=seed)
    try:
        gscn.SEED = seed
        f = gscn.fit_splat_field(X, y, Xv, yv, GSCN_CONFIG["rounds"], max(16, len(X) // cap), lambda s: None, solver="auto")
        f.mark_support(X)
        probe_candidate.FALLBACK = False
        km, _ = probe_candidate._hinges(f, X, y, Xv, yv)
        km.mark_support(X)
    finally:
        gscn.transition_network_init = orig
    return crease.Occluded(km)


def hdcgs(Xs, y, Xvs, yv):
    """The noise-gated pool's map rule on given (selected) inputs: pool, occlusion, filter, median, noise gate + wide pool."""
    vm = lambda m: float(np.mean((m.predict(Xvs) - yv) ** 2))
    pool = [hinged(Xs, y, Xvs, yv, s, P) for P in CAPS for s in SEEDS]
    v = [vm(m) for m in pool]
    m2 = Median([m for m, vv in zip(pool, v) if vv <= 10 * min(v)])
    v2 = vm(m2)
    floor = float(np.mean(np.spacing(np.abs(yv.astype(np.float32))).astype(np.float64) ** 2) / 12)
    info = dict(val_v2=v2, gate_open=bool(v2 > 1000 * floor), wide_chosen=False)
    if info["gate_open"]:
        wide = [hinged(Xs, y, Xvs, yv, s, WIDE_CAP, K0) for K0 in WIDE_K0 for s in SEEDS]
        vw = [vm(m) for m in wide]
        mw = Median([m for m, vv in zip(wide, vw) if vv <= 10 * min(vw)])
        info["val_wide"] = vm(mw)
        if info["val_wide"] < v2:
            info["wide_chosen"] = True
            return mw, info
    return m2, info


def main(system, site, seed=0):
    S, step = generate(system, seed)
    X, Y = S[:-1], S[1:, site]
    tr, va = slice(0, NTR), slice(NTR, NTR + NVA)
    te = slice(NTR + NVA, NTR + NVA + NTE)
    Xtr, ytr, Xva, yva, Xte, yte = X[tr], Y[tr], X[va], Y[va], X[te], Y[te]
    mse = lambda p: float(np.mean((np.asarray(p).reshape(-1) - yte) ** 2))
    res = dict(system=system, site=site, seed=seed, N=N, n=NTR, series_var=float(np.var(yte)),
               exact=mse(step(Xte)[:, site]))
    t0 = time.time()
    cols = select_inputs(Xtr, ytr, Xva, yva)
    res["selected"] = cols
    m, info = hdcgs(Xtr[:, cols], ytr, Xva[:, cols], yva)
    res["hdcgs"] = mse(m.predict(Xte[:, cols])); res["hdcgs_info"] = info; res["hdcgs_seconds"] = time.time() - t0
    print(f"{system} site {site}: selected {cols}  hdcgs {res['hdcgs']:.3e}  exact {res['exact']:.3e}", flush=True)
    import lolimot
    from hd_select import fit_validated_adaptive
    from baselines_local import classical_candidates
    for key, nm in (("lp", "Farmer-Sidorowich local polynomial"), ("smap", "S-map (Sugihara)")):
        cands = [c for c in classical_candidates(len(cols))[nm] if getattr(c, "k", 0) < NTR - 1]
        _, g, _ = fit_validated_adaptive(cands, len(cols), Xtr[:, cols], ytr, Xva[:, cols], yva, log=lambda s: None)
        res[key] = mse(g.predict(Xte[:, cols]))
    for deg, key in ((1, "lolimot"), (2, "lolimotq")):
        res[key] = mse(lolimot.Lolimot(degree=deg).fit(Xtr[:, cols], ytr, Xva[:, cols], yva).predict(Xte[:, cols]))
    res["lolimot_all"] = mse(lolimot.Lolimot(degree=1).fit(Xtr, ytr, Xva, yva).predict(Xte))
    from gscn import fit_trend
    tfit = fit_trend(Xtr, ytr, Xva, yva, log=lambda s: None)
    if tfit is not None:
        res["poly_all"] = mse(tfit[2].predict(Xte)); res["poly_degree"] = tfit[1]
    from sklearn.neural_network import MLPRegressor
    best = None
    for s in (0, 1):
        net = MLPRegressor(hidden_layer_sizes=(128, 128), activation="relu", solver="lbfgs", max_iter=3000, tol=1e-12, random_state=s).fit(Xtr, ytr)
        v = float(np.mean((net.predict(Xva) - yva) ** 2))
        if best is None or v < best[0]:
            best = (v, net)
    res["mlp_all"] = mse(best[1].predict(Xte))
    res["seconds"] = time.time() - t0
    keys = [k for k in ("hdcgs", "lp", "smap", "lolimot", "lolimotq", "lolimot_all", "poly_all", "mlp_all") if k in res]
    b = min(res[k] for k in keys)
    print(f"{system} site {site}: selected {cols} | exact {res['exact']:.2e} | " +
          "  ".join(f"{k} {res[k]:.2e}{'*' if res[k] <= 1.05 * b else ''}" for k in keys), flush=True)
    with open(OUT, "a") as fh:
        fh.write(json.dumps(res) + "\n")


if __name__ == "__main__":
    if sys.argv[1] == "check":
        for s in ("gcm_logistic", "gcm_tent", "rand_tent"):
            S, step = generate(s)
            from chaos_data_extra import lyapunov_lattice
            lam = lyapunov_lattice(lambda x: step(np.asarray(x, np.float64)), S[-1], n_steps=3000, transient=200)
            print(s, "range", S.min().round(3), S.max().round(3), "site spread", S.std(1).mean().round(3),
                  "lambda_max", round(lam, 3))
    else:
        main(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]) if len(sys.argv) > 3 else 0)
