"""Generalized Henon / Lozi ladder (highdim playground, exploratory). The scalar series obeys
x_{t+1} = F(x_{t-d+2}, x_{t-d+1}); methods, all on training + validation data only:

  exact     the true map on the float32 readings (the floor)
  oracle    ChaosSplat (gscn.fit_splat_field, paper settings) on the two true lags -- what perfect lag selection gives
  select    greedy forward lag selection (lags 0..LMAX; each step adds the lag that most lowers the validation MSE of a
            local linear fit on the chosen lags, K = 20 neighbours; stop when no lag lowers it by 10%), then ChaosSplat
            on the selected lags
  the dilated rule        ChaosSplat as in the paper (gscn.train: window search up to 16 consecutive delays)
  poly      validated global polynomial (gscn.fit_trend) on the d-delay window
  lp, smap  local polynomial and S-map on their own validated windows (run_heldout.own_window)

Scores: one-step test MSE (targets from index 40), 1 - R^2 over 5 closed-loop steps.

    python highdim/ladder.py <henon|lozi> <d> <n> [methods...]
"""
import os as _os, sys as _sys
_sys.path += [_os.path.normpath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", _d)) for _d in ('src',)]
import json, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path[:0] = [REPO, HERE, os.path.join(REPO, "probes")]
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import numpy as np
from scipy.spatial import cKDTree
import gen_maps
import gscn
from bench_common import GSCN_CONFIG

LMAX, K, T0 = 25, 20, 40
OUT = os.path.join(HERE, "results")


def lagged(s, lags, t):
    return np.stack([s[t - l] for l in lags], 1)


class OnLags:
    def __init__(self, f, lags):
        self.f, self.lags, self.m = f, lags, max(lags) + 1

    def predict(self, H):  # H rows: x_t, x_{t-1}, ...
        return np.asarray(self.f.predict(np.atleast_2d(H)[:, self.lags])).reshape(-1)


def loclin_val(tr, va, lags):
    t, tv = np.arange(LMAX, len(tr) - 1), np.arange(LMAX, len(va) - 1)
    X, y, Xv, yv = lagged(tr, lags, t), tr[t + 1], lagged(va, lags, tv), va[tv + 1]
    _, nb = cKDTree(X).query(Xv, K)
    p = np.empty(len(Xv))
    for i, (q, ii) in enumerate(zip(Xv, nb)):
        A = np.hstack([np.ones((K, 1)), X[ii] - q])
        p[i] = np.linalg.lstsq(A, y[ii], rcond=None)[0][0]
    return float(np.mean((p - yv) ** 2))


def select_lags(tr, va):
    chosen, best = [], np.inf
    while len(chosen) < 6:
        trials = {l: loclin_val(tr, va, chosen + [l]) for l in range(LMAX) if l not in chosen}
        l = min(trials, key=trials.get)
        if trials[l] > 0.9 * best:
            break
        chosen, best = chosen + [l], trials[l]
    return sorted(chosen)


def splat_on(tr, va, lags, seed=0, min_points=None):
    """min_points: at most len(train)/min_points splats (fewer, wider splats where data are thin)."""
    t, tv = np.arange(LMAX, len(tr) - 1), np.arange(LMAX, len(va) - 1)
    gscn.SEED = seed
    kmax = GSCN_CONFIG["Kmax"] if min_points is None else max(16, len(t) // min_points)
    f = gscn.fit_splat_field(lagged(tr, lags, t), tr[t + 1], lagged(va, lags, tv), va[tv + 1], GSCN_CONFIG["rounds"],
                             kmax, lambda s: None, solver="auto")
    f.mark_support(lagged(tr, lags, t))
    return OnLags(f, lags)


def hinge_on(tr, va, base):
    """The base pool's hinge step (validation, then training CV; one-sided rule; no fallback bound) on a splat field over lags."""
    sys.path.insert(0, os.path.join(REPO, "prototypes"))
    import probe_candidate
    probe_candidate.FALLBACK = False
    lags = base.lags
    t, tv = np.arange(LMAX, len(tr) - 1), np.arange(LMAX, len(va) - 1)
    X, y, Xv, yv = lagged(tr, lags, t), tr[t + 1], lagged(va, lags, tv), va[tv + 1]
    km, n_on = probe_candidate._hinges(base.f, X, y, Xv, yv)
    km.mark_support(X)
    return OnLags(km, lags), n_on


def hinge_global(tr, va, base):
    """Hinges with global kink lines from the gradient field (kink_lines) offered to every splat they cross; then the
    one-sided rule; validation, then training CV, as the base pool."""
    sys.path.insert(0, os.path.join(REPO, "prototypes"))
    from kinked_splats import kinkify
    from kink_lines import kink_lines
    lags = base.lags
    t, tv = np.arange(LMAX, len(tr) - 1), np.arange(LMAX, len(va) - 1)
    X, y, Xv, yv = lagged(tr, lags, t), tr[t + 1], lagged(va, lags, tv), va[tv + 1]
    gl = kink_lines(X, y) if X.shape[1] == 2 else None
    km, info = kinkify(base.f, X, y, Xv, yv, log=lambda s: None, select="val", global_lines=gl)
    if km is base.f:
        km, info = kinkify(base.f, X, y, Xv, yv, log=lambda s: None, select="cv", global_lines=gl)
    if km is not base.f:
        km.clamp_hinges(X)
    km.mark_support(X)
    return OnLags(km, lags), info.get("n_on", 0), None if gl is None else gl.round(4).tolist()


class Median:
    def __init__(self, models):
        self.models, self.m = models, max(f.m for f in models)

    def predict(self, H):
        return np.median(np.stack([np.asarray(f.predict(H)).reshape(-1) for f in self.models], 1), 1)


class OnProj:
    """A field on the projection P^T (x - mean) of the window x = (x_t, ..., x_{t-L+1})."""
    def __init__(self, f, mean, P, m):
        self.f, self.mean, self.P, self.m = f, mean, P, m

    def predict(self, H):
        H = np.atleast_2d(H)[:, :self.m]
        return np.asarray(self.f.predict((H - self.mean) @ self.P)).reshape(-1)


def opg_project(tr, va, k_max=4, kn=20):
    """Global active subspace of the map on the LMAX-delay window: average outer product of local gradients
    (linear fits to kn neighbours at 20,000 sampled inputs); k = number of leading directions chosen on validation
    (local linear fit, as select_lags), then ChaosSplat on the k projected coordinates."""
    t, tv = np.arange(LMAX, len(tr) - 1), np.arange(LMAX, len(va) - 1)
    Lw = list(range(LMAX))
    X, y, Xv, yv = lagged(tr, Lw, t), tr[t + 1], lagged(va, Lw, tv), va[tv + 1]
    mean = X.mean(0)
    rng = np.random.default_rng(0)
    pick = rng.choice(len(X), min(20_000, len(X)), replace=False)
    _, nb = cKDTree(X).query(X[pick], kn)
    G = np.empty((len(pick), X.shape[1]))
    for i, idx in enumerate(nb):
        A = np.hstack([np.ones((kn, 1)), X[idx] - X[pick[i]]])
        G[i] = np.linalg.lstsq(A, y[idx], rcond=None)[0][1:]
    lam, V = np.linalg.eigh(G.T @ G / len(G))
    V = V[:, ::-1]
    best = None
    for k in range(1, k_max + 1):
        Z, Zv = (X - mean) @ V[:, :k], (Xv - mean) @ V[:, :k]
        _, nb2 = cKDTree(Z).query(Zv, K)
        p = np.array([np.linalg.lstsq(np.hstack([np.ones((K, 1)), Z[ii] - q]), y[ii], rcond=None)[0][0] for q, ii in zip(Zv, nb2)])
        v = float(np.mean((p - yv) ** 2))
        if best is None or v < 0.9 * best[0]:
            best = (v, k)
    k = best[1]
    gscn.SEED = 0
    P = V[:, :k]
    f = gscn.fit_splat_field((X - mean) @ P, y, (Xv - mean) @ P, yv, GSCN_CONFIG["rounds"], GSCN_CONFIG["Kmax"],
                             lambda s: None, solver="auto")
    f.mark_support((X - mean) @ P)
    return OnProj(f, mean, P, LMAX), k, (lam[::-1][:6] / lam.max()).round(6).tolist()


def score(f, te):
    from run_learning_curve import evaluate
    t = np.arange(T0, len(te) - 1)
    H = np.stack([te[t - j] for j in range(f.m)], 1)
    e = float(np.mean((np.asarray(f.predict(H)).reshape(-1) - te[t + 1]) ** 2))
    ev = evaluate(lambda W: np.asarray(f.predict(W[:, ::-1][:, :f.m])).reshape(-1), te)
    return dict(mse=e, unexpl5=1 - ev["cum_r2"][4], m=f.m)


def main(kind, d, n, methods):
    tr, va, te = gen_maps.load(kind, d, 0)
    tr, va = tr[:n], va[:max(250, n // 4)]
    res = dict(kind=kind, d=d, n=n)
    a, b = (float(v) for v in gen_maps.PARAMS[kind])
    for meth in methods:
        t0 = time.time()
        if meth == "exact":
            F = (lambda u, w: a - u * u - b * w) if kind == "henon" else (lambda u, w: 1 - a * np.abs(u) + b * w)
            f = OnLags(type("E", (), {"predict": staticmethod(lambda X: F(X[:, 0], X[:, 1]))})(), [d - 2, d - 1])
        elif meth == "oracle":
            f = splat_on(tr, va, [d - 2, d - 1])
        elif meth == "select":
            lags = select_lags(tr, va)
            res["selected_lags"] = lags
            f = splat_on(tr, va, lags)
        elif meth == "select_k":
            lags = res.get("selected_lags") or select_lags(tr, va)
            res["selected_lags"] = lags
            f, res["hinges"] = hinge_on(tr, va, splat_on(tr, va, lags))
        elif meth == "v1":
            gscn.SEED = 0
            g, m = gscn.train(tr, va, log=lambda s: None, **GSCN_CONFIG)
            f = OnLags(g, list(range(m)))
        elif meth == "poly":
            t, tv = np.arange(LMAX, len(tr) - 1), np.arange(LMAX, len(va) - 1)
            L = list(range(d))
            best = gscn.fit_trend(lagged(tr, L, t), tr[t + 1], lagged(va, L, tv), va[tv + 1], lambda s: None)
            f = OnLags(best[2], L)
        elif meth == "select_g":
            lags = res.get("selected_lags") or select_lags(tr, va)
            res["selected_lags"] = lags
            f, res["hinges_g"], res["kink_lines"] = hinge_global(tr, va, splat_on(tr, va, lags))
        elif meth == "select_km":  # the base pool's seed median: hinged models with seeds 0, 1, 2 on the selected lags
            lags = res.get("selected_lags") or select_lags(tr, va)
            res["selected_lags"] = lags
            f = Median([hinge_on(tr, va, splat_on(tr, va, lags, s))[0] for s in (0, 1, 2)])
        elif meth == "select_kp":  # splat cap chosen on validation, then hinges
            lags = res.get("selected_lags") or select_lags(tr, va)
            res["selected_lags"] = lags
            tv = np.arange(LMAX, len(va) - 1)
            Hv = np.stack([va[tv - j] for j in range(max(lags) + 1)], 1)
            best = None
            for P in (None, 30, 60, 120):
                g = hinge_on(tr, va, splat_on(tr, va, lags, 0, P))[0]
                v = float(np.mean((g.predict(Hv) - va[tv + 1]) ** 2))
                print(f"    min points per splat {P}: val {v:.2e} splats {len(g.f.mu)}", flush=True)
                if best is None or v < best[0]:
                    best = (v, g, P)
            f, res["min_points"] = best[1], best[2]
        elif meth == "opg":
            f, res["opg_k"], res["opg_spectrum"] = opg_project(tr, va)
        elif meth in ("lp_sel", "smap_sel"):  # the classical methods on the same selected lags (fair comparison)
            from baselines_local import fit_validated_adaptive, classical_candidates
            lags = res.get("selected_lags") or select_lags(tr, va)
            res["selected_lags"] = lags
            t, tv = np.arange(LMAX, len(tr) - 1), np.arange(LMAX, len(va) - 1)
            nm = "S-map (Sugihara)" if meth == "smap_sel" else "Farmer-Sidorowich local polynomial"
            cands = [c for c in classical_candidates(len(lags))[nm] if getattr(c, "k", 0) < len(t) - 1]
            _, g, _ = fit_validated_adaptive(cands, len(lags), lagged(tr, lags, t), tr[t + 1], lagged(va, lags, tv), va[tv + 1],
                                             log=lambda s: None)
            f = OnLags(g, lags)
        else:
            from run_heldout import own_window
            nm = "S-map (Sugihara)" if meth == "smap" else "Farmer-Sidorowich local polynomial"
            g, m, _ = own_window(nm, tr, va, lambda s: None)
            f = OnLags(g, list(range(m)))
        res[meth] = dict(score(f, te), seconds=time.time() - t0)
        print(f"{kind} d={d} n={n} {meth:7s} test {res[meth]['mse']:.2e}  1-R2(5) {res[meth]['unexpl5']:.2e}  window {res[meth]['m']}"
              f"{'  lags ' + str(res['selected_lags']) if meth == 'select' else ''}{'  lines ' + str(res.get('kink_lines')) if meth == 'select_g' else ''}{'  k ' + str(res.get('opg_k')) + ' spectrum ' + str(res.get('opg_spectrum')) if meth == 'opg' else ''}  {res[meth]['seconds']:.0f} s", flush=True)
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "ladder.jsonl"), "a") as fh:
        fh.write(json.dumps(res) + "\n")


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4:] or ["exact", "oracle", "select", "select_k", "lp_sel", "smap_sel", "poly", "lp", "smap", "v1"])
