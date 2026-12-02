"""Further baselines on the data,
validation segment and test points of run_models.py ( initial conditions A = 9 and B = 10).

  krr     Gaussian-process regression / kernel ridge regression with a Gaussian kernel (its posterior mean): inputs
          standardised; length scale l = median pairwise distance x {1/32 .. 2}, relative ridge {0, 1e-14 .. 1e-4};
          searched on 3,000 training pairs, the three best (l, ridge) refitted on all n and the best kept on validation
  mars    MARS (Friedman 1991) by R's earth package (Milborrow), the reference implementation: interaction degree 1-2,
          forward-pass threshold {earth's default 0.001, 1e-5, 1e-8, 0}, max terms {default, 200, 500, doubled
          while the largest is chosen, up to 2,000}, GCV pruning
  gbt     gradient-boosted trees (scikit-learn HistGradientBoostingRegressor): learning rate, leaves, iterations,
          minimum leaf size; and a random forest (max features 1 or 1/3); the better on validation
  mlp     ReLU multilayer perceptron (scikit-learn MLPRegressor, float64): widths/depths, L2 penalty, L-BFGS to
          convergence, inputs and target standardised
  setar   self-exciting threshold autoregression (Tong): two or three regimes split on one delay, a linear
          autoregression of the window in each, delay and thresholds on a grid of quantiles
  ngrc    NG-RC and the ESN, fitted and selected by the paper's own code (hard_baselines.NGRC / ESN .select), as in
  esn     its learning curves, on the same segments

Every method chooses its window m = 1, 2, ... (stopping after two windows without a lower validation MSE, at most 8)
and its hyperparameters by the one-step MSE on validation windows inside the validation segment (run_heldout.embed),
as every baseline in the paper. Scores as run_models.py: one-step MSE on the test points t >= 80 and the variance
left unexplained over 20 closed-loop steps (run_learning_curve.evaluate).

    python experiments/extra_baselines/run_extra.py <method> <system> <n> <ic>
    python experiments/extra_baselines/run_extra.py run <method> <workers>
    python experiments/extra_baselines/run_extra.py report
"""
import os as _os, sys as _sys
_sys.path += [_os.path.normpath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "../..", _d)) for _d in ('src', 'experiments')]
import json, os, subprocess, sys, tempfile, time
HERE = os.path.dirname(os.path.abspath(__file__))
AUD = os.path.dirname(HERE)
REPO = os.path.dirname(AUD)
sys.path[:0] = [os.path.join(AUD, "run"), AUD, REPO]
import numpy as np

OUT = os.path.join(HERE, "results")
MMAX, PATIENCE, COMMON = 16, 2, 80   # windows up to 16 values, the cap of the local methods' own windows
N = 10_000


def data(system, n, ic):
    import budget_data
    tr_all, va_all, te = budget_data.load(system, ic)
    return tr_all[:n].astype(np.float64), va_all[:max(250, n // 4)].astype(np.float64), te.astype(np.float64)


def embed(s, m):
    from run_heldout import embed as E
    return E(s, m)


class Std:
    def __init__(self, X):
        self.mu, self.sd = X.mean(0), X.std(0) + 1e-300

    def __call__(self, X):
        return (X - self.mu) / self.sd


# ---------------- methods: fit(X, y, Xv, yv) -> (predict, val_mse, settings) ----------------

def m_krr(X, y, Xv, yv):
    from scipy.spatial.distance import cdist
    from scipy.linalg import eigh, cho_factor, cho_solve
    S = Std(X); Z, Zv = S(X), S(Xv)
    rng = np.random.default_rng(0)
    sub = np.sort(rng.choice(len(Z), min(3000, len(Z)), replace=False))
    D2s = cdist(Z[sub], Z[sub], "sqeuclidean")
    med = float(np.sqrt(np.median(D2s[np.triu_indices(len(sub), 1)])))
    D2vs = cdist(Zv, Z[sub], "sqeuclidean")
    facs = [1 / 32, 1 / 16, 1 / 8, 1 / 4, 1 / 2, 1, 2]
    ridges = [0.0, 1e-14, 1e-12, 1e-10, 1e-8, 1e-6, 1e-4]
    scores = {}

    def score_l(f):
        l = med * f
        K = np.exp(-D2s / (2 * l * l)); Kv = np.exp(-D2vs / (2 * l * l))
        w, V = eigh(K); Vy = V.T @ y[sub]
        for r in ridges:
            if r == 0:
                keep = w > w.max() * len(w) * np.finfo(float).eps
                d = np.where(keep, 1 / np.where(keep, w, 1), 0)
            else:
                d = 1 / (np.maximum(w, 0) + r * w.mean())
            scores[(f, r)] = float(np.mean((Kv @ (V @ (d * Vy)) - yv) ** 2))
    for f in facs:
        score_l(f)
    for _ in range(6):                       # extend the grids past an edge (the paper's rule), within limits
        (f, r) = min(scores, key=scores.get)
        grew = False
        if f == min(facs) and f > 1 / 1024:
            facs.insert(0, f / 2); score_l(f / 2); grew = True
        if f == max(facs) and f < 64:
            facs.append(f * 2); score_l(f * 2); grew = True
        if r == max(ridges) and r < 1e2:
            ridges.append(r * 100); [score_l(g) for g in facs]; grew = True
        if not grew:
            break
    cand = sorted(scores, key=scores.get)[:3]
    D2 = cdist(Z, Z, "sqeuclidean"); D2v = cdist(Zv, Z, "sqeuclidean")
    best = None
    for f, r in cand:                        # the three best refitted on all training pairs
        l = med * f
        K = np.exp(-D2 / (2 * l * l))
        if r == 0:
            w, V = eigh(K)
            keep = w > w.max() * len(w) * np.finfo(float).eps
            a = V @ (np.where(keep, 1 / np.where(keep, w, 1), 0) * (V.T @ y)); del V
        else:
            K[np.diag_indices_from(K)] += r * float(np.trace(K)) / len(K)
            try:
                a = cho_solve(cho_factor(K, overwrite_a=True, check_finite=False), y, check_finite=False)
            except np.linalg.LinAlgError:
                # a ridge of ~1e-14 can leave the 10^4 x 10^4 kernel matrix numerically indefinite in float64: the same
                # estimator through the eigendecomposition (as on the search subset), negative rounding eigenvalues set to 0
                K = np.exp(-D2 / (2 * l * l))
                w, V = eigh(K)
                a = V @ ((1 / (np.maximum(w, 0) + r * w.mean())) * (V.T @ y)); del V
        del K
        v = float(np.mean((np.exp(-D2v / (2 * l * l)) @ a - yv) ** 2))
        if best is None or v < best[0]:
            best = (v, l, f, r, a)
    v, l, f, r, a = best
    Ztr = Z.copy()

    def predict(Q):
        out = np.empty(len(np.atleast_2d(Q)))
        Zq = S(np.atleast_2d(Q))
        for i in range(0, len(Zq), 2000):
            out[i:i + 2000] = np.exp(-cdist(Zq[i:i + 2000], Ztr, "sqeuclidean") / (2 * l * l)) @ a
        return out
    return predict, v, dict(length_scale=l, length_scale_over_median=f, ridge=r)


def m_mars(X, y, Xv, yv):
    R = r'''
args <- commandArgs(TRUE); d <- args[1]
suppressMessages(library(earth))
rd <- function(f, nc) matrix(readBin(file.path(d, f), "double", n = file.size(file.path(d, f)) / 8), ncol = nc)
m <- as.integer(args[2]); X <- rd("X.bin", m); y <- as.vector(rd("y.bin", 1)); Xv <- rd("Xv.bin", m); yv <- as.vector(rd("yv.bin", 1))
Q <- rd("Q.bin", m)
best <- Inf
nks <- c(-1, 200, 500)
i <- 0
while (i < length(nks)) { i <- i + 1; nk <- nks[i]
 for (deg in 1:2) for (th in c(0.001, 1e-5, 1e-8, 0)) {
  nk_ <- if (nk < 0) min(200, max(20, 2 * m)) + 1 else nk   # earth's default
  f <- tryCatch(earth(X, y, degree = deg, thresh = th, nk = nk_), error = function(e) NULL)
  if (is.null(f)) next
  v <- mean((predict(f, Xv) - yv)^2)
  cat(sprintf("deg=%d thresh=%g nk=%d terms=%d val %.3e\n", deg, th, nk_, length(f$selected.terms), v))
  if (is.finite(v) && v < best) { best <- v; bf <- f; bs <- c(deg, th, nk_, length(f$selected.terms)) }
 }
 # the largest term limit tried is the best: extend it (the paper's rule for any grid edge), up to 2000 terms
 if (i == length(nks) && bs[3] == nks[i] && nks[i] < 2000) nks <- c(nks, 2 * nks[i])
}
writeBin(as.double(predict(bf, Q)), file.path(d, "pQ.bin"))
writeBin(as.double(c(best, bs)), file.path(d, "sel.bin"))
saveRDS(bf, file.path(d, "model.rds"))
'''
    d = tempfile.mkdtemp(prefix="mars_")
    m = X.shape[1]
    for a, f in ((X, "X"), (y, "y"), (Xv, "Xv"), (yv, "yv")):
        np.asarray(a, np.float64).T.tofile(os.path.join(d, f + ".bin")) if a.ndim == 2 else np.asarray(a, np.float64).tofile(os.path.join(d, f + ".bin"))
    np.zeros((1, m)).T.tofile(os.path.join(d, "Q.bin"))
    open(os.path.join(d, "fit.R"), "w").write(R)
    subprocess.run(["Rscript", os.path.join(d, "fit.R"), d, str(m)], check=True, capture_output=True, text=True)
    sel = np.fromfile(os.path.join(d, "sel.bin"))
    pred_R = r'''
args <- commandArgs(TRUE); d <- args[1]; m <- as.integer(args[2])
suppressMessages(library(earth)); f <- readRDS(file.path(d, "model.rds"))
Q <- matrix(readBin(file.path(d, "Q.bin"), "double", n = file.size(file.path(d, "Q.bin")) / 8), ncol = m)
writeBin(as.double(predict(f, Q)), file.path(d, "pQ.bin"))
'''
    open(os.path.join(d, "pred.R"), "w").write(pred_R)

    def predict(Q):
        Q = np.atleast_2d(np.asarray(Q, np.float64))
        Q.T.tofile(os.path.join(d, "Q.bin"))
        subprocess.run(["Rscript", os.path.join(d, "pred.R"), d, str(m)], check=True, capture_output=True)
        return np.fromfile(os.path.join(d, "pQ.bin"))
    predict.batch_only = True
    return predict, float(sel[0]), dict(degree=int(sel[1]), thresh=float(sel[2]), nk=int(sel[3]), terms=int(sel[4]))


def m_gbt(X, y, Xv, yv):
    """LightGBM (fine binning: up to 10,000 bins per input, so the binning does not cap its precision), the number of
    trees by early stopping on validation; and a random forest (exact splits); the better on validation."""
    import lightgbm as lgb
    from sklearn.ensemble import RandomForestRegressor
    best = None
    leaves_grid = [31, 255, 1023]
    i = 0
    while i < len(leaves_grid):
        leaves = leaves_grid[i]; i += 1
        for lr in (0.01, 0.05, 0.2):
            for mcs in (1, 20):
                f = lgb.LGBMRegressor(n_estimators=20000, learning_rate=lr, num_leaves=leaves, min_child_samples=mcs,
                                      max_bin=10000, min_data_in_bin=1, reg_lambda=0.0, subsample=1.0,
                                      colsample_bytree=1.0, deterministic=True, force_row_wise=True, num_threads=1,
                                      random_state=0, verbose=-1)
                f.fit(X, y, eval_set=[(Xv, yv)], eval_metric="l2",
                      callbacks=[lgb.early_stopping(300, verbose=False)])
                v = float(np.mean((f.predict(Xv, num_iteration=f.best_iteration_) - yv) ** 2))
                if best is None or v < best[0]:
                    best = (v, f, dict(model="LightGBM", learning_rate=lr, num_leaves=leaves, min_child_samples=mcs,
                                       trees=int(f.best_iteration_)))
        if i == len(leaves_grid) and best[2]["num_leaves"] == leaves_grid[-1] and leaves_grid[-1] < 8191:
            leaves_grid.append(leaves_grid[-1] * 4)      # the largest tree size won: extend the grid
    v, gb, s = best
    rf_best = None
    for mf in (1.0, 1 / 3):
        rf = RandomForestRegressor(n_estimators=300, max_features=mf, min_samples_leaf=1, random_state=0, n_jobs=1).fit(X, y)
        vr = float(np.mean((rf.predict(Xv) - yv) ** 2))
        if rf_best is None or vr < rf_best[0]:
            rf_best = (vr, mf, rf)
    if rf_best[0] < v:
        return rf_best[2].predict, rf_best[0], dict(model="random forest", max_features=rf_best[1], trees=300,
                                                     lightgbm_val_mse=v)
    it = gb.best_iteration_
    return (lambda Q: gb.predict(np.atleast_2d(Q), num_iteration=it)), v, dict(s, forest_val_mse=rf_best[0])


def m_mlp(X, y, Xv, yv):
    from sklearn.neural_network import MLPRegressor
    S = Std(X); ym, ys = y.mean(), y.std()
    best = None
    hids = [(64, 64), (128, 128, 128)]
    k = 0
    while k < len(hids):
        hid = hids[k]; k += 1
        for alpha in (0.0, 1e-6, 1e-4):
            f = MLPRegressor(hidden_layer_sizes=hid, activation="relu", solver="lbfgs", alpha=alpha, max_iter=5000,
                             max_fun=50000, tol=0.0, random_state=0)
            f.fit(S(X), (y - ym) / ys)
            v = float(np.mean((f.predict(S(Xv)) * ys + ym - yv) ** 2))
            if best is None or v < best[0]:
                best = (v, hid, alpha, f)
        if k == len(hids) and best[1] == hids[-1] and len(hids) < 4:
            hids.append(tuple([2 * hids[-1][0]] * 3))       # the largest network won: try a wider one
    v, hid, alpha, f = best
    return (lambda Q: f.predict(S(np.atleast_2d(Q))) * ys + ym), v, dict(hidden=list(hid), alpha=alpha, solver="lbfgs",
                                                                       iterations=int(f.n_iter_))


def m_setar(X, y, Xv, yv):
    m = X.shape[1]
    A = np.column_stack([np.ones(len(X)), X]); Av = np.column_stack([np.ones(len(Xv)), Xv])
    qs = np.linspace(0.05, 0.95, 37)
    best = None

    def fit_regimes(cuts, d):
        z = X[:, d]; zv = Xv[:, d]
        r = np.searchsorted(cuts, z); rv = np.searchsorted(cuts, zv)
        coefs = []
        for k in range(len(cuts) + 1):
            idx = r == k
            if idx.sum() < 2 * (m + 1):
                return None
            coefs.append(np.linalg.lstsq(A[idx], y[idx], rcond=None)[0])
        C = np.array(coefs)
        p = np.einsum("ij,ij->i", Av, C[rv])
        return float(np.mean((p - yv) ** 2)), C
    for d in range(m):
        cs = np.quantile(X[:, d], qs)
        for c in cs:                                            # two regimes
            r = fit_regimes(np.array([c]), d)
            if r and (best is None or r[0] < best[0]):
                best = (r[0], d, [float(c)], r[1])
        cs3 = np.quantile(X[:, d], np.linspace(0.05, 0.95, 19))
        for i in range(len(cs3)):                               # three regimes
            for j in range(i + 1, len(cs3)):
                r = fit_regimes(np.array([cs3[i], cs3[j]]), d)
                if r and (best is None or r[0] < best[0]):
                    best = (r[0], d, [float(cs3[i]), float(cs3[j])], r[1])
    v, d, cuts, C = best
    cuts_a = np.array(cuts)

    def predict(Q):
        Q = np.atleast_2d(Q)
        rq = np.searchsorted(cuts_a, Q[:, d])
        return np.einsum("ij,ij->i", np.column_stack([np.ones(len(Q)), Q]), C[rq])
    return predict, v, dict(delay=d + 1, thresholds=cuts, regimes=len(cuts) + 1)


METHODS = {"krr": m_krr, "mars": m_mars, "gbt": m_gbt, "mlp": m_mlp, "setar": m_setar}
RESERVOIR = ("ngrc", "esn")   # fitted and selected by the paper's own code (hard_baselines), as in its learning curves


def reservoir(method, tr, va):
    """NG-RC and ESN exactly as run_learning_curve.run fits them: hard_baselines.NGRC.select / ESN.select on the training
    and validation segments (their own windows, degrees, reservoir settings and ridges, grids extended at edges).
    Returns next(H) for histories H (N, T) oldest..newest, the history length it needs, and its settings."""
    # the paper's NG-RC and ESN searches with gap-safe validation (hard_baselines_gapfix: validation inside the validation
    # segment, which here does not follow the first n training values)
    from hard_baselines_gapfix import NGRC_gapsafe as NGRC, ESN_gapsafe as ESN
    if method == "ngrc":
        ng = NGRC.select(tr[:, None], va[:, None], log=lambda s: None)
        return (lambda H: np.asarray(ng.predict(H[:, -ng.k:, None]))[:, 0]), ng.k, dict(ng.params)
    from run_learning_curve import HIST
    esn = ESN.select(tr[:, None], va[:, None], log=lambda s: None)
    return (lambda H: np.asarray(esn.warm(H[:, :, None]))[:, 0]), HIST, dict(esn.params)


def unit(method, system, n, ic):
    import run_models as F
    from run_learning_curve import evaluate
    tr, va, te = data(system, n, ic)
    t0 = time.time()
    best, sel = None, []
    fails = 0
    if method in RESERVOIR:
        nxt, L, s = reservoir(method, tr, va)
        fit_s = time.time() - t0
        t = np.arange(max(32, L - 1), len(te) - 1)
        e = np.empty(len(t))
        t1 = time.time()
        for k in range(0, len(t), 5000):                 # histories te[t-L+1 .. t] (oldest first) -> te[t+1]
            tk = t[k:k + 5000]
            e[k:k + 5000] = (nxt(np.stack([te[tk - L + 1 + j] for j in range(L)], 1)) - te[tk + 1]) ** 2
        pred_s = time.time() - t1
        ev = evaluate(lambda H: nxt(H), te)
        return finish(method, system, n, ic, L, None, s, sel, e, t, ev, fit_s, pred_s, te)
    # resume: each window's validation result is checkpointed (the local machine restarts about hourly); a restarted
    # unit replays the recorded windows and refits only the chosen one (every fit is seeded, so the refit is identical)
    import run_models as _F
    ck = os.path.join(OUT, "checkpoints", f"{_F.name(system, n, ic)}__{method}.json")
    rec = json.load(open(ck)) if os.path.exists(ck) else {}
    for m in range(1, MMAX + 1):
        if str(m) in rec:
            v, s = rec[str(m)]["val_mse"], rec[str(m)]["settings"]; p = None
        else:
            X, y = embed(tr, m); Xv, yv = embed(va, m)
            p, v, s = METHODS[method](X, y, Xv, yv)
            rec[str(m)] = dict(val_mse=v, settings=s)
            os.makedirs(os.path.dirname(ck), exist_ok=True)
            json.dump(rec, open(ck, "w"), default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
        sel.append(dict(m=m, val_mse=v, **s))
        print(f"{method} {system} {n} {ic}: m={m} val {v:.3e} {s}", flush=True)
        if best is None or v < best[0]:
            best, fails = (v, m, p, s), 0
        else:
            fails += 1
            if fails >= PATIENCE:
                break
    v, m, predict, s = best
    if predict is None:                                  # the chosen window was recorded before a restart: refit it
        X, y = embed(tr, m); Xv, yv = embed(va, m)
        predict, v2, _ = METHODS[method](X, y, Xv, yv)
        assert abs(v2 / v - 1) < 1e-9, f"refit differs from the recorded validation MSE ({v2} vs {v})"
    fit_s = time.time() - t0
    t = np.arange(32, len(te) - 1); t = t[t >= m - 1]
    Q = np.stack([te[t - j] for j in range(m)], 1)
    t1 = time.time()
    e = (np.asarray(predict(Q)).reshape(-1) - te[t + 1]) ** 2
    pred_s = time.time() - t1
    ev = evaluate(lambda H: predict(H[:, ::-1][:, :m]), te)
    return finish(method, system, n, ic, m, v, s, sel, e, t, ev, fit_s, pred_s, te)


def finish(method, system, n, ic, m, v, s, sel, e, t, ev, fit_s, pred_s, te):
    import run_models as F
    base = json.load(open(os.path.join(F.OUT, f"{F.name(system, n, ic)}__baselines.json")))
    meth = json.load(open(os.path.join(F.OUT, f"{F.name(system, n, ic)}__method.json")))
    keys = [k for k in base if isinstance(base[k], dict) and "mse_from80" in base[k]
            and (k.startswith("S-map") or k.startswith("local polynomial"))]
    best_local = min((base[k]["mse_from80"], k) for k in keys)
    r = dict(method=method, system=system, n=n, ic=ic, m=m, val_mse=v, settings=s, selection=sel,
             mse_from80=float(e[t >= COMMON].mean()), median=float(np.median(e)),
             unexpl20=float(1 - ev["cum_r2"][19]), fit_seconds=fit_s,
             predict_us_per_query=1e6 * pred_s / len(t), ldcgs_mse_from80=meth["ChaosSplat (changed)"]["mse_from80"],
             best_local=dict(key=best_local[1], mse_from80=best_local[0]))
    os.makedirs(OUT, exist_ok=True)
    json.dump(r, open(os.path.join(OUT, f"{F.name(system, n, ic)}__{method}.json"), "w"), indent=1,
              default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
    np.save(os.path.join(OUT, f"{F.name(system, n, ic)}__{method}_errors.npy"), e[t >= COMMON].astype(np.float32))
    print({k: r[k] for k in ("method", "system", "ic", "m", "mse_from80", "ldcgs_mse_from80", "unexpl20")}, flush=True)


def units():
    import run_models as F
    return [u for u in F.UNITS if u[1] == N]


def run(method, workers):
    import run_models as F
    os.makedirs(os.path.join(OUT, "logs"), exist_ok=True)
    todo = [u for u in units() if not os.path.exists(os.path.join(OUT, f"{F.name(*u)}__{method}.json"))]
    running = []
    while todo or running:
        while todo and len(running) < workers:
            s, n, ic = todo.pop(0)
            fh = open(os.path.join(OUT, "logs", f"{F.name(s, n, ic)}__{method}.log"), "w")
            running.append((subprocess.Popen([sys.executable, __file__, method, s, str(n), str(ic)], stdout=fh,
                                             stderr=subprocess.STDOUT,
                                             env=dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")), fh))
        time.sleep(5)
        for p, fh in list(running):
            if p.poll() is not None:
                fh.close(); running.remove((p, fh))


def report():
    import run_models as F
    for method in list(METHODS) + list(RESERVOIR):
        rows = []
        for u in units():
            f = os.path.join(OUT, f"{F.name(*u)}__{method}.json")
            if os.path.exists(f):
                rows.append(json.load(open(f)))
        if not rows:
            continue
        print(f"== {method}: {len(rows)} units; LD-CGS more accurate on "
              f"{sum(r['ldcgs_mse_from80'] < r['mse_from80'] for r in rows)}; this method more accurate than the best "
              f"of S-map/Farmer-Sidorowich on {sum(r['mse_from80'] < r['best_local']['mse_from80'] for r in rows)}")
        for r in rows:
            print(f"  {r['system']:13s} {r['ic']:2d} m={r['m']} {r['method']} {r['mse_from80']:.2e}  best local "
                  f"{r['best_local']['mse_from80']:.2e}  LD-CGS {r['ldcgs_mse_from80']:.2e}  20-step {r['unexpl20']:.2e}")


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] in METHODS or a[0] in RESERVOIR:
        unit(a[0], a[1], int(a[2]), int(a[3]))
    elif a[0] == "run":
        run(a[1], int(a[2]))
    elif a[0] == "report":
        report()
