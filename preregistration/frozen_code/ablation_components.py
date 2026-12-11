"""Component ablation: what does each part of GS-CN contribute?

For each series, GS-CN is refitted with its paper embedding dimension m held fixed, once in full
and once with each component removed or replaced:
  full            the complete model (as train(), without the dimension search)
  uniform init    initial splats drawn uniformly from the training states (same count) instead of
                  the state-transition network's stretch-weighted allocation
  k-means init    initial splats at k-means centroids (same count), no transition network
  no densify      no adaptive density control: the initial splats are fitted once (rounds=1)
  no trend        splats only, no global polynomial trend
  trend only      the validated global polynomial trend alone, no splats
Every variant keeps the rest of the pipeline (solvers, validation selection, closed-loop
stability filter, outlier guard). Scores: one-step test MSE and 20-step cumulative R^2.

A second table compares embedding-dimension estimators on the same series: the recurrence-network
coherence used by GS-CN (choose_dim), false nearest neighbours (Kennel et al. 1992) and Cao's
E1 method (Cao 1997), with GS-CN's one-step test MSE at each estimator's m (no search), next to
the paper's validation-searched m.

Training is subsampled to the last N_TRAIN points (same for every variant) so the whole ablation
runs on a laptop; absolute errors are therefore a little above the paper's full-data numbers.

    python ablation_components.py [--series series3 henon lorenz] [--n-train 200000]
    python ablation_components.py --variants full "uniform init" "k-means init" --seed 1 --skip-dims \
        --out results/ablation_components/seed1.json      # placement repeats
"""
import argparse, functools, json, os, time
import numpy as np
from scipy.spatial import cKDTree
from sklearn.cluster import MiniBatchKMeans
import gscn
from gscn import embed, fit_splat_field, fit_trend, rollout_r2, choose_dim
from bench_common import GSCN_CONFIG, data_path, results_path, rollout

# paper embedding dimensions (results_maps_final.json, results_series_clean.json, results_flows.json)
PAPER_M = {"series1": 16, "series2": 5, "series3": 4, "series4": 1, "series5": 1, "series6": 1,
           "henon": 6, "lorenz": 8}
VARIANTS = ("full", "uniform init", "k-means init", "no densify", "no trend", "trend only")
_STN = gscn.transition_network_init


def load(name):
    if name.startswith("series"):
        from chaos_data import split
        return split(np.load(data_path(f"{name}.npy")))
    if name == "lorenz":
        from chaos_data_flows import split
        return split(np.load(data_path("lorenz.npy")))
    import chaos_data_extra as E
    return E.split(np.load(data_path(f"{name}.npy")))


def _init_uniform(X, y, n_nodes=128, K0=192, seed=0):
    c, info = _STN(X, y, n_nodes, K0, seed)
    idx = np.random.default_rng(seed).choice(len(X), len(c), replace=False)
    return X[idx], dict(info, init="uniform")


def _init_kmeans(X, y, n_nodes=128, K0=192, seed=0):
    c, info = _STN(X, y, n_nodes, K0, seed)
    km = MiniBatchKMeans(len(c), random_state=seed, n_init=3, batch_size=4096).fit(X[:200000])
    return km.cluster_centers_, dict(info, init="k-means")


class _Trend:
    def __init__(self, pp):
        self.pp = pp

    def predict(self, X):
        # a free-running polynomial can blow up in closed loop: clamp, so it scores as diverged
        X = np.where(np.isfinite(X), np.clip(X, -1e3, 1e3), 1e3)
        with np.errstate(over="ignore", invalid="ignore"):
            p = self.pp.predict(X)
        return np.where(np.isfinite(p), np.clip(p, -1e3, 1e3), 1e3)


def fit_variant(v, X, y, Xv, yv, va, m, rounds, seed=0):
    init = {"uniform init": _init_uniform, "k-means init": _init_kmeans}.get(v, _STN)
    gscn.transition_network_init = functools.partial(init, seed=seed)
    try:
        if v == "trend only":
            t = fit_trend(X, y, Xv, yv, log=lambda s: None)
            return _Trend(t[2]), dict(trend_degree=t[1], splats=0)
        model = fit_splat_field(X, y, Xv, yv, rounds=1 if v == "no densify" else rounds,
                                Kmax=GSCN_CONFIG["Kmax"], log=lambda s: None,
                                clip_radius=GSCN_CONFIG["clip_radius"], solver=GSCN_CONFIG["solver"],
                                trend="none" if v == "no trend" else "auto",
                                rollout_score=lambda f: rollout_r2(f.predict, va, m))
        return model, dict(trend_degree=model.trend_degree, splats=len(model.mu), solver=model.solver)
    finally:
        gscn.transition_network_init = _STN


def score(model, te, m):
    Xt, yt = embed(te, m)
    p = np.concatenate([model.predict(Xt[i:i + 50000]) for i in range(0, len(Xt), 50000)])
    _, cum, _ = rollout(lambda H: model.predict(H.astype(np.float64)), te, m)
    return dict(mse=float(np.mean((p - yt) ** 2)), r2_20=float(cum[-1]))


# ---------- embedding-dimension estimators ----------
def fnn_dim(s, mmax=16, n=20000, rtol=15.0, atol=2.0, frac=0.01):
    """False nearest neighbours (Kennel, Brown & Abarbanel 1992): smallest m whose fraction of
    false neighbours on going to m+1 is below frac; None if no m <= mmax qualifies."""
    s = np.asarray(s[:n + mmax + 1], dtype=np.float64)
    ra = s.std()
    fr = []
    for m in range(1, mmax + 1):
        # embed row i is (x_t, ..., x_{t-m+1}) with x_{t-m+1} = s[i]; going to m+1 adds x_{t-m} = s[i-1]
        X = embed(s, m)[0][1:]
        old = s[:len(X)]
        d, j = cKDTree(X).query(X, 2)
        d, j = d[:, 1], j[:, 1]
        extra = np.abs(old - old[j])
        f = np.mean((extra / np.maximum(d, 1e-300) > rtol) | (np.sqrt(d ** 2 + extra ** 2) / ra > atol))
        fr.append(float(f))
        if f < frac:
            return m, fr
    return None, fr  # never converged (non-invertible maps: x_{t-m} is not a function of the later values)


def cao_dim(s, mmax=16, n=20000, tol=0.05):
    """Cao (1997): E1(m) = E(m+1)/E(m) saturates at 1 from the minimum embedding dimension;
    smallest m with |E1(m+1) - E1(m)| < tol and E1(m) > 0.9 (E(m) uses the max norm); None if E1 never saturates."""
    s = np.asarray(s[:n + mmax + 2], dtype=np.float64)
    E = []
    for m in range(1, mmax + 2):
        X, _ = embed(s, m)
        X1, _ = embed(s, m + 1)
        k = min(len(X), len(X1))
        X, X1 = X[-k:], X1[-k:]
        d, j = cKDTree(X).query(X, 2, p=np.inf)
        d, j = d[:, 1], j[:, 1]
        d1 = np.max(np.abs(X1 - X1[j]), 1)
        ok = d > 0
        E.append(float(np.mean(d1[ok] / d[ok])))
    E1 = [E[i + 1] / E[i] for i in range(len(E) - 1)]
    for m in range(1, len(E1)):
        if E1[m - 1] > 0.9 and abs(E1[m] - E1[m - 1]) < tol:
            return m, E1
    return None, E1  # E1 never saturated


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--series", nargs="+", default=list(PAPER_M))
    ap.add_argument("--n-train", type=int, default=200_000)
    ap.add_argument("--rounds", type=int, default=GSCN_CONFIG["rounds"])
    ap.add_argument("--skip-dims", action="store_true")
    ap.add_argument("--variants", nargs="+", default=list(VARIANTS))
    ap.add_argument("--seed", type=int, default=0,
                    help="seed of the initial-splat placement (k-means seeding, sampling)")
    ap.add_argument("--out", default=results_path("results_ablation_components.json"))
    args = ap.parse_args()
    res = json.load(open(args.out)) if os.path.exists(args.out) else {}
    res["config"] = dict(n_train=args.n_train, rounds=args.rounds, seed=args.seed)
    for name in args.series:
        tr, va, te = load(name)
        tr = tr[-args.n_train:]
        m = PAPER_M[name]
        X, y = embed(tr, m)
        Xv, yv = embed(va, m)
        e = res.get(name, {})
        e["m"] = m
        e.setdefault("variants", {})
        for v in args.variants:
            if v in e["variants"]:
                continue
            t0 = time.time()
            model, info = fit_variant(v, X, y, Xv, yv, va, m, args.rounds, args.seed)
            e["variants"][v] = dict(info, **score(model, te, m), fit_time=time.time() - t0)
            r = e["variants"][v]
            print(f"{name:8s} {v:13s} MSE {r['mse']:.3e}  R2_20 {r['r2_20']:.6f}  splats {r['splats']}"
                  f"  trend {r['trend_degree']}  {r['fit_time']:.0f}s", flush=True)
            res[name] = e
            json.dump(res, open(args.out, "w"), indent=1)
        if not args.skip_dims and "dims" not in e:
            mc, _ = choose_dim(tr)
            mf, _ = fnn_dim(tr)
            mk, _ = cao_dim(tr)
            dims = dict(coherence=mc, fnn=mf, cao=mk, searched=m)
            mse = {}
            for mm in sorted({mc, mf, mk} - {None}):
                if mm == m:
                    mse[str(mm)] = e["variants"]["full"]["mse"]
                    continue
                Xa, ya = embed(tr, mm)
                Xva, yva = embed(va, mm)
                model, _ = fit_variant("full", Xa, ya, Xva, yva, va, mm, args.rounds)
                mse[str(mm)] = score(model, te, mm)["mse"]
            e["dims"] = dict(dims, mse=mse)
            print(f"{name:8s} dims {dims}  test MSE by m {mse}", flush=True)
            res[name] = e
            json.dump(res, open(args.out, "w"), indent=1)


if __name__ == "__main__":
    main()
