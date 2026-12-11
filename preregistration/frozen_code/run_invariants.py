"""Long-term ("climate") behaviour and dynamical / fractal invariants of the learned models: does
the model, run freely far beyond the forecast horizon, reproduce the attractor?

For every saved GS-CN model (results/models/*_gscn.pkl, written by run_benchmark.py,
run_benchmark_flows.py and run_benchmark_series.py) and, for contrast, the validated global
polynomial and an ESN on the same series:
  - free runs: 20 independent trajectories x 5,000 steps from test-set histories (predictions fed
    back as float32, like the observations)
  - largest Lyapunov exponent: (a) exact for the learned map (Benettin, in delay space) and (b)
    Rosenstein's model-free estimator applied identically to the free runs and to the true series
  - correlation dimension D2 (Grassberger-Procaccia), same embedding and fit rule for truth and model
  - invariant density: Hellinger and Wasserstein-1 distances between value histograms
  - power spectrum: RMS difference of log10 Welch spectra
A model whose free run leaves the attractor or becomes non-finite is reported as diverged.

    python run_invariants.py [--systems series3 lorenz henon]
"""
import argparse, glob, json, os, pickle, re, time
import numpy as np
from scipy.signal import welch
from scipy.spatial import cKDTree
from scipy.spatial.distance import pdist
from scipy.stats import wasserstein_distance
from gscn import embed, fit_trend
from bench_common import results_path
from run_benchmark_series import load_clean
import chaos_data_extra as E

N_TRAJ, N_STEPS = 20, 5000


def autocorr_lag(s, max_lag=200):
    """First lag where the autocorrelation drops below 1/e (1 for maps)."""
    x = (s - s.mean()) / s.std()
    for lag in range(1, max_lag):
        if np.mean(x[:-lag] * x[lag:]) < 1 / np.e:
            return lag
    return max_lag


def free_run(step, hist0, n):
    """hist0 (B, m) delay histories (col 0 newest); returns (B, n) free-run values."""
    hist = hist0.astype(np.float32).copy()
    out = np.full((len(hist), n), np.nan)
    alive = np.ones(len(hist), bool)
    for t in range(n):
        with np.errstate(all="ignore"):
            p = np.asarray(step(hist[alive].astype(np.float64)), dtype=np.float64).astype(np.float32)
        ok = np.isfinite(p)
        idx = np.flatnonzero(alive)
        out[idx[ok], t] = p[ok]
        alive[idx[~ok]] = False
        hist[idx[ok]] = np.concatenate([p[ok][:, None], hist[idx[ok], :-1]], 1)
        if not alive.any():
            break
    return out


def lyap_benettin(step, hist0, n=3000, d0=1e-7, transient=200):
    """Largest Lyapunov exponent (per step) of the learned delay-space map."""
    rng = np.random.default_rng(0)
    h = hist0.astype(np.float64).copy()
    v = rng.standard_normal(h.shape)
    g = h + d0 * v / np.linalg.norm(v, axis=1, keepdims=True)
    s, cnt = np.zeros(len(h)), 0
    for t in range(n + transient):
        with np.errstate(all="ignore"):
            ph, pg = np.asarray(step(h)), np.asarray(step(g))
        h = np.concatenate([ph[:, None], h[:, :-1]], 1)
        g = np.concatenate([pg[:, None], g[:, :-1]], 1)
        dist = np.linalg.norm(g - h, axis=1)
        if not np.isfinite(dist).all() or (dist == 0).any():
            return None
        if t >= transient:
            s += np.log(dist / d0)
            cnt += 1
        g = h + (d0 / dist)[:, None] * (g - h)
    return float(np.median(s / cnt))


def rosenstein(series_list, m_e, lag, theiler, kmax=30):
    """Rosenstein et al. (1993) largest-Lyapunov estimate (per step) from one or more series:
    mean log divergence of nearest-neighbour pairs, slope fitted over the initial linear range."""
    vecs, owner = [], []
    for i, s in enumerate(series_list):
        s = s[np.isfinite(s)]
        n = len(s) - (m_e - 1) * lag - kmax
        if n <= 10:
            continue
        V = np.stack([s[j * lag:j * lag + n] for j in range(m_e)], 1)
        vecs.append(V)
        owner.append(np.c_[np.full(n, i), np.arange(n)])
    if not vecs:
        return None
    V, own = np.concatenate(vecs), np.concatenate(owner)
    sub = np.random.default_rng(0).choice(len(V), min(4000, len(V)), replace=False)
    tree = cKDTree(V)
    dist, nb = tree.query(V[sub], 50)
    div = np.zeros(kmax)
    cnt = np.zeros(kmax)
    for row, i in enumerate(sub):
        for jn, j in zip(dist[row, 1:], nb[row, 1:]):
            if own[j, 0] == own[i, 0] and abs(own[j, 1] - own[i, 1]) <= theiler or jn == 0:
                continue
            ser = series_list[int(own[i, 0])], series_list[int(own[j, 0])]
            a0, b0 = int(own[i, 1]), int(own[j, 1])
            for k in range(kmax):
                ia = np.array([ser[0][a0 + k + q * lag] for q in range(m_e)])
                ib = np.array([ser[1][b0 + k + q * lag] for q in range(m_e)])
                dd = np.linalg.norm(ia - ib)
                if dd > 0 and np.isfinite(dd):
                    div[k] += np.log(dd)
                    cnt[k] += 1
            break
    y = div / np.maximum(cnt, 1)
    k_fit = max(3, min(kmax, int(np.argmax(y > y[0] + 0.7 * (y.max() - y[0]))) + 1))
    return float(np.polyfit(np.arange(k_fit), y[:k_fit], 1)[0])


def corr_dim(series_list, m_e, lag, n_pts=3000):
    """Grassberger-Procaccia D2: slope of log C(r) vs log r where C(r) is in [1e-3, 1e-1]."""
    vecs = []
    for s in series_list:
        s = s[np.isfinite(s)]
        n = len(s) - (m_e - 1) * lag
        if n > 10:
            vecs.append(np.stack([s[j * lag:j * lag + n] for j in range(m_e)], 1))
    if not vecs:
        return None
    V = np.concatenate(vecs)
    V = V[np.random.default_rng(1).choice(len(V), min(n_pts, len(V)), replace=False)]
    d = np.sort(pdist(V))
    d = d[d > 0]
    C = np.arange(1, len(d) + 1) / len(d)
    sel = (C > 1e-3) & (C < 1e-1)
    if sel.sum() < 20:
        return None
    idx = np.linspace(np.flatnonzero(sel)[0], np.flatnonzero(sel)[-1], 40).astype(int)
    return float(np.polyfit(np.log(d[idx]), np.log(C[idx]), 1)[0])


def density_dist(true, model, bins=100):
    lo, hi = np.nanmin(true), np.nanmax(true)
    h1, e = np.histogram(true, bins, (lo, hi))
    h2, _ = np.histogram(np.clip(model, lo, hi), e)
    p, q = h1 / h1.sum(), h2 / max(h2.sum(), 1)
    return dict(hellinger=float(np.sqrt(0.5 * np.sum((np.sqrt(p) - np.sqrt(q)) ** 2))),
                wasserstein=float(wasserstein_distance(true, model) / (np.std(true) + 1e-300)))


def psd_err(true_runs, model_runs):
    f, pt = welch(true_runs, nperseg=512, axis=-1)
    _, pm = welch(model_runs, nperseg=512, axis=-1)
    lt, lm = np.log10(pt.mean(0) + 1e-300), np.log10(pm.mean(0) + 1e-300)
    return float(np.sqrt(np.mean((lt - lm) ** 2)))


def invariants(name, runs, true_runs, lag, m_e, step=None, hist0=None):
    finite = np.isfinite(runs).all(1)
    lo, hi = np.min(true_runs), np.max(true_runs)
    span = hi - lo
    bounded = finite & (runs.min(1) > lo - 0.5 * span) & (runs.max(1) < hi + 0.5 * span)
    out = dict(trajectories_ok=int(bounded.sum()), trajectories=len(runs))
    if bounded.sum() < 2:
        out["diverged"] = True
        return out
    R = runs[bounded]
    out.update(lyap_rosenstein=rosenstein(list(R), m_e, lag, theiler=5 * lag),
               corr_dim=corr_dim(list(R), m_e, lag), psd_log_rms=psd_err(true_runs, R),
               **density_dist(true_runs.ravel(), R.ravel()))
    if step is not None:
        out["lyap_benettin"] = lyap_benettin(step, hist0)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--systems", nargs="*", default=None)
    ap.add_argument("--skip-esn", action="store_true")
    ap.add_argument("--quick", action="store_true", help="use the --quick models, 5 x 1000-step free runs")
    ap.add_argument("--out", default=results_path("results_invariants.json"))
    args = ap.parse_args()
    global N_TRAJ, N_STEPS
    if args.quick:
        N_TRAJ, N_STEPS = 5, 1000
        args.out = args.out.replace(".json", "_quick.json")
    models = {}
    for p in sorted(glob.glob(results_path("models/*_gscn.pkl"))):
        base = os.path.basename(p)
        if ("quick" in base) != args.quick or ("noise" in base and "noise0_" not in base):
            continue
        base = base.replace("_quick", "")
        m = re.match(r"(maps|flows)_(\w+?)_gscn\.pkl", base)
        name = (f"series{m.group(2)}" if m.group(1) == "maps" else m.group(2)) if m else base.split("_noise")[0]
        models[name] = p
    names = args.systems or sorted(models)
    results = json.load(open(args.out)) if os.path.exists(args.out) else {}
    for name in names:
        if name not in models:
            print(f"no saved GS-CN model for {name}; run its benchmark first", flush=True)
            continue
        t0 = time.time()
        saved = pickle.load(open(models[name], "rb"))
        model, m = saved["model"], saved["m"]
        clean, _, _ = load_clean(name)
        tr, va, te = E.split(clean)
        lag = autocorr_lag(np.asarray(te, dtype=np.float64))
        m_e = 4 if lag == 1 else 3
        starts = np.linspace(m, len(te) - N_STEPS - 1, N_TRAJ).astype(int)
        hist0 = np.stack([te[s - m + 1:s + 1][::-1] for s in starts]).astype(np.float64)
        true_runs = np.stack([te[s + 1:s + 1 + N_STEPS] for s in starts]).astype(np.float64) \
            if len(te) > N_STEPS + m + 1 else None
        if true_runs is None:  # short test split: use the validation + test data as the truth pool
            pool = np.r_[va, te].astype(np.float64)
            true_runs = np.stack([pool[i * (len(pool) // N_TRAJ):(i + 1) * (len(pool) // N_TRAJ)] for i in range(N_TRAJ)])
        entry = dict(m=m, lag=lag, embed_dim=m_e)
        tr_true = invariants(name, true_runs, true_runs, lag, m_e)
        entry["truth"] = {k: v for k, v in tr_true.items() if k not in ("trajectories_ok", "trajectories", "hellinger",
                                                                        "wasserstein", "psd_log_rms")}
        runs = free_run(lambda H: model.predict(H), hist0, N_STEPS)
        entry["GS-CN"] = invariants(name, runs, true_runs, lag, m_e, lambda H: model.predict(H), hist0)
        X, y = embed(tr, m)
        Xv, yv = embed(va, m)
        _, deg, pp = fit_trend(X, y, Xv, yv, log=lambda s: None)
        runs = free_run(lambda H: pp.predict(H), hist0, N_STEPS)
        entry["poly"] = dict(degree=deg, **invariants(name, runs, true_runs, lag, m_e, lambda H: pp.predict(H), hist0))
        if not args.skip_esn:
            from baselines_flows import ESN
            esn = ESN(n_res=400, spectral_radius=0.95, input_scale=1.0, leak=1.0, seed=0).fit(
                tr[-200_000:].astype(np.float64), washout=1000)
            hist_esn = np.stack([te[s - 99:s + 1][::-1] for s in np.maximum(starts, 100)]).astype(np.float64)
            runs = free_run(esn.step, hist_esn, N_STEPS)
            entry["ESN"] = invariants(name, runs, true_runs, lag, m_e)
        results[name] = entry
        json.dump(results, open(args.out, "w"), indent=1)
        g, t = entry["GS-CN"], entry["truth"]
        print(f"{name}: lag {lag} | lambda (Rosenstein) true {t.get('lyap_rosenstein')} GS-CN {g.get('lyap_rosenstein')} "
              f"(Benettin {g.get('lyap_benettin')}) | D2 true {t.get('corr_dim')} GS-CN {g.get('corr_dim')} | "
              f"Hellinger {g.get('hellinger')} | poly diverged: {entry['poly'].get('diverged', False)} ({time.time()-t0:.0f}s)",
              flush=True)
    print(f"wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
