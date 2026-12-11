"""Fresh confirmation of ChaosSplat v4 on all ten systems, initial conditions 9 and 10 (PROTOCOL_V4.md). Prepared by
the second-opinion audit. Based on fresh_confirmation/run_fresh.py (same scoring, fairness and clocks).

    python audit_second_opinion/fresh_v4/run_fresh_v4.py precheck        # data provenance; must pass first
    python audit_second_opinion/fresh_v4/run_fresh_v4.py run [workers] [session]   # pending jobs, resumable
    python audit_second_opinion/fresh_v4/run_fresh_v4.py report
    python audit_second_opinion/fresh_v4/run_fresh_v4.py job <system> <n> <ic> <part>

Jobs (unit, part) write results/<system>_<n>_ic<ic>__<part>.json (+ _errors.npz; method part on kinked maps: _members.npz):
  method    ChaosSplat v4 (../v4_model.py: fit_v4), with its stages from the same fit: v3 (no channels) and the
            channel model (the previous final model's method), the channel model's seed 0 alone ("one seed") and
            each other seed alone
  v2        frozen ChaosSplat v2, every system but Rossler (keep-the-wins reference and ablation)
  baselines S-map and local polynomial with every input view (and on their own window only), and the paper's v1
Claims use the one-step MSE on the common test set t >= 80, with paired moving-block bootstrap intervals.
"""
import json, os, platform, re, subprocess, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, REPO); sys.path.insert(0, os.path.join(REPO, "probes")); sys.path.insert(0, os.path.join(REPO, "prototypes"))
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import numpy as np

# ---- METHOD: the settings frozen by the freeze commit (PROTOCOL_V4.md) ----
METHOD = dict(
    base="audit_second_opinion/v4_model.py: fit_v4 (on probes/chaossplat_v3.py: fit_v3)",
    m_search_max=8, svd_grid="wide", neural_patch=False,   # as the previous frozen method
    channels="kinked maps only (v3's kink diagnostic, training data)",
    multiview="long-window path (base window >= 5)",
    combination="kinked maps: six per-seed models (v3 x3, channels x3); where they split, the network referee "
                "(network_referee.py: kNN graph of training windows cut at its data kinks, heat-kernel edge weights, "
                "local quadratic with its own prediction interval, z = sqrt(2 ln n); every setting from the data) picks "
                "the closest member when some member is inside its interval, or answers itself when none is; else the "
                "medoid of the six with a density tie-break",
    fallback=None,
)
# L <= 50: the rollout metric keeps 50 values of history; k in {4, 5}: k = 6, 7 never won on development data and are the
# slowest candidates (the 12-candidate grid gives the same choice as the 16-candidate grid on both development ICs)
WIDE_GRID = [(L, k) for L in (15, 20, 25, 30, 40, 50) for k in (4, 5)]
# ------------------------------------------------------------------------------------------------------------------

OUT = os.path.join(HERE, "results")
SYSTEMS = ("series3", "series4", "series5", "series6", "quadtent", "curvedtent", "bentlogistic", "lozi", "bcnf", "rossler")
ICS = (9, 10)
ALL_UNITS = [(s, n, ic) for n in (100_000, 10_000) for s in SYSTEMS for ic in ICS if not (s == "rossler" and n == 100_000)]
# v4 changes every system's path (channels and the combination on the kinked maps, multi-view on Rossler), so every
# system is confirmed.
UNITS = ALL_UNITS
# Ablation ladder (owner): v1 (baselines part), v2 (every system but Rossler, where it does not finish in a 12-hour
# session; also the keep-the-wins reference), and from the method part's single fit: v3 (no channels), the previous
# final model (channels) and v4, plus the one-seed variant (the channel model's seed 0 alone) and each seed alone.
# Each part is its own job (own process), so no patch leaks between them.
PARTS = lambda system: ("method", "baselines") if system == "rossler" else ("method", "v2", "baselines")
BASE = ("S-map", "local polynomial")
# Session layout (Kaggle CPU, 4 workers, 12-hour limit), from the ICs 7-8 run on Kaggle at n = 10^5: the channel
# model 2.2-5.1 h per kinked unit (v4 costs the same: its v3 members reuse the channel model's window fits and hinges,
# v4_model._Reuse), v2 1.4-2.8 h, baselines 1.5-2.7 h; series3's v2 up to 4.8 h. Sessions 2-4 took 8-9 h there (first
# to last push), the Lozi + BCNF session ~11.4 h, so here Lozi and BCNF at n = 10^5 are in different sessions.
KINKED_PAIRS = (("series4", "series5"), ("series6", "quadtent"), ("curvedtent", "bentlogistic"), ("lozi", "bcnf"))
SESSIONS = {1: lambda s, n: s == "series3" and n == 100_000,           # 6 jobs; v2 at n = 10^5 longest (~4.8 h)
            2: lambda s, n: s in KINKED_PAIRS[0] and n == 100_000,     # 12 jobs, ~27 CPU-h
            3: lambda s, n: s in KINKED_PAIRS[1] and n == 100_000,     # 12 jobs, ~29 CPU-h
            4: lambda s, n: s in KINKED_PAIRS[2] and n == 100_000,     # 12 jobs, ~25 CPU-h
            5: lambda s, n: s == "lozi" and n == 100_000,              # 6 jobs, ~19 CPU-h (Lozi + BCNF took ~11.4 h)
            6: lambda s, n: n == 10_000 and s not in ("series3", "rossler"),  # 48 jobs: kinked maps at n = 10^4, ~22 CPU-h
            7: lambda s, n: (n == 10_000 and s in ("series3", "rossler")) or (s == "bcnf" and n == 100_000)}
            # 7: 16 jobs, ~24 CPU-h: BCNF at n = 10^5 (method up to ~3.9 h) and series3 / Rossler at n = 10^4
assert all(sum(f(s, n) for f in SESSIONS.values()) == 1 for s, n, _ in ALL_UNITS), "each unit in exactly one session"
COMMON = 80
name = lambda s, n, ic: f"{s}_{n}_ic{ic}"


def environment():
    env = dict(python=platform.python_version(), machine=platform.machine())
    for mod in ("numpy", "scipy", "sklearn", "torch"):
        try:
            env[mod] = __import__(mod).__version__
        except Exception as e:
            env[mod] = f"unavailable ({type(e).__name__})"
    try:
        env["cpu"] = next(l.split(":", 1)[1].strip() for l in open("/proc/cpuinfo") if l.startswith("model name"))
    except Exception:
        env["cpu"] = "unknown"
    env["OPENBLAS_CORETYPE"] = os.environ.get("OPENBLAS_CORETYPE", "(auto)")
    try:
        import threadpoolctl
        env["blas"] = [{k: i.get(k) for k in ("internal_api", "version", "architecture")}
                       for i in threadpoolctl.threadpool_info()]
    except Exception:
        pass
    try:
        env["commit"] = subprocess.run(["git", "-C", REPO, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    except Exception:
        pass
    return env


def apply_method():
    sys.path.insert(0, os.path.dirname(HERE))
    import v4_model
    v4_model.apply_settings()
    return v4_model.fit_v4


class Fallback:
    """ChaosSplat with the out-of-coverage fallback: queries whose nearest training window (at ChaosSplat's window)
    is farther than the training-only threshold are predicted by the S-map (or the median of ChaosSplat, S-map and
    local polynomial). Applied per query, so closed-loop rollouts use it at every step."""

    def __init__(self, base, others, tree, thr, mode):
        self.base, self.others, self.tree, self.thr, self.mode = base, others, tree, thr, mode
        self.m = max([base.m] + [mm for _, mm in others.values()])
        self.n_flagged = 0

    def predict(self, H):
        H = np.atleast_2d(np.asarray(H, float))
        out = np.asarray(self.base.predict(H[:, :self.base.m]), float).reshape(-1)
        far = self.tree.query(H[:, :self.base.m], 1)[0] > self.thr
        if far.any():
            self.n_flagged += int(far.sum())
            sm, msm = self.others["S-map"]
            p_sm = np.asarray(sm.predict(H[far, :msm]), float).reshape(-1)
            if self.mode == "smap":
                out[far] = p_sm
            else:
                lp, mlp = self.others["local polynomial"]
                p_lp = np.asarray(lp.predict(H[far, :mlp]), float).reshape(-1)
                out[far] = np.median(np.stack([out[far], p_sm, p_lp]), 0)
        return out


def fallback_model(f, tr, va):
    from scipy.spatial import cKDTree
    from run_heldout import own_window
    ttr = np.arange(f.m - 1, len(tr) - 1)
    X = np.stack([tr[ttr - j] for j in range(f.m)], 1)
    tree = cKDTree(X)
    thr = float(np.quantile(tree.query(X, 2)[0][:, 1], METHOD["far_q"]))
    others = {}
    names = (("S-map (Sugihara)", "S-map"),) + ((("Farmer-Sidorowich local polynomial", "local polynomial"),)
                                                if METHOD["fallback"] == "median" else ())
    for nm, short in names:
        model, mm, _ = own_window(nm, tr, va, lambda s: None)
        others[short] = (model, mm)
    return Fallback(f, others, tree, thr, METHOD["fallback"])


# ---- clocks (for the paper's complexity and timing tables): wrappers only, every computation is unchanged ----
CLOCKS = {}  # stage label -> [calls, wall seconds, CPU seconds]; inclusive of nested stages


def clock_wrap(mod, attr, label):
    """Time a function (wall and CPU, inclusive of nested calls); arguments and result pass through unchanged."""
    orig = getattr(mod, attr, None)
    if orig is None or getattr(orig, "_clocked", False):
        return

    def timed(*a, **kw):
        w0, c0 = time.perf_counter(), time.process_time()
        try:
            return orig(*a, **kw)
        finally:
            c = CLOCKS.setdefault(label, [0, 0.0, 0.0])
            c[0] += 1
            c[1] += time.perf_counter() - w0
            c[2] += time.process_time() - c0
    timed._clocked = True
    setattr(mod, attr, timed)


def install_clocks():
    """Stage clocks; installed after apply_method (channels and multi-view define some of these functions). Labels
    are indented by nesting: an indented stage's time is included in the stage above it."""
    import gscn, probe_composite as PC, probe_candidate, chaossplat_v2 as V2, chaossplat_v3 as V3, probe_nn_patch as P
    for mod, attr, label in (
            (gscn, "train", "gscn.train: window search + full fit (base, window and v1 models)"),
            (gscn, "search_dim", "  window search (proxy fits, m = m0 .. cap)"),
            (gscn, "_fit_at", "  full fit at the chosen window"),
            (gscn, "fit_splat_field", "splat fitting, every fit_splat_field call"),
            (gscn, "fit_trend", "  global polynomial trend"),
            (gscn, "_densify_schedule", "  densification schedules (fit / validate / densify rounds)"),
            (gscn, "rollout_r2", "closed-loop validation (rollout_r2, every call)"),
            (PC, "_hinges", "hinge search, window models"),
            (probe_candidate, "_hinges", "hinge search, colour-channel models"),
            (PC, "_horizon_models", "colour channels: h = 2, 4 fits, refits and hinges"),
            (V2, "fit_svd", "SVD-embedding candidates"),
            (V3, "_fit_lag_views", "lagged views (multi-view)"),
            (P, "train_patch", "neural patch training (frozen v2 only)")):
        clock_wrap(mod, attr, label)


def model_size(obj):
    """Splat fields inside a fitted model (any nesting: seeds, windows, channels, views): count, splats, coefficients."""
    seen, fields = set(), []

    def walk(o, depth):
        if depth > 10 or id(o) in seen:
            return
        seen.add(id(o))
        mu = getattr(o, "mu", None)
        if isinstance(mu, np.ndarray) and hasattr(o, "coef"):
            fields.append((int(mu.shape[0]), int(np.asarray(o.coef).size)))
        items = (list(o.values()) if isinstance(o, dict) else list(o) if isinstance(o, (list, tuple))
                 else list(vars(o).values()) if hasattr(o, "__dict__") else [])
        for x in items:
            if not isinstance(x, (np.ndarray, str, bytes, int, float, bool, type(None))):
                walk(x, depth + 1)
    walk(obj, 0)
    return dict(splat_fields=len(fields), splats=sum(f[0] for f in fields), coefficients=sum(f[1] for f in fields))


class CpuClock:
    """Wall and CPU seconds of a block."""
    def __enter__(self):
        self.w0, self.c0 = time.perf_counter(), time.process_time()
        return self

    def __exit__(self, *a):
        self.wall, self.cpu = time.perf_counter() - self.w0, time.process_time() - self.c0


VIEW_K_CAP = [False]


def install_baseline_guard():
    """k nearest neighbours capped at the training-set size. The baselines' adaptive search doubles k past any grid
    edge; on uninformative inputs (an SVD or lagged view without information, time-shuffled data) it reached k > N and
    the k-d tree query returned out-of-range indices (IndexError: development series5 n = 10^4 view search). Capped,
    k = N means "every training point" and the search stops because the step past the edge is no better. Changes no
    result that did not crash. In-memory patch; baselines_local.py itself is unchanged."""
    import baselines_local as BL
    orig = BL._KNNRegressor._solve
    if getattr(orig, "_capped", False):
        return

    def _solve(self, Q, *a, **kw):
        k0 = self.k
        cap = len(self.X)
        if VIEW_K_CAP[0]:  # inside the view search only: four times the largest neighbourhood of the method's grid
            m = Q.shape[1] if np.ndim(Q) == 2 else 1
            cap = min(cap, 32 * (1 + m + m * (m + 1) // 2) if getattr(self, "degree", 1) == 2 else 64 * (m + 1))
        if k0 > cap:
            self.k = cap
        try:
            return orig(self, Q, *a, **kw)
        finally:
            self.k = k0
    _solve._capped = True
    BL._KNNRegressor._solve = _solve


# ---- embedding parity for the baselines (fairness): the same input views and selection rule as ChaosSplat ----
class _Own:
    def __init__(self, model, m):
        self.model, self.m = model, m

    def predict(self, H):
        return np.asarray(self.model.predict(np.atleast_2d(np.asarray(H, float))[:, :self.m])).reshape(-1)


def _capped_predict(model, X):
    """A view's baseline predicts with the neighbourhood cap it was tuned with (VIEW_K_CAP)."""
    VIEW_K_CAP[0] = True
    try:
        return np.asarray(model.predict(X)).reshape(-1)
    finally:
        VIEW_K_CAP[0] = False


class _SVDView:
    def __init__(self, model, mean, V, L):
        self.model, self.mean, self.V, self.m = model, mean, V, L

    def predict(self, H):
        H = np.atleast_2d(np.asarray(H, float))
        return _capped_predict(self.model, (H[:, :self.m] - self.mean) @ self.V)


class _LagView:
    def __init__(self, model, mm, tau):
        self.model, self.mm, self.tau, self.m = model, mm, tau, (mm - 1) * tau + 1

    def predict(self, H):
        H = np.atleast_2d(np.asarray(H, float))
        return _capped_predict(self.model, H[:, [j * self.tau for j in range(self.mm)]])


class _ViewMean:
    def __init__(self, views):
        self.views, self.m = views, max(v.m for v in views)

    def predict(self, H):
        H = np.atleast_2d(np.asarray(H, float))
        return np.mean([v.predict(H[:, :v.m]) for v in self.views], 0)


def baseline_with_views(nm, tr, va, own_model, own_m):
    """A classical baseline given every input view ChaosSplat may use, chosen by ChaosSplat's own long-window rule
    (multiview_v3 / fit_v3): candidates are the baseline on its own validated window, on each SVD embedding of the
    12-candidate grid, and on each lagged delay view; every candidate's hyperparameters are validated by the
    baseline's own adaptive search at that view's input dimension; among the closed-loop-stable candidates
    (gscn._stability_filter on rollout_r2), the mean of those within 1/0.8 of the best validation MSE (from a common
    start) is the prediction. Offered on every system, with no window gate: more generous than ChaosSplat's own
    rule (views only when its base window is >= 5). Training data for fitting, validation for every choice."""
    import gscn
    from gscn import embed
    from baselines_local import fit_validated_adaptive, classical_candidates  # own_window's grids
    import multiview_v3 as MV
    def fit_at(X, y, Xv, yv, dim):
        # neighbourhoods capped at four times the grid's largest inside the view search (VIEW_K_CAP): an uninformative
        # view otherwise drives the adaptive search to k = N, where every prediction is a least-squares fit on all
        # training points (development: > 2 h per view search at n = 10^4); such a view is never near the best one
        VIEW_K_CAP[0] = True
        try:
            return fit_validated_adaptive([c for c in classical_candidates(dim)[nm] if getattr(c, "k", 0) < len(X)],
                                          dim, X, y, Xv, yv, log=lambda s: None)[1]
        finally:
            VIEW_K_CAP[0] = False
    tv0 = time.time()
    cands = [("own window", _Own(own_model, own_m))]
    for L, k in WIDE_GRID:
        X, y = embed(tr, L); Xv, yv = embed(va, L)
        mean = X.mean(0)
        V = np.linalg.svd(X - mean, full_matrices=False)[2][:k].T
        cands.append((f"svd L={L} k={k}", _SVDView(fit_at((X - mean) @ V, y, (Xv - mean) @ V, yv, k), mean, V, L)))
        print(f"  {nm} view svd L={L} k={k} fitted at {time.time() - tv0:.0f}s", flush=True)
    for mm, tau in MV.LAG_VIEWS:
        span = (mm - 1) * tau
        Lw = lambda S, t: np.stack([S[t - j * tau] for j in range(mm)], 1)
        ttr, tva = np.arange(span, len(tr) - 1), np.arange(span, len(va) - 1)
        cands.append((f"lag m={mm} tau={tau}", _LagView(fit_at(Lw(tr, ttr), tr[ttr + 1], Lw(va, tva), va[tva + 1], mm), mm, tau)))
        print(f"  {nm} view lag m={mm} tau={tau} fitted at {time.time() - tv0:.0f}s", flush=True)
    t0 = max(c.m for _, c in cands)
    tv = np.arange(t0, len(va) - 1)
    v = [float(np.mean((c.predict(np.stack([va[tv - j] for j in range(c.m)], 1)) - va[tv + 1]) ** 2)) for _, c in cands]
    r2 = []
    for _, c in cands:
        VIEW_K_CAP[0] = True  # the same capped neighbourhoods at prediction time
        try:
            r2.append(float(gscn.rollout_r2(c.predict, va, c.m)))
        finally:
            VIEW_K_CAP[0] = False
    print(f"  {nm} closed-loop checks done at {time.time() - tv0:.0f}s", flush=True)
    ok = gscn._stability_filter(r2)
    i = min(ok, key=lambda j: v[j])
    band = [j for j in ok if v[j] <= v[i] / MV.TT]
    model = cands[i][1] if len(band) == 1 else _ViewMean([cands[j][1] for j in band])
    info = dict(views_averaged=[cands[j][0] for j in band],
                candidates={nm_: dict(val=v[j], closed_loop_r2=r2[j]) for j, (nm_, _) in enumerate(cands)})
    return model, info


def job(system, n, ic, part):
    assert ic in ICS, "this protocol uses initial conditions 9 and 10 only"
    import budget_data, gscn
    from bench_common import GSCN_CONFIG
    from run_heldout import own_window
    from run_learning_curve import evaluate
    tr_all, va_all, te = budget_data.load(system, ic)
    tr, va, te = tr_all[:n].astype(np.float64), va_all[:max(250, n // 4)].astype(np.float64), te.astype(np.float64)
    t = np.arange(32, len(te) - 1)
    errs = {}

    def score(key, predict, m, extra=None):
        tt = t[t >= m - 1]
        Q = np.stack([te[tt - j] for j in range(m)], 1)
        with CpuClock() as cp:
            e = (np.asarray(predict(Q)).reshape(-1) - te[tt + 1]) ** 2
        with CpuClock() as cr:
            ev = evaluate(lambda H: predict(H[:, ::-1][:, :m]), te)
        errs[key] = e.astype(np.float32)
        timing = dict(predict_queries=int(len(tt)), predict_seconds=cp.wall, predict_cpu_seconds=cp.cpu,
                      predict_us_per_query=1e6 * cp.cpu / len(tt), rollout_seconds=cr.wall, rollout_cpu_seconds=cr.cpu)
        return dict(mse=float(e.mean()), mse_from80=float(e[tt >= COMMON].mean()), median=float(np.median(e)),
                    q999=float(np.quantile(e, 0.999)), max=float(e.max()), first_test_index=int(tt[0]),
                    unexpl5=1 - ev["cum_r2"][4], unexpl20=1 - ev["cum_r2"][19], m=m, timing=timing, **(extra or {}))

    res = dict(system=system, n=n, ic=ic, part=part, environment=environment())
    if part == "method":
        fit = apply_method()
        res["method_settings"] = METHOD
        install_clocks()
        import probe_composite as PC, v4_model
        clock_wrap(v4_model, "referee_kinks", "v4 referee: network kinks and pooled hinge models")
        seed_done, seed_cpu, fc = [], [], PC.fit_composite

        def timed_fc(*a, **kw):  # seeds run in order, channel model first: seed_done[0] = the one-seed model's fit time
            r = fc(*a, **kw)
            seed_done.append(time.time() - t0)
            seed_cpu.append(time.process_time() - c0)
            return r
        PC.fit_composite = timed_fc
        t0, c0 = time.time(), time.process_time()
        with CpuClock() as cf:
            f = fit(tr, va)
        t_fit = time.time() - t0
        PC.fit_composite = fc
        res["ChaosSplat v4"] = score("ChaosSplat v4", f.predict, f.m,
                                     dict(time=t_fit, fit_cpu_seconds=cf.cpu, size=model_size(f), meta=f.meta,
                                          v4_stats=dict(v4_model.V4Model.STATS)))
        res["ChaosSplat (changed)"] = res["ChaosSplat v4"]  # the claims' key (report)
        res["seed_done_seconds"], res["seed_done_cpu_seconds"] = seed_done, seed_cpu
        stages = getattr(f, "stages", None) or {}
        B = stages.get("channels", f)  # the channel model (= f itself on the long-window path or a smooth map)
        if "v3 (no channels)" in stages:
            A = stages["v3 (no channels)"]
            res["ChaosSplat v3"] = score("ChaosSplat v3", A.predict, A.m, dict(stage=True))
            res["ChaosSplat final (channels)"] = score("ChaosSplat final (channels)", B.predict, B.m, dict(stage=True))
            # ablation: the network referee on its own (kink-cut kNN graph, heat-kernel weights; no splats), to show
            # how much of v4 comes from the kink handling and how much from the splat members (reported, not claimed)
            NR = getattr(f, "referee", None)
            if NR is not None:
                res["Network model alone"] = score("Network model alone",
                                                   lambda Q: NR.predict_at(Q, np.ones(len(Q), bool))[0], f.m_ref,
                                                   dict(stage=True))
        else:  # no channel built (long-window path or smooth map): v3, the channel model and v4 coincide
            res["ChaosSplat v3"] = dict(res["ChaosSplat v4"], same_as_v4=True)
            res["ChaosSplat final (channels)"] = dict(res["ChaosSplat v4"], same_as_v4=True)
        st = (getattr(B, "stages", None) or {}).get("seed-0 composite")
        res["ChaosSplat one seed"] = (score("ChaosSplat one seed", st.predict, st.m, dict(time=seed_done[0], fit_cpu_seconds=seed_cpu[0],
                                                                                       size=model_size(st)))
                                      if st is not None and seed_done else dict(res["ChaosSplat v4"], same_as_three_seed=True))
        mixes = getattr(B, "mixes", None) if st is not None else None
        for i, mx in enumerate((mixes or [])[1:], 1):
            res[f"ChaosSplat seed {i} alone"] = score(f"ChaosSplat seed {i} alone", mx.predict, mx.m,
                                                      dict(seed_fit_seconds=seed_done[i] - seed_done[i - 1]))
        # the six per-seed models of v4 (kinked maps): signed test residuals (prediction - truth) from t = 32, so the
        # seed spread and any other combination of the same models can be examined afterwards (reported, never claims)
        if getattr(f, "members", None):
            resid = {}
            for i, mb in enumerate(f.members):
                tt = t[t >= mb.m - 1]
                p = np.asarray(mb.predict(np.stack([te[tt - j] for j in range(mb.m)], 1))).reshape(-1)
                resid[f"{'v3' if i < 3 else 'channels'} seed {i % 3}"] = (p - te[tt + 1]).astype(np.float32)
                resid[f"{'v3' if i < 3 else 'channels'} seed {i % 3} first_test_index"] = np.array(tt[0])
            tt = t[t >= f.m - 1]
            resid["v4"] = (np.asarray(f.predict(np.stack([te[tt - j] for j in range(f.m)], 1))).reshape(-1)
                           - te[tt + 1]).astype(np.float32)
            resid["v4 first_test_index"] = np.array(tt[0])
            os.makedirs(OUT, exist_ok=True)
            np.savez_compressed(os.path.join(OUT, f"{name(system, n, ic)}__{part}_members.npz"), **resid)
    elif part == "v2":
        from chaossplat_v2 import fit_v2
        install_clocks()
        t0 = time.time()
        with CpuClock() as cf:
            f = fit_v2(tr, va)
        res["ChaosSplat v2"] = score("ChaosSplat v2", f.predict, f.m, dict(time=time.time() - t0, fit_cpu_seconds=cf.cpu,
                                                                            size=model_size(f), meta=f.meta))
    else:
        t0 = time.time()
        gscn.SEED = 0
        with CpuClock() as cf:
            v1, m1 = gscn.train(tr, va, log=lambda s: None, **GSCN_CONFIG)
        res["ChaosSplat v1"] = score("ChaosSplat v1", v1.predict, m1, dict(time=time.time() - t0, fit_cpu_seconds=cf.cpu,
                                                                          size=model_size(v1)))
        sys.path.insert(0, os.path.dirname(HERE))  # multiview_v3 (lagged views and margin), as in apply_method
        install_baseline_guard()
        for nm, short in (("S-map (Sugihara)", "S-map"), ("Farmer-Sidorowich local polynomial", "local polynomial")):
            t0 = time.time()
            with CpuClock() as cf:
                model, mm, _ = own_window(nm, tr, va, lambda s: None)
            t_own = time.time() - t0
            # lazy learners: the model is the stored training set plus a k-d tree; all fitting happens per query
            res[short + " (own window only)"] = score(short + " (own window only)", model.predict, mm,
                                                      dict(time=t_own, fit_cpu_seconds=cf.cpu, model=repr(model),
                                                           stored_points=int(len(getattr(model, "X", ())))))
            # fairness: the baseline with every input view ChaosSplat may use and the same selection rule; this is
            # the baseline the claims use (it can only be at least as good on validation as the own window alone)
            with CpuClock() as cv:
                vm, vinfo = baseline_with_views(nm, tr, va, model, mm)
            res[short] = score(short, vm.predict, vm.m, dict(time=t_own + cv.wall, fit_cpu_seconds=cf.cpu + cv.cpu,
                                                             view_search_seconds=cv.wall, views=vinfo))
    import resource
    res["clocks"] = {k: dict(calls=c, wall_seconds=w, cpu_seconds=cp) for k, (c, w, cp) in CLOCKS.items()}
    res["peak_rss_mb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    res["sizes"] = dict(n_train=int(len(tr)), n_val=int(len(va)), n_test=int(len(te)))
    os.makedirs(OUT, exist_ok=True)
    stem = os.path.join(OUT, f"{name(system, n, ic)}__{part}")
    np.savez_compressed(stem + "_errors.npz", **errs)
    json.dump(res, open(stem + ".json", "w"), indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
    print(f"{name(system, n, ic)} {part} done", flush=True)


def precheck():
    """Fresh data for ICs 9 and 10. budget_data starts IC i at offset i and, while a trajectory is invalid, retries at
    i + 5j; IC 0 is the paper's own trajectory. Offsets 9 + 5j and 10 + 5j are therefore reachable from no IC used
    before except ICs 4 and 5 (i = 1..8: only i = 4 and i = 5 share the residues 9 and 10 mod 5), so the data are fresh
    exactly when ICs 4 and 5 kept offsets 4 and 5. ICs 9 and 10 may themselves need a retry (recorded, still fresh).
    Generates ICs 4, 5, 9, 10 if needed and uses only the recorded offsets, never the series."""
    import budget_data
    ok = True
    for s in SYSTEMS:
        for ic in (4, 5) + ICS:
            budget_data.load(s, ic)
            path = budget_data.data_path(os.path.join("budget", f"{s}_ic{ic}.npy")) + ".x0.txt"
            k = int(re.search(r"\+ (\d+) x", open(path).read()).group(1))
            good = k == ic if ic in (4, 5) else k % 5 == ic % 5
            ok &= good
            note = "ok" if k == ic else ("ok (retry: fresh offset)" if good else "COLLISION RISK: offset differs from the IC")
            print(f"  {s} ic{ic}: offset {k} {note}")
    print("precheck", "passed" if ok else "FAILED (do not run; amend the protocol)")
    os.makedirs(OUT, exist_ok=True)
    json.dump(dict(passed=bool(ok), environment=environment()), open(os.path.join(OUT, "precheck.json"), "w"), indent=1)
    return ok


HOLD = ""


def est_hours(system, n, part):
    """Median job hours in the ICs 7-8 run on Kaggle (4 workers): the order in which a session starts its jobs."""
    if n == 100_000:
        return {"method": 2.0 if system == "series3" else 3.0, "v2": 4.8 if system == "series3" else 1.8,
                "baselines": 3.2 if system == "series3" else 2.3}[part]
    return {"method": 0.75 if system == "rossler" else 0.5, "v2": 0.6 if system == "series3" else 0.3,
            "baselines": 2.3 if system == "rossler" else (1.2 if system == "series3" else 0.65)}[part]


def run(workers, session=None):
    assert not HOLD, f"do not run: {HOLD}"
    pre = os.path.join(OUT, "precheck.json")
    assert os.path.exists(pre) and json.load(open(pre))["passed"], "run 'precheck' first; it must pass"
    os.makedirs(os.path.join(OUT, "logs"), exist_ok=True)
    todo = [(s, n, ic, p) for s, n, ic in UNITS for p in PARTS(s)
            if not os.path.exists(os.path.join(OUT, f"{name(s, n, ic)}__{p}.json"))
            and (session is None or SESSIONS[session](s, n))]
    # longest first (job hours estimated from the ICs 7-8 run on Kaggle; only the order depends on them)
    todo.sort(key=lambda u: -est_hours(u[0], u[1], u[3]))
    running = []
    while todo or running:
        while todo and len(running) < workers:
            u = todo.pop(0)
            fh = open(os.path.join(OUT, "logs", f"{name(*u[:3])}__{u[3]}.log"), "w")
            running.append((subprocess.Popen([sys.executable, __file__, "job", u[0], str(u[1]), str(u[2]), u[3]],
                                             stdout=fh, stderr=subprocess.STDOUT), fh))
        time.sleep(15)
        for p, fh in list(running):
            if p.poll() is not None:
                fh.close(); running.remove((p, fh))


BOOT_BLOCK, BOOT_N, BOOT_SEED = 500, 2000, 0  # moving-block bootstrap of per-point errors (decided before any result)


def ratio_ci(e_a, e_b):
    """95% interval of MSE(a) / MSE(b) on the common test set from paired per-point squared errors, by a moving-block
    bootstrap (blocks of BOOT_BLOCK consecutive test points keep the series' serial dependence; same blocks for a
    and b, so the comparison is paired)."""
    n = min(len(e_a), len(e_b))
    e_a, e_b = np.asarray(e_a[-n:], float), np.asarray(e_b[-n:], float)
    rng = np.random.default_rng(BOOT_SEED)
    nb = int(np.ceil(n / BOOT_BLOCK))
    starts = rng.integers(0, n - BOOT_BLOCK + 1, size=(BOOT_N, nb))
    idx = (starts[:, :, None] + np.arange(BOOT_BLOCK)).reshape(BOOT_N, -1)[:, :n]
    r = e_a[idx].mean(1) / np.maximum(e_b[idx].mean(1), 1e-300)
    return float(e_a.mean() / max(e_b.mean(), 1e-300)), float(np.quantile(r, 0.025)), float(np.quantile(r, 0.975))


def common_errors(s, n, ic, part, key):
    """Per-point squared errors of one method on the common test set t >= COMMON (saved by job)."""
    f = os.path.join(OUT, f"{name(s, n, ic)}__{part}.json")
    z = os.path.join(OUT, f"{name(s, n, ic)}__{part}_errors.npz")
    if not (os.path.exists(f) and os.path.exists(z)):
        return None
    E = np.load(z)
    # without a fallback "ChaosSplat (changed)" is the same model as "ChaosSplat (no fallback)" (stored once), and on
    # the long-window path the one-seed variant is the three-seed model (same_as_three_seed: not stored separately)
    src = key if key in E.files else ("ChaosSplat v4" if "ChaosSplat v4" in E.files else "ChaosSplat (no fallback)")
    first = json.load(open(f))[src]["first_test_index"]
    return E[src][COMMON - first:]


def report():
    """Claims use the one-step MSE on the COMMON test set (t >= COMMON = 80, every method's window fits), so every
    method is scored on exactly the same test points; the per-method-start MSE is printed for reference."""
    M = "mse_from80"
    R = {}
    for s, n, ic in UNITS:
        r = {}
        for p in PARTS(s):
            f = os.path.join(OUT, f"{name(s, n, ic)}__{p}.json")
            if os.path.exists(f):
                r.update({k: v for k, v in json.load(open(f)).items() if isinstance(v, dict) and M in v})
        R[(s, n, ic)] = r
    print("one-step MSE on the common test set t >= 80 (ChaosSplat v4 and its one-seed variant vs best baseline; v2)")
    for (s, n, ic), r in R.items():
        if "ChaosSplat (changed)" in r and all(b in r for b in BASE):
            b = min(BASE, key=lambda k: r[k][M])
            c = r["ChaosSplat (changed)"]
            v2 = f"  v2 {r['ChaosSplat v2'][M]:.2e}" if "ChaosSplat v2" in r else ""
            o = r.get("ChaosSplat one seed")
            one = (f"  one seed {o[M]:.2e} ({o['time']:.0f}s) {'win' if o[M] < r[b][M] else 'LOSS'}" if o else "")
            print(f"  {s:12s} n={n:6d} ic{ic}  ChaosSplat v4 {c[M]:.2e} ({c['time']:.0f}s)  {b} {r[b][M]:.2e}  "
                  f"{'win' if c[M] < r[b][M] else 'LOSS'}{one}{v2}  (per-method start: {c['mse']:.2e})")
        else:
            print(f"  {s:12s} n={n:6d} ic{ic}  incomplete: {sorted(r)}")
    print("\nMSE ratio ChaosSplat / best baseline on the common test set, 95% moving-block bootstrap interval "
          "(a win whose interval contains 1 is reported as 'not resolved')")
    for (s, n, ic), r in R.items():
        if "ChaosSplat (changed)" in r and all(b in r for b in BASE):
            b = min(BASE, key=lambda k: r[k][M])
            eb = common_errors(s, n, ic, "baselines", b)
            for key in ("ChaosSplat (changed)", "ChaosSplat one seed"):
                ea = common_errors(s, n, ic, "method", key) if key in r else None
                if ea is not None and eb is not None:
                    q, lo, hi = ratio_ci(ea, eb)
                    tag = "resolved win" if hi < 1 else "resolved loss" if lo > 1 else "not resolved"
                    print(f"  {s:12s} n={n:6d} ic{ic}  {key:22s} / {b:16s} {q:.3g} [{lo:.3g}, {hi:.3g}]  {tag}")
    print("\nseed sensitivity: each channel-model seed alone vs that model's seed median and v4 (common test set)")
    for (s, n, ic), r in R.items():
        one = [r[k][M] for k in ("ChaosSplat one seed", "ChaosSplat seed 1 alone", "ChaosSplat seed 2 alone") if k in r]
        if len(one) == 3 and "ChaosSplat (changed)" in r and "ChaosSplat final (channels)" in r:
            print(f"  {s:12s} n={n:6d} ic{ic}  seeds alone {' '.join(f'{x:.2e}' for x in one)}  spread "
                  f"{max(one) / max(min(one), 1e-300):.1f}x  seed median {r['ChaosSplat final (channels)'][M]:.2e}"
                  f"  v4 {r['ChaosSplat (changed)'][M]:.2e}")
    print("\nv4 relative to v2, v3 and the previous final model (MSE ratio on the common test set); keep-the-wins rule:"
          " v4 wins wherever v2 wins")
    for (s, n, ic), r in R.items():
        if "ChaosSplat (changed)" in r and all(b in r for b in BASE):
            bb = min(r[b][M] for b in BASE)
            c = r["ChaosSplat (changed)"][M]
            cells = [f"/{lab} {c / r[k][M]:.3g}" for k, lab in (("ChaosSplat v2", "v2"), ("ChaosSplat v3", "v3"),
                                                                 ("ChaosSplat final (channels)", "final")) if k in r]
            kept = ("" if "ChaosSplat v2" not in r else
                    "  v2 win kept" if r["ChaosSplat v2"][M] < bb and c < bb else
                    "  v2 WIN LOST" if r["ChaosSplat v2"][M] < bb else "  (v2 no win)")
            print(f"  {s:12s} n={n:6d} ic{ic}  " + "  ".join(cells) + kept)
    print("\nablation ladder (reported, not used for claims): v1 -> v2 -> v3 -> final (channels) -> v4; one seed; the network model alone")
    for (s, n, ic), r in R.items():
        cells = []
        for k, lab in (("ChaosSplat v1", "v1"), ("ChaosSplat v2", "v2"), ("ChaosSplat v3", "v3"),
                       ("ChaosSplat final (channels)", "final (channels)"), ("ChaosSplat (changed)", "v4"),
                       ("ChaosSplat one seed", "one seed"), ("Network model alone", "network alone")):
            tm = f"{r[k]['time']:.0f}s" if "time" in r.get(k, {}) else "same fit"
            cells.append(f"{lab} {r[k][M]:.2e} ({tm})" if k in r else f"{lab} -")
        b = min((r[k][M] for k in BASE if k in r), default=float("nan"))
        print(f"  {s:12s} n={n:6d} ic{ic}  " + "  ".join(cells) + f"  | best baseline {b:.2e}")
    print("\nwins (both initial conditions), the protocol's rule")
    for s in SYSTEMS:
        for n in sorted({u[1] for u in UNITS if u[0] == s}, reverse=True):
            rs = [R[(s, n, ic)] for ic in ICS]
            if all("ChaosSplat (changed)" in r and all(b in r for b in BASE) for r in rs):
                w = lambda k: all(k in r and r[k][M] < min(r[b][M] for b in BASE) for r in rs)
                print(f"  {s:12s} n={n:6d} v4 {'win' if w('ChaosSplat (changed)') else 'no win'}, "
                      f"one seed {'win' if w('ChaosSplat one seed') else 'no win'}")


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "job":
        job(sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), sys.argv[5])
    elif cmd == "precheck":
        sys.exit(0 if precheck() else 1)
    elif cmd == "run":
        run(int(sys.argv[2]) if len(sys.argv) > 2 else 4, int(sys.argv[3]) if len(sys.argv) > 3 else None)
    else:
        report()
