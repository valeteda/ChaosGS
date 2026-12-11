"""Budget study (BUDGET_PROTOCOL.md): accuracy against memory, cost at equal accuracy, construction time against
prediction savings, and their spread over initial conditions and training seeds.

One unit is (system, n, initial condition, seed), on budget_data's series: training = the first n points, validation
= the first max(250, n/4) points of the validation segment, test = the 3,000 windows of the test segment used
throughout the paper (one-step MSE, and 1 - cumulative R^2 over 20 closed-loop steps with float32 feedback).

  ChaosSplat      gscn.train with the paper's configuration and training seed `seed` (gscn.SEED). Every validated
                  round of every full fit is recorded (gscn.ROUND_HOOK), and two further schedules of the selected
                  trend and solver start from 16 and 64 splats (a transition network of as many nodes), so that small
                  budgets have candidates. At each memory budget the model is chosen as ChaosSplat chooses among its
                  candidates: per schedule the best round on validation that fits the budget, then the closed-loop
                  stability filter, then the lowest validation MSE.
  k-means splats  the ablation: for each budget's ChaosSplat model, splats at the k-means centres of the training
                  windows (as many as that model has), with the same window, trend, solver, local ridge path and
                  outlier-guard choice, fitted once without density control.
  local polynomial, S-map
                  the full library on a window of the method's own (run_heldout.own_window, the paper's rule), and at
                  every budget below the full library's size, smaller libraries: the first values of the training
                  series (prefix, stored as a series), or delay pairs (window and target) chosen from the training
                  pairs at random, by coverage (one pair per occupied cell of the coarsest grid with enough occupied
                  cells) or by error (a quarter at random, then three rounds adding the pairs the current library
                  predicts worst among 2 x 10^5 it does not hold); each library tuned on the whole validation segment
                  as in the paper (classical_candidates, self-extending grid).

Memory: serialized = the numbers an inference-only file must hold at the precision the code uses (ChaosSplat:
float64 centres, coefficients, trend and output bounds; local methods: their float32 training values, the series
itself for a full library, window-and-target pairs for a subset), plus HEADER bytes of hyperparameters; runtime =
the arrays the loaded model holds (float64 library or centres, coefficients, scales, k-d tree nodes and index).
Accuracy targets (1.1, 1.25, 1.5 x the full local polynomial's validation MSE): per method, the smallest serialized
model whose validation MSE meets the target; those models are saved for the timing phase, which loads each one from
its saved arrays and times initialisation, one prediction, a batch and a recursive trajectory, with nothing else
running.

    python run_budget_study.py unit lozi 100000 0 0     # -> results/budget/lozi_100000_ic0_s0.json
    python run_budget_study.py time                     # time every saved model not yet timed
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")  # one thread per process: timings comparable across methods and workers
os.environ.pop("GSCN_CHECKPOINT_DIR", None)  # every fit must run (and be recorded), never be resumed
import copy, glob, json, pickle, sys, time, tracemalloc, zlib
import numpy as np
from sklearn.cluster import MiniBatchKMeans

import gscn
from gscn import SplatField, embed, rollout_r2, _stability_filter, _densify_schedule, transition_network_init
import baselines_local as BL
from baselines_local import classical_candidates, fit_validated_adaptive, LocalPolynomial, SMap
from bench_common import GSCN_CONFIG, results_path
from run_learning_curve import evaluate
from run_heldout import own_window
import budget_data

OUT = results_path("budget")
MODELS = os.environ.get("BUDGET_MODELS", os.path.join(os.path.dirname(os.path.abspath(__file__)), "budget_models"))
LOGS = os.environ.get("BUDGET_LOGS", os.path.join(OUT, "logs"))  # Kaggle: outside the repository (pulls replace files)
CHECKPOINTS = bool(os.environ.get("BUDGET_CHECKPOINTS"))  # stage checkpoints of long runs (see unit's stage())
CKPT = os.path.join(OUT, "checkpoints")
CK_AFTER = float(os.environ.get("BUDGET_CK_AFTER", 1800))
SECOND_MACHINE = dict(ic=0, seed=0, n=(10_000, 100_000))  # runs whose models are kept for the second-machine check
KiB = 1024
LEVELS = [KiB * 2 ** j for j in range(11)]  # 1 KiB ... 1 MiB
HEADER = 64
EXTRA_K0 = (16, 64)
TARGETS = (1.1, 1.25, 1.5)
LP, SM = "Farmer-Sidorowich local polynomial", "S-map (Sugihara)"
SHORT = {LP: "local polynomial", SM: "S-map"}
STRATEGIES = ("prefix", "random", "coverage", "error")
POOL, ROUNDS = 200_000, 3
quiet = lambda s: None


# ---------- memory ----------
def tree_bytes(tree, owner):
    """k-d tree nodes and index permutation, plus its data unless it shares the model's array."""
    st = tree.__getstate__()
    b = st[0].nbytes + tree.indices.nbytes
    return b if np.shares_memory(tree.data, owner) else b + tree.data.nbytes


def cs_arrays(f):
    a = dict(mu=f.mu, coef=f.coef, bounds=np.r_[f._out_lo, f._out_hi, f._full_lo, f._full_hi],
             thr=np.atleast_1d(np.float64(f._outlier_threshold)))
    if f.trend is not None:
        a["tcoef"] = f.trend.coef
        if f.trend.mu is not None:
            a["tmu"], a["tsd"] = f.trend.mu, f.trend.sd
    return a


def cs_bytes(f):
    return HEADER + sum(v.nbytes for v in cs_arrays(f).values())


def cs_runtime(f):
    a = cs_arrays(f)
    return sum(v.nbytes for v in a.values()) + f.sig.nbytes + tree_bytes(f.tree, f.mu)


def lp_runtime(model):
    return model.X.nbytes + model.Y.nbytes + tree_bytes(model.tree, model.X)


# ---------- ChaosSplat with round recording ----------
class Recorder:
    """gscn.ROUND_HOOK: per (schedule, budget) the best validated round within the budget, and a trace of all."""

    def __init__(self, levels):
        self.levels, self.best, self.trace, self.active, self.k0 = levels, {}, [], False, 192

    def __call__(self, model, it, v_on, v_off, focus):
        if not self.active:
            return
        label = (model.m, None if model.trend is None else model.trend.degree, model.solver, float(focus), self.k0)
        b, v = cs_bytes(model), float(min(v_on, v_off))
        self.trace.append(dict(label=list(label), round=it, splats=len(model.mu), bytes=b, val=v,
                               val_guard_on=float(v_on), val_guard_off=float(v_off)))
        snap = None
        for L in self.levels:
            if b <= L and v < self.best.get((label, L), (np.inf,))[0]:
                if snap is None:
                    snap = copy.copy(model)
                    for k in gscn._FITTED_STATE:
                        setattr(snap, k, copy.deepcopy(getattr(model, k)))
                    snap._rescale()  # scales and tree of the copied centres (the same values)
                    snap.guard = bool(v_on <= v_off)
                    snap.label, snap.round = label, it
                self.best[(label, L)] = (v, snap)


def chaossplat(tr, va, seed, rec, log, msearch_dir=None):
    """msearch_dir: where gscn keeps the scores of its window search (gscn._checkpoint, tag "msearch"), so that a re-run
    of a stopped run reuses the windows already scored; the fits themselves are never resumed from a checkpoint (their
    rounds must be recorded). None: nothing saved."""
    gscn.SEED = seed
    gscn.ROUND_HOOK = rec
    fit_at, checkpoint = gscn._fit_at, gscn._checkpoint
    if msearch_dir:
        os.environ["GSCN_CHECKPOINT_DIR"] = msearch_dir
        gscn._checkpoint = lambda tag, *a, **k: checkpoint(tag, *a, **k) if tag == "msearch" else None

    def recorded(*a, **k):  # the full fits (not search_dim's proxy fits) are the candidates
        rec.active = True
        try:
            return fit_at(*a, **k)
        finally:
            rec.active = False
    gscn._fit_at = recorded
    try:
        t0, c0 = time.perf_counter(), time.process_time()
        model, m = gscn.train(tr, va, log=log, **GSCN_CONFIG)
        t_train, c_train = time.perf_counter() - t0, time.process_time() - c0
        # small-budget schedules: the selected trend and solver from 16 and 64 splats
        t0, c0 = time.perf_counter(), time.process_time()
        X, y = embed(tr, m)
        Xv, yv = embed(va, m)
        T = None if model.trend is None else model.trend.predict(X)
        rec.active = True
        for K0 in EXTRA_K0:
            rec.k0 = K0
            c, _ = transition_network_init(X, y if T is None else y - T, n_nodes=K0, K0=K0)
            f = SplatField(c, clip_radius=GSCN_CONFIG["clip_radius"], solver=model.solver)
            f.trend, f._scalar_y = model.trend, True
            _densify_schedule(f, X, y, Xv, yv, GSCN_CONFIG["rounds"], GSCN_CONFIG["Kmax"], quiet, y_trend=T,
                              focus=gscn.FOCUS_GRID[0], patience=gscn.PATIENCE)
        rec.active = False
        # per budget: best round per schedule within it, stability filter, lowest validation MSE
        r2, chosen = {}, {}
        for L in rec.levels:
            cands = [(v, s) for (lab, LL), (v, s) in rec.best.items() if LL == L]
            if not cands:
                continue
            for v, s in cands:
                if id(s) not in r2:
                    r2[id(s)] = rollout_r2(s.predict, va, s.m)
            ok = _stability_filter([r2[id(s)] for _, s in cands])
            chosen[L] = min((cands[i] for i in ok), key=lambda c: c[0])[1]
        t_sel, c_sel = time.perf_counter() - t0, time.process_time() - c0
    finally:
        gscn._fit_at, gscn.ROUND_HOOK, gscn.SEED, gscn._checkpoint = fit_at, None, 0, checkpoint
        os.environ.pop("GSCN_CHECKPOINT_DIR", None)
    return model, m, chosen, dict(train=t_train, train_cpu=c_train, budget_selection=t_sel, budget_selection_cpu=c_sel)


def kmeans_splats(snap, tr, va, seed):
    """The ablation model: snap's splat count at k-means centres, everything else as snap, no density control."""
    m, K = snap.m, len(snap.mu)
    X, y = embed(tr, m)
    Xv, yv = embed(va, m)
    T = None if snap.trend is None else snap.trend.predict(X)
    km = MiniBatchKMeans(K, random_state=seed, n_init=3, batch_size=4096).fit(X)
    f = SplatField(np.unique(km.cluster_centers_, axis=0), clip_radius=GSCN_CONFIG["clip_radius"], solver=snap.solver)
    f.trend, f._scalar_y = snap.trend, True
    _densify_schedule(f, X, y, Xv, yv, 1, 1, quiet, y_trend=T)  # local ridge path, one fit, guard on validation
    return f


# ---------- local methods ----------
def tune(name, m, X, y, Xv, yv):
    """The paper's tuning with no neighbourhood larger than the library (probe_equal_size_subsets.tune)."""
    cands = [c for c in classical_candidates(m)[name] if getattr(c, "k", 0) < len(X)]
    if not cands:
        return None, None
    edges = BL.edge_candidates
    BL.edge_candidates = lambda model, tried, m_: [c for c in edges(model, tried, m_) if getattr(c, "k", 0) < len(X)]
    try:
        val, model, _ = fit_validated_adaptive(cands, m, X, y, Xv, yv, log=quiet)
    finally:
        BL.edge_candidates = edges
    return val, model


def coverage(Xa, P, rng):
    """One pair per occupied cell of the coarsest regular grid (equal cells per axis over the training range) with at
    least P occupied cells; P of those cells at random when there are more."""
    lo, hi = Xa.min(0), Xa.max(0)
    U = (Xa - lo) / np.maximum(hi - lo, 1e-300)
    m = Xa.shape[1]

    def keys(g):
        c = np.minimum((U * g).astype(np.int64), g - 1)
        return np.ravel_multi_index(c.T, (g,) * m) if g ** m < 2 ** 62 else np.unique(c, axis=0, return_inverse=True)[1]

    a, b = 1, 2
    while len(np.unique(keys(b))) < P and b < 2 ** 30:
        a, b = b, 2 * b
    while b - a > 1:
        g = (a + b) // 2
        a, b = (g, b) if len(np.unique(keys(g))) < P else (a, g)
    perm = rng.permutation(len(Xa))
    _, first = np.unique(keys(b)[perm], return_index=True)
    reps = perm[first]
    return np.sort(rng.choice(reps, min(P, len(reps)), replace=False))


def error_driven(name, m, Xa, ya, Xv, yv, P, rng):
    held = np.zeros(len(Xa), bool)
    held[rng.choice(len(Xa), max(P // 4, min(P, 4 * (m + 2))), replace=False)] = True
    _, model = tune(name, m, Xa[held], ya[held], Xv, yv)
    for r in range(ROUNDS):
        add = (P - held.sum()) // (ROUNDS - r)
        free = np.flatnonzero(~held)
        if add <= 0 or not len(free) or model is None:
            break
        pool = rng.choice(free, min(POOL, len(free)), replace=False)
        model.fit(Xa[held], ya[held])
        err = np.abs(np.asarray(model.predict(Xa[pool])).ravel() - ya[pool])
        err = np.where(np.isfinite(err), err, np.inf)
        held[pool[np.argsort(-err)[:add]]] = True
    return np.flatnonzero(held)


def local_hyper(model):
    return dict(cls=type(model).__name__, k=model.k, degree=getattr(model, "degree", 1),
                theta=getattr(model, "theta", 0.0), ridge=model.ridge)


# ---------- saving and loading models (the timing phase and the second-machine check use the saved arrays) ----------
def save_model(path, kind, arrays, meta):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.savez(path + ".tmp.npz", **arrays)
    os.replace(path + ".tmp.npz", path + ".npz")
    json.dump(dict(meta, kind=kind), open(path + ".json", "w"), indent=1)


def load_model(path):
    """Inference model from saved arrays: (predict(H newest-first) function, model object, meta)."""
    meta = json.load(open(path + ".json"))
    z = dict(np.load(path + ".npz"))
    if meta["kind"] == "chaossplat":
        from polyprop_lite import PolyPropLite
        f = SplatField(z["mu"], topk=meta["topk"], clip_radius=None, solver=meta["solver"])
        f.coef, f.guard, f._scalar_y = z["coef"], meta["guard"], True
        f._out_lo, f._out_hi, f._full_lo, f._full_hi = (z["bounds"][i:i + 1] for i in range(4))
        f._outlier_threshold = float(z["thr"][0])
        if "tcoef" in z:
            t = PolyPropLite(degree=meta["trend_degree"])
            t.poly.fit(np.zeros((1, z["mu"].shape[1])))
            t.coef = z["tcoef"]
            t.mu, t.sd = z.get("tmu"), z.get("tsd")
            f.trend = t
        return f.predict, f, meta
    h = meta["hyper"]
    model = (LocalPolynomial(h["k"], h["degree"]) if h["cls"] == "LocalPolynomial" else SMap(h["theta"], h["k"]))
    model.ridge = h["ridge"]
    m = meta["m"]
    if "series" in z:
        X, y = embed(z["series"].astype(np.float64), m)
    elif "pairs" in z:
        X, y = z["pairs"][:, :m].astype(np.float64), z["pairs"][:, m].astype(np.float64)
    else:  # a full library saved by reference: the unit's training series
        tr = budget_data.load(meta["system"], meta["ic"])[0][:meta["n"]]
        X, y = embed(tr.astype(np.float64), m)
    model.fit(X, y)
    return model.predict, model, meta


# ---------- one unit ----------
def unit_name(system, n, ic, seed):
    return f"{system}_{n}_ic{ic}_s{seed}"


def score(predict, m, te):
    ev = evaluate(lambda Hh: predict(Hh[:, ::-1][:, :m]), te)
    return dict(mse=ev["mse"], unexpl=float(1 - ev["cum_r2"][-1]))


def unit(system, n, ic, seed):
    name = unit_name(system, n, ic, seed)
    path = os.path.join(OUT, name + ".json")
    if os.path.exists(path):
        return
    os.makedirs(LOGS, exist_ok=True)
    logf = open(os.path.join(LOGS, name + ".log"), "w")
    log = lambda s: (logf.write(s + "\n"), logf.flush())
    t_unit = time.perf_counter()
    tr_all, va_all, te = budget_data.load(system, ic)
    tr = tr_all[:n].astype(np.float64)
    va = va_all[:max(250, n // 4)].astype(np.float64)
    te = te.astype(np.float64)
    res = dict(system=system, n=n, ic=ic, seed=seed, levels=LEVELS, header=HEADER, targets=TARGETS)
    mdir = os.path.join(MODELS, name)
    configs = {}  # family -> list of (serialized bytes, val MSE, key); every key is saved under mdir when chosen
    keep = {}  # key -> (kind, arrays, meta) of every candidate model, saved if a target or a reference selects it

    starts = np.linspace(50, len(te) - 21, 3000).astype(int)  # the test windows, as in evaluate()
    phash = lambda predict, m_: zlib.crc32(np.asarray(predict(np.stack([te[s - m_ + 1:s + 1][::-1] for s in starts[:200]])),
                                                      np.float64).tobytes())
    resumed = []

    def stage(key, fn):
        """Run one stage, fn() -> (res entries {path tuple: value}, configs entries, keep entries), merging its
        outputs; with BUDGET_CHECKPOINTS set, a stage of a run that has taken over CK_AFTER seconds is saved as it ends
        and a re-run of the run loads it instead of recomputing (the computations are the same either way)."""
        ck = os.path.join(CKPT, name, key + ".pkl")
        if CHECKPOINTS and os.path.exists(ck):
            out = pickle.load(open(ck, "rb"))
            resumed.append(key)
            log(f"stage {key}: loaded from its checkpoint")
        else:
            out = fn()
            if CHECKPOINTS and time.perf_counter() - t_unit > CK_AFTER:
                os.makedirs(os.path.dirname(ck), exist_ok=True)
                pickle.dump(out, open(ck + ".tmp", "wb"))
                os.replace(ck + ".tmp", ck)
        entries, conf, kp = out
        for path_, v in entries.items():
            d = res
            for k in path_[:-1]:
                d = d.setdefault(k, {})
            d[path_[-1]] = v
        for fam, cs in conf.items():
            configs.setdefault(fam, []).extend(cs)
        keep.update(kp)

    # ChaosSplat
    def cs_stage():
        kp = {}
        rec = Recorder(LEVELS + [np.inf])
        model, m, chosen, times = chaossplat(tr, va, seed, rec, log,
                                             os.path.join(CKPT, name, "msearch") if CHECKPOINTS else None)

        def cs_entry(f, key):
            v = float(np.mean((f.predict(embed(va, f.m)[0]) - embed(va, f.m)[1]) ** 2))
            e = dict(m=f.m, splats=len(f.mu), bytes=cs_bytes(f), runtime_bytes=cs_runtime(f), val=v,
                     trend=None if f.trend is None else f.trend.degree, solver=f.solver, guard=bool(f.guard),
                     **score(f.predict, f.m, te))
            kp[key] = ("chaossplat", cs_arrays(f), dict(m=f.m, topk=f.topk, solver=f.solver, guard=bool(f.guard),
                                                        trend_degree=e["trend"], pred_hash=phash(f.predict, f.m)))
            return e
        CS = dict(full=dict(cs_entry(model, "cs_full"), **times), trace=rec.trace, levels={})
        conf = {"ChaosSplat": [(CS["full"]["bytes"], CS["full"]["val"], "cs_full")], "k-means splats": []}
        KM = dict(levels={})
        done = {}
        t_km = 0.0
        for L, s in sorted(chosen.items()):
            Lk = "inf" if np.isinf(L) else str(L)
            if id(s) not in done:
                e = cs_entry(s, f"cs_{Lk}")
                e.update(label=list(s.label), round=s.round)
                t0 = time.perf_counter()
                km = kmeans_splats(s, tr, va, seed)
                t_km += time.perf_counter() - t0
                ek = cs_entry(km, f"km_{Lk}")
                done[id(s)] = (Lk, e, ek)
                conf["ChaosSplat"].append((e["bytes"], e["val"], f"cs_{Lk}"))
                conf["k-means splats"].append((ek["bytes"], ek["val"], f"km_{Lk}"))
            first, e, ek = done[id(s)]
            CS["levels"][Lk] = e if first == Lk else dict(same_as=first)
            KM["levels"][Lk] = ek if first == Lk else dict(same_as=first)
        KM["time"] = t_km
        log(f"ChaosSplat m={m}: {len(model.mu)} splats, {CS['full']['bytes']} bytes, "
            f"val {CS['full']['val']:.3e}, test {CS['full']['mse']:.3e}")
        return {("ChaosSplat",): CS, ("k-means splats",): KM}, conf, kp
    stage("cs", cs_stage)

    # local methods: full library on their own window, then subsets at every smaller budget
    for meth in (LP, SM):
        short = SHORT[meth]

        def full_stage():
            t0, c0 = time.perf_counter(), time.process_time()
            full, m_own, val = own_window(meth, tr, va, log)
            t_win, c_win = time.perf_counter() - t0, time.process_time() - c0
            key = f"{short}_full"
            e = dict(m=m_own, model=repr(full), bytes=HEADER + 4 * n, runtime_bytes=lp_runtime(full), val=float(val),
                     time=t_win, time_cpu=c_win, **score(full.predict, m_own, te))
            kp = {key: ("local", dict(series=tr.astype(np.float32)),
                        dict(m=m_own, hyper=local_hyper(full), system=system, ic=ic, n=n, pred_hash=phash(full.predict, m_own)))}
            return {(short, "full"): e, (short, "subsets"): {}}, {f"{short} full": [(HEADER + 4 * n, float(val), key)]}, kp
        stage(f"{short}_full", full_stage)
        m_own, val = res[short]["full"]["m"], res[short]["full"]["val"]
        Xa, ya = embed(tr, m_own)
        Xvo, yvo = embed(va, m_own)
        for strat in STRATEGIES:
            def strat_stage(strat=strat):
                entries, cs, kp = {}, [], {}
                for L in LEVELS:
                    if HEADER + 4 * n <= L:
                        continue  # the full library fits the budget
                    rng = np.random.default_rng(zlib.crc32(f"{system}/{n}/{ic}/{seed}/{short}/{strat}/{L}".encode()))
                    t0, c0 = time.perf_counter(), time.process_time()
                    if strat == "prefix":  # the first values of the training series, stored as a series
                        nv = (L - HEADER) // 4
                        X, y = embed(tr[:nv], m_own)
                        b, stored = HEADER + 4 * nv, dict(series=tr[:nv].astype(np.float32))
                    else:  # delay pairs, m + 1 values each
                        P = (L - HEADER) // (4 * (m_own + 1))
                        if P >= len(Xa):
                            continue
                        idx = (np.sort(rng.choice(len(Xa), P, replace=False)) if strat == "random"
                               else coverage(Xa, P, rng) if strat == "coverage" else error_driven(meth, m_own, Xa, ya, Xvo, yvo, P, rng))
                        X, y = Xa[idx], ya[idx]
                        b, stored = HEADER + 4 * len(idx) * (m_own + 1), dict(pairs=np.c_[X, y].astype(np.float32))
                    if len(X) < 2 * (m_own + 2):
                        continue  # too few pairs for any candidate
                    t_sel, c_sel = time.perf_counter() - t0, time.process_time() - c0
                    t0, c0 = time.perf_counter(), time.process_time()
                    v, mod = tune(meth, m_own, X, y, Xvo, yvo)
                    t_tune, c_tune = time.perf_counter() - t0, time.process_time() - c0
                    if mod is None:
                        continue
                    key = f"{short}_{strat}_{L}"
                    entries[(short, "subsets", f"{strat}/{L}")] = dict(
                        strategy=strat, level=L, pairs=int(len(X)), m=m_own, model=repr(mod), bytes=b,
                        runtime_bytes=lp_runtime(mod), val=float(v), time_select=t_sel, time_tune=t_tune,
                        time_select_cpu=c_sel, time_tune_cpu=c_tune, **score(mod.predict, m_own, te))
                    kp[key] = ("local", stored, dict(m=m_own, hyper=local_hyper(mod), pred_hash=phash(mod.predict, m_own)))
                    cs.append((b, float(v), key))
                return entries, {f"{short} {strat}": cs}, kp
            stage(f"{short}_{strat}", strat_stage)
        log(f"{short}: own window m={m_own}, full val {val:.3e}, {len(res[short]['subsets'])} subsets")

    # accuracy targets on validation: smallest serialized model per family meeting each
    ref = res["local polynomial"]["full"]["val"]
    res["targets"] = {}
    save = {"cs_full", "local polynomial_full", "S-map_full"}
    for t in TARGETS:
        res["targets"][str(t)] = {}
        for fam, cs in configs.items():
            ok = [c for c in cs if c[1] <= t * ref]
            pick = min(ok) if ok else None
            res["targets"][str(t)][fam] = None if pick is None else dict(bytes=pick[0], val=pick[1], key=pick[2])
            if pick:
                save.add(pick[2])
    for key in save:
        kind, arrays, meta = keep[key]
        save_model(os.path.join(mdir, key), kind, arrays, dict(meta, unit=name, key=key))
    res["time_unit"] = time.perf_counter() - t_unit  # this session's part when stages were resumed
    res["resumed_stages"] = resumed
    import resource
    res["peak_rss_mb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024  # the whole unit's peak memory
    json.dump(res, open(path + ".tmp", "w"), indent=1, default=float)
    os.replace(path + ".tmp", path)
    if CHECKPOINTS:  # the run is complete: its stage checkpoints are no longer needed
        import shutil
        shutil.rmtree(os.path.join(CKPT, name), ignore_errors=True)
    print(f"{name}: done in {res['time_unit']:.0f}s", flush=True)


# ---------- timing phase ----------
def _median_time(fn, reps):
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        ts.append(time.perf_counter() - t0)
    return float(np.median(ts))


def time_unit(udir):
    """Time every saved model of one unit: initialisation from the saved arrays, one prediction (median of 200
    single-window calls), a batch of the 3,000 test windows, and a 100-step recursive trajectory from one window."""
    name = os.path.basename(udir)
    out = os.path.join(OUT, "timing", name + ".json")
    if os.path.exists(out):
        return
    res = json.load(open(os.path.join(OUT, name + ".json")))
    te = budget_data.load(res["system"], res["ic"])[2].astype(np.float64)
    starts = np.linspace(50, len(te) - 21, 3000).astype(int)
    timing = dict(machine=os.uname().nodename, cpus=os.cpu_count(), threads=os.environ.get("OMP_NUM_THREADS"))
    for p in sorted(glob.glob(os.path.join(udir, "*.json"))):
        base = p[:-5]
        t_load = _median_time(lambda: load_model(base), 3)
        predict, model, meta = load_model(base)
        m = meta["m"]
        H = np.stack([te[s - m + 1:s + 1][::-1] for s in starts])
        predict(H[:50])  # warm-up
        single = []
        for i in range(200):
            q = H[i:i + 1]
            t0 = time.perf_counter()
            predict(q)
            single.append(time.perf_counter() - t0)
        t_batch = _median_time(lambda: predict(H), 3) / len(H)

        def traj(h=H[0].copy()):
            for _ in range(100):
                p = np.float32(np.asarray(predict(h[None]))[0])
                h = np.r_[np.float64(p), h[:-1]]
        t_traj = _median_time(traj, 3) / 100
        tracemalloc.start()
        predict(H[:1])
        work1 = tracemalloc.get_traced_memory()[1]
        tracemalloc.reset_peak()
        predict(H)
        workb = tracemalloc.get_traced_memory()[1]
        tracemalloc.stop()
        timing[meta["key"]] = dict(load_s=t_load, single_s=float(np.median(single)), single_mean_s=float(np.mean(single)),
                                   batch_s=t_batch, traj_s=t_traj, work_bytes_single=work1, work_bytes_batch=workb,
                                   runtime_bytes=cs_runtime(model) if meta["kind"] == "chaossplat" else lp_runtime(model),
                                   same_predictions=zlib.crc32(np.asarray(predict(H[:200]), np.float64).tobytes())
                                   == meta["pred_hash"])
    os.makedirs(os.path.dirname(out), exist_ok=True)
    json.dump(timing, open(out + ".tmp", "w"), indent=1)
    os.replace(out + ".tmp", out)
    print(f"timed {name}: {len(timing) - 3} models", flush=True)


def export(dest):
    """Copy the saved models of the second-machine runs (SECOND_MACHINE) to dest/<unit>/, full local libraries by
    reference to their training series (load_model regenerates it)."""
    import shutil
    for d in sorted(glob.glob(os.path.join(MODELS, "*"))):
        name = os.path.basename(d)
        if not os.path.exists(os.path.join(OUT, name + ".json")):
            continue
        r = json.load(open(os.path.join(OUT, name + ".json")))
        if r["ic"] != SECOND_MACHINE["ic"] or r["seed"] != SECOND_MACHINE["seed"] or r["n"] not in SECOND_MACHINE["n"]:
            continue
        os.makedirs(os.path.join(dest, name), exist_ok=True)
        for p in glob.glob(os.path.join(d, "*.json")):
            base = os.path.basename(p)[:-5]
            z = dict(np.load(p[:-5] + ".npz"))
            if base.endswith("_full"):
                z.pop("series", None)
            np.savez_compressed(os.path.join(dest, name, base + ".npz"), **z)
            shutil.copy(p, os.path.join(dest, name, base + ".json"))


if __name__ == "__main__":
    if sys.argv[1] == "unit":
        unit(sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]))
    elif sys.argv[1] == "export":
        export(sys.argv[2])
    elif sys.argv[1] == "time":  # optional: a deadline (Unix time) after which no further unit is timed
        deadline = float(sys.argv[2]) if len(sys.argv) > 2 else np.inf
        for d in sorted(glob.glob(os.path.join(MODELS, "*"))):
            if time.time() > deadline:
                print("timing deadline reached", flush=True)
                break
            if os.path.exists(os.path.join(OUT, os.path.basename(d) + ".json")):
                time_unit(d)
