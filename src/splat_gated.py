"""The gated composite: the composite (splat_composite.py) with two cost gates, both decided from training data only.

the composite runs its kink machinery (hinge search with a cross-validation fallback, neural patch) and three seeds of the
window composite on every system. On a smooth flow observed through a long delay window (Rossler, m* ~ 8) that is
many full fits in 8-9 dimensions plus a cross-validated hinge search that ends with no hinges: a 10^4-point unit did
not finish in a 12-hour session. The gated composite adds:

  1. kink gate: the a-priori kink diagnostic (leave-one-out misfit of local quadratics over the
     60 nearest neighbours, at 3,000 training points, windows m = 1, 2, 3); a map is treated as kinked when the tail
     ratio (99.9th percentile / median misfit) exceeds KINK_TAIL at some window. Not kinked: no hinge search, no
     patch (the window composite and the seeds are kept). Values at n = 10^5, IC 0: smooth series 3 9 and
     Rossler <= 41; every kinked map >= 253.
  2. long-window gate: when seed 0's base window m* >= SVD_MIN_WINDOW (finely sampled flows), the composite candidate
     is seed 0's ChaosSplat alone (no further seeds, window models or hinges) and the SVD-embedding candidates of the composite
     are fitted beside it; the choice between them is the composite's (closed-loop stable on validation, then lowest one-step
     validation MSE).

On a kinked map with a short window, the gated composite runs exactly the composite's code path (same seeds, same choices). The kink gate is only
used on the short-window path: at windows 1-3 a flow is not yet embedded and its folded projection reads as kinked
(Rossler: tail ratios ~7,000-9,300 at m = 1-3, <= 41 at its own windows 4-8), but a flow takes the long-window path.
Check of the gate (training data only, ICs 0, 1, 5, 6, n = 10^4 and 10^5): series 3 smooth
(8-9) everywhere; the eight kinked maps kinked everywhere (smallest margin: bentlogistic n = 10^5 ic1, 164).

    fit_v3(tr, va) -> model with .predict(H), .m, .meta, .stages
"""
import os as _os, sys as _sys
_sys.path += [_os.path.normpath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", _d)) for _d in ('src', 'experiments')]
import os, sys
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO); sys.path.insert(0, os.path.join(REPO, "probes")); sys.path.insert(0, os.path.join(REPO, "prototypes"))
import numpy as np
from scipy.spatial import cKDTree
import splat_composite as V2
import probe_nn_patch as P

KINK_TAIL = 100.0
KINK_S, KINK_K, KINK_WINDOWS = 3000, 60, (1, 2, 3)


def kink_tail(tr, seed=0):
    """Largest tail ratio of the local-quadratic misfit over windows 1-3 (training data only)."""
    from gscn import embed
    rng = np.random.default_rng(seed)
    best = 0.0
    for m in KINK_WINDOWS:
        X, y = embed(tr, m)
        tree = cKDTree(X)
        pick = rng.choice(len(X), min(KINK_S, len(X)), replace=False)
        _, nb = tree.query(X[pick], KINK_K + 1)
        iu, ju = np.triu_indices(m)
        out = np.empty(len(pick))
        for i, (q, idx) in enumerate(zip(pick, nb)):
            idx = idx[idx != q][:KINK_K]
            U = X[idx] - X[q]
            U = U / (np.abs(U).max() or 1.0)
            A = np.hstack([np.ones((len(idx), 1)), U, U[:, iu] * U[:, ju]])
            c, *_ = np.linalg.lstsq(A, y[idx], rcond=None)
            out[i] = abs(c[0] - y[q])
        med = np.median(out)
        best = max(best, float(np.quantile(out, 0.999) / max(med, 1e-300)))
    return best


def fit_v3(tr, va, log=lambda s: None):
    import gscn
    import probe_composite as PC
    from bench_common import GSCN_CONFIG
    tail = kink_tail(tr)
    kinked = tail > KINK_TAIL
    log(f"kink diagnostic: tail ratio {tail:.0f} -> {'kinked' if kinked else 'smooth'}")
    meta = dict(kink_tail=tail, kinked=kinked, path=None, seeds=[], patch=None)
    # seed 0's composite model first: its window decides the long-window path
    gscn.WINDOW_CHECK_DOWN = gscn.WINDOW_CHECK_UP = True
    gscn.SEED = V2.SEEDS[0]
    base0, m0 = gscn.train(tr, va, log=log, **GSCN_CONFIG)
    gscn.WINDOW_CHECK_DOWN = gscn.WINDOW_CHECK_UP = False
    if m0 >= V2.SVD_MIN_WINDOW:
        meta["path"] = "long window"
        from gscn import embed
        base0.mark_support(embed(tr, m0)[0])
        comp = PC.WindowMix({m0: base0}, np.sort(base0.mu[:, 0]), np.full(len(base0.mu), m0))
        comp.mode = "gated"
        cands = [("composite", comp)] + [(f"svd L={L} k={k}", V2.fit_svd(tr, va, L, k)) for L, k in V2.SVD_GRID]
        t0 = max(c.m for _, c in cands)
        r2 = [float(gscn.rollout_r2(c.predict, va, c.m)) for _, c in cands]
        v = [V2._val_mse(c, va, t0) for _, c in cands]
        ok = gscn._stability_filter(r2)
        i = min(ok, key=lambda j: v[j])
        meta["svd"] = dict(choice=cands[i][0], candidates={nm: dict(val=v[j], closed_loop_r2=r2[j]) for j, (nm, _) in enumerate(cands)})
        model = cands[i][1]
        model.meta, model.stages = meta, {"seed-0 ChaosSplat": comp, "best SVD candidate": cands[1 + int(np.argmin(v[1:]))][1]}
        return model
    meta["path"] = "short window"
    # the composite's composites; without a kink, its hinge step is skipped (probe_candidate._hinges -> the plain field)
    import probe_candidate
    orig = probe_candidate._hinges
    if not kinked:
        PC._hinges = lambda f, X, y, Xv, yv: (f, 0)
    # seed 0's base fit is reused, not repeated: fit_composite's first gscn.train call (seed 0, window searched)
    # returns the model computed above, which is what it would compute again (same data, settings and seed)
    real_train, used = gscn.train, [False]

    def train_once(*a, **kw):
        if not used[0] and kw.get("m") is None and gscn.SEED == V2.SEEDS[0]:
            used[0] = True
            return base0, m0
        return real_train(*a, **kw)
    try:
        mixes = []
        gscn.train = train_once
        for s in V2.SEEDS:
            mix, info = PC.fit_composite(tr, va, seed=s)
            mixes.append(mix); meta["seeds"].append({k: v for k, v in info.items() if k != "models"})
    finally:
        PC._hinges = orig
        gscn.train = real_train
    model = V2.SeedMedian(mixes)
    stages = {"seed-0 composite": mixes[0], "seed median": model}
    bm = mixes[0].models[meta["seeds"][0]["m_base"]]
    if kinked and hasattr(bm, "kon"):
        M = model.m
        X, y = P.windows(tr, np.arange(M - 1, len(tr) - 1), M), tr[M:]
        Xv, yv = P.windows(va, np.arange(M - 1, len(va) - 1), M), va[M:]
        share = float(P.Patched(model, bm, None, 0, 1, 1, "direct").inside(X).mean())
        meta["patch_share"] = share
        if share <= V2.PATCH_MAX_SHARE:
            best, binfo, bkey = None, None, None
            for mode in ("direct", "residual"):
                for w in P.WIDTHS:
                    for rs in range(P.RESTARTS):
                        q, qi = P.train_patch(model, bm, X, y, Xv, yv, mode, w, log, rs)
                        if q is not None and (binfo is None or qi["patch_val"] < binfo["patch_val"]):
                            best, binfo, bkey = q, qi, f"{mode} w{w} restart {rs}"
            if best is not None:
                model = best
                meta["patch"] = dict(binfo, choice=bkey)
            stages["seed median + patch"] = model
    model.meta, model.stages = meta, stages
    return model
