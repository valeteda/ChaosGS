"""The composite: the assembled method.

  1. three composites (probe_composite.fit_composite: windows m* and neighbours, hinges with the one-sided
     rule, orphan splats skipped, per-region window gate, gated vs median by validation), seeds 0, 1, 2;
  2. their median, per query;
  3. a neural kink patch (probe_nn_patch) where the kink region is compact: the region whose nearest splat
     (seed 0's composite model) has a hinge on, if it holds at most PATCH_MAX_SHARE of the training windows. Small ReLU
     networks (widths 8, 32; direct or on the residual; 3 restarts each) are trained there; the one with the lowest
     validation MSE inside the region is used, and only if it beats step 2 there;
  4. for long windows (the composite's base window m* >= SVD_MIN_WINDOW, as on finely sampled flows) also ChaosSplat
     on an SVD (Broomhead-King) embedding: delay windows of L readings projected on their k leading principal
     directions, (L, k) in SVD_GRID; among these and the model of steps 1-3, the closed-loop stable ones on
     validation (gscn._stability_filter on gscn.rollout_r2), then the lowest one-step validation MSE (Rossler n = 1e4
     ic0: L = 30, k = 5, 2.6e-14 against the composite's 7.8e-14 and the local polynomial's 4.1e-14).

    fit_v2(tr, va) -> model with .predict(H) (H: rows x_t, x_t-1, ...) and .m
"""
import os as _os, sys as _sys
_sys.path += [_os.path.normpath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", _d)) for _d in ('src', 'experiments')]
import os, sys
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO); sys.path.insert(0, os.path.join(REPO, "probes")); sys.path.insert(0, os.path.join(REPO, "prototypes"))
import numpy as np
from probe_composite import fit_composite
import probe_nn_patch as P

SEEDS = (0, 1, 2)
PATCH_MAX_SHARE = 0.10
SVD_MIN_WINDOW = 5
SVD_GRID = [(L, k) for L in (15, 20, 25, 30) for k in (4, 5)]


class SVDSplat:
    def __init__(self, field, mean, V, L):
        self.field, self.mean, self.V, self.m = field, mean, V, L

    def predict(self, H):
        H = np.atleast_2d(np.asarray(H, float))[:, :self.m]
        return np.asarray(self.field.predict((H - self.mean) @ self.V)).reshape(-1)


def fit_svd(tr, va, L, k):
    import gscn
    from bench_common import GSCN_CONFIG
    from gscn import embed
    X, y = embed(tr, L); Xv, yv = embed(va, L)
    mean = X.mean(0)
    V = np.linalg.svd(X - mean, full_matrices=False)[2][:k].T
    gscn.SEED = 0
    f = gscn.fit_splat_field((X - mean) @ V, y, (Xv - mean) @ V, yv, GSCN_CONFIG["rounds"], GSCN_CONFIG["Kmax"],
                             lambda s: None, solver="auto")
    f.mark_support((X - mean) @ V)
    return SVDSplat(f, mean, V, L)


def _val_mse(f, va, t0):
    t = np.arange(t0, len(va) - 1)
    return float(np.mean((f.predict(np.stack([va[t - j] for j in range(f.m)], 1)) - va[t + 1]) ** 2))


class SeedMedian:
    def __init__(self, mixes):
        self.mixes, self.m = mixes, max(x.m for x in mixes)

    def predict(self, H):
        H = np.atleast_2d(np.asarray(H, float))
        return np.median(np.stack([x.predict(H[:, :x.m]) for x in self.mixes], 1), 1)


def fit_v2(tr, va, log=lambda s: None):
    mixes, infos = [], []
    for s in SEEDS:
        mix, info = fit_composite(tr, va, seed=s)
        mixes.append(mix); infos.append({k: v for k, v in info.items() if k != "models"})
        log(f"seed {s}: mode {info['mode']}, base window {info['m_base']}, regions {info['regions']}")
    model = SeedMedian(mixes)
    meta = dict(seeds=infos, patch=None)
    # ablation stages from the same fit (not part of the prediction)
    stages = {"seed-0 composite": mixes[0], "seed median": model}
    base = mixes[0].models[infos[0]["m_base"]]
    if hasattr(base, "kon"):
        M = model.m
        X, y = P.windows(tr, np.arange(M - 1, len(tr) - 1), M), tr[M:]
        Xv, yv = P.windows(va, np.arange(M - 1, len(va) - 1), M), va[M:]
        share = float(P.Patched(model, base, None, 0, 1, 1, "direct").inside(X).mean())
        meta["patch_share"] = share
        if share <= PATCH_MAX_SHARE:
            best, binfo, bkey = None, None, None
            for mode in ("direct", "residual"):
                for w in P.WIDTHS:
                    for rs in range(P.RESTARTS):
                        q, qi = P.train_patch(model, base, X, y, Xv, yv, mode, w, log, rs)
                        if q is not None and (binfo is None or qi["patch_val"] < binfo["patch_val"]):
                            best, binfo, bkey = q, qi, f"{mode} w{w} restart {rs}"
            if best is not None:
                model = best
                meta["patch"] = dict(binfo, choice=bkey)
            stages["seed median + patch"] = model
            log(f"patch: share {share:.3f}, {meta['patch']}")
    if infos[0]["m_base"] >= SVD_MIN_WINDOW:
        import gscn
        cands = [("composite", model)] + [(f"svd L={L} k={k}", fit_svd(tr, va, L, k)) for L, k in SVD_GRID]
        t0 = max(c.m for _, c in cands)
        r2 = [float(gscn.rollout_r2(c.predict, va, c.m)) for _, c in cands]
        v = [_val_mse(c, va, t0) for _, c in cands]
        ok = gscn._stability_filter(r2)
        i = min(ok, key=lambda j: v[j])
        meta["svd"] = dict(choice=cands[i][0], candidates={nm: dict(val=v[j], closed_loop_r2=r2[j]) for j, (nm, _) in enumerate(cands)})
        log(f"svd candidates: chosen {cands[i][0]}")
        stages["best SVD candidate"] = cands[1 + int(np.argmin(v[1:]))][1]
        if i:
            m = cands[i][1]
            m.meta, m.stages = meta, stages
            return m
    model.meta, model.stages = meta, stages
    return model
