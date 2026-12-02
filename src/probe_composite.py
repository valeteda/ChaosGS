"""The composite -- ChaosSplat models at several windows, each with hinges, combined by a
per-region window choice.

  1. window m* from gscn.train with full-fit window checks (gscn.WINDOW_CHECK_DOWN = UP = True);
  2. ChaosSplat at each window in {1, 2, 3} if m* = 1, else {m*-1, m*, m*+1} (for m = 1 also the low-support
     variant, SplatField.lin_support = 2, kept if its training-CV MSE is lower), each with hinges (validation, then training CV),
     the one-sided rule and the fallback bound (probe_candidate._hinges);
  3. state space partitioned by the composite model's splats (nearest centre in the window's first coordinate, x_t);
     each region takes the window with the lowest local one-step validation MSE, switching from the globally best
     window only with >= MIN_POINTS validation pairs and a gain beyond 1/MARGIN.

    python src/probe_composite.py <system> <n> <ic>
"""
import os as _os, sys as _sys
_sys.path += [_os.path.normpath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", _d)) for _d in ('src', 'experiments')]
import json, os, pickle, sys, time
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO); sys.path.insert(0, os.path.join(REPO, "probes")); sys.path.insert(0, os.path.join(REPO, "prototypes"))
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import numpy as np
import budget_data, gscn
from bench_common import GSCN_CONFIG
from gscn import embed
import probe_candidate
from probe_candidate import _hinges
from kinked_splats import cv_score
from run_learning_curve import evaluate
from run_heldout import own_window

MIN_POINTS, MARGIN = 30, 0.8


class WindowMix:
    def __init__(self, models, centres, choice):
        self.models, self.centres, self.choice, self.m = models, centres, choice, max(models)

    def predict(self, H):
        H = np.atleast_2d(np.asarray(H, dtype=np.float64))
        if getattr(self, "mode", "gated") == "median":  # median of the window models (chosen on validation)
            return np.median(np.stack([np.asarray(f.predict(H[:, :m])).reshape(-1) for m, f in self.models.items()], 1), 1)
        use = self.choice[np.argmin(np.abs(H[:, :1] - self.centres[None, :]), 1)]
        out = np.empty(len(H))
        for m, f in self.models.items():
            s = use == m
            if s.any():
                out[s] = np.asarray(f.predict(H[s, :m])).reshape(-1)
        return out


def fit_composite(tr, va, log=lambda s: None, fallback=False, orphans=True, refit=False, seed=0):
    """fallback: the hinged models' fallback bound (on in the first composites, off since: it reverted correct kink
    corrections). orphans: skip splats no training input uses (SplatField.mark_support). refit: once every choice is
    made (windows, splats, hinges, gate, combination), each window model's coefficients are refitted on the training
    and validation pairs together -- off: it helped one-step on BCNF n = 1e5 (1.1e-12 -> 3.8e-13) and Lozi n = 1e4 ic2
    (3.8e-14 -> 1.8e-14) but made Lozi n = 1e4 ic1's 20-step 1 - R^2 40x worse (2.5e-4 -> 1.05e-2), and once it is
    applied validation can no longer check the model."""
    probe_candidate.FALLBACK = fallback
    gscn.WINDOW_CHECK_DOWN = gscn.WINDOW_CHECK_UP = True
    gscn.SEED = seed
    base, m0 = gscn.train(tr, va, log=log, **GSCN_CONFIG)
    gscn.WINDOW_CHECK_DOWN = gscn.WINDOW_CHECK_UP = False
    # {1, 2, 3} for a one-dimensional base window, else m* +- 1: wider windows gave nothing and the
    # hinge search at m = 5 needed ~12 GB (Lozi n = 1e5, killed out of memory)
    windows = [1, 2, 3] if m0 == 1 else [m0 - 1, m0, m0 + 1]
    models, hinges, variant_b = {}, {}, False
    for m in windows:
        if m == m0:
            f = base
        else:
            gscn.SEED = seed
            f, _ = gscn.train(tr, va, log=log, m=m, **GSCN_CONFIG)
        X, y = embed(tr, m)
        Xv, yv = embed(va, m)
        if orphans:
            f.mark_support(X)
        models[m], hinges[m] = _hinges(f, X, y, Xv, yv)
        if m == 1:  # also the low-support variant; the lower training-CV MSE wins (reliable for m = 1)
            gscn.SEED, gscn.SplatField.lin_support = seed, 2.0
            fb, _ = gscn.train(tr, va, log=log, m=1, **GSCN_CONFIG)
            gscn.SplatField.lin_support = None
            fb.lin_support = 2.0
            if orphans:
                fb.mark_support(X)
            kb, hb = _hinges(fb, X, y, Xv, yv)
            kb.lin_support = 2.0
            if cv_score(kb, X, y) < cv_score(models[1], X, y):
                models[1], hinges[1] = kb, hb
                variant_b = True
    tv = np.arange(max(windows), len(va) - 1)
    yv = va[tv + 1]
    err = {m: (np.asarray(f.predict(np.stack([va[tv - j] for j in range(m)], 1))).reshape(-1) - yv) ** 2
           for m, f in models.items()}
    m_glob = min(windows, key=lambda m: err[m].mean())
    centres = np.sort(base.mu[:, 0])
    reg = np.argmin(np.abs(va[tv][:, None] - centres[None, :]), 1)
    choice = np.full(len(centres), m_glob)
    for r in range(len(centres)):
        s = reg == r
        if s.sum() >= MIN_POINTS:
            loc = {m: err[m][s].mean() for m in windows}
            best = min(loc, key=loc.get)
            if loc[best] < MARGIN * loc[m_glob]:
                choice[r] = best
    mix = WindowMix(models, centres, choice)
    Hv = np.stack([va[tv - j] for j in range(max(windows))], 1)
    e_gated = np.mean((mix.predict(Hv) - yv) ** 2)
    mix.mode = "median"
    e_median = np.mean((mix.predict(Hv) - yv) ** 2)
    mix.mode = "median" if e_median < e_gated else "gated"
    if refit:
        for m, f in models.items():
            X, y = embed(tr, m)
            Xv, yv_m = embed(va, m)
            XX = np.vstack([X, Xv])
            f.fit(XX, np.concatenate([y, yv_m]))
            if orphans:
                f.mark_support(XX)
    return mix, dict(m_base=m0, mode=mix.mode, windows=windows, variant_b=variant_b, m_global=m_glob, hinges=hinges,
                     regions={int(m): int((choice == m).sum()) for m in windows}, models=models)


if __name__ == "__main__":
    system, n, ic = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    TAG = sys.argv[4] if len(sys.argv) > 4 else "v2"
    tr_all, va_all, te = budget_data.load(system, ic)
    tr, va, te = tr_all[:n].astype(np.float64), va_all[:max(250, n // 4)].astype(np.float64), te.astype(np.float64)
    t0 = time.time()
    mix, info = fit_composite(tr, va)
    pickle.dump((mix, info), open(f"/tmp/improve_models/composite{TAG}_{system}_{n}_ic{ic}.pkl", "wb"))
    tt = np.arange(32, len(te) - 1)

    def score(f, m):
        e1 = float(np.mean((np.asarray(f.predict(np.stack([te[tt - j] for j in range(m)], 1))).reshape(-1) - te[tt + 1]) ** 2))
        ev = evaluate(lambda H: f.predict(H[:, ::-1][:, :m]), te)
        return dict(mse=e1, unexpl5=1 - ev["cum_r2"][4], unexpl20=1 - ev["cum_r2"][19], m=m)
    res = dict(system=system, n=n, ic=ic, time=time.time() - t0, **{k: v for k, v in info.items() if k != "models"})
    res["composite"] = score(mix, mix.m)
    for m, f in info["models"].items():
        res[f"window {m}"] = score(f, m)
    for nm, short in (("S-map (Sugihara)", "S-map"), ("Farmer-Sidorowich local polynomial", "local polynomial")):
        model, mm, _ = own_window(nm, tr, va, lambda s: None)
        res[short] = score(model.predict.__self__ if hasattr(model.predict, "__self__") else model, mm)
    for k, v in res.items():
        if isinstance(v, dict) and "mse" in v:
            print(f"{system} n={n} ic{ic} {k:18s} one-step {v['mse']:.2e}  1-R2(5) {v['unexpl5']:.2e}  1-R2(20) {v['unexpl20']:.2e}", flush=True)
    print("combination", info["mode"], "regions", info["regions"], "hinges", info["hinges"], "base window", info["m_base"], flush=True)
    open(os.path.join(REPO, "results", "improve", f"composite{TAG}.jsonl"), "a").write(json.dumps(res, default=float) + "\n")
