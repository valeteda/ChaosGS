"""Shared benchmark plumbing: paths, the single GS-CN configuration every benchmark uses,
and the closed-loop rollout / R^2 evaluation (identical for GS-CN and baselines)."""
import os as _os, sys as _sys
_sys.path += [_os.path.normpath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", _d)) for _d in ('src', 'experiments')]
import os
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
HERE = os.path.dirname(HERE)
DATA_DIR = os.path.join(HERE, "data")
RESULTS_DIR = os.path.join(HERE, "results")

# The final GS-CN configuration used for every reported number.
#   clip_radius=None : no input clipping. clip_radius=3.0 was tried as the default and made
#                      every benchmark worse (results/*_clip3.json): any contributing splat
#                      more than 3 sigma away is evaluated at a wrong (clipped) coordinate, and
#                      even its ~0.4% blending weight dominates a 1e-15..1e-9 error floor.
#                      It only helped one case (Rossler at forced m=3, closed-loop divergence).
#   solver="auto"    : global coupled solve where splats overlap little, per-splat local fits
#                      where they overlap heavily (see gscn.SplatField docstring)
GSCN_CONFIG = dict(rounds=30, Kmax=6000, clip_radius=None, solver="auto")
# --quick: smoke-test settings to check every script runs in minutes.
QUICK_TRAIN_POINTS = 60_000
QUICK_ROUNDS = 3
QUICK_CFG = dict(rounds=QUICK_ROUNDS, m_search_span=1)  # overrides GSCN_CONFIG in --quick mode

H, NW, WIN = 20, 3000, 100  # rollout horizon, number of test windows, warm-up offset


def data_path(name):
    return os.path.join(DATA_DIR, name)


def save_atomic(path, array):
    """np.save to a temporary file renamed into place, so a job that finds the file finds it whole (jobs run
    side by side generate the same series; a reader could otherwise load one being written)."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = f"{path}.{os.getpid()}.tmp"
    with open(tmp, "wb") as fh:
        np.save(fh, array)
    os.replace(tmp, path)


def results_path(name):
    os.makedirs(RESULTS_DIR, exist_ok=True)
    return os.path.join(RESULTS_DIR, name)


def r2(y, p):
    return 1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum()


def rollout(step, test, m, n_windows=NW, truth=None):
    """Closed-loop H-step forecast from n_windows evenly spaced test positions. step() maps
    an (N, m) history (x_t first, float32 values) to the next value; each prediction is cast
    to float32 and fed back, matching the float32 benchmark data. truth: series the forecasts
    are scored against (default: test itself; the clean series in the noise sweep)."""
    truth_s = test if truth is None else truth
    starts = np.linspace(WIN, len(test) - H - 1, n_windows).astype(int)
    hist = np.stack([test[s - m + 1:s + 1][::-1] for s in starts]).astype(np.float32)
    truth = np.stack([truth_s[s + 1:s + 1 + H] for s in starts]).astype(np.float64)
    preds = np.empty_like(truth)
    for h in range(H):
        with np.errstate(over="ignore", invalid="ignore"):
            p = np.asarray(step(hist)).astype(np.float32)
        preds[:, h] = p
        hist = np.concatenate([p[:, None], hist[:, :-1]], 1)
    per = [r2(truth[:, h], preds[:, h]) for h in range(H)]
    cum = [r2(truth[:, :h + 1].ravel(), preds[:, :h + 1].ravel()) for h in range(H)]
    ad = np.abs(truth - preds).mean(0)
    return np.array(per), np.array(cum), ad


def poly_baseline(Xtr, ytr, Xv, yv, Xt, yt, test, m, log=print, **rollout_kw):
    """Global polynomial regression (polyprop_lite) with its degree chosen on validation --
    the same selection GS-CN's trend uses (gscn.fit_trend), so the baseline is as strong as
    the budget allows. Closed-loop rows that diverge become nan instead of crashing."""
    from gscn import fit_trend
    best = fit_trend(Xtr, ytr, Xv, yv, log=lambda s: log(s.replace("trend", "poly baseline")))
    val, deg, pp = best

    def step(H):
        H = np.asarray(H, dtype=np.float64)
        ok = np.isfinite(H).all(1)
        out = np.full(len(H), np.nan)
        if ok.any():
            out[ok] = pp.predict(H[ok])
        return out

    per, cum, _ = rollout(step, test, m, **rollout_kw)
    return dict(degree=deg, n_params=int(pp.coef.size), val_mse=val,
                mse=float(np.mean((pp.predict(Xt) - yt) ** 2)), r2_step=per.tolist(),
                r2_cum=cum.tolist(), rollout_diverged=bool(~np.isfinite(cum).all()))
