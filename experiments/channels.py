"""Colour channels as forecast horizons inside the gated composite.

First form: The median of the h = 1, 2, 4 channel-1 forecasters, with internal selection on
channel 1 and the splat budget capped at the h = 1 model's, gained on 10 of 17 units (up to 95,000x). Inside the gated composite the
window models carry kink hinges, so the horizon models get the same treatment before the median:

  for each window model f (h = 1: the gated composite's own, hinged) and h in (2, 4):
    g_h = gscn.fit_splat_field(X, [x(t+1) ... x(t+h)], ...) with Kmax = len(f.mu) (same budget), trend "none", internal
          selection on channel 1 (gscn._val_scores wrapped), seed as the gated composite's;
    g_h.fit(X, x(t+1)): its geometry kept, coefficients refitted on the one-step target;
    g_h.mark_support(X); g_h = probe_candidate._hinges(g_h, ...): the gated composite's own hinge search and one-sided rule;
  window model = per-point median of f, g_2, g_4.

Everything else in the gated composite (window models, gated/median combination on validation, seeds, SVD route) is unchanged.
Applied by patching probe_composite.fit_composite in memory; no file on disk is changed.
"""
import os as _os, sys as _sys
_sys.path += [_os.path.normpath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", _d)) for _d in ('src', 'experiments')]
import numpy as np

HORIZONS = (2, 4)


GUARD = False         # channel-disagreement guard (set by run_recheck --channels-guard)
GUARD_Q, GUARD_MULT = 0.999, 10.0
INSTANCES = []       # every guarded HorizonMedian (run_recheck re-scores the same fit with the guard off)
CALIBRATIONS = []    # (window m, threshold, training flag rate) per guarded window model, for the run record


class HorizonMedian:
    """Per-point median of the channel members. With the guard on, a query where the members disagree far more than
    they ever do on the fit data (spread > GUARD_MULT x the GUARD_Q training quantile) is unseen territory (a gap of
    the attractor), and the prediction falls back to the h = 1 member, the gated composite's own window model: the same rule as the
    splat field's own outlier guard, applied across colour channels."""
    def __init__(self, members, m):
        self.members, self.m, self.thr, self.flag_rate_train = members, m, None, None

    def calibrated(self, tr):
        if GUARD:
            m = self.m
            t = np.arange(m - 1, len(tr) - 1)
            X = np.stack([tr[t - j] for j in range(m)], 1)
            P = self._members(X)
            sp = P.max(1) - P.min(1)
            self.thr = GUARD_MULT * float(np.quantile(sp, GUARD_Q))
            self.flag_rate_train = float(np.mean(sp > self.thr))
            CALIBRATIONS.append((m, self.thr, self.flag_rate_train))
            INSTANCES.append(self)
        return self

    def _members(self, H):
        return np.stack([np.asarray(g.predict(H[:, :self.m])).reshape(-1) for g in self.members], 1)

    def predict(self, H):
        H = np.atleast_2d(np.asarray(H, dtype=np.float64))
        P = self._members(H)
        out = np.median(P, 1)
        if self.thr is not None:
            out = np.where(P.max(1) - P.min(1) > self.thr, P[:, 0], out)
        return out

    def mark_support(self, X):
        for g in self.members:
            if hasattr(g, "mark_support"):
                g.mark_support(X)


def _horizon_models(f, tr, va, m, seed):
    import gscn
    from bench_common import GSCN_CONFIG
    from probe_candidate import _hinges
    orig_vs = gscn._val_scores

    def ch1_val_scores(model, Xv, yv):
        yv = np.asarray(yv)
        if yv.ndim == 2 and yv.shape[1] > 1:
            pon, poff = np.asarray(model.predict(Xv, detect_outliers=True)), np.asarray(model.predict(Xv, detect_outliers=False))
            return float(np.mean((pon[:, 0] - yv[:, 0]) ** 2)), float(np.mean((poff[:, 0] - yv[:, 0]) ** 2))
        return orig_vs(model, Xv, yv)
    W = lambda s, t: np.stack([s[t - j] for j in range(m)], 1)
    t1, tv1 = np.arange(m - 1, len(tr) - 1), np.arange(m - 1, len(va) - 1)
    X1, y1, Xv1, yv1 = W(tr, t1), tr[t1 + 1], W(va, tv1), va[tv1 + 1]
    out = []
    for h in HORIZONS:
        th, tvh = np.arange(m - 1, len(tr) - h), np.arange(m - 1, len(va) - h)
        Y = np.stack([tr[th + 1 + j] for j in range(h)], 1)
        Yv = np.stack([va[tvh + 1 + j] for j in range(h)], 1)
        gscn._val_scores = ch1_val_scores
        try:
            gscn.SEED = seed
            g = gscn.fit_splat_field(W(tr, th), Y, W(va, tvh), Yv, GSCN_CONFIG["rounds"], max(16, len(f.mu)),
                                     lambda s: None, clip_radius=None, solver=GSCN_CONFIG["solver"], trend="none")
        finally:
            gscn._val_scores = orig_vs
        g.fit(X1, y1)  # geometry kept; coefficients refitted on the one-step target
        g.mark_support(X1)
        gk, _ = _hinges(g, X1, y1, Xv1, yv1)
        out.append(gk)
    return out


def install():
    import probe_composite as PC, splat_composite
    import tie_tolerant as T
    if getattr(PC, "_channels_installed", False):
        return True
    PC.__dict__["_horizon_models"], PC.__dict__["HorizonMedian"] = _horizon_models, HorizonMedian
    T._patch(PC, "fit_composite", [
        ("    tv = np.arange(max(windows), len(va) - 1)\n",
         "    for _m in list(models):\n"
         "        models[_m] = HorizonMedian([models[_m]] + _horizon_models(models[_m], tr, va, _m, seed), _m).calibrated(tr)\n"
         "    tv = np.arange(max(windows), len(va) - 1)\n")])
    splat_composite.fit_composite = PC.fit_composite
    PC._channels_installed = True
    return True
