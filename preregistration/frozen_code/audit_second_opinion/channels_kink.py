"""Kink-aware colour channels (development candidate for a later version; NOT part of the frozen confirmation).

Finding (PILOTS.md section 24 and the 16-unit development check): where the colour-channel model loses badly to v2,
the points sit on the map's kink lines (series4/6 at x = 0.5, curvedtent at 0.6, bentlogistic at 0.31, Lozi and BCNF
at x = 0). Each channel model (h = 2, 4) is hinged by its own fit, so its kink lines can sit slightly off the one-step
model's; on the strip between them the members predict different branches of the map, and the per-point median mixes
them.

Rule (no tuned threshold): for each query, find each member's most heavily weighted active hinge among its k nearest
splats, as a hyperplane in input space. Use the one-step hinged model (member 0) instead of the median where a
channel member conflicts with it near its kink:
  - both have a kink there and the query lies on different sides of them (the members predict different branches), or
  - member 0 has a kink there and the channel member has none (the channel member smooths across it);
"near" = within one splat scale of either kink. Elsewhere the median is kept, where the channel gains come from.

Applied in memory on top of channels_v3 (whose file is frozen and must not change while the confirmation runs).
"""
import numpy as np


def nearest_hinge(M, X):
    """Most heavily weighted active hinge of field M among each query's k nearest splats, in input space:
    (has (N,), signed distance d (N,), unit normal u (N, m), splat scale sig (N,)); None if M has no hinges."""
    if not hasattr(M, "kon") or not np.any(M.kon):
        return None
    idx, U, a = M._coords(X)
    act = M.kon[idx] > 0                                 # (N, k, H)
    W = np.where(act, a[..., None], -1.0).reshape(len(X), -1)
    j, has = W.argmax(1), W.max(1) > 0
    kk, hh = np.divmod(j, M.kon.shape[1])
    sp = idx[np.arange(len(X)), kk]
    w = M.kn[sp, hh] / M.sig[sp][:, None]                # s = (x - mu)/sig . n - c  =>  x . w = mu . w + c
    b = (M.mu[sp] * w).sum(1) + M.kc[sp, hh]
    nw = np.maximum(np.linalg.norm(w, axis=1), 1e-300)
    return has, ((X * w).sum(1) - b) / nw, w / nw[:, None], M.sig[sp]


STATS = {"queries": 0, "deferred": 0}


def kink_predict(self, H):
    H = np.atleast_2d(np.asarray(H, dtype=np.float64))
    P = self._members(H)
    out = np.median(P, 1)
    X = H[:, :self.m]
    h1 = nearest_hinge(self.members[0], X)
    if h1 is not None:
        has1, d1, u1, s1 = h1
        use1 = np.zeros(len(X), bool)
        for g in self.members[1:]:
            hg = nearest_hinge(g, X)
            if hg is None:
                use1 |= has1 & (np.abs(d1) < s1)
                continue
            hasg, dg, ug, sg = hg
            dg = np.where((ug * u1).sum(1) < 0, -dg, dg)  # orient the channel's normal like member 0's
            near = (np.abs(d1) < s1) | (np.abs(dg) < sg)
            use1 |= has1 & hasg & near & (np.sign(dg) != np.sign(d1))
            use1 |= has1 & ~hasg & (np.abs(d1) < s1)
        out = np.where(use1, P[:, 0], out)
        STATS["queries"] += len(X)
        STATS["deferred"] += int(use1.sum())
    return out


def install():
    import channels_v3
    channels_v3.HorizonMedian.predict = kink_predict
    return True


# ---- candidate 2: shared kink geometry -----------------------------------------------------------------------------
# Every colour channel gets the one-step model's kink lines: each channel splat takes the active hinges of its nearest
# one-step splat, converted to its own local coordinates (the same hyperplanes in input space); only the coefficients
# are refitted on the one-step target, then the one-sided clamp as in v3. All members then agree where the kink is.

def share_hinges(f, g, X1, y1):
    from scipy.spatial import cKDTree
    from kinked_splats import KinkedSplatField
    import probe_candidate
    if not hasattr(f, "kon") or not np.any(f.kon):
        return g  # the one-step model has no kink here: the channel stays a plain field
    H = f.kon.shape[1]
    gk = KinkedSplatField.from_field(g, H)
    _, nn = cKDTree(f.mu).query(g.mu)
    for h in range(H):
        w = f.kn[nn, h] / f.sig[nn][:, None]              # hyperplane x . w = b of the nearest one-step splat
        b = (f.mu[nn] * w).sum(1) + f.kc[nn, h]
        wj = g.sig[:, None] * w                            # in g's local coordinates: U . (sig_j w) = b - mu_j . w
        nrm = np.maximum(np.linalg.norm(wj, axis=1), 1e-300)
        gk.kn[:, h] = wj / nrm[:, None]
        gk.kc[:, h] = (b - (g.mu * w).sum(1)) / nrm
        gk.kon[:, h] = f.kon[nn, h]
    if hasattr(f, "lin"):
        gk.lin = f.lin[nn].copy()
    gk.fit(X1, y1)
    gk.mark_support(X1)
    gk.clamp_hinges(X1)
    if getattr(probe_candidate, "FALLBACK", None):
        gk.set_fallback(g, X1, 2.0)
    return gk


def _horizon_models_shared(f, tr, va, m, seed):
    """channels_v3._horizon_models with the channel's own hinge search replaced by share_hinges."""
    import gscn, channels_v3
    from bench_common import GSCN_CONFIG
    orig_vs = gscn._val_scores

    def ch1_val_scores(model, Xv, yv):
        yv = np.asarray(yv)
        if yv.ndim == 2 and yv.shape[1] > 1:
            pon, poff = np.asarray(model.predict(Xv, detect_outliers=True)), np.asarray(model.predict(Xv, detect_outliers=False))
            return float(np.mean((pon[:, 0] - yv[:, 0]) ** 2)), float(np.mean((poff[:, 0] - yv[:, 0]) ** 2))
        return orig_vs(model, Xv, yv)
    W = lambda s, t: np.stack([s[t - j] for j in range(m)], 1)
    t1 = np.arange(m - 1, len(tr) - 1)
    X1, y1 = W(tr, t1), tr[t1 + 1]
    out = []
    for h in channels_v3.HORIZONS:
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
        g.fit(X1, y1)
        g.mark_support(X1)
        out.append(share_hinges(f, g, X1, y1))
    return out


def install_shared():
    import probe_composite as PC
    assert getattr(PC, "_channels_installed", False), "install channels_v3 first"
    PC.__dict__["_horizon_models"] = _horizon_models_shared
    return True
