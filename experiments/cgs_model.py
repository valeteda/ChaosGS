"""The model (CGS full mode) as one fitted model.

    fit_v4(tr, va) -> model with .predict(H) and .m

1. Channels only on kinked maps: the gated composite's kink diagnostic (training data) decides; smooth maps get the gated composite exactly.
2. Long-window path (base window >= 5): the multi-view model.
3. Kinked maps (short-window path): six per-seed models, the gated composite (no channels) x 3 and the gated composite + colour channels x 3, combined
   point by point:
   - where the six members split, the network referee (network_referee.py) decides: the training windows' kNN graph,
     cut at the kinks it locates from the training data alone (model_parts.network_kinks, offsets refined by
     continuity), with heat-kernel edge weights, gives a one-sided local model across a kink and a smooth local model
     elsewhere, each with its own per-query prediction interval z * se_q (z = sqrt(2 ln n)); if some member is inside
     the interval and some outside, the member closest to the referee is output; if none is inside (gap points), the
     referee's own value. Every setting comes from the data (no fixed multiplier);
   - everywhere else, the medoid of the six with a density tie-break: of the two middle members (equally close to the
     median of an even number, so that rounding would decide), the one whose nearest other member is closer.
   Both rules depend only on clear gaps, never on exact ties, so the choice does not move with the floating-point
   environment (BLAS kernel, threads). The referee keeps the training windows (as the
   kernel baselines do) and is evaluated only at the split points.
Settings: window cap 8, 12-candidate SVD grid, no neural patch. Every choice uses training or
validation data only.
"""
import os as _os, sys as _sys
_sys.path += [_os.path.normpath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", _d)) for _d in ('src', 'experiments')]
import os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REF_NLOCAL = 1000
WIDE_GRID = [(L, k) for L in (15, 20, 25, 30, 40, 50) for k in (4, 5)]


def referee_kinks(tr, m):
    """Network kinks with their pooled local hinge model (coefficients, training residual, neighbourhood radius)."""
    from scipy.spatial import cKDTree
    import model_parts as V
    tr = np.asarray(tr, float)
    t = np.arange(m - 1, len(tr) - 1)
    X = np.stack([tr[t - j] for j in range(m)], 1); y = tr[t + 1]
    tree = cKDTree(X)
    out = []
    for q in V.network_kinks(tr, m):
        _, li = tree.query(q["c0"], min(REF_NLOCAL, len(X)))
        Xl, yl = X[li], y[li]
        s = (Xl - q["c0"]) @ q["n"]
        D = np.column_stack([np.ones(len(Xl)), Xl - q["c0"], s ** 2, np.abs(s - q["k"])])
        beta = np.linalg.lstsq(D, yl, rcond=None)[0]
        out.append(dict(q, beta=beta, sig_r=float(np.sqrt(np.mean((D @ beta - yl) ** 2))),
                        radius=float(np.max(np.linalg.norm(Xl - q["c0"], axis=1)))))
    return out


def medoid_dense(P):
    """Per column of P (members x points): the medoid without its tie. For an even number of members the two middle
    ones are equally close to the median, so rounding would decide between them; here the one whose nearest other
    member is closer (the denser side) is output. For an odd number it is the median member."""
    k = P.shape[0]
    S = np.sort(P, 0)
    if k % 2:
        return S[k // 2]
    lo, hi = k // 2 - 1, k // 2
    gap = S[hi] - S[lo]
    nn_lo = np.minimum(S[lo] - S[lo - 1], gap) if lo >= 1 else gap
    nn_hi = np.minimum(S[hi + 1] - S[hi], gap) if hi + 1 < k else gap
    return np.where(nn_lo <= nn_hi, S[lo], S[hi])


class V4Model:
    STATS = {"queries": 0, "referee": 0, "own": 0}

    def __init__(self, members, kinks, m_ref, tr):
        from network_referee import NetworkReferee
        self.members, self.kinks, self.m_ref = members, kinks, m_ref
        self.m = max([mb.m for mb in members] + [m_ref])
        self.referee = NetworkReferee(tr, m_ref, kinks)

    def predict(self, H):
        H = np.atleast_2d(np.asarray(H, dtype=np.float64))
        P = np.stack([np.asarray(mb.predict(H[:, :mb.m])).reshape(-1) for mb in self.members], 0)  # (6, N)
        out = medoid_dense(P)                                                       # medoid of six, density tie-break
        V4Model.STATS["queries"] += P.shape[1]
        R = self.referee
        spread = P.max(0) - P.min(0)
        cand = spread > R.z * R.se_floor            # the members spread beyond the referee's best precision: ask it
        if cand.any():
            r, se = R.predict_at(H[:, :self.m_ref], cand)
            ok = cand & np.isfinite(r) & np.isfinite(se)
            dist = np.abs(P - np.where(ok, r, 0)[None])
            consistent = dist <= (R.z * np.where(ok, se, np.inf))[None]   # inside the referee's prediction interval
            n_cons = consistent.sum(0)
            split = ok & (n_cons < P.shape[0])
            out = np.where(split & (n_cons > 0), P[np.argmin(dist, 0), np.arange(P.shape[1])], out)
            own = split & (n_cons == 0)                                   # no member is consistent: its own value
            out = np.where(own, r, out)
            V4Model.STATS["referee"] += int(split.sum()); V4Model.STATS["own"] += int(own.sum())
        return out


def apply_settings():
    import gscn, splat_composite as V2
    gscn.M_SEARCH_MAX = 8
    V2.SVD_GRID = WIDE_GRID
    V2.PATCH_MAX_SHARE = -1.0
    sys.path.insert(0, HERE)
    import channels, multiview, model_parts
    channels.GUARD = False
    channels.install()
    multiview.install()
    model_parts.install(kink_only=True, arbitrate=False)
    from splat_gated import fit_v3
    return fit_v3


class _Reuse:
    """The model without channels has the channel model's seeds, window models and hinges; only the channel members
    and the validation combination (window choice, gated/median) differ. Its window fits (gscn.train) and hinge searches
    are therefore taken from the channel model's fit instead of being computed again. Every random draw in gscn is
    seeded explicitly (np.random.default_rng(seed)), so a repeated call with the same arguments and global settings
    returns the same model; reusing it changes no number (checked bit for bit against separate fits, one BLAS thread:
    bcnf IC 0 and lozi IC 1, n = 10^4)."""

    def __init__(self):
        import gscn, probe_composite as PC, probe_candidate
        self.mods = (gscn, PC, probe_candidate)
        self.orig = (gscn.train, PC._hinges, probe_candidate._hinges)
        self.fits, self.hinges, self.trained = {}, {}, {}
        self.calls = {"train": [0, 0], "hinges": [0, 0]}   # [computed, reused]

    def __enter__(self):
        gscn, PC, probe_candidate = self.mods
        real_train, real_h_pc, real_h_cand = self.orig

        def train(*a, **kw):
            key = (tuple(id(x) for x in a), tuple(sorted((k, repr(v)) for k, v in kw.items() if k != "log")),
                   gscn.SEED, gscn.SplatField.lin_support, gscn.WINDOW_CHECK_DOWN, gscn.WINDOW_CHECK_UP, gscn.M_SEARCH_MAX)
            if key in self.fits:
                self.calls["train"][1] += 1
            else:
                self.calls["train"][0] += 1
                self.fits[key] = (a, real_train(*a, **kw))      # a kept: the ids in the key stay unique
                self.trained[id(self.fits[key][1][0])] = self.fits[key][1][0]
            return self.fits[key][1]

        def hinge(real):
            def h(f, X, y, Xv, yv):
                if self.trained.get(id(f)) is not f:            # only window models from gscn.train (not channel members)
                    return real(f, X, y, Xv, yv)
                key = (id(f), X.shape, Xv.shape, getattr(f, "lin_support", None))
                if key in self.hinges:
                    self.calls["hinges"][1] += 1
                else:
                    self.calls["hinges"][0] += 1
                    self.hinges[key] = real(f, X, y, Xv, yv)
                return self.hinges[key]
            return h
        gscn.train, PC._hinges, probe_candidate._hinges = train, hinge(real_h_pc), hinge(real_h_cand)
        return self

    def __exit__(self, *exc):
        gscn, PC, probe_candidate = self.mods
        gscn.train, PC._hinges, probe_candidate._hinges = self.orig
        return False


def fit_v4(tr, va, log=lambda s: None, reuse=True):
    import contextlib
    import model_parts as V
    import probe_composite as PC
    fit_v3 = apply_settings()
    R = _Reuse() if reuse else contextlib.nullcontext()
    with R:
        # (b) with channels first (kink-only rule inside): on the long-window path or a smooth map no channel is built,
        # so the model without channels would be the same computation; it is then not fitted again
        B = fit_v3(tr, va, log=log)
        kinked = V.CTX["kinked"]
        if not hasattr(B, "mixes") or not kinked:
            B.meta = dict(getattr(B, "meta", {}) or {}, v4=dict(path=(getattr(B, "meta", None) or {}).get("path"),
                                                                 kinked=kinked, combination=None))
            return B
        # (a) the gated composite without channels: the channel builder returns nothing; window fits and hinges reused (_Reuse)
        hm = PC.__dict__["_horizon_models"]
        PC.__dict__["_horizon_models"] = lambda f, tr_, va_, m, seed: []
        try:
            A = fit_v3(tr, va, log=log)
        finally:
            PC.__dict__["_horizon_models"] = hm
    m_ref = int((B.meta.get("seeds") or [{}])[0].get("m_base") or 1)
    kinks = referee_kinks(tr, m_ref)
    model = V4Model(list(A.mixes) + list(B.mixes), kinks, m_ref, tr)
    model.meta = dict(v3_meta=A.meta, channels_meta=B.meta,
                      v4=dict(path="short window", kinked=True, combination="network referee where the six members split (kink-cut graph near data kinks, smooth local model elsewhere; per-query prediction intervals, z = sqrt(2 ln n)): the closest member when some member is inside its interval, its own value when none is; else the medoid of six (density tie-break)",
                              m_ref=m_ref, kinks=[dict(x_kink=q["x_kink"], n=q["n"].tolist(), k_locator=q["k_locator"],
                                                       k=q["k"], offset_se=q["dk"], guard=q["guard"], k_side=S["k"])
                                                  for q, S in zip(model.referee.kinks, model.referee.sides)],
                              referee=dict(z=model.referee.z, k_smooth=model.referee.k_smooth,
                                           se_floor=model.referee.se_floor),
                              reused=getattr(R, "calls", None)))
    model.stages = {"v3 (no channels)": A, "channels": B}
    return model
