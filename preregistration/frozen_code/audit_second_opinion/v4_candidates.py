"""Candidate improvements for a later version (v4), developed on development data only; NOT part of the frozen
confirmation. Applied in memory on top of channels_v3 (whose file is frozen and must not change while the confirmation
runs). See PILOTS.md sections 24-28.

1. Channels only on kinked maps (PILOTS 28): the colour channels were designed for and tested on kinked maps; on the
   smooth logistic map (series3, fresh IC 7, short-window path) they lost a win at the float32 floor. Rule: when v3's
   kink diagnostic (training data only) finds the map smooth, no channels: each window model is v3's own.
2. Validation-arbitrated kink deferral (PILOTS 27): deferring to the one-step hinged model where a channel member
   disagrees about the kink side near a kink fixed most kink failures but, on series5 IC 1, overrode channels that were
   right (the one-step model was the one wrong at the kink). Rule: for each window model, compare on its validation
   windows, at the disputed points only, the one-step model with the channel median; defer only if the one-step model
   is more accurate there (validation MSE at least 1/TT times smaller, the project's margin TT = 0.8). Too few disputed
   validation points (< MIN_DISPUTED): no deferral (the frozen channels' behaviour).
"""
import numpy as np

TT = 0.8
MIN_DISPUTED = 10
CTX = {"va": None, "kinked": True}
LOG = []  # per window model: (window, disputed validation points, val MSE one-step, val MSE median, deferred?)


def disputed_mask(hm, X):
    """Points where a channel member conflicts with the one-step hinged model near its kink (channels_kink rule)."""
    from channels_kink import nearest_hinge
    h1 = nearest_hinge(hm.members[0], X)
    use1 = np.zeros(len(X), bool)
    if h1 is None:
        return use1
    has1, d1, u1, s1 = h1
    for g in hm.members[1:]:
        hg = nearest_hinge(g, X)
        if hg is None:
            use1 |= has1 & (np.abs(d1) < s1)
            continue
        hasg, dg, ug, sg = hg
        dg = np.where((ug * u1).sum(1) < 0, -dg, dg)
        near = (np.abs(d1) < s1) | (np.abs(dg) < sg)
        use1 |= has1 & hasg & near & (np.sign(dg) != np.sign(d1))
        use1 |= has1 & ~hasg & (np.abs(d1) < s1)
    return use1


def calibrated(self, tr):
    """Replaces HorizonMedian.calibrated: decides, on validation data, whether this window model defers at kinks."""
    self.defer = False
    va = CTX["va"]
    if va is None or len(self.members) < 2:
        return self
    m = self.m
    t = np.arange(m - 1, len(va) - 1)
    Xv, yv = np.stack([va[t - j] for j in range(m)], 1), va[t + 1]
    D = disputed_mask(self, Xv)
    if D.sum() >= MIN_DISPUTED:
        P = self._members(Xv[D])
        e1 = float(np.mean((P[:, 0] - yv[D]) ** 2))
        em = float(np.mean((np.median(P, 1) - yv[D]) ** 2))
        self.defer = e1 <= TT * em
        LOG.append((m, int(D.sum()), e1, em, bool(self.defer)))
    else:
        LOG.append((m, int(D.sum()), None, None, False))
    return self


def predict(self, H):
    H = np.atleast_2d(np.asarray(H, dtype=np.float64))
    P = self._members(H)
    out = np.median(P, 1)
    if getattr(self, "defer", False):
        out = np.where(disputed_mask(self, H[:, :self.m]), P[:, 0], out)
    return out


def install(kink_only=True, arbitrate=True):
    """After channels_v3.install(). kink_only: no channels when the kink diagnostic finds the map smooth.
    arbitrate: validation-arbitrated kink deferral."""
    import channels_v3, probe_composite as PC, chaossplat_v3 as V3
    assert getattr(PC, "_channels_installed", False), "install channels_v3 first"
    if getattr(PC, "_v4_installed", False):
        return True
    PC._v4_installed = True
    if arbitrate:
        channels_v3.HorizonMedian.calibrated = calibrated
        channels_v3.HorizonMedian.predict = predict
        fc = PC.fit_composite

        def fit_composite(tr, va, *a, **kw):  # gives calibrated() the validation segment
            CTX["va"] = va
            return fc(tr, va, *a, **kw)
        PC.fit_composite = fit_composite
    if kink_only:
        kt = V3.kink_tail

        def kink_tail(tr, *a, **kw):  # fit_v3 calls it first; record its verdict
            v = kt(tr, *a, **kw)
            CTX["kinked"] = v > V3.KINK_TAIL
            return v
        V3.kink_tail = kink_tail
        hm = PC.__dict__["_horizon_models"]

        def horizon_models(f, tr, va, m, seed):
            return hm(f, tr, va, m, seed) if CTX["kinked"] else []  # smooth map: the window model stays v3's own
        PC.__dict__["_horizon_models"] = horizon_models
    return True


# ---- network kink judge (owner's heat-kernel idea; PILOTS 25) -------------------------------------------------------
# Kinks located from the training data alone: two-scale local-linear residual on the kNN graph of training windows
# (smooth curvature ~h^2 cancels, a kink ~h stays), edge points dropped (one-sided neighbourhoods), candidates grouped
# into kinks, and each kink placed by one pooled hinge regression over the training windows around it:
#   y ~ [1, (X - c0), s^2] beta + gamma |s - k|,  s = n . (X - c0)
# with the direction n chosen from a small candidate set and the offset k by a grid refined parabolically.

def _ll_resid(X, y, d, nb, bw):
    w = np.exp(-0.5 * (d / bw) ** 2)
    D = np.concatenate([np.ones(nb.shape + (1,)), X[nb] - X[:, None, :]], -1)
    Wd = D * w[..., None]
    A = np.einsum("nki,nkj->nij", Wd, D) + 1e-12 * np.eye(D.shape[-1])
    b = np.einsum("nki,nk->ni", Wd, y[nb])
    return y - np.linalg.solve(A, b[..., None])[..., 0][:, 0]


def _hinge_sse(Xl, yl, c0, n, k):
    s = (Xl - c0) @ n
    D = np.column_stack([np.ones(len(Xl)), Xl - c0, s ** 2, np.abs(s - k)])
    beta, *_ = np.linalg.lstsq(D, yl, rcond=None)
    return float(((D @ beta - yl) ** 2).sum())


def network_kinks(tr, m, k_nb=100, top_frac=0.005, n_local=400):
    """Kink hyperplanes n . (x - c0) = k found from the training series alone; list of dicts."""
    from scipy.spatial import cKDTree
    from scipy import sparse
    from scipy.sparse.csgraph import connected_components
    tr = np.asarray(tr, float)
    t = np.arange(m - 1, len(tr) - 1)
    X = np.stack([tr[t - j] for j in range(m)], 1); y = tr[t + 1]
    tree = cKDTree(X)
    d, nb = tree.query(X, k_nb + 1); d, nb = d[:, 1:], nb[:, 1:]
    h = float(np.median(d[:, 14]))
    score = np.abs(4 * _ll_resid(X, y, d, nb, h) - _ll_resid(X, y, d, nb, 2 * h)) / (2 * h)
    cand = np.argsort(score)[::-1][:max(20, int(top_frac * len(X)))]
    off = np.linalg.norm(X[nb[cand, :30]].mean(1) - X[cand], axis=1)
    cand = cand[off < 0.5 * d[cand, 29]]  # one-sided neighbourhood = edge of the attractor, not a kink
    if len(cand) < 5:
        return []
    pairs = cKDTree(X[cand]).query_pairs(5 * h, output_type="ndarray")
    A = sparse.coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(len(cand), len(cand)))
    _, lab = connected_components(A, directed=False)
    kinks = []
    for c in np.unique(lab):
        P = X[cand[lab == c]]
        if len(P) < 5:
            continue
        c0 = np.median(P, 0)
        _, li = tree.query(c0, min(n_local, len(X)))
        Xl, yl = X[li], y[li]
        dirs = [np.eye(m)[i] for i in range(m)]
        if m > 1:
            for M in (Xl - Xl.mean(0), P - P.mean(0)):
                w_, V = np.linalg.eigh(M.T @ M)
                dirs += [V[:, -1], V[:, 0]]
        rad = float(np.max(np.abs((Xl - c0) @ dirs[0]))) if m == 1 else 3 * h
        best = None
        for n in dirs:
            n = n / np.linalg.norm(n)
            ks = np.linspace(-3 * h, 3 * h, 121)
            sse = np.array([_hinge_sse(Xl, yl, c0, n, k) for k in ks])
            i = int(np.argmin(sse))
            k = ks[i]
            if 0 < i < len(ks) - 1:  # parabolic refinement of the offset
                a, b_, cc = sse[i - 1], sse[i], sse[i + 1]
                den = a - 2 * b_ + cc
                if den > 0:
                    k = ks[i] + 0.5 * (a - cc) / den * (ks[1] - ks[0])
            s_k = _hinge_sse(Xl, yl, c0, n, k)
            if best is None or s_k < best[0]:
                best = (s_k, n, k)
        D0 = np.column_stack([np.ones(len(Xl)), Xl - c0, ((Xl - c0) @ best[1]) ** 2])
        sse0 = float(((D0 @ np.linalg.lstsq(D0, yl, rcond=None)[0] - yl) ** 2).sum())
        if best[0] < 0.5 * sse0:  # a real kink: the hinge at least halves the local misfit
            kinks.append(dict(n=best[1], c0=c0, k=float(best[2]), h=h, gain=sse0 / max(best[0], 1e-300),
                              x_kink=float((c0 + best[2] * best[1])[0]), points=int(len(P))))
    return kinks


KCACHE = {}
NET_STATS = {"queries": 0, "disputed": 0, "judged": 0}


def calibrated_net(self, tr):
    key = (len(tr), float(tr[0]), float(tr[-1]), self.m)
    if key not in KCACHE:
        KCACHE[key] = network_kinks(tr, self.m)
    self.kinks = KCACHE[key]
    return self


def predict_net(self, H):
    """Channel median, except at disputed kink points: there, the median of the members whose kink placement agrees
    with the network kink about which side of the kink the point lies on."""
    from channels_kink import nearest_hinge
    H = np.atleast_2d(np.asarray(H, dtype=np.float64))
    P = self._members(H)
    out = np.median(P, 1)
    kinks = getattr(self, "kinks", None)
    NET_STATS["queries"] += len(H)
    if not kinks or len(self.members) < 2:
        return out
    X = H[:, :self.m]
    idx = np.flatnonzero(disputed_mask(self, X))
    NET_STATS["disputed"] += len(idx)
    if not len(idx):
        return out
    Xd = X[idx]
    C = np.array([q["c0"] for q in kinks]); N = np.array([q["n"] for q in kinks])
    K = np.array([q["k"] for q in kinks]); Hh = np.array([q["h"] for q in kinks])
    s = np.einsum("dkm,km->dk", Xd[:, None, :] - C[None], N) - K[None]            # signed offset from each kink
    near = np.linalg.norm(Xd[:, None, :] - C[None], axis=2) < 20 * Hh[None]
    a = np.where(near, np.abs(s), np.inf)
    j = np.argmin(a, 1)
    rows = np.arange(len(idx))
    ok = np.isfinite(a[rows, j])
    side_net, nj = np.sign(s[rows, j]), N[j]
    sides = []
    for g in self.members:
        nh = nearest_hinge(g, Xd)
        if nh is None:
            sides.append(np.zeros(len(idx)))
            continue
        has, dg, ug, _ = nh
        sides.append(np.where(has, np.sign(dg) * np.sign((ug * nj).sum(1)), 0.0))
    agree = (np.stack(sides, 1) == side_net[:, None]) & ok[:, None]
    use = agree.any(1)
    vals = np.where(agree, P[idx], np.nan)
    with np.errstate(all="ignore"):
        med = np.nanmedian(np.where(use[:, None], vals, 0.0), 1)
    out[idx[use]] = med[use]
    NET_STATS["judged"] += int(use.sum())
    return out


def install_net(kink_only=True):
    """Channels only on kinked maps (optional) + the network kink judge at disputed points."""
    import channels_v3
    install(kink_only=kink_only, arbitrate=False)
    channels_v3.HorizonMedian.calibrated = calibrated_net
    channels_v3.HorizonMedian.predict = predict_net
    return True


# ---- network referee (variant 2): defer to the one-step model only where its kink coincides with the data kink ------
REF_TOL = 0.1          # x the network bandwidth h: how close the one-step kink must sit to the data kink
REF_STATS = {"queries": 0, "disputed": 0, "deferred": 0}


def predict_ref(self, H):
    from channels_kink import nearest_hinge
    H = np.atleast_2d(np.asarray(H, dtype=np.float64))
    P = self._members(H)
    out = np.median(P, 1)
    kinks = getattr(self, "kinks", None)
    REF_STATS["queries"] += len(H)
    if not kinks or len(self.members) < 2:
        return out
    X = H[:, :self.m]
    idx = np.flatnonzero(disputed_mask(self, X))
    REF_STATS["disputed"] += len(idx)
    if not len(idx):
        return out
    Xd = X[idx]
    C = np.array([q["c0"] for q in kinks]); N = np.array([q["n"] for q in kinks])
    K = np.array([q["k"] for q in kinks]); Hh = np.array([q["h"] for q in kinks])
    s = np.einsum("dkm,km->dk", Xd[:, None, :] - C[None], N) - K[None]
    near = np.linalg.norm(Xd[:, None, :] - C[None], axis=2) < 20 * Hh[None]
    a = np.where(near, np.abs(s), np.inf)
    j = np.argmin(a, 1)
    rows = np.arange(len(idx))
    ok = np.isfinite(a[rows, j])
    h1 = nearest_hinge(self.members[0], Xd)
    if h1 is None:
        return out
    has1, d1, u1, _ = h1
    d1n = d1 * np.sign((u1 * N[j]).sum(1))          # the one-step model's signed offset, oriented like the data kink
    agree = ok & has1 & (np.abs(d1n - s[rows, j]) < REF_TOL * Hh[j])
    out[idx[agree]] = P[idx[agree], 0]
    REF_STATS["deferred"] += int(agree.sum())
    return out


def install_ref(kink_only=True):
    import channels_v3
    install(kink_only=kink_only, arbitrate=False)
    channels_v3.HorizonMedian.calibrated = calibrated_net
    channels_v3.HorizonMedian.predict = predict_ref
    return True
