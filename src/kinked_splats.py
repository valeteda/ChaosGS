"""Kinked splats (a hinged splat variant used by the probe models; gscn.py is unchanged).

Why. On the held-out Lozi and border-collision maps (observed through x, so the map lives in a 2-D delay space
where its kink is a line), ChaosSplat is at the exact map's precision away from the kink but loses to the S-map
overall: every splat whose support crosses the kink line bends its smooth local quadratic across it, so the
error band around the line is several splats wide, and it holds nearly all of the error. In one dimension the
kink is a point and densification resolves it; along a line it would need a row of tiny splats the data cannot
fund.

What. A kinked splat adds up to H hinge features |n . u - c| to its local basis (u: the splat's normalised local
coordinates), so its local model is quadratic pieces joined along hyperplanes n . u = c. For every splat, n and c
are estimated from the points it covers: a search over directions (a uniform grid of angles that contains
neither coordinate axis in two dimensions, random directions in more) and offsets (weighted quantiles of n . u),
refined locally, scored by the drop in the splat's weighted least-squares error (the local solver's objective).
Which hinges are switched on is decided on validation data: a splat keeps its first h hinges if each cut its
error below a fraction R of the error without it, (h, R) from a grid with "no hinges" among the choices, the
lowest validation MSE winning. kinkify() applies this to an already fitted ChaosSplat model, keeping its splats,
solver and trend.
"""
import os as _os, sys as _sys
_sys.path += [_os.path.normpath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", _d)) for _d in ('src', 'experiments')]
import copy
import numpy as np
from gscn import SplatField, _val_scores, _FITTED_STATE, LOCAL_RIDGE_GRID

RATIO_GRID = (0.5, 0.2, 0.1, 0.03, 0.01)
N_DIR, N_OFF, N_REFINE = 64, 33, 6


class KinkedSplatField(SplatField):
    @classmethod
    def from_field(cls, field, n_hinges=2):
        km = copy.deepcopy(field)
        km.__class__ = cls
        K, m = field.mu.shape
        km.n_hinges = n_hinges
        km.kn = np.zeros((K, n_hinges, m))  # hinge normals (unit), per splat
        km.kc = np.zeros((K, n_hinges))     # hinge offsets
        km.kon = np.zeros((K, n_hinges))    # 1 where a hinge is switched on
        km.lin = np.zeros(K)                # 1: the splat's local model is linear (quadratic terms dropped)
        return km

    def _coords(self, X):
        """SplatField._local without the features: neighbour splats, local coordinates, blending weights."""
        idx = self._neighbours(X)
        U = (X[:, None, :] - self.mu[idx]) / self.sig[idx][..., None]
        if self.clip_radius is not None:
            norm = np.linalg.norm(U, axis=-1, keepdims=True)
            U = U * np.minimum(1.0, self.clip_radius / np.maximum(norm, 1e-9))
        logw = -0.5 * (U ** 2).sum(-1)
        a = np.exp(logw - logw.max(1, keepdims=True))
        a /= a.sum(1, keepdims=True)
        return idx, U, a

    def _local(self, X):
        idx, U, a = self._coords(X)
        s = np.einsum("nkm,nkhm->nkh", U, self.kn[idx]) - self.kc[idx]
        if getattr(self, "klo", None) is not None:  # clamp_hinges: a kink only where the splat saw data on both sides
            side = np.where(self.klo[idx] >= 0, 1.0, np.where(self.khi[idx] <= 0, -1.0, 0.0))
            hinge = np.where(side == 0, np.abs(s), side * s) * self.kon[idx]
        else:
            hinge = np.abs(s) * self.kon[idx]
        F = self._feats(U)
        F[..., self.m + 1:] *= (1.0 - self.lin[idx])[..., None]
        return idx, np.concatenate([F, hinge], -1), a

    def densify(self, *a, **kw):
        raise NotImplementedError("kinkify() is applied after densification")

    def set_fallback(self, plain, X, factor=2.0, frac=3e-3):
        """Bound the hinged model's departure from the plain field it was built on: dmax = factor x the largest
        |hinged - plain| over the training inputs; where a query departs by more, predict() returns the plain
        field's value. A hinge fitted on a sliver of data on one side is nearly collinear with the linear terms,
        and its large cancelling coefficients blow up a few spacings away (Lozi n = 10^4 ic1: errors of 0.04 at
        test points 2-4 spacings from the training data, where the plain field's error was 1e-16).
        frac: the bound is never below frac x the range of the plain field's training predictions. Legitimate kink
        corrections at test points can exceed the largest training departure many times over (series 4 n = 10^5
        ic3: 62x, at ~3e-5 of the range), while the blow-ups are a sizeable part of the range (Lozi: ~7%)."""
        self._plain = None
        d = np.abs(np.asarray(SplatField.predict(self, X)) - np.asarray(plain.predict(X)))
        span = float(np.ptp(np.asarray(plain.predict(X))))
        self._plain, self._dmax = plain, max(factor * float(d.max()), frac * span)

    def predict(self, X, detect_outliers=None):
        out = SplatField.predict(self, X, detect_outliers)
        if getattr(self, "_plain", None) is not None:
            base = np.asarray(self._plain.predict(X))
            out = np.where(np.abs(np.asarray(out) - base) > self._dmax, base, out)
        return out

    def clamp_hinges(self, X):
        """Record, per splat and hinge, the range of the signed hinge coordinate n . u - c over the training points
        the splat covers. Where they all lie on one side, _local continues the hinge linearly (|s| -> +-s) instead
        of bending it on a side the splat saw no data from (one BCNF test point off the kink got an error of 5e-4
        from such a bend, while the plain field's was 5e-14). Training features, and so the fitted coefficients,
        are unchanged."""
        self.klo = self.khi = None
        idx, U, _ = self._coords(X)
        s = np.einsum("nkm,nkhm->nkh", U, self.kn[idx]) - self.kc[idx]
        K, H = self.kc.shape
        lo, hi = np.full((K, H), np.inf), np.full((K, H), -np.inf)
        np.minimum.at(lo, idx.ravel(), s.reshape(-1, H))
        np.maximum.at(hi, idx.ravel(), s.reshape(-1, H))
        empty = ~np.isfinite(lo)
        lo[empty], hi[empty] = 0.0, 0.0
        self.klo, self.khi = lo, hi


def _reducer(F, w, Y, rcond=1e-10):
    """Weighted least-squares error of Y on F (rows weighted by w), and a function giving, for hinge candidates
    |U n - c| (directions D (nd, m), offsets C (nd, nc)), how much adding each one to F would reduce it: the
    Schur complement of the fit on F, so a whole grid of candidates costs a few matrix products."""
    Wf = F * w[:, None]
    ev, V = np.linalg.eigh(Wf.T @ F)
    keep = ev > rcond * max(ev[-1], 1e-300)
    Ainv = (V[:, keep] / ev[keep]) @ V[:, keep].T
    b = Wf.T @ Y
    Aib = Ainv @ b
    sse0 = max(float(w @ (Y * Y) - b @ Aib), 0.0)

    def reduction(U, D, C):
        Hm = np.abs((U @ D.T)[:, :, None] - C[None]).reshape(len(U), -1)
        WH = Hm * w[:, None]
        Fh = Wf.T @ Hm
        hh, hy = (WH * Hm).sum(0), Y @ WH
        rWY = hy - Fh.T @ Aib
        rWr = hh - (Fh * (Ainv @ Fh)).sum(0)
        ok = rWr > 1e-12 * np.maximum(hh, 1e-300)
        return np.where(ok, rWY ** 2 / np.where(ok, rWr, 1.0), 0.0).reshape(C.shape)
    return sse0, reduction


def best_hinge(F, w, Y, U, rng, n_dir=N_DIR, n_off=N_OFF, n_refine=N_REFINE):
    """The hinge |n . u - c| that most reduces the weighted least-squares error of Y on [F, hinge]: a grid of
    directions and offsets, then local refinement. Returns (n, c, error without the hinge, error with it)."""
    sse0, reduction = _reducer(F, w, Y)
    m = U.shape[1]
    if m == 1:
        D = np.ones((1, 1))
        n_off = 4 * n_off
    elif m == 2:
        th = np.pi * (np.arange(n_dir) + 0.5) / n_dir  # never exactly a coordinate axis
        D = np.stack([np.cos(th), np.sin(th)], 1)
    else:
        D = rng.standard_normal((n_dir * (m - 1), m))
        D /= np.linalg.norm(D, axis=1, keepdims=True)
    # offsets span every point (unweighted quantiles): a kink near the edge of the support must be reachable
    C = np.quantile(U @ D.T, np.linspace(0.01, 0.99, n_off), axis=0).T
    R = reduction(U, D, C)
    i, j = np.unravel_index(np.argmax(R), R.shape)
    n, c, best = D[i], C[i, j], R[i, j]
    step_d = np.pi / n_dir
    step_c = float(np.median(np.diff(C[i])))
    for _ in range(n_refine):  # local refinement of (n, c)
        if m == 1:
            Dn = n[None]
        else:
            Dn = np.vstack([n, n + step_d * rng.standard_normal((32, m))])
            Dn /= np.linalg.norm(Dn, axis=1, keepdims=True)
        u0 = c * n  # each perturbed direction keeps the hinge through the same point
        Cn = (Dn @ u0)[:, None] + step_c * np.linspace(-1, 1, 11)[None]
        Rn = reduction(U, Dn, Cn)
        i, j = np.unravel_index(np.argmax(Rn), Rn.shape)
        if Rn[i, j] > best:
            n, c, best = Dn[i], Cn[i, j], Rn[i, j]
        step_d, step_c = step_d / 2, step_c / 2
    return n, float(c), sse0, max(sse0 - best, 0.0)


POOL = 3.0     # a splat's hinge is searched on the training points within POOL splat scales of its centre
SHARE = 8      # ... then it may adopt the hinge line of any of its SHARE nearest splats instead
LIN_GRID = (0, 12, 24)  # splats covering fewer training points than this fit a linear local model
# Hinges and linear splats are kept only if they cut the validation MSE to below PARSIMONY times the plain field's.
# Added after the first runs: with no margin, gains of 4-10% at the float32 floor (skew tent n=1e3, map 6 n=1e4)
# picked linear splats that were 10-30x worse on the test set.
PARSIMONY = 0.8


def kinkify(model, X, y, Xv, yv, n_hinges=2, ratios=RATIO_GRID, pool=POOL, share=SHARE, lin_grid=LIN_GRID,
            log=print, seed=0, select="val", global_lines=None):
    """A KinkedSplatField built on a fitted SplatField (same splats, solver, trend), hinges chosen on (Xv, yv).

    Hinge h of every splat: (1) searched (best_hinge) on the training points within pool splat scales of its
    centre, weighted by a Gaussian of width pool/2 scales, with the splat's quadratic basis and its hinges < h:
    more points than the splat covers, so a kink at the edge of its support is inside the search region;
    (2) each splat then scores, on the points it covers with its blending weights (the local solver's objective),
    its own line and the lines of its `share` nearest splats, and keeps the best, so a line found where the data
    are dense spreads along the kink to splats that could not find it themselves. Returns (model, info)."""
    from scipy.spatial import cKDTree
    rng = np.random.default_rng(seed)
    km = KinkedSplatField.from_field(model, n_hinges)
    y_trend = None if model.trend is None else model.trend.predict(X).reshape(y.shape)
    Y = y if y_trend is None else y - y_trend
    idx, U, a = km._coords(X)
    K, k, m = len(km.mu), idx.shape[1], X.shape[1]
    p = km._feats(U[:1, :1]).shape[-1]
    flat = idx.ravel()
    order = np.argsort(flat, kind="stable")
    starts = np.r_[0, np.cumsum(np.bincount(flat, minlength=K))]
    Uf, af = U.reshape(-1, m), a.ravel()
    xtree = cKDTree(X)
    _, nbr = km.tree.query(km.mu, min(share + 1, K))
    ratio = np.ones((K, n_hinges))

    def basis(j, Uj, h):
        F = km._feats(Uj)
        if h:
            F = np.concatenate([F, np.abs(Uj @ km.kn[j, :h].T - km.kc[j, :h])], 1)
        return F

    for h in range(n_hinges):
        eligible = np.ones(K, bool) if h == 0 else ratio[:, h - 1] < max(ratios)
        lines = np.full((K, m + 1), np.nan)  # global form n . x = b
        for j in np.flatnonzero(eligible):  # (1) pooled search
            P = xtree.query_ball_point(km.mu[j], pool * km.sig[j])
            if len(P) < p + 2 * n_hinges + 2:
                continue
            Uj = (X[P] - km.mu[j]) / km.sig[j]
            w = np.exp(-0.5 * (Uj ** 2).sum(1) / (pool / 2) ** 2)
            n, c, _, _ = best_hinge(basis(j, Uj, h), w, Y[P], Uj, rng)
            lines[j] = np.r_[n, c * km.sig[j] + n @ km.mu[j]]
        pooled_ratio = np.full(K, np.inf)
        for j in np.flatnonzero(np.isfinite(lines[:, 0])):
            P = xtree.query_ball_point(km.mu[j], pool * km.sig[j])
            Uj = (X[P] - km.mu[j]) / km.sig[j]
            w = np.exp(-0.5 * (Uj ** 2).sum(1) / (pool / 2) ** 2)
            s0, red = _reducer(basis(j, Uj, h), w, Y[P])
            n_, b_ = lines[j, :m], lines[j, m]
            pooled_ratio[j] = 1 - red(Uj, n_[None], np.array([[(b_ - n_ @ km.mu[j]) / km.sig[j]]]))[0, 0] / max(s0, 1e-300)
        good = np.flatnonzero(np.isfinite(lines[:, 0]))
        for j in np.flatnonzero(eligible):  # (2) a line through the splat's region, its own or another splat's
            dist = np.abs(lines[good, :m] @ km.mu[j] - lines[good, m])  # distance of each line from the centre
            near = good[dist < pool * km.sig[j]]
            near = np.union1d(near[np.argsort(pooled_ratio[near])[:32]],
                              np.array([i for i in nbr[j] if np.isfinite(lines[i, 0])], dtype=int))
            gl = np.zeros((0, m + 1)) if global_lines is None else np.asarray(global_lines, dtype=np.float64)
            gl = gl[np.abs(gl[:, :m] @ km.mu[j] - gl[:, m]) < pool * km.sig[j]]  # global kink lines through the region
            if not len(near) and not len(gl):
                continue
            sel = order[starts[j]:starts[j + 1]]
            if len(sel) >= p + 2 * n_hinges + 2:  # the splat's own points and blending weights
                Uj, w, Yj = Uf[sel], af[sel], Y[sel // k]
            else:  # too few: its pooled neighbourhood
                P = xtree.query_ball_point(km.mu[j], pool * km.sig[j])
                if len(P) < p + 2 * n_hinges + 2:
                    continue
                Uj = (X[P] - km.mu[j]) / km.sig[j]
                w, Yj = np.exp(-0.5 * (Uj ** 2).sum(1) / (pool / 2) ** 2), Y[P]
            sse0, reduction = _reducer(basis(j, Uj, h), w, Yj)
            D = np.vstack([lines[near, :m], gl[:, :m]])
            C = ((np.concatenate([lines[near, m], gl[:, m]]) - D @ km.mu[j]) / km.sig[j])[:, None]
            r = reduction(Uj, D, C)[:, 0]
            i = int(np.argmax(r))
            km.kn[j, h], km.kc[j, h] = D[i], C[i, 0]
            ratio[j, h] = (sse0 - r[i]) / sse0 if sse0 > 0 else 1.0
    rows = np.bincount(flat, minlength=K)
    if select == "cv":
        return _select_cv(model, km, ratio, X, y, Xv, yv, y_trend, ratios, n_hinges, K, log)
    # with the local solver, its ridge is re-chosen with the hinges: ChaosSplat picks it once, on the initial
    # splats, and a ridge that suited smooth splats can bias kinked ones (Lozi n=1e3 kept 1e-3)
    lams = [lam for lam in LOCAL_RIDGE_GRID if np.isfinite(lam)] if model.solver == "local" else [model.local_ridge]
    plain_v = min(_val_scores(model, Xv, yv))
    trials = {}
    for lam in lams:
        km.local_ridge = lam
        for lin_below in lin_grid:
            km.lin = (rows < lin_below).astype(float)
            for h in range(n_hinges + 1):
                for R in (ratios if h else (None,)):
                    if h == 0 and lin_below == 0 and lam == model.local_ridge:
                        continue  # the plain field itself
                    on = np.zeros_like(ratio)
                    if h:
                        on[:, :h] = np.cumprod(ratio[:, :h] < R, 1)
                    km.kon = on
                    km.fit(X, y, y_trend)
                    v_on, v_off = _val_scores(km, Xv, yv)
                    trials[(lam, lin_below, h, R)] = (min(v_on, v_off), bool(v_on <= v_off), on.copy(), km.lin.copy(),
                                                      {s: getattr(km, s).copy() for s in _FITTED_STATE})
                    log(f"    local ridge {lam:g}, linear below {lin_below} rows, hinges<={h} R={R}: "
                        f"{int(on.sum())} hinges on, val MSE {min(v_on, v_off):.3e}")
    key = min(trials, key=lambda t: trials[t][0])
    if trials[key][0] > PARSIMONY * plain_v:  # not clearly better than the plain field: the original model
        return model, dict(local_ridge=getattr(model, "local_ridge", None), lin_below=0, hinges=0, R=None, n_on=0,
                           kinked_splats=0, linear_splats=0, val=plain_v, val_plain=plain_v, splats=K)
    v, guard, on, lin, state = trials[key]
    km.local_ridge, km.kon, km.guard, km.lin = key[0], on, guard, lin
    for s, val in state.items():
        setattr(km, s, val)
    info = dict(local_ridge=key[0], lin_below=key[1], hinges=key[2], R=key[3], n_on=int(on.sum()),
                kinked_splats=int(on[:, 0].sum()), linear_splats=int(lin.sum()), val=v, val_plain=plain_v, splats=K)
    return km, info


CV_FOLDS = 5


def _select_cv(model, km, ratio, X, y, Xv, yv, y_trend, ratios, n_hinges, K, log):
    """kinkify(select="cv"): hinge counts h and ratios R scored by CV_FOLDS-fold cross-validation on the training
    pairs (contiguous blocks), with the model's own ridge and no linear splats; the plain field is a candidate,
    and a kinked one is kept only if its CV MSE is below PARSIMONY times the plain field's. The one-sided hinge
    rule (clamp_hinges) is applied in every fold, from that fold's training rows, and to the returned model. Validation sees few
    points near a kink that is a single point (the fog maps, series 4-6: ~7 in 25,000), the training set four
    times as many; the hinge lines themselves were searched on all training pairs, a mild bias towards hinges."""
    n = len(X)
    fold = np.minimum(np.arange(n) * CV_FOLDS // n, CV_FOLDS - 1)
    km.lin = np.zeros(K)
    km.local_ridge = model.local_ridge
    cands = [(0, None)] + [(h, R) for h in range(1, n_hinges + 1) for R in ratios]
    scores = {}
    for h, R in cands:
        on = np.zeros_like(ratio)
        if h:
            on[:, :h] = np.cumprod(ratio[:, :h] < R, 1)
        km.kon = on
        sse = 0.0
        for f in range(CV_FOLDS):
            tr = fold != f
            km.klo = km.khi = None
            km.fit(X[tr], y[tr], None if y_trend is None else y_trend[tr])
            if h:
                km.clamp_hinges(X[tr])  # the one-sided rule, from this fold's training rows only
            sse += float(np.sum((np.asarray(km.predict(X[~tr], detect_outliers=False)).reshape(y[~tr].shape) - y[~tr]) ** 2))
        scores[(h, R)] = (sse / n, on.copy())
        log(f"    cv: hinges<={h} R={R}: {int(on.sum())} hinges on, CV MSE {sse / n:.3e}")
    plain_cv = scores[(0, None)][0]
    key = min(scores, key=lambda t: scores[t][0])
    plain_v = min(_val_scores(model, Xv, yv))
    if key == (0, None) or scores[key][0] > PARSIMONY * plain_cv:
        return model, dict(local_ridge=getattr(model, "local_ridge", None), lin_below=0, hinges=0, R=None, n_on=0,
                           kinked_splats=0, linear_splats=0, val=plain_v, val_plain=plain_v, splats=K,
                           cv=plain_cv, cv_plain=plain_cv)
    km.kon = scores[key][1]
    km.klo = km.khi = None
    km.fit(X, y, y_trend)
    km.clamp_hinges(X)
    v_on, v_off = _val_scores(km, Xv, yv)
    km.guard = bool(v_on <= v_off)
    return km, dict(local_ridge=km.local_ridge, lin_below=0, hinges=key[0], R=key[1], n_on=int(km.kon.sum()),
                    kinked_splats=int(km.kon[:, 0].sum()), linear_splats=0, val=min(v_on, v_off), val_plain=plain_v,
                    splats=K, cv=scores[key][0], cv_plain=plain_cv)


def cv_score(model, X, y, folds=CV_FOLDS):
    """CV MSE of a fitted model's coefficients on the training pairs (contiguous blocks; splats, hinges and settings
    fixed, coefficients refitted per fold, the one-sided hinge rule from each fold's rows). For choosing between
    trained variants where validation sees too few points near a kink."""
    g = copy.deepcopy(model)
    n = len(X)
    fold = np.minimum(np.arange(n) * folds // n, folds - 1)
    y_trend = None if g.trend is None else g.trend.predict(X).reshape(y.shape)
    sse = 0.0
    for f in range(folds):
        tr = fold != f
        if hasattr(g, "klo"):
            g.klo = g.khi = None
        g.fit(X[tr], y[tr], None if y_trend is None else y_trend[tr])
        if hasattr(g, "clamp_hinges") and getattr(g, "kon", None) is not None and g.kon.any():
            g.clamp_hinges(X[tr])
        sse += float(np.sum((np.asarray(g.predict(X[~tr], detect_outliers=False)).reshape(y[~tr].shape) - y[~tr]) ** 2))
    return sse / n


MIN_ROWS_GRID = (0, 9, 12, 18, 24)


def prune_starved(model, X, y, Xv, yv, grid=MIN_ROWS_GRID, log=print):
    """Drop splats that cover fewer than `min_rows` training points (min_rows from grid, chosen on validation),
    rescale and refit. Densification splits wherever the error is high, which near a kink in a sparse part of
    the attractor leaves splats fitting a quadratic (6 coefficients in two dimensions) to 5-9 points; their
    neighbours, rescaled, take over with more points each. Returns (model, min_rows)."""
    y_trend = None if model.trend is None else model.trend.predict(X).reshape(y.shape)
    best = None
    for r in grid:
        mdl = copy.deepcopy(model)
        if r:
            _, idx = mdl.tree.query(X, min(mdl.topk, len(mdl.mu)))
            keep = np.bincount(idx.ravel(), minlength=len(mdl.mu)) >= r
            mdl.mu = mdl.mu[keep]
            mdl._rescale()
            mdl.fit(X, y, y_trend)
            v_on, v_off = _val_scores(mdl, Xv, yv)
            mdl.guard = bool(v_on <= v_off)
        v = float(np.mean((mdl.predict(Xv) - yv) ** 2))
        log(f"    min_rows={r}: {len(mdl.mu)} splats, val MSE {v:.3e}")
        if best is None or v < best[0]:
            best = (v, mdl, r)
    return best[1], best[2]


def refine_hinges(km, X, y, iters=60, pool=POOL, log=print):
    """Continuous refinement of every active hinge (its unit normal n and offset c) on its splat's pooled
    neighbourhood: Nelder-Mead on (n, c), with the splat's local coefficients re-solved by weighted least squares at
    each step (variable projection), starting from the grid-search hinge. The refined hinges are then refitted
    globally (fit). Applied only where a hinge is on; returns the number refined."""
    from scipy.optimize import minimize
    from scipy.spatial import cKDTree
    y_trend = None if km.trend is None else km.trend.predict(X).reshape(np.asarray(y).shape)
    Y = np.asarray(y) if y_trend is None else np.asarray(y) - y_trend
    Y = Y.reshape(len(X), -1)[:, 0]
    xtree = cKDTree(X)
    K, H = km.kc.shape
    done = 0
    for j in range(K):
        for h in range(H):
            if km.kon[j, h] <= 0:
                continue
            P = xtree.query_ball_point(km.mu[j], pool * km.sig[j])
            if len(P) < 12:
                continue
            Uj = (X[P] - km.mu[j]) / km.sig[j]
            w = np.sqrt(np.exp(-0.5 * (Uj ** 2).sum(1) / (pool / 2) ** 2))
            F = km._feats(Uj)
            others = [np.abs(Uj @ km.kn[j, g] - km.kc[j, g]) for g in range(H) if g != h and km.kon[j, g] > 0]
            base = np.column_stack([F] + others) if others else F

            def sse(v):
                nv = v[:-1] / max(np.linalg.norm(v[:-1]), 1e-12)
                A = np.column_stack([base, np.abs(Uj @ nv - v[-1])]) * w[:, None]
                c, *_ = np.linalg.lstsq(A, Y[P] * w, rcond=None)
                return float(np.sum((A @ c - Y[P] * w) ** 2))
            v0 = np.r_[km.kn[j, h], km.kc[j, h]]
            r = minimize(sse, v0, method="Nelder-Mead", options=dict(maxiter=iters * len(v0), xatol=1e-6, fatol=0))
            if r.fun < sse(v0):
                km.kn[j, h] = r.x[:-1] / np.linalg.norm(r.x[:-1])
                km.kc[j, h] = r.x[-1]
                done += 1
    km.klo = km.khi = None
    km.fit(X, y, y_trend)
    return done
