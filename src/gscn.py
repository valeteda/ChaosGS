"""GS-CN: Gaussian-Splat map field with Complex-Network guidance.

Idea: learn the one-step map F: R^m -> R as a field of Gaussian "splats" living in
delay-embedding space (3DGS analogue: the attractor is the scene, splats are primitives).
  y(x) = sum_{k in topK(x)} a_k(x) * P_k((x - mu_k)/sigma_k),   a_k = softmax-normalised Gaussian weights
  P_k  = per-splat degree-2 polynomial ("SH colour" analogue)
Only the K nearest splats contribute (tile-based culling analogue), which makes fitting a
sparse linear least-squares problem.

Complex-network tools:
  1. Recurrence (kNN) network in delay space -> successor-coherence picks embedding dim m.
  2. Coarse-grained state-transition network -> per-node local stretching (|F'| proxy) and
     visit density -> network-guided splat initialisation.
3DGS tools:
  3. Adaptive density control: split splats with the largest accumulated residual,
     prune splats with negligible accumulated opacity, re-derive scales from kNN spacing.
"""
import os as _os, sys as _sys
_sys.path += [_os.path.normpath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", _d)) for _d in ('src', 'experiments')]
import json, os
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import splu
from scipy.spatial import cKDTree
from sklearn.cluster import MiniBatchKMeans


def embed(s, m):
    n = len(s) - m
    X = np.stack([s[i:i + n] for i in range(m)], 1).astype(np.float64)[:, ::-1]  # x_t, x_{t-1}, ...
    y = s[m:m + n].astype(np.float64)
    return X, y


def _dispersion(v):
    """RMS distance from centroid; reduces exactly to v.std() when v is 1-D scalar,
    generalises to vector-valued y (full-state observation, no delay embedding)."""
    v2 = v if v.ndim == 2 else v[:, None]
    d = v2 - v2.mean(0)
    return np.sqrt(np.mean(np.sum(d * d, axis=1)))


# ---------- complex-network tools ----------
def choose_dim(s, mmax=8, n=20000, k=8, tol=1.15, horizon=20):
    """Recurrence-network successor coherence, checked `horizon` steps ahead instead of
    just 1 step: for each candidate m, embed via m lags, find each point's k nearest
    neighbours in that embedding, and measure how spread out their values are `horizon`
    steps into the future. The original 1-step-only version was fooled by finely-sampled
    continuous flows -- immediate successors look coherent from continuity alone even at
    m=1-2, regardless of whether the embedding actually reconstructs the full state
    (confirmed on the Lorenz/Rossler partial-observation series, where it under-selected
    m=2 and forcing m=3-5 cut one-step MSE by 5-6 orders of magnitude). A multi-step
    horizon breaks that: only a genuine attractor-reconstruction stays predictive that far
    out, while a merely-continuous-but-under-embedded one decorrelates.
    (An FNN/backward-neighbour variant was tried first and dropped: it assumes an
    invertible system, which breaks on non-invertible discrete maps like the logistic map
    -- two close x_t values can have arbitrarily different predecessors x_{t-1} even
    though the map is perfectly deterministic going forward, which is the direction that
    actually matters for GS-CN's F: R^m -> R.)"""
    scores = []
    for m in range(1, mmax + 1):
        X, _ = embed(s[:n + m + horizon], m)
        Xq = X[:len(X) - horizon]
        y_h = s[m + horizon: m + horizon + len(Xq)].astype(np.float64)  # horizon-step-ahead value
        _, idx = cKDTree(Xq).query(Xq, k + 1)
        spread = np.abs(y_h[idx[:, 1:]] - y_h[:, None]).mean(1)
        scores.append(np.median(spread) / y_h.std())
    best = min(scores)
    m = next(i + 1 for i, v in enumerate(scores) if v <= tol * best)
    return m, scores


# Training seed: the k-means initialisation of transition_network_init and the split directions of densify. 0 is
# the setting of the paper's results (those code paths are unchanged at 0); the budget study repeats training with
# seeds 1 and 2 (run_budget_study.py).
SEED = 0
# Optional callable(model, round, val MSE guard on, val MSE guard off, focus), called by _densify_schedule after every
# round is validated (before it densifies), with the model in that round's fitted state. None (the default) changes
# nothing; run_budget_study.py uses it to keep, for every memory budget, the best round that fits in it.
ROUND_HOOK = None


def transition_network_init(X, y, n_nodes=128, K0=192, seed=None):
    """State-transition network: nodes = k-means cells, edges = observed transitions.
    Node stretching = successor dispersion / member dispersion (local expansion rate).
    Splats are allocated to nodes in proportion to sqrt(visits) * (1 + log(1+stretch)).
    seed: None -> SEED."""
    seed = SEED if seed is None else seed
    km = MiniBatchKMeans(n_nodes, random_state=seed, n_init=3, batch_size=4096).fit(X[:200000])
    lab = km.predict(X)
    nxt = np.r_[lab[1:], lab[-1]]
    A = sparse.coo_matrix((np.ones(len(lab)), (lab, nxt)), shape=(n_nodes, n_nodes)).tocsr()
    visits = np.asarray(A.sum(1)).ravel()
    stretch = np.zeros(n_nodes)
    for c in range(n_nodes):
        msk = lab == c
        if msk.sum() > 2:
            stretch[c] = _dispersion(y[msk]) / (np.linalg.norm(X[msk] - X[msk].mean(0), axis=1).mean() + 1e-12)
    w = np.sqrt(visits) * (1 + np.log1p(stretch))
    alloc = np.maximum(1, np.round(K0 * w / w.sum())).astype(int)
    rng = np.random.default_rng(seed)
    centers = []
    for c in range(n_nodes):
        pts = X[lab == c]
        if len(pts) == 0:
            continue
        centers.append(pts[rng.choice(len(pts), min(alloc[c], len(pts)), replace=False)])
    info = dict(n_edges=A.nnz, mean_out_degree=A.nnz / n_nodes, max_stretch=stretch.max())
    return np.unique(np.concatenate(centers), axis=0), info


# ---------- Gaussian-splat field ----------
MAX_GLOBAL_COUPLING = 25  # see SplatField.coupling_degree


class SplatField:
    def __init__(self, centers, topk=4, ridge=1e-12, clip_radius=None, solver="global",
                 local_rcond=1e-10, local_ridge=0.0, bandwidth=1.0):
        """clip_radius: if set, clamp the normalised local coordinate's norm to this radius
        before evaluating the local polynomial, so a query point far outside a splat's
        support degrades gracefully instead of extrapolating the polynomial unboundedly.
        None (default) preserves the original unbounded-extrapolation behaviour.

        solver: how the per-splat polynomial coefficients are fit.
          "global" -- one coupled least-squares problem over all splats' coefficients
                      (original GS-CN): exact joint optimum of the blended prediction, sparse
                      LU. Best when splats overlap little (low-dimensional inputs).
          "local"  -- partition-of-unity fit: every splat independently solves a weighted
                      least-squares problem on the points it covers (weights = its blending
                      weights). K small p x p solves, no global system.
        Where splats overlap heavily (high-dimensional input, e.g. Lorenz-96 d>=10), the
        coefficients of overlapping splats are jointly non-identifiable -- many different
        splits reproduce the training data -- so the global solve both fills in to a dense
        system (sparse LU fill-in) and resolves that redundancy with huge cancelling
        coefficients that generalise badly (Lorenz-96 d=10, same 195 splats: val MSE 1.6e-5
        global vs 4.5e-6 local with the outlier guard, 7.6e-2 vs 2.8e-5 without it; 213 s vs
        1.7 s). The local fit removes that redundancy by construction.
        fit_splat_field(solver="auto") picks between the two on validation data.
        local_rcond: relative eigenvalue cutoff for each local solve (pseudo-inverse).
        local_ridge: ridge penalty for each local solve, relative to the mean eigenvalue of
          its Gram matrix -- shrinks each splat's polynomial toward zero, i.e. toward the
          global trend when one is fitted (see fit_splat_field(trend=...)). np.inf zeroes
          every splat, so validation can fall back to the trend alone (Lorenz-96 d=40,
          where 45k samples cannot support local corrections in 40 dimensions).
        bandwidth: multiplier on every splat's kNN-derived scale sigma. >1 widens the
          blending kernel; in high dimension the default kernel is nearly one-hot, so the
          blend degenerates into Voronoi cells.

        (An anisotropic-covariance variant was tried and dropped -- two different ways of
        deriving per-splat directional shape both made accuracy worse. Splats are isotropic.)"""
        self.mu = centers.astype(np.float64)
        self.topk = topk
        self.ridge = ridge
        self.clip_radius = clip_radius
        self.solver = solver
        self.local_rcond = local_rcond
        self.local_ridge = local_ridge
        self.bandwidth = bandwidth
        self.guard = True  # predict()'s default for detect_outliers; fit_splat_field validates it
        self.trend = None  # optional global polynomial the splats correct (fit_splat_field)
        self._rescale()

    def _rescale(self):
        d, _ = cKDTree(self.mu).query(self.mu, min(3, len(self.mu)))
        self.sig = np.maximum(d[:, 1:].mean(1), 1e-9) * getattr(self, "bandwidth", 1.0)
        self.tree = cKDTree(self.mu)

    @property
    def m(self):
        return self.mu.shape[1]

    degree = 2  # local polynomial degree; the paper's ChaosSplat is quadratic (degree 2)
    # global solve: splats with under lin_support training points' weight per coefficient are fitted as linear (None:
    # off, the rule the paper's results were produced with). A split at a map's kink can leave tiny splats over one or
    # two points whose quadratics swing in a data gap; rare test points there then carry nearly the whole test MSE
    # (series 4-6), while a line is the right local model beside a kink.
    lin_support = None

    def _feats(self, U):  # polynomial basis in local normalised coords
        if getattr(self, "degree", 2) != 2:
            from itertools import combinations_with_replacement as cwr
            cols = [np.ones(U.shape[:-1])]
            for q in range(1, self.degree + 1):
                cols += [np.prod(U[..., list(c)], axis=-1) for c in cwr(range(self.m), q)]
            return np.stack(cols, -1)
        iu, ju = np.triu_indices(self.m)
        F = np.empty(U.shape[:-1] + (1 + self.m + len(iu),))
        F[..., 0] = 1.0
        F[..., 1:self.m + 1] = U
        F[..., self.m + 1:] = U[..., iu] * U[..., ju]
        return F

    def _local(self, X):
        """The k nearest splats of each query, their polynomial features in local normalised
        coordinates (clipped if clip_radius is set), and the softmax blending weights."""
        idx = self._neighbours(X)
        U = (X[:, None, :] - self.mu[idx]) / self.sig[idx][..., None]
        if self.clip_radius is not None:
            norm = np.linalg.norm(U, axis=-1, keepdims=True)
            U = U * np.minimum(1.0, self.clip_radius / np.maximum(norm, 1e-9))
        logw = -0.5 * (U ** 2).sum(-1)
        a = np.exp(logw - logw.max(1, keepdims=True))
        a /= a.sum(1, keepdims=True)
        if getattr(self, "axes", None) is not None:  # each splat's own principal axes (set_local_dims)
            U = np.einsum("nkm,nkmj->nkj", U, self.axes[idx])
        return idx, self._feats(U), a

    def _neighbours(self, X):
        """Indices of each query's k nearest splats, in order of distance. With self.supported set (mark_support),
        splats no training point has among its k nearest are skipped and the next supported ones taken instead."""
        k = min(self.topk, len(self.mu))
        sup = getattr(self, "supported", None)
        if sup is None or sup.all():
            return self.tree.query(X, k)[1].reshape(len(X), k)
        kk = min(len(self.mu), k + 8)
        idx = self.tree.query(X, kk)[1].reshape(len(X), kk)
        short = sup[idx].sum(1) < k
        while short.any() and kk < len(self.mu):
            kk = min(len(self.mu), 2 * kk)
            more = self.tree.query(X[short], kk)[1].reshape(-1, kk)
            pad = np.full((len(X), kk), idx[0, 0]); pad[:, :idx.shape[1]] = idx; pad[short] = more
            idx = pad
            short = sup[idx].sum(1) < k
        order = np.argsort(~sup[idx], axis=1, kind="stable")[:, :k]
        return np.take_along_axis(idx, order, 1)

    def mark_support(self, X):
        """Record which splats are among some training input's k nearest; the others (orphans: densification can
        place a splat no training point picks) never received data, so their coefficients are zero, and a query
        that picked one would be pulled towards the trend (Lozi n = 10^4 ic2: one test point, error 0.27, carried
        the whole test MSE). Training predictions are unchanged by construction."""
        self.supported = None
        idx = self._neighbours(np.atleast_2d(X))
        self.supported = np.bincount(idx.ravel(), minlength=len(self.mu)) > 0

    def set_local_dims(self, X, tau):
        """Per-splat local dimension: each splat's principal axes from the training points it covers (covariance
        weighted by its blending weights); directions whose variance is below tau x the largest are inactive, and the
        global solve pins the quadratic terms that involve them (the splat stays linear across them). tau=None
        removes the axes. Refit (fit) afterwards."""
        if tau is None:
            self.axes = self.inactive = None
            return
        self.axes = None
        idx, _, a = self._local(X)
        K, m = len(self.mu), self.m
        W = np.bincount(idx.ravel(), a.ravel(), K)
        U = (X[:, None, :] - self.mu[idx]) / self.sig[idx][..., None]
        C = np.zeros((K, m, m))
        np.add.at(C, idx.ravel(), (a[..., None, None] * U[..., :, None] * U[..., None, :]).reshape(-1, m, m))
        C /= np.maximum(W, 1e-300)[:, None, None]
        lam, V = np.linalg.eigh(C)  # ascending
        self.axes = V
        self.inactive = lam < tau * np.maximum(lam[:, -1:], 1e-300)

    def _design(self, idx, F, a):
        N, k, p = F.shape
        rows = np.repeat(np.arange(N), k * p)
        cols = (idx[..., None] * p + np.arange(p)).ravel()
        return sparse.csr_matrix(((F * a[..., None]).ravel(), (rows, cols)),
                                 shape=(N, len(self.mu) * p))

    def _per_splat(self, idx, F):
        """Each of the k nearest splats' OWN polynomial prediction, unblended: (N, k, d).
        The blended prediction is sum_k a_k * this; the spread across k is the
        ensemble-disagreement signal used by predict(). Chunked over N so the gathered
        (chunk, k, p, d) coefficient block stays ~160 MB even at d=40."""
        N, k, p = F.shape
        C = self.coef.reshape(len(self.mu), p, -1)
        out = np.empty((N, k, C.shape[-1]))
        step = max(1, int(2e7 // (k * p * C.shape[-1])))
        for s in range(0, N, step):
            out[s:s + step] = (F[s:s + step, :, None, :] @ C[idx[s:s + step]])[:, :, 0, :]
        return out

    def coupling_degree(self, X):
        """Mean number of distinct splats each splat shares a query point with. Low (~10-16
        for delay embeddings and Lorenz-96 d=5) -> the global solve stays sparse and
        well-posed; high (45 at d=10, ~100 at d=40) -> dense fill-in and non-identifiable
        overlaps, use the local solver."""
        K = len(self.mu)
        _, idx = self.tree.query(X, min(self.topk, K))
        idx = idx.reshape(len(X), -1)
        return len(np.unique((idx[:, :, None] * K + idx[:, None, :]).ravel())) / K

    def _normal_equations(self, idx, F, a, Y):
        """G = D^T D and b = D^T Y for the blended design matrix D, without forming D.
        Every row touches exactly k splats, so G is a sum of p x p outer-product blocks, one per
        (splat u, splat v) pair that share a point. For each of the k*k slot pairs (j, l), rows
        are sorted by their (idx[:, j], idx[:, l]) block and each block is one dense BLAS
        product over a contiguous slice -- ~10x faster than scipy's single-threaded sparse
        D.T @ D, which dominated the global solve on large N (28 s of every 39 s round on the
        900k-point flow benchmark)."""
        N, k, p = F.shape
        K = len(self.mu)
        W = F * a[..., None]  # (N, k, p): D's non-zero blocks
        sj, sl = (s.ravel() for s in np.meshgrid(np.arange(k), np.arange(k), indexing="ij"))
        key = (idx[:, sj].astype(np.int64) * K + idx[:, sl]).ravel()  # one per (row, slot pair)
        order = np.argsort(key, kind="stable")
        ks = key[order]
        starts = np.r_[0, np.flatnonzero(np.diff(ks)) + 1, len(ks)]
        n_of, sp = np.divmod(order, k * k)
        js, ls = sj[sp], sl[sp]
        blocks = np.empty((len(starts) - 1, p, p))
        for g, (s, e) in enumerate(zip(starts[:-1], starts[1:])):
            blocks[g] = W[n_of[s:e], js[s:e]].T @ W[n_of[s:e], ls[s:e]]
        brow, bcol = np.divmod(ks[starts[:-1]], K)
        ii, jj = np.meshgrid(np.arange(p), np.arange(p), indexing="ij")
        rows = (brow[:, None, None] * p + ii).ravel()
        cols = (bcol[:, None, None] * p + jj).ravel()
        G = sparse.csc_matrix((blocks.ravel(), (rows, cols)), shape=(K * p, K * p))
        b = np.zeros((K, p, Y.shape[1]))
        flat = idx.ravel()
        order = np.argsort(flat.astype(np.int16) if K < 2 ** 15 else flat, kind="stable")
        starts = np.r_[0, np.cumsum(np.bincount(flat, minlength=K))]
        Wf = W.reshape(N * k, p)
        for u in range(K):
            sel = order[starts[u]:starts[u + 1]]
            if len(sel):
                b[u] = Wf[sel].T @ Y[sel // k]
        return G, b.reshape(K * p, -1)

    def _fit_global(self, idx, F, a, Y):
        G, b = self._normal_equations(idx, F, a, Y)
        # global_ridge: Tikhonov strength relative to the mean diagonal of G. It damps the
        # directions the data leaves unconstrained -- e.g. transverse to a thin attractor in
        # a high-dimensional delay space, which otherwise amplify closed-loop errors.
        lam = self.ridge + getattr(self, "global_ridge", 0.0) * float(G.diagonal().mean())
        I = sparse.identity(G.shape[0], format="csc")
        c = getattr(self, "lin_support", None)
        if c:  # splats with under c training points' weight per coefficient: linear (higher terms pinned to 0)
            p = F.shape[-1]
            low = np.flatnonzero(np.bincount(idx.ravel(), a.ravel(), len(self.mu)) < c * p)
            pin = (low[:, None] * p + np.arange(1 + self.m, p)).ravel()
            d = np.zeros(G.shape[0])
            d[pin] = 1e8 * float(G.diagonal().mean())
            G = G + sparse.diags(d, format="csc")
            self.n_linear = len(low)
        if getattr(self, "inactive", None) is not None and getattr(self, "degree", 2) == 2:
            p = F.shape[-1]
            iu, ju = np.triu_indices(self.m)
            bad = self.inactive[:, iu] | self.inactive[:, ju]  # (K, quadratic terms) involving an inactive direction
            ks, qs = np.nonzero(bad)
            d = np.zeros(G.shape[0])
            d[ks * p + 1 + self.m + qs] = 1e8 * float(G.diagonal().mean())
            G = G + sparse.diags(d, format="csc")
        try:
            return splu(G + lam * I).solve(b)  # one factorisation, reused across all output dims
        except RuntimeError:  # exactly singular pivot (rare; seen once, series 5 on one machine): a tiny relative ridge
            for rel in (1e-12, 1e-10, 1e-8):
                try:
                    return splu(G + (lam + rel * float(G.diagonal().mean())) * I).solve(b)
                except RuntimeError:
                    continue
            raise

    def _fit_local(self, idx, F, a, Y):
        K, (N, k, p) = len(self.mu), F.shape
        if np.isinf(self.local_ridge):  # end of the ridge path: no splat corrections at all
            return np.zeros((K * p, Y.shape[1]))
        flat = idx.ravel()
        # group rows by splat; int16 keys let numpy's stable sort use radix sort (~10x faster)
        order = np.argsort(flat.astype(np.int16) if K < 2 ** 15 else flat, kind="stable")
        starts = np.r_[0, np.cumsum(np.bincount(flat, minlength=K))]
        Ff, af = F.reshape(N * k, p), a.ravel()
        coef = np.zeros((K, p, Y.shape[1]))
        act = np.ones((K, p), bool)  # feature columns each splat may use (set_local_dims pins the rest at 0)
        if getattr(self, "inactive", None) is not None and getattr(self, "degree", 2) == 2:
            iu, ju = np.triu_indices(self.m)
            act[:, 1 + self.m:] = ~(self.inactive[:, iu] | self.inactive[:, ju])
        for j in range(K):
            sel = order[starts[j]:starts[j + 1]]
            if len(sel) == 0:
                continue
            Fj = Ff[sel][:, act[j]]
            Wj = Fj * af[sel, None]
            G = Wj.T @ Fj
            if self.local_ridge:
                G[np.diag_indices_from(G)] += self.local_ridge * np.trace(G) / Fj.shape[1]
            w, V = np.linalg.eigh(G)
            keep = w > self.local_rcond * max(w[-1], 1e-300)
            coef[j, act[j]] = (V[:, keep] / w[keep]) @ (V[:, keep].T @ (Wj.T @ Y[sel // k]))
        return coef.reshape(K * p, -1)

    def _trend(self, X, like):
        T = self.trend.predict(X)
        return T.reshape(like.shape)

    def fit(self, X, y, y_trend=None):
        """Fit the splat coefficients to y (minus self.trend, if set; pass y_trend to reuse a
        precomputed trend prediction). Returns residuals, neighbour indices and weights."""
        idx, F, a = self._local(X)
        y = np.asarray(y)
        self._scalar_y = (y.ndim == 1)
        Y = y if y.ndim == 2 else y[:, None]
        span = np.maximum(Y.max(0) - Y.min(0), 1e-9)  # bound on the final output (see predict)
        self._full_lo, self._full_hi = Y.min(0) - 0.5 * span, Y.max(0) + 0.5 * span
        if self.trend is not None:
            Y = Y - (self._trend(X, Y) if y_trend is None else y_trend.reshape(Y.shape))
        fit_fn = {"global": self._fit_global, "local": self._fit_local}[self.solver]
        self.coef = fit_fn(idx, F, a, Y)
        per_splat = self._per_splat(idx, F)
        r = np.einsum("nk,nkd->nd", a, per_splat) - Y
        # output bound from the observed training-target range, with a generous margin --
        # the attractor is bounded, so the fit should never need to predict wildly outside
        # it; catches the rare case where clip_radius bounds the polynomial's INPUT but a
        # large local coefficient still blows up its OUTPUT (one Lorenz test point out of
        # ~50k had squared error ~108 despite a clamped input).
        y_lo, y_hi = Y.min(0), Y.max(0)
        span = np.maximum(y_hi - y_lo, 1e-9)
        self._out_lo, self._out_hi = y_lo - 0.5 * span, y_hi + 0.5 * span
        # calibrate the outlier threshold from a HIGH PERCENTILE of training disagreement,
        # not a multiple of the median -- disagreement is heavily right-skewed (routine
        # high-curvature regions can have much higher spread than the bulk of points), so
        # a median-relative threshold false-triggers on ~20% of normal training points.
        # Using the 99.9th percentile means at most ~0.1% of training points would have
        # triggered, calibrating this as a genuine rare-event detector.
        disagree_tr = np.linalg.norm(per_splat.std(axis=1), axis=-1)
        self._outlier_threshold = np.quantile(disagree_tr, 0.999)
        return r, idx, a

    def predict(self, X, detect_outliers=None):
        """detect_outliers: fall back to the median of the per-splat predictions where the
        splats disagree beyond the 99.9th training percentile. None -> self.guard, which
        fit_splat_field sets on validation data (it helps where rare wild predictions occur,
        e.g. Lorenz-96 d>=10, and costs accuracy at the float32 floor, e.g. map series 6)."""
        if detect_outliers is None:
            detect_outliers = self.guard
        X = np.atleast_2d(X)
        # rows are independent: chunk large inputs so the (rows, k, p) feature block stays
        # ~160 MB (2.4M 13-dim stencil neighbourhoods would otherwise need ~8 GB)
        step = max(1024, int(2e7 // (min(self.topk, len(self.mu)) * (self.coef.shape[0] // len(self.mu)))))
        if len(X) > step:
            return np.concatenate([self.predict(X[s:s + step], detect_outliers)
                                   for s in range(0, len(X), step)])
        idx, F, a = self._local(X)
        per_splat = self._per_splat(idx, F)
        out = np.einsum("nk,nkd->nd", a, per_splat)
        if hasattr(self, "_out_lo"):
            out = np.clip(out, self._out_lo, self._out_hi)
        if hasattr(self, "_outlier_threshold") and detect_outliers:
            disagree = np.linalg.norm(per_splat.std(axis=1), axis=-1)
            is_outlier = disagree > self._outlier_threshold
            if is_outlier.any():
                robust = np.median(per_splat, axis=1)  # (N, d): robust to one bad splat
                robust = np.clip(robust, self._out_lo, self._out_hi) if hasattr(self, "_out_lo") else robust
                out = np.where(is_outlier[:, None], robust, out)
        if self.trend is not None:  # the trend is an unbounded polynomial: re-clamp the sum
            out = np.clip(out + self._trend(np.atleast_2d(X), out), self._full_lo, self._full_hi)
        return out[:, 0] if self._scalar_y else out

    def _principal_axes(self, splats, idx, a, X, fallback):
        """Unit principal axis of the points each splat covers (blending-weighted covariance about
        the weighted mean); the normalised fallback direction where a splat covers fewer than
        m + 1 points."""
        flat = idx.ravel()
        order = np.argsort(flat, kind="stable")
        starts = np.r_[0, np.cumsum(np.bincount(flat, minlength=len(self.mu)))]
        af = a.ravel()
        k = idx.shape[1]
        out = fallback / np.linalg.norm(fallback, axis=1, keepdims=True)
        for i, j in enumerate(splats):
            sel = order[starts[j]:starts[j + 1]]
            if len(sel) <= self.m:
                continue
            P, w = X[sel // k], af[sel]
            mu = (w[:, None] * P).sum(0) / w.sum()
            C = ((P - mu).T * w) @ (P - mu) / w.sum()
            out[i] = np.linalg.eigh(C)[1][:, -1]
        return out

    def densify(self, idx, a, r, frac=0.25, prune_q=0.02, focus=None, X=None):
        """3DGS adaptive density control: split the splats with the largest accumulated
        residual (at most frac of them), prune near-transparent ones.
        focus: if set, only splats whose error density (accumulated squared residual per unit
        opacity) exceeds focus x its median are eligible for splitting, so refinement
        concentrates where the fit is locally worst (e.g. a kink in the map) instead of also
        splitting splats already at the noise floor. None = original fixed-fraction rule.
        X: the training inputs. When given (and SPLIT_ALONG_DATA), a split splat's two children
        are placed at mu +- 0.5 sigma along the principal axis of the points it covers (weighted
        by its blending weights), so they stay on the data. Without X the offset is along a random
        sign pattern in every coordinate, which in a delay space of dimension m >= 2 points off a
        thin attractor (to a hypercube corner 0.5 sigma sqrt(m) away) and adds splats that cover
        almost nothing (x-observed Lorenz, m = 15: 170 -> 251 splats changed nothing). In one
        dimension the two rules coincide."""
        K = len(self.mu)
        sqerr = (r * r).sum(1) if r.ndim > 1 else r * r
        err = np.bincount(idx.ravel(), (a * sqerr[:, None]).ravel(), K)
        opac = np.bincount(idx.ravel(), a.ravel(), K)
        # prune near-transparent splats. The absolute floor of 3.0 assumes many training
        # points per splat; with few (a 400-point training set spreads ~2 per splat) it would
        # prune nearly everything, so it is capped at a tenth of the median opacity.
        floor = min(3.0, 0.1 * np.median(opac))
        p = self._feats(np.zeros((1, self.m))).shape[-1]
        if MIN_SUPPORT:  # every splat keeps >= MIN_SUPPORT x (its coefficients) training points' worth of weight
            floor = max(floor, MIN_SUPPORT * p)
        keep = opac > max(np.quantile(opac, prune_q), floor)
        if keep.sum() < 2:
            keep[np.argsort(opac)[-2:]] = True
        n_split = max(1, int(frac * K))
        split = np.zeros(K, bool)
        split[np.argsort(err)[-n_split:]] = True
        if focus is not None:
            density = err / np.maximum(opac, 1e-12)
            split &= density > focus * np.median(density[keep])
        split &= keep
        if MIN_SUPPORT:  # a split halves the support: only splats that can fund two children
            split &= opac >= 2 * MIN_SUPPORT * p
        offs = 0.5 * self.sig[split][:, None] * np.sign(np.random.default_rng(K if SEED == 0 else (SEED, K)).standard_normal((split.sum(), self.m)))
        if X is not None and SPLIT_ALONG_DATA and self.m > 1 and split.any():
            offs = 0.5 * self.sig[split][:, None] * self._principal_axes(np.flatnonzero(split), idx, a, X, offs)
        new = np.concatenate([self.mu[keep & ~split], self.mu[split] + offs, self.mu[split] - offs])
        self.mu = np.unique(new, axis=0)
        self._rescale()


def _log(s):
    print(s, flush=True)


# densify: minimum data support per splat, in training points per polynomial coefficient (None: off, the rule the
# paper's results were produced with). Splitting can otherwise leave tiny splats over one or two points -- at a
# map's kink, where a data gap is common -- whose underdetermined polynomials swing in the gap: rare test points
# there then carry nearly the whole test MSE (series 4-6).
MIN_SUPPORT = None


# densify: place a split splat's children along the principal axis of its data (True) or along a random
# sign pattern (False, the rule the paper's results were produced with). True is the better rule in delay
# spaces of dimension m >= 2 (x-observed Lorenz: density control improves round after round instead of
# degrading); it is left off by default so that the code reproduces the
# published results.
SPLIT_ALONG_DATA = False


_FITTED_STATE = ("mu", "coef", "_out_lo", "_out_hi", "_full_lo", "_full_hi", "_outlier_threshold")
LOCAL_RIDGE_GRID = (0.0, 1e-4, 1e-3, 1e-2, 1e-1, 1.0, np.inf)  # inf = trend only
FOCUS_GRID = (10.0, 4.0)  # densify(focus=...) candidates; the first is used for the main search
PATIENCE = 15  # 8 cut series 4 off before its late kink refinement (val 8.6e-15 vs 3.0e-15)
TREND_MAX_DEGREE = 8
TREND_MAX_FEATURES = 12_000  # ~1.2 GB Gram matrix
# relative ridge grid of the global trend, chosen on validation with standardised inputs (0 keeps
# the unregularised fit for clean data; larger values stop the trend from fitting noise or
# overflowing on few points in many dimensions)
TREND_RIDGES = (0.0, 1e-14, 1e-12, 1e-10, 1e-8, 1e-6, 1e-4, 1e-2, 1.0)
TREND_COST_BUDGET = 1.5e9  # max (training points x trend features): bounds fit time (the fit is chunked, so not memory)


def _val_scores(model, Xv, yv):
    v_on = np.mean((model.predict(Xv, detect_outliers=True) - yv) ** 2)
    v_off = np.mean((model.predict(Xv, detect_outliers=False) - yv) ** 2)
    return v_on, v_off


def _densify_schedule(model, X, y, Xv, yv, rounds, Kmax, log, y_trend=None, focus=None,
                      patience=None):
    """Fit / validate / densify for up to `rounds` rounds (stopping early after `patience`
    rounds without a validation improvement). Each round is scored by its validation MSE
    under the better of outlier guard on / off; the best round is restored (including its
    calibration and guard setting) and its score returned. With the local solver, round 0
    also picks local_ridge from LOCAL_RIDGE_GRID on validation. focus: see densify()."""
    if model.solver == "local":
        scores = {}
        for lam in LOCAL_RIDGE_GRID:
            model.local_ridge = lam
            model.fit(X, y, y_trend)
            scores[lam] = min(_val_scores(model, Xv, yv))
        model.local_ridge = min(scores, key=scores.get)
        log(f"  [local] round-0 local_ridge grid: "
            f"{', '.join(f'{k:g}: {v:.3e}' for k, v in scores.items())} -> {model.local_ridge:g}")
        if np.isinf(model.local_ridge):
            rounds = 1  # trend only: densifying zero-coefficient splats changes nothing
    best, since_best = (np.inf, None, True), 0
    for it in range(rounds):
        r, idx, a = model.fit(X, y, y_trend)
        v_on, v_off = _val_scores(model, Xv, yv)
        vm = min(v_on, v_off)
        if ROUND_HOOK is not None:
            ROUND_HOOK(model, it, v_on, v_off, focus)
        log(f"  [{model.solver}, focus={focus}] round {it:2d}  splats={len(model.mu):5d}  "
            f"train MSE={np.mean(r**2):.3e}  val MSE={v_on:.3e} (guard off {v_off:.3e})")
        if vm < best[0]:
            best = (vm, {k: getattr(model, k).copy() for k in _FITTED_STATE}, bool(v_on <= v_off))
            since_best = 0
        else:
            since_best += 1
        if len(model.mu) >= Kmax or (patience is not None and since_best >= patience):
            break
        model.densify(idx, a, r, focus=focus, X=X)
    for k, v in best[1].items():
        setattr(model, k, v)
    model.guard = best[2]
    model._rescale()
    return best[0]


ROLLOUT_H, ROLLOUT_WINDOWS = 30, 4000  # rare closed-loop blow-ups (~0.2% of windows) need many windows to be seen
# A candidate stays eligible if its closed-loop unexplained variance (1 - R^2) is within 50% of the best,
# plus ROLLOUT_ABS_TOL. The absolute allowance (1e-7, the setting of the paper's results) lets every
# candidate through on the flows, where good models differ 30-fold at 1 - R^2 ~ 1e-9 while one-step
# errors sit at the float32 rounding floor and cannot tell them apart; ROLLOUT_ABS_TOL = 0 makes the
# filter purely relative (it changes none of the paper's selections, but lets closed-loop accuracy decide
# among candidates that differ only there).
ROLLOUT_REL_TOL, ROLLOUT_ABS_TOL = 0.5, 1e-7


def rollout_r2(predict, s, m, H=ROLLOUT_H, n_windows=ROLLOUT_WINDOWS):
    """Cumulative R^2 of H-step closed-loop forecasts on the scalar series s (delay embedding
    m, predictions fed back as float32 like the observations), from n_windows evenly spaced
    start points. One-step validation error cannot see closed-loop instability: in m-dim delay
    space the attractor is a thin manifold, nothing constrains the learned map off it, and a
    model can have excellent one-step error yet amplify its own errors in closed loop."""
    starts = np.linspace(m - 1, len(s) - H - 1, n_windows).astype(int)
    hist = np.stack([s[t - m + 1:t + 1][::-1] for t in starts]).astype(np.float32)
    truth = np.stack([s[t + 1:t + 1 + H] for t in starts]).astype(np.float64)
    preds = np.empty_like(truth)
    for h in range(H):
        with np.errstate(over="ignore", invalid="ignore"):
            p = np.asarray(predict(hist.astype(np.float64)), dtype=np.float64).astype(np.float32)
        preds[:, h] = p
        if not np.isfinite(p).all():
            return -np.inf
        hist = np.concatenate([p[:, None], hist[:, :-1]], 1)
    return float(1 - ((truth - preds) ** 2).sum() / ((truth - truth.mean()) ** 2).sum())


def _stability_filter(r2s):
    """Indices whose closed-loop unexplained variance (1 - R^2) is within ROLLOUT_REL_TOL
    (relative) + ROLLOUT_ABS_TOL (absolute) of the best. On chaotic maps every good model's
    20-step error is dominated by chaos itself, so all stay eligible and selection falls back
    to one-step accuracy; on the flows, unstable candidates are excluded."""
    u = [1 - r for r in r2s]
    best = min(u)
    return [i for i, v in enumerate(u) if v <= best * (1 + ROLLOUT_REL_TOL) + ROLLOUT_ABS_TOL]


def fit_trend(X, y, Xv, yv, log=_log, ridges=TREND_RIDGES):
    """Global polynomial trend (polyprop_lite.PolyPropLite, the same regression used as the
    baseline, so any gain over it is attributable to the splats). Degree 1..TREND_MAX_DEGREE
    within TREND_COST_BUDGET; returns the best on validation
    as (val MSE, degree, fitted model), or None if no degree fits the budget.
    ridges: each degree standardises its inputs and picks a relative ridge from this grid on
    validation (PolyPropLite.fit_ridge_path); needed under observation noise, where the
    unregularised trend fits the noise, and with few points in many dimensions, where it
    overflows. None: the original unregularised fit on raw coordinates."""
    from polyprop_lite import PolyPropLite, feature_count
    best = None
    for q in range(1, TREND_MAX_DEGREE + 1):
        if feature_count(X.shape[1], q) * len(X) > TREND_COST_BUDGET:
            break
        if feature_count(X.shape[1], q) > len(X) // 2:
            break  # at least two training points per coefficient
        if feature_count(X.shape[1], q) > TREND_MAX_FEATURES:
            break  # Gram matrix memory (Lorenz-96 d=10 at degree 7: 19k features, 6 GB peak)
        if ridges is None:
            pp = PolyPropLite(degree=q).fit(X, y)
            v = float(np.mean((pp.predict(Xv) - yv) ** 2))
        else:
            v, pp = PolyPropLite.fit_ridge_path(X, y, Xv, yv, q, ridges)
        log(f"  trend degree {q} ({pp.n_features} features, ridge {pp.ridge:g}): val MSE {v:.3e}")
        if best is None or v < best[0]:
            best = (v, q, pp)
    return best


def fit_splat_field(X, y, Xv, yv, rounds=30, Kmax=6000, log=_log, clip_radius=None,
                    solver="auto", trend="auto", rollout_score=None, trend_ridges=TREND_RIDGES,
                    k0_grid=None, trend_model=None):
    """Stage 1b + 2 + 3 (transition-network init, splat fit, adaptive density control) on
    pre-built (X, y) pairs. Shared core used by train() (scalar, delay-embedded series) and
    directly by callers with a full-state vector series (no delay embedding needed, since the
    state is already Markovian -- see chaos_data_lorenz96.py).
    clip_radius: forwarded to SplatField -- see its docstring.
    solver: "global" | "local" | "auto". "auto" runs the full densification schedule with the
    local solver and, if the splat coupling degree is low enough for the global solve to stay
    sparse (<= MAX_GLOBAL_COUPLING), with the global solver too. (Comparing at round 0 only
    is misleading: local fits win with few splats, the global solve pulls ahead after
    densification.)
    trend: "auto" | "none". "auto" also fits the best global polynomial trend (fit_trend) and
    runs the splats on its residual -- a smooth global base plus local corrections -- in
    addition to the plain splat field. This is what lets GS-CN match or beat global
    polynomial regression where the dynamics are globally polynomial (Lorenz-96 at d>=10),
    while the plain field wins where they are not (non-polynomial maps).
    Every (trend, solver) combination runs the full schedule; the lowest validation MSE wins.
    Densification is focused (densify(focus=...)): the search runs with FOCUS_GRID[0], then
    the winning combination is re-run with the other FOCUS_GRID values and the best kept.
    Schedules stop early after PATIENCE rounds without validation improvement.
    Rounds are scored with the outlier guard on and off; model.guard keeps the better one.
    rollout_score: optional model -> closed-loop validation R^2 (see rollout_r2). When given,
    candidates are first filtered for closed-loop stability (_stability_filter), then the
    lowest one-step validation MSE among the stable ones wins.
    trend_ridges: forwarded to fit_trend as its ridge grid (None: unregularised trend).
    k0_grid: optional initial splat counts (transition_network_init's K0; default 192) to
    try with the winning (trend, solver). Fewer, wider splats pool more samples per local
    fit, so local corrections can survive observation noise or small training sets where
    192 splats are switched off by the local ridge path (local_ridge = inf)."""
    trends = [(None, None)]
    if trend_model is not None:  # a trend chosen elsewhere (closed-loop selection): splats on its residual only
        trends = [(trend_model.degree, trend_model)]
    elif trend == "auto":
        t = fit_trend(X, y, Xv, yv, log, ridges=trend_ridges)
        if t is not None:
            trends.append((t[1], t[2]))
    if solver == "auto":
        c0, info = transition_network_init(X, y)
        coupling = SplatField(c0).coupling_degree(X)
        solvers = ["local", "global"] if coupling <= MAX_GLOBAL_COUPLING else ["local"]
        log(f"  solver=auto: coupling degree {coupling:.1f} -> trying {solvers}")
    else:
        solvers = [solver]
    fitted, inits = [], {}

    def run(q, tr, s, focus, K0=192):
        if (q, K0) not in inits:
            T = None if tr is None else tr.predict(X)
            c0, info = transition_network_init(X, y if T is None else y - T, K0=K0)
            log(f"  trend={'none' if q is None else f'degree {q}'}: transition net {info} -> "
                f"{len(c0)} initial splats")
            inits[(q, K0)] = (T, c0)
        T, c0 = inits[(q, K0)]
        model = SplatField(c0, clip_radius=clip_radius, solver=s)
        model.trend = tr
        model._scalar_y = (y.ndim == 1)
        vm = _densify_schedule(model, X, y, Xv, yv, rounds, Kmax, log, y_trend=T, focus=focus,
                               patience=PATIENCE)
        label = (f"{s}, trend={'none' if q is None else q}, focus={focus:g}"
                 + ("" if K0 == 192 else f", K0={K0}"))
        fitted.append((vm, label, model, (q, tr, s, K0)))

    r2 = {}

    def best(cands):
        if rollout_score is None:
            return min(cands, key=lambda t: t[0])
        for c in cands:
            if c[1] not in r2:
                r2[c[1]] = rollout_score(c[2])
        ok = _stability_filter([r2[c[1]] for c in cands])
        return min((cands[i] for i in ok), key=lambda t: t[0])

    for q, tr in trends:
        for s in solvers:
            run(q, tr, s, FOCUS_GRID[0])
    q, tr, s, _ = best(fitted)[3]
    for K0 in (k0_grid or ()):
        if K0 != 192:
            run(q, tr, s, FOCUS_GRID[0], K0)
    q, tr, s, K0 = best(fitted)[3]
    for focus in FOCUS_GRID[1:]:
        run(q, tr, s, focus, K0)
    vm, label, model, _ = best(fitted)
    model.trend_degree = None if model.trend is None else model.trend.degree
    model.selection = {c: float(v) for v, c, _, _ in fitted}  # validation MSE of every candidate
    model.rollout_selection = {c: float(v) for c, v in r2.items()}  # closed-loop val R^2
    log(f"  selected {label} (best val MSE: {'; '.join(f'{c} {v:.3e}' for v, c, _, _ in fitted)}"
        + (f"; closed-loop val R2: {'; '.join(f'{c} {v:.6f}' for c, v in r2.items())}" if r2 else "")
        + f"), outlier guard {'on' if model.guard else 'off'}")
    return model


M_SEARCH_MAX = 16
M_SEARCH_PROXY_POINTS = 300_000
M_SEARCH_PATIENCE = 2


def _checkpoint(tag, *arrays, **params):
    """Path of an on-disk checkpoint for a deterministic computation, or None when checkpointing is
    off. Set GSCN_CHECKPOINT_DIR to make long runs resumable after an interruption: results are
    keyed by a hash of the input data and settings, so a resumed run reuses exactly what the
    interrupted one computed."""
    import hashlib, os
    root = os.environ.get("GSCN_CHECKPOINT_DIR")
    if not root:
        return None
    from polyprop_lite import PolyPropLite
    rules = dict(split_along_data=SPLIT_ALONG_DATA, rollout_abs_tol=ROLLOUT_ABS_TOL)
    if PolyPropLite.SOLVER != "normal":
        rules["trend_solver"] = PolyPropLite.SOLVER
    legacy = rules == dict(split_along_data=False, rollout_abs_tol=1e-7)  # keys of the earlier runs unchanged
    h = hashlib.sha1(repr(sorted(params.items()) + ([] if legacy else sorted(rules.items()))).encode())
    for a in arrays:
        h.update(np.ascontiguousarray(a).tobytes())
    os.makedirs(root, exist_ok=True)
    return os.path.join(root, f"{tag}_{h.hexdigest()[:16]}")


def search_dim(train_s, val_s, m0, log=_log, clip_radius=None, solver="auto", rounds=30, m_max=M_SEARCH_MAX):
    """Extend the recurrence-network embedding dimension m0 on validation data. choose_dim
    finds the smallest m that reconstructs the attractor; with float32-rounded observations,
    extra delay coordinates can still help by averaging out the rounding noise (Lorenz x-only:
    val MSE 2.4e-13 at m=6 -> 1.8e-13 at m=8). A proxy fit (last M_SEARCH_PROXY_POINTS
    training points, no trend) scores m = m0, m0+1, ... until M_SEARCH_PATIENCE consecutive
    dimensions fail to improve on the best; among the closed-loop-stable dimensions
    (_stability_filter on rollout_r2), the lowest proxy val MSE wins."""
    proxy = train_s[-M_SEARCH_PROXY_POINTS:]
    scores, r2s, since = {}, {}, 0
    for m in range(m0, m_max + 1):
        ck = _checkpoint("msearch", proxy, val_s, m=m, clip=clip_radius, solver=solver, rounds=rounds)
        if ck and os.path.exists(ck + ".json"):
            scores[m], r2s[m] = json.load(open(ck + ".json"))
        else:
            X, y = embed(proxy, m)
            Xv, yv = embed(val_s, m)
            f = fit_splat_field(X, y, Xv, yv, rounds=rounds, log=lambda s: None,
                                clip_radius=clip_radius, solver=solver, trend="none")
            scores[m] = min(f.selection.values())
            r2s[m] = rollout_r2(f.predict, val_s, m)
            if ck:
                json.dump([float(scores[m]), float(r2s[m])], open(ck + ".json", "w"))
        log(f"  embedding-dim search: m={m} proxy val MSE {scores[m]:.3e}, "
            f"closed-loop val R2 {r2s[m]:.6f}")
        best_before = min((v for k, v in scores.items() if k != m), default=np.inf)
        since = 0 if scores[m] < best_before else since + 1
        if since >= M_SEARCH_PATIENCE:
            break
    ms = list(scores)
    stable = [ms[i] for i in _stability_filter([r2s[m] for m in ms])]
    return min(stable, key=scores.get), scores


# Window refinement after search_dim. Its quick proxy fit (no trend, last M_SEARCH_PROXY_POINTS points) can be
# under-resolved one window up: on the kinked maps a kink becomes a curve in two dimensions and needs more splats
# than the proxy gives it, so the proxy's error jumped 11-140x from m = 1 to m = 2 while the full model at m = 2
# was better on validation. On smooth series the proxy changes by at most
# ~1.2x between neighbouring windows. When the proxy's error at m + 1 exceeds WINDOW_REFINE_JUMP x its error at
# m, the full model is fitted at m + 1 and kept if its one-step validation error is lower and its closed-loop
# validation error stays within the stability tolerance; repeated while it improves. None: the proxy's choice.
WINDOW_REFINE_JUMP = 2.0
# After the search (and WINDOW_REFINE_JUMP), also fit the full model at m - 1 and keep it if its one-step validation
# error is lower and its closed-loop validation error stays within the stability tolerance; repeated while it
# improves. False: the rule the paper's results were produced with. The proxy can overrate a larger window on a
# kinked 1-D map (quadtent: m = 2 chosen, validation 4.7e-14; the full fit at m = 1 validates at 1.2e-15).
WINDOW_CHECK_DOWN = False
# Likewise upwards: full fits at m + 1, m + 2, ... while validation improves (False: the paper's rule). The proxy can
# stop too early on a flow (x-observed Rossler n = 10^4: m = 8 chosen, validation 7.9e-14; m = 12 validates at 6.9e-14).
WINDOW_CHECK_UP = False
# Small-data options (None: the paper's rule). K0_GRID: further initial splat counts tried by fit_splat_field (its
# k0_grid; the winning one chosen on validation) -- fewer, wider splats pool more points per local fit.
# KMAX_POINTS: cap the number of splats at (training pairs) / KMAX_POINTS, so every splat keeps that many points on
# average (at n = 10^4 densification otherwise grows ~300-500 splats of 20-35 points each).
K0_GRID = None
KMAX_POINTS = None


def _fit_at(train_s, val_s, m, rounds, Kmax, log, clip_radius, solver, trend):
    ck = _checkpoint("model", train_s, val_s, m=m, rounds=rounds, Kmax=Kmax, clip=clip_radius,
                     solver=solver, trend=trend)
    if ck and os.path.exists(ck + ".pkl"):
        import pickle
        log(f"  resumed fitted model from checkpoint {ck}.pkl")
        return pickle.load(open(ck + ".pkl", "rb"))
    X, y = embed(train_s, m)
    Xv, yv = embed(val_s, m)
    if KMAX_POINTS:
        Kmax = min(Kmax, max(16, len(X) // KMAX_POINTS))
    model = fit_splat_field(X, y, Xv, yv, rounds, Kmax, log, clip_radius=clip_radius,
                            solver=solver, trend=trend, k0_grid=K0_GRID,
                            rollout_score=lambda f: rollout_r2(f.predict, val_s, m))
    if ck:
        import pickle
        pickle.dump(model, open(ck + ".pkl", "wb"))
    return model


def train(train_s, val_s, rounds=30, Kmax=6000, log=_log, m=None, clip_radius=None,
          solver="auto", trend="auto", m_search=True, m_search_span=None):
    """m=None: pick the embedding dimension -- recurrence-network coherence (choose_dim) gives
    the minimal reconstruction, then (m_search=True) search_dim extends it on validation and
    WINDOW_REFINE_JUMP checks windows the proxy may have misjudged with full fits.
    m=int: force that embedding dimension (both stages bypassed). m_search_span: try at most this
    many dimensions above choose_dim's (None: up to M_SEARCH_MAX; smoke tests use 1).
    clip_radius, solver, trend: forwarded to fit_splat_field."""
    mscores, m_max = None, None
    if m is None:
        m, cscores = choose_dim(train_s)
        log(f"  recurrence-net embedding dim m={m}  coherence={np.round(cscores, 5)}")
        if m_search:
            m_max = M_SEARCH_MAX if m_search_span is None else min(M_SEARCH_MAX, m + m_search_span)
            m, mscores = search_dim(train_s, val_s, m, log, clip_radius, solver, rounds, m_max)
            log(f"  validation-selected embedding dim m={m}")
    else:
        log(f"  forced embedding dim m={m} (choose_dim bypassed)")
    fit = lambda m_: _fit_at(train_s, val_s, m_, rounds, Kmax, log, clip_radius, solver, trend)
    model = fit(m)
    if mscores and WINDOW_REFINE_JUMP:
        val = lambda mdl, m_: float(np.mean((mdl.predict(embed(val_s, m_)[0]) - embed(val_s, m_)[1]) ** 2))
        v, r = val(model, m), rollout_r2(model.predict, val_s, m)
        while m + 1 <= m_max and m + 1 in mscores and mscores[m + 1] > WINDOW_REFINE_JUMP * mscores[m]:
            log(f"  window refinement: proxy error {mscores[m + 1] / mscores[m]:.1f}x higher at m={m + 1}; full fit")
            cand = fit(m + 1)
            v2, r2_ = val(cand, m + 1), rollout_r2(cand.predict, val_s, m + 1)
            log(f"    m={m}: val MSE {v:.3e}, closed-loop R2 {r:.6f};  m={m + 1}: val MSE {v2:.3e}, closed-loop R2 {r2_:.6f}")
            if not (v2 < v and 1 in _stability_filter([r, r2_])):
                break
            model, m, v, r = cand, m + 1, v2, r2_
        log(f"  window after refinement: m={m}")
    if mscores and (WINDOW_CHECK_DOWN or WINDOW_CHECK_UP):
        val = lambda mdl, m_: float(np.mean((mdl.predict(embed(val_s, m_)[0]) - embed(val_s, m_)[1]) ** 2))
        v, r = val(model, m), rollout_r2(model.predict, val_s, m)
        for step, on in ((-1, WINDOW_CHECK_DOWN), (1, WINDOW_CHECK_UP)):
            moved = False
            while on and 1 <= m + step <= M_SEARCH_MAX:
                cand = fit(m + step)
                v2, r2_ = val(cand, m + step), rollout_r2(cand.predict, val_s, m + step)
                log(f"  window check {'down' if step < 0 else 'up'}: m={m} val MSE {v:.3e};  m={m + step} val MSE {v2:.3e}")
                if not (v2 < v and 1 in _stability_filter([r, r2_])):
                    break
                model, m, v, r, moved = cand, m + step, v2, r2_, True
            if moved:
                break  # a window that improved going down is not then re-grown
    return model, m


DENOISE_HALF_WIDTHS = (2, 3, 5, 8, 12, 18)
DENOISE_DEGREES = (2, 3, 4)


def _sg_weights(w, p, exclude_center=False, exclude=()):
    """Local-polynomial (Savitzky-Golay) weights evaluating the degree-p fit over offsets
    -w..w at offset 0; exclude_center drops offset 0 from the fit (leave-one-out), exclude
    drops the given offsets."""
    t = np.arange(-w, w + 1, dtype=np.float64)
    keep = ~np.isin(t, list(exclude) + ([0] if exclude_center else []))
    V = np.vander(t[keep], p + 1, increasing=True)
    out = np.zeros_like(t)
    out[keep] = np.linalg.pinv(V)[0]
    return out


def _smooth(S, wts):
    w = len(wts) // 2
    out = np.asarray(S, np.float64).copy()
    for j in range(S.shape[1]):
        out[w:len(S) - w, j] = np.convolve(S[:, j], wts[::-1], mode="valid")
    return out


def denoise_series(S, log=_log):
    """Smooth a sampled trajectory (T, d) along time with a local polynomial whose half-width
    and degree are chosen by leave-one-out cross-validation of the smoother itself (each
    sample predicted from its neighbours only): model-free, and it picks no smoothing when
    the data are clean (the LOO error is then smallest for the narrowest, highest-degree
    fit). Returns (smoothed series, (w, p), LOO MSE of every candidate).
    Ends (w samples each side) are left unsmoothed; callers drop them."""
    S = np.asarray(S, np.float64)
    scores = {}
    for w in DENOISE_HALF_WIDTHS:
        if 2 * w + 1 > len(S) // 4:
            break
        for p in DENOISE_DEGREES:
            if p >= 2 * w:
                continue
            loo = _smooth(S, _sg_weights(w, p, exclude_center=True))[w:len(S) - w]
            scores[(w, p)] = float(np.mean((loo - S[w:len(S) - w]) ** 2))
    best = min(scores, key=scores.get)
    log(f"  denoise: LOO-selected half-width {best[0]}, degree {best[1]}")
    return _smooth(S, _sg_weights(*best)), best, scores


DESPIKE_THRESHOLD = 10.0  # spike size in local robust standard deviations


def despike_series(S, w=3, p=2, n_iter=5, log=_log):
    """Replace isolated outliers (sensor glitches) in a trajectory (T, d) by their
    leave-one-out local-polynomial estimate from the neighbours.
    A sample is flagged when, in some component, its LOO residual (a) exceeds
    DESPIKE_THRESHOLD local robust standard deviations -- 1.4826 x the running median of
    |residual| over the surrounding 8w+1 samples, since the residual of a clean trajectory
    varies with the local curvature -- and (b) is the largest |residual| within +-w samples,
    since a spike also inflates its neighbours' residuals (it sits in their windows).
    Repeated until nothing is flagged. Returns (series, number replaced)."""
    from scipy.ndimage import median_filter, maximum_filter1d
    S = np.asarray(S, np.float64).copy()
    c = _sg_weights(w, p, exclude_center=True)
    flagged = np.zeros(len(S), bool)
    for _ in range(n_iter):
        R = S - _smooth(S, c)
        R[:w], R[len(S) - w:] = 0.0, 0.0
        A = np.abs(R)
        # local scale, floored at the global one so near-zero stretches of a clean
        # trajectory's residual do not flag ordinary samples
        scale = 1.4826 * np.maximum(median_filter(A, size=(8 * w + 1, 1), mode="nearest"),
                                    np.median(A[w:len(S) - w], axis=0)) + 1e-300
        is_max = A >= maximum_filter1d(A, 2 * w + 1, axis=0, mode="nearest")
        bad = ((A > DESPIKE_THRESHOLD * scale) & is_max).any(1)
        if not bad.any():
            break
        flagged |= bad
        S[bad] -= R[bad]
    # re-estimate every replaced sample now that all spikes are gone: nearby spikes
    # contaminated each other's first estimates
    for _ in range(5):
        S[flagged] = _smooth(S, c)[flagged]
    total = int(flagged.sum())
    log(f"  despike: replaced {total} samples")
    return S, total


class StateMap:
    """A splat field over a window of the last k full states, predicting the next state as
    the newest state plus the fitted increment (see fit_state_map)."""

    def __init__(self, field, k, increment):
        self.field, self.k, self.increment = field, k, increment

    def predict(self, H, **kw):
        """H: (N, k, d) state history, oldest..newest -> (N, d) next state."""
        H = np.asarray(H, np.float64)
        out = self.field.predict(H.reshape(len(H), -1), **kw)
        return H[:, -1] + out if self.increment else out


def state_windows(S, k):
    """(T, d) series -> (T-k, k, d) windows and (T-k, d) next states."""
    from numpy.lib.stride_tricks import sliding_window_view
    return sliding_window_view(S, k, axis=0)[:-1].transpose(0, 2, 1), S[k:]


DENOISE_MIN_REL = 1e-6  # LOO error / variance below which a series counts as noise-free
class TrendStateMap:
    """The global polynomial trend alone over a window of the last k states, predicting the
    increment (the splat corrections switched off). Used for long delay windows on noisy
    series, where validation switches the splats off anyway and fitting them in k*d
    dimensions would be slow."""

    def __init__(self, trend, k):
        self.trend, self.k = trend, k

    def predict(self, H):
        H = np.asarray(H, np.float64)
        return H[:, -1] + self.trend.predict(H.reshape(len(H), -1))


class AverageStateMap:
    """Mean prediction of several state maps (each reads the window length it needs)."""

    def __init__(self, maps):
        self.maps, self.k = maps, max(m.k for m in maps)

    def predict(self, H):
        return np.mean([m.predict(np.asarray(H)[:, -m.k:]) for m in self.maps], 0)


def val_forecast_horizon(sm, S, Sv, wp, eps=0.5, stride=3, min_left=20, max_h=None):
    """Validation analogue of the valid prediction time, for choosing between model families
    on noisy data (one-step scores cannot: they reward models fit to noisy inputs, while
    forecasts start from clean states). Closed-loop forecasts start at every stride-th
    validation step from the denoise_series smoothing (half-width, degree wp) of the
    series and run until their error against the RAW validation series exceeds eps x its
    standard deviation (observation noise well below eps barely moves that time) or the
    series ends. Returns the mean valid time in steps."""
    full = np.r_[S, Sv]
    sm_full = full if wp is None else _smooth(full, _sg_weights(*wp))  # wp=None: clean data
    sigma = full.std()
    starts = np.arange(len(S), len(full) - min_left, stride)
    cap = len(full) - 1 - starts
    if max_h is not None:
        cap = np.minimum(cap, max_h)
    hist = np.stack([sm_full[t - sm.k + 1:t + 1] for t in starts])
    alive, vt = np.ones(len(starts), bool), np.zeros(len(starts))
    for h in range(1, cap.max() + 1):
        with np.errstate(all="ignore"):
            x = sm.predict(hist)
        x = np.clip(np.where(np.isfinite(x), x, 1e6), -1e6, 1e6)
        ok = h <= cap
        err = np.linalg.norm(x - full[np.minimum(starts + h, len(full) - 1)], axis=1) / sigma
        dead = alive & ok & (err > eps)
        vt[dead] = h - 1
        alive &= ~dead
        vt[alive & (h == cap)] = h
        if not (alive & (h < cap)).any():
            break
        hist = np.concatenate([hist[:, 1:], x[:, None]], 1)
    return float(vt.mean())


def _fit_family(S, Sv, ks, delay_ks, increment, trend_ridges, log, kw):
    """Best state map on one version of the series, by one-step validation MSE: the splat
    field on windows of ks states, and the trend alone on longer windows of delay_ks."""
    best = None
    for k in tuple(ks) + tuple(delay_ks):
        H, Y = state_windows(S, k)
        Hv, Yv = state_windows(np.r_[S[-k:], Sv], k)
        X, Xv = H.reshape(len(H), -1), Hv.reshape(len(Hv), -1)
        T, Tv = (Y - H[:, -1], Yv - Hv[:, -1]) if increment else (Y, Yv)
        if k in ks:
            sm = StateMap(fit_splat_field(X, T, Xv, Tv, log=log, trend_ridges=trend_ridges, **kw),
                          k, increment)
        else:
            t = fit_trend(X, T, Xv, Tv, lambda s: None, ridges=trend_ridges)
            if t is None:
                continue
            sm = TrendStateMap(t[2], k)
        v = float(np.mean((sm.predict(Hv) - Yv) ** 2))
        log(f"    k={k}{'' if k in ks else ' (trend only)'}: val MSE {v:.3e}")
        if best is None or v < best[0]:
            best = (v, sm, k)
    return best


CL_KS = (1, 2, 3, 4)          # state-window lengths tried by closed-loop selection
CL_MAX_STEPS = 2000            # cap on each validation forecast (steps)
CL_STRIDE = 10                 # validation forecasts start every CL_STRIDE steps
CL_SPLAT_MEMORY = 2e9          # bytes: skip the splat stage if its (N, 4, p) feature block would exceed this


def _trend_path(X, Y, Xv, Yv, q, ridges):
    """Every ridge of the standardised degree-q trend (fit_trend's model), from one pass over the
    data: [(ridge, one-step val MSE, model)]."""
    from polyprop_lite import PolyPropLite
    m0 = PolyPropLite(degree=q)
    m0.mu, m0.sd = X.mean(0), np.maximum(X.std(0), 1e-12)
    m0.poly.fit(X[:1])
    Pv = m0._phi(Xv)
    out = []
    for lam, coef in m0._ridge_path(X, Y, ridges):  # PolyPropLite.SOLVER: stable ridge path by default
        m = PolyPropLite(degree=q)
        m.mu, m.sd, m.poly, m.ridge, m.coef = m0.mu, m0.sd, m0.poly, lam, coef
        out.append((lam, float(np.mean((Pv @ coef - Yv) ** 2)), m))
    return out


def fit_state_map_closed_loop(S, Sv, ks=CL_KS, trend_ridges=TREND_RIDGES, log=_log, kmax_fn=None, **kw):
    """Clean full-state series: choose the window of past states, the trend degree and its ridge
    by CLOSED-LOOP validation (val_forecast_horizon, no smoothing) rather than one-step validation
    MSE, then fit the splats on the chosen trend's residual and keep them only if they lengthen the
    validation forecasts. One-step selection can pick models that are excellent one step ahead but
    unstable in closed loop: windows of past states with a near-zero ridge behave like a
    zero-unstable multistep integrator (Lorenz-96 d=20: one-step choice k=3, ridge 0 -> VPT 0.08;
    closed-loop choice k=4, ridge 1e-12 -> 7.9). Predicts the increment."""
    from polyprop_lite import feature_count
    S, Sv = np.asarray(S, np.float64), np.asarray(Sv, np.float64)
    hz = lambda m: val_forecast_horizon(m, S, Sv, None, stride=CL_STRIDE, max_h=CL_MAX_STEPS)
    best = None
    for k in ks:
        H, Y = state_windows(S, k)
        Hv, Yv = state_windows(np.r_[S[-k:], Sv], k)
        X, Xv = H.reshape(len(H), -1), Hv.reshape(len(Hv), -1)
        T, Tv = Y - H[:, -1], Yv - Hv[:, -1]
        for q in range(1, TREND_MAX_DEGREE + 1):
            D = feature_count(X.shape[1], q)
            if D * len(X) > TREND_COST_BUDGET or D > len(X) // 2 or D > TREND_MAX_FEATURES:
                break
            for lam, v, pp in _trend_path(X, T, Xv, Tv, q, trend_ridges):
                sm = TrendStateMap(pp, k)
                h = hz(sm)
                log(f"    closed-loop: k={k} degree {q} ridge {lam:g}: val MSE {v:.3e}, val horizon {h:.1f} steps")
                if best is None or (h, -v) > (best[0], -best[1]):
                    best = (h, v, k, q, lam, sm, (X, T, Xv, Tv))
    h0, v0, k, q, lam, trend_map, (X, T, Xv, Tv) = best
    log(f"  closed-loop trend: k={k}, degree {q}, ridge {lam:g} (val horizon {h0:.1f} steps)")
    dim = X.shape[1]
    p_local = 1 + dim + dim * (dim + 1) // 2
    if len(X) * 4 * p_local * 8 > CL_SPLAT_MEMORY:  # quadratic splats in many dimensions: too large
        log(f"  splats skipped: {dim}-dimensional input, {p_local} coefficients per splat")
        h1 = -np.inf
    else:
        if kmax_fn is not None:  # splat budget depends on the input dimension, known only now
            kw = dict(kw, Kmax=kmax_fn(dim))
        field = fit_splat_field(X, T, Xv, Tv, log=log, trend_model=trend_map.trend, **kw)
        splat_map = StateMap(field, k, True)
        h1 = hz(splat_map)
        log(f"  splats on the trend: val horizon {h1:.1f} steps (trend alone {h0:.1f})")
    if h1 > h0:
        out, out.variant, out.val_horizon = splat_map, f"closed-loop k={k}, trend {q}, splats", h1
    else:
        out, out.variant, out.val_horizon = trend_map, f"closed-loop k={k}, trend {q} only", h0
    out.val_mse = float(np.mean((out.predict(state_windows(np.r_[S[-k:], Sv], k)[0]) - Sv) ** 2))
    out.trend_choice = dict(k=k, degree=q, ridge=lam)
    return out


def fit_state_map(S, Sv, ks=(1,), increment=True, denoise=False, delay_ks=(),
                  smooth_delay_ks=(), trend_ridges=None, log=_log, closed_loop=False, **kw):
    """Full-state series (T, d) -> state map with predict(H: (N, k, d) history) -> (N, d).
    increment=True fits x_{t+1} - x_t, so every shrinkage (trend ridge, local splat ridge)
    pulls toward persistence rather than toward zero. ks: window lengths for the splat
    field (chosen by one-step validation MSE); delay_ks: longer windows fitted with the
    global trend alone (on noisy data a window of past states averages the noise out, the
    reason next-generation reservoir computing uses delays).

    denoise=True: if leave-one-out smoothing detects observation noise (error above
    DENOISE_MIN_REL of the variance; float32 rounding alone is far below), three
    candidates are built -- the best map on the raw series (ks + delay_ks), the best on the
    series smoothed by denoise_series (ks + smooth_delay_ks), and the average of the two --
    and the one with the longest validation forecast horizon (val_forecast_horizon) wins.
    Smoothing removes input noise the local polynomials cannot average away but biases
    sharp turns; delay windows on raw data keep improving with more data; which wins
    depends on noise level and data size (Lorenz-63), hence the closed-loop choice.
    Noise-free series are left untouched. Sv continues S in time.
    kw: forwarded to fit_splat_field."""
    S, Sv = np.asarray(S, np.float64), np.asarray(Sv, np.float64)
    noisy = False
    if denoise:
        Ss, wp, loo = denoise_series(S, log)
        rel = loo[wp] / S.var(0).mean()
        noisy = rel >= DENOISE_MIN_REL
        if not noisy:
            log(f"  denoise: series is noise-free (LOO error {rel:.1e} of variance), skipped")
    if closed_loop and not noisy:  # clean series: windows, degree and ridge chosen in closed loop
        return fit_state_map_closed_loop(S, Sv, trend_ridges=trend_ridges or TREND_RIDGES, log=log, **kw)
    log("  state map on the raw series:")
    v, raw, k = _fit_family(S, Sv, ks, delay_ks if noisy else (), increment, trend_ridges, log, kw)
    if not noisy:
        raw.val_mse, raw.variant = v, f"raw k={k}"
        return raw
    w = wp[0]
    Svs = _smooth(Sv, _sg_weights(*wp))
    log(f"  state map on the smoothed series (half-width {w}, degree {wp[1]}):")
    vs, smo, ks_ = _fit_family(Ss[w:len(Ss) - w], Svs[w:len(Svs) - w], ks, smooth_delay_ks,
                               increment, trend_ridges, log, kw)
    cands = {f"raw k={k}": raw, f"smoothed w={w} p={wp[1]} k={ks_}": smo}
    cands[f"average({', '.join(cands)})"] = AverageStateMap([raw, smo])
    hz = {name: val_forecast_horizon(m, S, Sv, wp) for name, m in cands.items()}
    log(f"  validation forecast horizon (steps): {', '.join(f'{n} {h:.1f}' for n, h in hz.items())}")
    name = max(hz, key=hz.get)
    best = cands[name]
    best.val_mse, best.variant, best.val_horizon = None, name, hz[name]
    return best


# ---------- translation-invariant lattices ----------
def stencil(S, r):
    """(N, d) states on a periodic 1-D lattice -> (N*d, w) neighbourhoods
    (x_{i-r}, ..., x_{i+r}), one row per (time, site), ordered time-major. When 2r+1 > d the
    stencil would wrap onto itself; each site is kept once (w = d, offsets -r .. d-r-1) --
    a repeated site makes the regression exactly singular."""
    d = S.shape[1]
    offs = np.arange(-r, r + 1)[:d]
    nb = (np.arange(d)[:, None] + offs[None, :]) % d
    return S[:, nb].reshape(-1, len(offs))


class StencilModel:
    """One shared scalar map (anything with .predict, e.g. a SplatField) applied to every
    site's neighbourhood: the model for translation-invariant, locally coupled lattices.
    Attributes not defined here (solver, guard, mu, coef, ...) are read from the map."""

    def __init__(self, field, r):
        self.field, self.r = field, r

    def __getattr__(self, name):
        if name == "field":
            raise AttributeError(name)
        return getattr(self.field, name)

    def predict(self, S, **kw):
        S = np.atleast_2d(S)
        return np.asarray(self.field.predict(stencil(S, self.r), **kw)).reshape(S.shape)


def stencil_samples(X, Y, r, max_rows=None, seed=0):
    W, w = stencil(X, r), np.asarray(Y).ravel()
    if max_rows is not None and len(W) > max_rows:
        sel = np.sort(np.random.default_rng(seed).choice(len(W), max_rows, replace=False))
        W, w = W[sel], w[sel]
    return W, w


def fit_stencil_field(X, Y, Xv, Yv, radii=(1, 2, 3, 4), max_train=450_000, max_val=100_000,
                      log=_log, **kw):
    """GS-CN for translation-invariant, locally coupled lattice dynamics (Lorenz-96, coupled
    map lattices): instead of one map R^d -> R^d, fit one shared scalar map from each site's
    (2r+1)-neighbourhood to its next value -- d times more samples, in 2r+1 dimensions
    instead of d. Sharing one map across sites cuts estimation variance even when the
    neighbourhood spans the whole ring (2r+1 = d or d+1, one site repeated), which is where a
    full-state fit is variance-limited (Lorenz-96 d=10: training residual 21x below
    validation). The radius is chosen on validation. This uses structural knowledge
    (homogeneity, locality), so a fair baseline gets the same stencil.
    kw: forwarded to fit_splat_field."""
    best, scores = None, {}
    for r in radii:
        if 2 * r + 1 > X.shape[1] + 1:
            break
        W, w = stencil_samples(X, Y, r, max_train)
        Wv, wv = stencil_samples(Xv, Yv, r, max_val, seed=1)
        log(f"  stencil radius {r}: {len(W)} training neighbourhoods in {W.shape[1]} dims")
        field = fit_splat_field(W, w, Wv, wv, log=log, **kw)
        scores[r] = float(np.mean((field.predict(Wv) - wv) ** 2))
        log(f"  stencil radius {r}: val MSE {scores[r]:.3e}")
        if best is None or scores[r] < best[0]:
            best = (scores[r], r, field)
    model = StencilModel(best[2], best[1])
    model.stencil_selection = scores
    return model
