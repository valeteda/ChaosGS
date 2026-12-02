"""Classical local-approximation forecasters -- the lineage GS-CN belongs to, so the standard
baselines:

  LocalPolynomial -- Farmer & Sidorowich (1987), "Predicting chaotic time series": for each query,
                     a degree-1 or degree-2 least-squares fit on its k nearest training points
                     (in the same delay/state space), evaluated at the query.
  SMap            -- Sugihara (1994), "Nonlinear forecasting for the classification of natural
                     time series": locally weighted linear regression, weights
                     exp(-theta * dist / mean_dist); truncated to the k nearest neighbours so it
                     scales to 10^6 training points (theta=0 is a local linear fit).
  RBFNetwork      -- Casdagli (1989), "Nonlinear prediction of chaotic time series": Gaussian
                     radial basis functions at k-means centres plus an affine term, fit globally
                     by ridge regression (normal equations accumulated in chunks).

All take X (N, m) inputs and y (N,) or (N, d) targets, and pick their hyperparameter on
validation data with fit_validated(), exactly like GS-CN and the polynomial baseline.
"""
import os as _os, sys as _sys
_sys.path += [_os.path.normpath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", _d)) for _d in ('src',)]
import numpy as np
from scipy.spatial import cKDTree
from sklearn.cluster import MiniBatchKMeans

CHUNK_ELEMENTS = 2e7
# How the local and RBF least-squares problems are solved. "svd" (default): each neighbourhood is centred
# at the query and scaled by its radius, and one SVD of its (weighted) design matrix gives the fit at every
# ridge of LOCAL_RIDGES, chosen on validation like the other hyperparameters; the RBF readout uses the same
# stable ridge path as the global baselines (hard_baselines.RidgePath). "normal": the first runs -- unscaled
# local normal equations with a fixed ridge 1e-10, whose solution was limited by rounding in the many
# nearly degenerate directions of a delay embedding.
SOLVER = "svd"
LOCAL_RIDGES = (0.0, 1e-12, 1e-10, 1e-8, 1e-6, 1e-4, 1e-2)  # relative to the mean eigenvalue of A^T W A
RBF_RIDGES = (0.0, 1e-14, 1e-12, 1e-10, 1e-8, 1e-6, 1e-4, 1e-2, 1.0)


def _as2d(y):
    y = np.asarray(y, dtype=np.float64)
    return y[:, None] if y.ndim == 1 else y


def _local_features(U, degree):
    cols = [np.ones(U.shape[:-1] + (1,)), U]
    if degree == 2:
        iu, ju = np.triu_indices(U.shape[-1])
        cols.append(U[..., iu] * U[..., ju])
    return np.concatenate(cols, -1)


def _svd(A):
    """Thin SVDs of a stack of neighbourhood matrices. LAPACK's divide-and-conquer driver (gesdd, numpy's)
    on rare matrices fails to converge; the stack is then decomposed matrix by matrix, the failing ones by
    the QR-iteration driver (gesvd). Stacks on which gesdd converges are untouched."""
    try:
        return np.linalg.svd(A, full_matrices=False)
    except np.linalg.LinAlgError:
        import scipy.linalg
        n, k, p = A.shape
        q = min(k, p)
        Uu, sv, Vt = np.empty((n, k, q)), np.empty((n, q)), np.empty((n, q, p))
        for i in range(n):
            try:
                Uu[i], sv[i], Vt[i] = np.linalg.svd(A[i], full_matrices=False)
            except np.linalg.LinAlgError:
                Uu[i], sv[i], Vt[i] = scipy.linalg.svd(A[i], full_matrices=False, lapack_driver="gesvd")
        return Uu, sv, Vt


class _KNNRegressor:
    ridge = 1e-10  # the first runs' fixed ridge; with SOLVER "svd" chosen from self.ridges on validation
    ridges = None

    def fit(self, X, y):
        self.X, self.Y = np.asarray(X, dtype=np.float64), _as2d(y)
        self.scalar = np.asarray(y).ndim == 1
        self.tree = cKDTree(self.X)
        return self

    def _solve(self, Q, weights_fn, degree, ridges=None):
        """Local fits at the queries Q: (len(ridges), N, dout) predictions, one per ridge."""
        ridges = (self.ridge,) if ridges is None else tuple(ridges)
        Q = np.atleast_2d(np.asarray(Q, dtype=np.float64))
        m, dout = Q.shape[1], self.Y.shape[1]
        p = _local_features(np.zeros((1, m)), degree).shape[-1]
        out = np.empty((len(ridges), len(Q), dout))
        step = max(1, int(CHUNK_ELEMENTS // (self.k * p)))
        for s in range(0, len(Q), step):
            q = Q[s:s + step]
            dist, idx = self.tree.query(q, self.k)
            U = self.X[idx] - q[:, None, :]  # centred at the query: prediction = intercept
            w = weights_fn(dist)
            if SOLVER == "normal":
                A = _local_features(U, degree)
                Aw = A * w[:, :, None]  # batched BLAS products: einsum is ~100x slower at p ~ 150
                AtA = Aw.transpose(0, 2, 1) @ A
                AtY = Aw.transpose(0, 2, 1) @ self.Y[idx]
                for i, r in enumerate(ridges):
                    lam = r * np.trace(AtA, axis1=1, axis2=2)[:, None, None] / p
                    out[i, s:s + step] = np.linalg.solve(AtA + lam * np.eye(p), AtY)[:, 0, :]
                continue
            h = dist[:, -1]
            U = U / np.where(h > 0, h, 1.0)[:, None, None]  # unit radius: every monomial O(1)
            sw = np.sqrt(w)[:, :, None]
            Uu, sv, Vt = _svd(_local_features(U, degree) * sw)
            UtY = Uu.transpose(0, 2, 1) @ (self.Y[idx] * sw)
            v0, scale = Vt[:, :, 0], (sv ** 2).sum(1, keepdims=True) / p  # intercept row of V
            for i, r in enumerate(ridges):
                if r == 0:
                    keep = sv > sv[:, :1] * self.k * np.finfo(np.float64).eps
                    d = np.where(keep, 1.0 / np.where(keep, sv, 1.0), 0.0)
                else:
                    d = sv / (sv ** 2 + r * scale)
                out[i, s:s + step] = ((v0 * d)[:, :, None] * UtY).sum(1)
        return out[:, :, 0] if self.scalar else out

    def predict(self, Q):
        return self.predict_path(Q, (self.ridge,))[0]

    def select_ridge(self, Xv, yv):
        """Pick the local ridge on validation (all ridges from one solve per query); returns the val MSE."""
        if SOLVER == "normal" or not self.ridges:
            return float(np.mean((np.asarray(self.predict(Xv)) - np.asarray(yv)) ** 2))
        P = self.predict_path(Xv, self.ridges)
        v = [float(np.mean((P_ - np.asarray(yv)) ** 2)) for P_ in P]
        i = int(np.nanargmin(v))
        self.ridge = self.ridges[i]
        return v[i]


class LocalPolynomial(_KNNRegressor):
    """Farmer & Sidorowich local polynomial prediction (degree 1 or 2, k nearest neighbours)."""

    def __init__(self, k, degree=1, ridges=None):
        self.k, self.degree, self.ridges = k, degree, ridges

    def predict_path(self, Q, ridges):
        return self._solve(Q, lambda d: np.ones_like(d), self.degree, ridges)

    def __repr__(self):
        r = f", ridge={self.ridge:g}" if self.ridges else ""
        return f"LocalPolynomial(k={self.k}, degree={self.degree}{r})"


class SMap(_KNNRegressor):
    """Sugihara S-map: exponentially distance-weighted local linear regression."""

    def __init__(self, theta, k, ridges=None):
        self.theta, self.k, self.ridges = theta, k, ridges

    def predict_path(self, Q, ridges):
        def w(dist):
            return np.exp(-self.theta * dist / (dist.mean(1, keepdims=True) + 1e-300))
        return self._solve(Q, w, 1, ridges)

    def __repr__(self):
        r = f", ridge={self.ridge:g}" if self.ridges else ""
        return f"SMap(theta={self.theta}, k={self.k}{r})"


class RBFNetwork:
    """Casdagli RBF network: K Gaussian bumps at k-means centres + affine term, ridge LS."""

    def __init__(self, n_centers, width=1.0, ridge=1e-10, seed=0, ridges=None):
        self.K, self.width, self.ridge, self.seed, self.ridges = n_centers, width, ridge, seed, ridges

    def _features(self, X):
        d2 = ((X[:, None, :] - self.C[None]) ** 2).sum(-1)
        return np.concatenate([np.ones((len(X), 1)), X, np.exp(-d2 / (2 * self.sig ** 2))], 1)

    def _feature_rows(self, X):
        step = max(1, int(CHUNK_ELEMENTS // (1 + X.shape[1] + self.K)))
        for s in range(0, len(X), step):
            yield s, self._features(X[s:s + step])

    def fit(self, X, y):
        X, Y = np.asarray(X, dtype=np.float64), _as2d(y)
        self.scalar = np.asarray(y).ndim == 1
        km = MiniBatchKMeans(self.K, random_state=self.seed, n_init=3, batch_size=4096).fit(X[:200_000])
        self.C = km.cluster_centers_
        nn, _ = cKDTree(self.C).query(self.C, 2)
        self.sig = self.width * np.mean(nn[:, 1])
        nf = 1 + X.shape[1] + self.K
        if SOLVER == "normal":
            A, B = np.zeros((nf, nf)), np.zeros((nf, Y.shape[1]))
            step = max(1, int(CHUNK_ELEMENTS // (nf * max(1, self.K // 50))))
            for s in range(0, len(X), step):
                F = self._features(X[s:s + step])
                A += F.T @ F
                B += F.T @ Y[s:s + step]
            A[np.diag_indices_from(A)] += self.ridge * np.trace(A) / nf
            self.coef = np.linalg.solve(A, B)
            return self
        from hard_baselines import RidgePath
        path, step = RidgePath("svd"), max(20_000, 8 * nf)  # TSQR blocks much taller than the factor
        for s in range(0, len(X), step):
            Xs = X[s:s + step]
            path.add(np.concatenate([F for _, F in self._feature_rows(Xs)]), Y[s:s + step])
        self._coefs = dict(path.solutions(self.ridges or (self.ridge,)))
        self.coef = self._coefs.get(self.ridge, next(iter(self._coefs.values())))
        return self

    def predict_path(self, X, ridges):
        X = np.atleast_2d(np.asarray(X, dtype=np.float64))
        W = np.concatenate([self._coefs[r] for r in ridges], 1)  # (nf, len(ridges) * dout)
        out = np.concatenate([F @ W for _, F in self._feature_rows(X)])
        out = out.reshape(len(X), len(ridges), -1).transpose(1, 0, 2)
        return out[:, :, 0] if self.scalar else out

    def predict(self, X):
        X = np.atleast_2d(np.asarray(X, dtype=np.float64))
        out = np.concatenate([F @ self.coef for _, F in self._feature_rows(X)])
        return out[:, 0] if self.scalar else out

    def select_ridge(self, Xv, yv):
        if SOLVER == "normal" or not self.ridges:
            return float(np.mean((np.asarray(self.predict(Xv)) - np.asarray(yv)) ** 2))
        P = self.predict_path(Xv, self.ridges)
        v = [float(np.mean((P_ - np.asarray(yv)) ** 2)) for P_ in P]
        i = int(np.nanargmin(v))
        self.ridge, self.coef = self.ridges[i], self._coefs[self.ridges[i]]
        return v[i]

    def __repr__(self):
        r = f", ridge={self.ridge:g}" if self.ridges else ""
        return f"RBFNetwork(K={self.K}, width={self.width}{r})"


def fit_validated(candidates, X, y, Xv, yv, log=print, max_train=None, seed=0):
    """Fit every candidate model, keep the one with the lowest validation MSE.
    max_train: optionally subsample training rows (the kNN methods keep all rows they are
    given as their memory)."""
    if max_train is not None and len(X) > max_train:
        sel = np.sort(np.random.default_rng(seed).choice(len(X), max_train, replace=False))
        X, y = X[sel], y[sel]
    X, y = np.asarray(X, np.float64), np.asarray(y, np.float64)  # one copy shared by every candidate
    best = None
    for model in candidates:
        model.fit(X, y)
        v = model.select_ridge(Xv, yv)  # picks the model's ridge too, where it has a grid
        log(f"    {model!r}: val MSE {v:.3e}")
        if best is None or v < best[0]:
            if best is not None:
                _release(best[1])
            best = (v, model)
        else:
            _release(model)
    return best


def _release(model):
    """Drop a fitted candidate's data (a kNN model holds its training set and a tree over it): the
    candidate lists outlive the search, and on 10^6 points every kept tree costs ~0.2 GB."""
    for a in ("X", "Y", "tree", "_coefs", "coef", "C"):
        model.__dict__.pop(a, None)


def _key(c):
    return (type(c).__name__, getattr(c, "k", None), getattr(c, "degree", None), getattr(c, "theta", None),
            getattr(c, "K", None), getattr(c, "width", None))


RBF_MAX_CENTRES = 2000  # computational limit: 4,000 centres on 10^6 points would take hours per candidate


def edge_candidates(model, tried, m):
    """Candidates one step beyond a selection that lies on an edge of its search range: neighbourhoods
    halfway to the well-posedness limit (k = p + 1) below and twice as large above, S-map sharpness x2,
    RBF widths /2 and x2 (centres up to RBF_MAX_CENTRES). None when the selection is interior or at
    one of those limits. The local ridge path (0 to 1e-2) is chosen with every candidate."""
    p1, p2 = m + 1, 1 + m + m * (m + 1) // 2
    same = [c for c in tried if type(c) is type(model)]
    out = []
    if isinstance(model, LocalPolynomial):
        p = p1 if model.degree == 1 else p2
        ks = sorted(c.k for c in same if c.degree == model.degree)
        if model.k == ks[0] and model.k > p + 1:
            out.append(LocalPolynomial(max(p + 1, (model.k + p) // 2), model.degree, model.ridges))
        if model.k == ks[-1]:
            out.append(LocalPolynomial(2 * model.k, model.degree, model.ridges))
    elif isinstance(model, SMap):
        thetas, ks = sorted({c.theta for c in same}), sorted({c.k for c in same})
        if model.theta == thetas[-1]:
            out += [SMap(2 * model.theta, k, model.ridges) for k in ks]
        if model.theta == thetas[0] and model.theta > 0:
            out += [SMap(model.theta / 2, k, model.ridges) for k in ks]
        if model.k == ks[-1]:
            out += [SMap(t, 2 * model.k, model.ridges) for t in thetas]
        if model.k == ks[0] and model.k > p1 + 1:
            out += [SMap(t, max(p1 + 1, model.k // 2), model.ridges) for t in thetas]
    elif isinstance(model, RBFNetwork):
        widths, Ks = sorted({c.width for c in same}), sorted({c.K for c in same})
        if model.width == widths[-1]:
            out += [RBFNetwork(K, 2 * model.width, ridges=model.ridges) for K in Ks]
        if model.width == widths[0]:
            out += [RBFNetwork(K, model.width / 2, ridges=model.ridges) for K in Ks]
        if model.K == Ks[-1] and 2 * model.K <= RBF_MAX_CENTRES:
            out += [RBFNetwork(2 * model.K, w, ridges=model.ridges) for w in widths]
    seen = {_key(c) for c in tried}
    return [c for c in out if _key(c) not in seen]


def _family(c):
    """Candidates whose search ranges are extended together: one family per local-polynomial degree."""
    return (type(c).__name__, getattr(c, "degree", None))


def fit_validated_adaptive(candidates, m, X, y, Xv, yv, log=print, max_rounds=8):
    """fit_validated, extending the search past every edge on which the best candidate of a family lies
    (edge_candidates; families: each local-polynomial degree, the S-map, the RBF network) until each is
    interior, at a limit, or the step past the edge is worse. Returns (val MSE, model, candidates tried)."""
    X, y = np.asarray(X, np.float64), np.asarray(y, np.float64)
    scores, best = {}, None

    def run(cands):
        nonlocal best
        for c in cands:
            c.fit(X, y)
            v = c.select_ridge(Xv, yv)
            log(f"    {c!r}: val MSE {v:.3e}")
            scores[_key(c)] = v
            if best is None or v < best[0]:
                if best is not None:
                    _release(best[1])
                best = (v, c)
            else:
                _release(c)

    tried = list(candidates)
    run(tried)
    for _ in range(max_rounds):
        new = []
        for fam in {_family(c) for c in tried}:
            group = [c for c in tried if _family(c) == fam]
            lead = min(group, key=lambda c: scores[_key(c)])
            # a neighbourhood larger than the training set is a limit too (the k-d tree would pad it with an
            # out-of-range index): such candidates are not tried. No run that completed before is affected.
            new += [c for c in edge_candidates(lead, group, m) if _key(c) not in scores and getattr(c, "k", 0) <= len(X)]
        if not new:
            break
        tried += new
        run(new)
    return best[0], best[1], len(tried)


def classical_candidates_v1(m):
    """The first grids: several selections sat on an edge."""
    p1, p2 = m + 1, 1 + m + m * (m + 1) // 2
    return {
        "Farmer-Sidorowich local polynomial": [LocalPolynomial(k, 1) for k in (2 * p1, 4 * p1, 8 * p1)]
                                              + [LocalPolynomial(k, 2) for k in (2 * p2, 4 * p2)],
        "S-map (Sugihara)": [SMap(theta, 8 * p1) for theta in (0.0, 1.0, 2.0, 4.0, 8.0)],
        "RBF network (Casdagli)": [RBFNetwork(K, w) for K in (300, 1000) for w in (0.5, 1.0, 2.0)],
    }


CLASSICAL_GRID = "v3.1"  # the grid recorded with each result: widened ranges, SOLVER "svd", and every family's
# edges extended around the selected candidate (fit_validated_adaptive)


def classical_candidates(m):
    """Hyperparameter grids for the three classical methods at input dimension m, wide enough that the
    selections of the paper's benchmarks fall inside them: neighbourhoods from just above the number of
    local coefficients p to 8p (degree 2) or 16 p (degree 1); S-map sharpness theta up to 32 and three
    neighbourhood sizes; RBF networks of 1,000 and 2,000 centres with widths up to 8 nearest-centre
    distances (the first grid's selections were all its largest network and width)."""
    p1, p2 = m + 1, 1 + m + m * (m + 1) // 2
    k1 = sorted({max(p1 + 2, int(1.5 * p1)), 2 * p1, 4 * p1, 8 * p1, 16 * p1})
    k2 = sorted({max(p2 + 2, int(1.25 * p2)), max(p2 + 3, int(1.5 * p2)), 2 * p2, 4 * p2, 8 * p2})
    lr = LOCAL_RIDGES if SOLVER == "svd" else None
    rr = RBF_RIDGES if SOLVER == "svd" else None
    return {
        "Farmer-Sidorowich local polynomial": [LocalPolynomial(k, 1, lr) for k in k1] + [LocalPolynomial(k, 2, lr) for k in k2],
        "S-map (Sugihara)": [SMap(theta, k * p1, lr) for theta in (0.0, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0) for k in (4, 8, 16)],
        # every first-grid selection was the largest network and width (K = 1000, width 2): extended upwards
        "RBF network (Casdagli)": [RBFNetwork(K, w, ridges=rr) for K in (1000, 2000) for w in (1.0, 2.0, 4.0, 8.0)],
    }
