"""Network referee of ChaosSplat v4 (audit; the owner's view of the series as a network, with its edge weights used
and every setting taken from the data).

The training windows form a k-nearest-neighbour graph. Its two-scale residual locates kinks (v4_candidates.network_kinks,
a heat-kernel band-pass of the target on the graph); each kink's offset is refined by continuity (where the two one-sided
local models meet), with its uncertainty (SE of the gap between the sides / slope jump). The graph is cut at the kinks:
a query whose graph neighbourhood, together with the query, lies on both sides of a kink hyperplane sees only training
windows on its own side, fitted by a local quadratic with heat-kernel edge weights exp(-(d/h)^2): the query's own side
where it is farther from the kink than z times the offset's uncertainty, and within that band the two one-sided
predictions combined by the kink's shape (min for a peak, max for a valley; the shape from the refined side fits).
Elsewhere the same weighted local
quadratic on the query's graph neighbourhood. Every answer carries its own prediction interval, se_q =
sigma_loc sqrt(1 + leverage_q), which grows where the query is far from its neighbours.

Settings from the data: z = sqrt(2 ln n) (the largest residual expected among n training windows); guard band = z x the
refined offset's uncertainty; neighbourhood sizes by leave-one-out error on training windows; the kink region by the
straddle test. Training data only. Used by v4_model.V4Model.predict where ChaosSplat's members split. Development
evidence: PILOTS.md section 34 (fixed-threshold version) and section 35 (this version).
"""
import numpy as np
from scipy.spatial import cKDTree

K_GRID = (20, 30, 40, 60)
N_LOO = 300


def _design(D):
    m = D.shape[1]
    cols = [np.ones(len(D))] + [D[:, i] for i in range(m)] + [D[:, i] * D[:, j] for i in range(m) for j in range(i, m)]
    return np.column_stack(cols)


def local_fit(Xn, yn, q, exclude=False):
    """Heat-kernel-weighted local quadratic at q -> (prediction, gradient (m,), se of a new value at q).

    The variance is the exact sandwich of the weighted least-squares estimate, computed from the SVD of the weighted
    design itself (beta = M yw with M = pinv(A_w), Var(beta) = sigma^2 M diag(w) M^T), not from (A_w^T A_w)^-1, whose
    squared condition number would hide the directions the neighbourhood barely determines (a thin patch of the
    attractor, a query off it): there the leverage, and so the prediction interval, is large, as it should be."""
    d = np.linalg.norm(Xn - q, axis=1)
    if exclude:
        keep = d > 0
        Xn, yn, d = Xn[keep], yn[keep], d[keep]
    h = max(np.max(d), 1e-300)
    w = np.exp(-(d / h) ** 2)
    A = _design(Xn - q); p = A.shape[1]; m = Xn.shape[1]
    sw = np.sqrt(w)
    Aw = A * sw[:, None]
    U, S, Vt = np.linalg.svd(Aw, full_matrices=False)
    keep = S > S[0] * len(Aw) * np.finfo(float).eps
    Minv = (Vt[keep].T / S[keep]) @ U[:, keep].T                    # pinv(A_w), from the SVD of A_w itself
    beta = Minv @ (yn * sw)
    r = yn - A @ beta
    dof = max(w.sum() - p * (w ** 2).sum() / w.sum(), 1.0)
    s2 = float((w * r ** 2).sum() / dof)
    row = Minv[0]                                                   # beta_0 = row . (sw * y)
    lev = float(np.sum(row ** 2 * w))                               # Var(beta_0) / sigma^2 = sum_i row_i^2 w_i
    if not keep.all():
        lev = np.inf                                                # an undetermined direction: no answer at q
    return float(beta[0]), beta[1:1 + m], float(np.sqrt(s2 * (1.0 + lev)))


class NetworkReferee:
    def __init__(self, tr, m, kinks):
        tr = np.asarray(tr, float)
        t = np.arange(m - 1, len(tr) - 1)
        self.X = np.stack([tr[t - j] for j in range(m)], 1); self.y = tr[t + 1]
        self.m, self.n = m, len(self.X)
        self.z = float(np.sqrt(2 * np.log(self.n)))
        self.tree = cKDTree(self.X)
        self.k_smooth = self._choose_k_smooth()
        self.kinks, self.sides = [], []
        for q in kinks:
            q = dict(q)
            q["k_locator"] = q["k"]
            S0 = self._split(q, 6.0 * q["h"])              # first pass: the locator's resolution (h, from the data)
            k1, dk = self._refine(q, S0)
            q["k"], q["dk"] = k1, dk
            g = max(self.z * dk, 0.0)                      # guard: z x the refined offset's uncertainty
            S = self._split(q, g)
            if min(len(S["L"]), len(S["R"])) < max(K_GRID):
                S = self._split(q, 6.0 * q["h"])
            if "concave_fit" in q:                         # the kink's shape from the refined side fits
                S["concave"] = q["concave_fit"]
            q["guard"] = g
            S["k"] = self._choose_k_side(q, S)
            self.kinks.append(q); self.sides.append(S)
        idx = np.linspace(0, self.n - 1, 200).astype(int)
        self.se_floor = float(np.min([self.predict_one(self.X[j])[1] for j in idx]))

    # --- geometry -------------------------------------------------------------------------------------------------
    def _s(self, q, X):
        return (X - q["c0"]) @ q["n"] - q["k"]

    def _split(self, q, guard):
        s = self._s(q, self.X)
        L, R = np.where(s < -guard)[0], np.where(s > guard)[0]
        return dict(L=L, R=R, tL=cKDTree(self.X[L]) if len(L) else None, tR=cKDTree(self.X[R]) if len(R) else None,
                    concave=q["beta"][-1] < 0, k=30)

    def _sides_at(self, S, x, k, loo=False):
        out = []
        for idx, tree in ((S["L"], S["tL"]), (S["R"], S["tR"])):
            if tree is None or len(idx) < 8:
                out.append(None); continue
            _, nb = tree.query(x, min(k + (1 if loo else 0), len(idx)))
            out.append(local_fit(self.X[idx[nb]], self.y[idx[nb]], x, exclude=loo))
        return out

    def _refine(self, q, S):
        """Offset where the one-sided models meet; its uncertainty = SE of the gap / slope jump along the normal."""
        h = q["h"]
        def gap(sv):
            x = q["c0"] + (q["k"] + sv) * q["n"]
            L, R = self._sides_at(S, x, 30)
            return (L[0] - R[0], L, R) if L and R else (np.nan, L, R)
        grid = np.linspace(-6 * h, 6 * h, 25)
        g = np.array([gap(v)[0] for v in grid])
        ok = np.isfinite(g)
        sgn = np.where(ok[:-1] & ok[1:] & (np.sign(g[:-1]) != np.sign(g[1:])))[0]
        if not len(sgn):
            return q["k"], 6 * h
        i = sgn[np.argmin(np.abs(grid[sgn]))]
        a, b, ga = grid[i], grid[i + 1], g[i]
        for _ in range(40):
            c = 0.5 * (a + b); gc = gap(c)[0]
            if np.sign(gc) == np.sign(ga):
                a, ga = c, gc
            else:
                b = c
        c = 0.5 * (a + b); _, L, R = gap(c)
        dslope = float((L[1] - R[1]) @ q["n"])         # slope along the normal falls across a peak: concave
        q["concave_fit"] = dslope > 0
        jump = abs(dslope)
        se_gap = float(np.hypot(L[2], R[2]))
        return q["k"] + c, (se_gap / jump if jump > 0 else 6 * h)

    # --- neighbourhood sizes by leave-one-out on training windows -------------------------------------------------
    def _loo_idx(self, mask):
        idx = np.where(mask)[0]
        return idx[np.linspace(0, len(idx) - 1, min(N_LOO, len(idx))).astype(int)] if len(idx) else idx

    def _choose_k_smooth(self):
        idx = self._loo_idx(np.ones(self.n, bool))
        best = None
        for k in K_GRID:
            e = []
            for j in idx:
                _, nb = self.tree.query(self.X[j], k + 1)
                e.append(local_fit(self.X[nb], self.y[nb], self.X[j], exclude=True)[0] - self.y[j])
            v = float(np.sqrt(np.mean(np.square(e))))
            if best is None or v < best[0]:
                best = (v, k)
        return best[1]

    def _choose_k_side(self, q, S):
        s = np.abs(self._s(q, self.X))
        idx = self._loo_idx((s <= 6 * q["h"]) & (s > q["guard"]))
        best = None
        for k in K_GRID:
            e = []
            for j in idx:
                L, R = self._sides_at(S, self.X[j], k, loo=True)
                vals = [v[0] for v in (L, R) if v]
                if vals:
                    e.append((min(vals) if S["concave"] else max(vals)) - self.y[j])
            if not e:
                continue
            v = float(np.sqrt(np.mean(np.square(e))))
            if best is None or v < best[0]:
                best = (v, k)
        return best[1] if best else 30

    # --- prediction ------------------------------------------------------------------------------------------------
    def predict_one(self, x):
        """(prediction, se) at one query: two-sided model if the query's graph neighbourhood straddles a kink
        hyperplane (the nearest such hyperplane), else the smooth local model."""
        _, nb = self.tree.query(x, self.k_smooth)
        best, which = np.inf, -1
        for i, q in enumerate(self.kinks):
            sv = np.append(self._s(q, self.X[nb]), self._s(q, x[None]))   # the query together with its neighbourhood
            if sv.min() < 0 < sv.max():                                    # lies on both sides of the kink hyperplane
                sq = abs(float(sv[-1]))
                if sq < best:
                    best, which = sq, i
        if which < 0:
            p, _, se = local_fit(self.X[nb], self.y[nb], x)
            return p, se
        S = self.sides[which]
        q = self.kinks[which]
        L, R = self._sides_at(S, x, S["k"])
        sq = float(self._s(q, x[None])[0])
        if abs(sq) > self.z * q["dk"] and (L if sq < 0 else R):   # the side is certain: the query's own side
            v = L if sq < 0 else R
            return v[0], v[2]
        c = [v for v in (L, R) if v]                               # within the offset's uncertainty: continuity
        if not c:
            p, _, se = local_fit(self.X[nb], self.y[nb], x)
            return p, se
        v = (min(c, key=lambda t: t[0]) if S["concave"] else max(c, key=lambda t: t[0]))
        return v[0], v[2]

    def predict_at(self, Q, which):
        Q = np.atleast_2d(np.asarray(Q, float))[:, :self.m]
        r = np.full(len(Q), np.nan); se = np.full(len(Q), np.nan)
        for j in np.where(which)[0]:
            r[j], se[j] = self.predict_one(Q[j])
        return r, se
