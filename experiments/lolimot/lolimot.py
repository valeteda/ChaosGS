"""LOLIMOT (Nelles & Isermann 1996): the local linear model tree, as a baseline for ChaosSplat.

The input space is split into axis-orthogonal hyperrectangles. Each rectangle i carries a Gaussian validity function
centred on it, with widths k_sigma times its side lengths (k_sigma = 1/3, Nelles' default), normalised over all
rectangles into a partition of unity Phi_i(x). Each also carries a local model fitted by weighted least squares with
weights Phi_i (Nelles' local estimation). Training is greedy: the local model with the largest weighted loss is
split in half along each input in turn, the best of those splits by global training loss is kept, and the tree
grows until M_MAX models; as in Nelles' local estimation only the two new models are fitted at a split
(by weighted least squares on the points where their validity is not negligible). At the end every local model of the
chosen tree is refitted under its normalised validity function, kept only if that lowers the validation error.
The model size is chosen on validation (the best along the path; growth stops after PATIENCE splits without a
validation improvement).

degree=1 is LOLIMOT; degree=2 gives each rectangle a full quadratic ("LOLIMOT-Q"), the closest local model network to
a splat field without hinges, densification and pruning.
"""
import numpy as np

K_SIGMA = 1.0 / 3.0
RIDGE = 1e-10
M_MAX = 400
PATIENCE = 20


def _feats(X, degree):
    N, D = X.shape
    cols = [np.ones(N)] + [X[:, j] for j in range(D)]
    if degree == 2:
        cols += [X[:, i] * X[:, j] for i in range(D) for j in range(i, D)]
    return np.stack(cols, 1)


class Lolimot:
    def __init__(self, degree=1, m_max=M_MAX, patience=PATIENCE, k_sigma=K_SIGMA):
        self.degree, self.m_max, self.patience, self.k_sigma = degree, m_max, patience, k_sigma

    # -- validity functions -------------------------------------------------------------------------------------
    def _logmu(self, Z, lo, hi):
        c, s = (lo + hi) / 2, np.maximum(self.k_sigma * (hi - lo), 1e-12)
        return -0.5 * (((Z - c) / s) ** 2).sum(1)

    @staticmethod
    def _normalise(LM):
        W = np.exp(LM - LM.max(1, keepdims=True))
        return W / W.sum(1, keepdims=True)

    def _fit_local(self, P, y, w):
        """Weighted least squares on the points where the validity function is not negligible (a split's new models
        have local support, so later splits cost little)."""
        m = w > 1e-12 * w.max()
        sw = np.sqrt(w[m])
        A = P[m] * sw[:, None]
        G = A.T @ A
        G[np.diag_indices_from(G)] += RIDGE * max(1.0, np.trace(G) / len(G))
        return np.linalg.solve(G, A.T @ (y[m] * sw))

    # -- fit --------------------------------------------------------------------------------------------------------
    def fit(self, X, y, Xv, yv):
        self.shift, self.scale = X.min(0), np.maximum(X.max(0) - X.min(0), 1e-12)
        Z, Zv = (X - self.shift) / self.scale, (Xv - self.shift) / self.scale
        P, Pv = _feats(Z, self.degree), _feats(Zv, self.degree)
        n_par, D = P.shape[1], Z.shape[1]
        rects = [(np.zeros(D), np.ones(D))]
        LM, LMv = self._logmu(Z, *rects[0])[:, None], self._logmu(Zv, *rects[0])[:, None]
        coefs = [self._fit_local(P, y, np.ones(len(y)))]
        Yh, Yv = (P @ coefs[0])[:, None], (Pv @ coefs[0])[:, None]  # each local model's prediction, one column each
        Phi = self._normalise(LM)
        val = lambda LMv_, Yv_: float(np.mean(((self._normalise(LMv_) * Yv_).sum(1) - yv) ** 2))
        best = (val(LMv, Yv), list(rects), list(coefs))
        self.path, since = [(1, best[0])], 0
        while len(rects) < self.m_max and since < self.patience:
            e2 = ((Phi * Yh).sum(1) - y) ** 2
            order = np.argsort(-(Phi * e2[:, None]).sum(0))
            done = False
            for i in order[:3]:  # the worst model; the next ones only if no split of it is admissible
                lo, hi = rects[i]
                LMr, Yr = np.delete(LM, i, 1), np.delete(Yh, i, 1)
                trial = None
                for j in range(D):
                    mid = (lo[j] + hi[j]) / 2
                    hi1, lo2 = hi.copy(), lo.copy()
                    hi1[j], lo2[j] = mid, mid
                    LM2 = np.concatenate([LMr, self._logmu(Z, lo, hi1)[:, None], self._logmu(Z, lo2, hi)[:, None]], 1)
                    Phi2 = self._normalise(LM2)
                    w1, w2 = Phi2[:, -2], Phi2[:, -1]
                    if min(w1.sum(), w2.sum()) < 2 * n_par:  # too few effective points for a local fit
                        continue
                    c1, c2 = self._fit_local(P, y, w1), self._fit_local(P, y, w2)
                    Y2 = np.concatenate([Yr, (P @ c1)[:, None], (P @ c2)[:, None]], 1)
                    tl = float(np.mean(((Phi2 * Y2).sum(1) - y) ** 2))
                    if trial is None or tl < trial[0]:
                        trial = (tl, LM2, Phi2, Y2, c1, c2, (lo, hi1), (lo2, hi))
                if trial is None:
                    continue
                _, LM, Phi, Yh, c1, c2, r1, r2 = trial
                rects = [r for k, r in enumerate(rects) if k != i] + [r1, r2]
                coefs = [c for k, c in enumerate(coefs) if k != i] + [c1, c2]
                LMv = np.concatenate([np.delete(LMv, i, 1), self._logmu(Zv, *r1)[:, None], self._logmu(Zv, *r2)[:, None]], 1)
                Yv = np.concatenate([np.delete(Yv, i, 1), (Pv @ c1)[:, None], (Pv @ c2)[:, None]], 1)
                done = True
                break
            if not done:
                break
            v = val(LMv, Yv)  # Nelles' local estimation: the other models keep their coefficients
            self.path.append((len(rects), v))
            if v < best[0]:
                best, since = (v, list(rects), list(coefs)), 0
            else:
                since += 1
        self.val_mse, self.rects, self.coefs = best
        self.capped = len(rects) >= self.m_max  # growth stopped by the cap, not by validation
        self.lo = np.stack([r[0] for r in self.rects])
        self.hi = np.stack([r[1] for r in self.rects])
        self.C = np.stack(self.coefs, 1)  # (n_par, M)
        # a final refit of every local model under its normalised validity function, kept only if validation agrees
        Phi_b = self._normalise(np.stack([self._logmu(Z, *r) for r in self.rects], 1))
        C2 = np.stack([self._fit_local(P, y, Phi_b[:, k]) for k in range(len(self.rects))], 1)
        Phv = self._normalise(np.stack([self._logmu(Zv, *r) for r in self.rects], 1))
        v2 = float(np.mean(((Phv * (Pv @ C2)).sum(1) - yv) ** 2))
        self.refit = v2 < self.val_mse
        if self.refit:
            self.C, self.val_mse = C2, v2
        return self

    @property
    def n_models(self):
        return len(self.rects)

    def predict(self, X):
        X = np.asarray(X, dtype=np.float64)
        Z = (X - self.shift) / self.scale
        c, s = (self.lo + self.hi) / 2, np.maximum(self.k_sigma * (self.hi - self.lo), 1e-12)
        out = np.empty(len(Z))
        for a in range(0, len(Z), 20000):
            Zc = Z[a:a + 20000]
            LM = -0.5 * ((((Zc[:, None, :] - c[None]) / s[None]) ** 2).sum(2))
            Phi = self._normalise(LM)
            out[a:a + 20000] = np.einsum("nm,nm->n", Phi, _feats(Zc, self.degree) @ self.C)
        return out
