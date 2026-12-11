"""Anisotropic (3DGS-style) splats for high-dimensional attractors (exploratory).

gscn.SplatField uses round Gaussians: weight exp(-|x - mu|^2 / 2 sig^2). Here each splat gets a covariance from its
own data: principal axes V and spreads s_1..s_m (local PCA, weighted by its blending weights), and the Gaussian is
stretched along the attractor and squeezed across it: weight exp(-|V^T (x - mu) / (sig * r)|^2 / 2) with axis ratios
r_j = clip((s_j / geomean(s)) ** POWER, RMIN, RMAX) normalised to geometric mean 1 (the splat's volume, set by
densification, is kept). The local polynomial uses the same rotated, rescaled coordinates. Splat centres come from the
usual fit; only the shape changes and the coefficients are refitted.
"""
import numpy as np
from gscn import SplatField

POWER, RMIN, RMAX = 1.0, 0.05, 20.0


class AnisoSplatField(SplatField):
    def _local(self, X):
        idx = self._neighbours(X)
        D = X[:, None, :] - self.mu[idx]                       # (N, k, m)
        U = np.einsum("nkm,nkmj->nkj", D, self.V[idx]) / (self.sig[idx][..., None] * self.R[idx])
        logw = -0.5 * (U ** 2).sum(-1)
        a = np.exp(logw - logw.max(1, keepdims=True))
        a /= a.sum(1, keepdims=True)
        return idx, self._feats(U), a


def make_aniso(field, X, power=POWER, rmin=RMIN, rmax=RMAX):
    """An AnisoSplatField with field's splats, shaped by local PCA of X; coefficients still to be refitted."""
    import copy
    g = copy.deepcopy(field)
    g.__class__ = AnisoSplatField
    K, m = len(g.mu), g.m
    g.V, g.R = np.repeat(np.eye(m)[None], K, 0), np.ones((K, m))
    idx, _, a = SplatField._local(field, X)
    W = np.bincount(idx.ravel(), a.ravel(), K)
    U = (X[:, None, :] - field.mu[idx]) / field.sig[idx][..., None]
    C = np.zeros((K, m, m))
    np.add.at(C, idx.ravel(), (a[..., None, None] * U[..., :, None] * U[..., None, :]).reshape(-1, m, m))
    C /= np.maximum(W, 1e-300)[:, None, None]
    lam, V = np.linalg.eigh(C)
    s = np.sqrt(np.maximum(lam, 1e-30))
    r = (s / np.exp(np.log(s).mean(1, keepdims=True))) ** power
    r = np.clip(r, rmin, rmax)
    r /= np.exp(np.log(r).mean(1, keepdims=True))
    ok = W > 3 * m  # too few points for a covariance: keep the splat round
    g.V[ok], g.R[ok] = V[ok], r[ok]
    g.axes = g.inactive = None
    return g


def make_opg(field, X, y, power=1.0, rmin=RMIN, rmax=RMAX, kn=None, seed=0):
    """Function-aware anisotropy (outer product of gradients, an 'active subspace' per splat): local gradients of the
    target from linear fits to the kn nearest training points at a sample of inputs; each splat's gradient covariance
    M_j (weighted by its blending weights) has eigenvectors V and energies lam. The splat is narrow where the map
    changes fast and wide where it barely changes: r = (lam / geomean(lam)) ** (-power / 2), clipped, geometric mean 1.
    Lag selection is the axis-aligned special case."""
    import copy
    from scipy.spatial import cKDTree
    g = copy.deepcopy(field)
    g.__class__ = AnisoSplatField
    K, m = len(g.mu), g.m
    kn = kn or max(4 * m, 12)
    g.V, g.R = np.repeat(np.eye(m)[None], K, 0), np.ones((K, m))
    rng = np.random.default_rng(seed)
    pick = rng.choice(len(X), min(20_000, len(X)), replace=False)
    _, nb = cKDTree(X).query(X[pick], kn)
    Gr = np.empty((len(pick), m))
    for i, idx in enumerate(nb):
        A = np.hstack([np.ones((kn, 1)), X[idx] - X[pick[i]]])
        Gr[i] = np.linalg.lstsq(A, y[idx], rcond=None)[0][1:]
    Gr *= field.sig[SplatField._local(field, X[pick])[0][:, 0]][:, None]  # in units of the splat scale
    idx, _, a = SplatField._local(field, X[pick])
    M = np.zeros((K, m, m))
    np.add.at(M, idx.ravel(), (a[..., None, None] * (Gr[:, None, :, None] * Gr[:, None, None, :])).reshape(-1, m, m))
    W = np.bincount(idx.ravel(), a.ravel(), K)
    lam, V = np.linalg.eigh(M / np.maximum(W, 1e-300)[:, None, None])
    lam = np.maximum(lam, 1e-30 * np.maximum(lam[:, -1:], 1e-300))
    r = (lam / np.exp(np.log(lam).mean(1, keepdims=True))) ** (-power / 2)
    r = np.clip(r, rmin, rmax)
    r /= np.exp(np.log(r).mean(1, keepdims=True))
    ok = W > 3 * m
    g.V[ok], g.R[ok] = V[ok], r[ok]
    g.axes = g.inactive = None
    return g
