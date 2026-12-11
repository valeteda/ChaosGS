"""Crease occlusion for hinged splat fields (HD-CGS v2 candidate): a splat does not contribute to queries on the far
side of a crease it does not model.

The hinge step finds crease lines locally (per splat: n . u = c in the splat's coordinates u = (x - mu) / sigma). At a
query x, the candidate splats are its K2 nearest supported splats, in order of distance. A crease line of any of them
that passes near x (within one scale of its splat) and separates x from a candidate's centre occludes that candidate,
unless the candidate itself carries an active two-sided hinge (it models the crease). The first topk unoccluded
candidates are blended as usual (softmax of the Gaussian log-weights); a query whose candidates are all occluded keeps
the ordinary blend. Only the splats' own crease lines are used: no global form, and the coefficients are unchanged.
"""
import numpy as np

K2 = 16


class Occluded:
    def __init__(self, km, k2=K2, reach=1.0):
        self.km, self.k2, self.reach = km, k2, reach
        self.n_changed = 0
        # a field without hinges (the hinge step kept none, e.g. on a smooth map) has no creases: nothing to occlude
        self.passthrough = getattr(km, "kc", None) is None or not (km.kon > 0).any()
        if self.passthrough:
            return
        K, H = km.kc.shape
        on = km.kon > 0
        # global form of every active line: g . x = b
        self.g = km.kn / km.sig[:, None, None]
        self.b = km.kc + np.einsum("khm,km->kh", km.kn, km.mu) / km.sig[:, None]
        self.on = on
        lo, hi = getattr(km, "klo", None), getattr(km, "khi", None)
        self.two_sided = on & (lo < 0) & (hi > 0) if lo is not None else on
        self.m = getattr(km, "m", km.mu.shape[1])

    def neighbours(self, X):
        """The topk splats for each query, crease occlusion applied (see the module docstring)."""
        km = self.km
        X = np.atleast_2d(np.asarray(X, np.float64))
        from scipy.spatial import cKDTree
        if not hasattr(self, "_tree"):
            sup = getattr(km, "supported", None)
            self._pool = np.flatnonzero(sup) if sup is not None else np.arange(len(km.mu))
            self._tree = cKDTree(km.mu[self._pool])
        k2 = min(self.k2, len(self._pool))
        _, nb = self._tree.query(X, k2)
        nb = self._pool[nb.reshape(len(X), k2)]
        topk = min(km.topk, k2)
        idx = nb[:, :topk].copy()
        for i in range(len(X)):
            x, cands = X[i], nb[i]
            G, B = [], []
            for j in cands:
                for h in np.flatnonzero(self.on[j]):
                    gn = np.linalg.norm(self.g[j, h])
                    if gn > 0 and abs(self.g[j, h] @ x - self.b[j, h]) / gn < self.reach * km.sig[j]:
                        G.append(self.g[j, h]); B.append(self.b[j, h])
            if not G:
                continue
            G, B = np.array(G), np.array(B)
            sx = np.sign(G @ x - B)
            keep = [j for j in cands if self.two_sided[j].any() or not np.any((np.sign(G @ km.mu[j] - B) != sx) & (sx != 0))]
            if len(keep) >= topk:
                idx[i] = keep[:topk]
                self.n_changed += int(list(idx[i]) != list(cands[:topk]))
        return idx

    def predict(self, X):
        """The hinged field's own predict (clips, outlier guard, trend), with occluded neighbour sets."""
        km, self.n_changed = self.km, 0
        if self.passthrough:
            return np.asarray(km.predict(np.atleast_2d(X))).reshape(-1)
        orig = km._neighbours
        km._neighbours = self.neighbours
        try:
            return np.asarray(km.predict(np.atleast_2d(X))).reshape(-1)
        finally:
            km._neighbours = orig
