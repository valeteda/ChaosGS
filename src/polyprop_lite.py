"""Reimplementation of PolyProp's actual method (arXiv:2507.09652): a single GLOBAL
degree-p multivariate polynomial map F: R^d -> R^d, fit by ridge-regularised ordinary
least squares. This is deliberately float64 (numpy/BLAS), NOT the paper's 512-bit
MPLAPACK/MPFR arithmetic -- that precision is what lets them push VPT to 35-105
Lyapunov times on low-d systems, and this baseline will likely undershoot that on
Lorenz-63-scale systems. The point of this baseline is orthogonal to precision: their
own paper states the feature count D_feat = C(d+p, d) scales combinatorially with state
dimension d and becomes "computationally prohibitive for high-dimensional settings" --
a structural property of global polynomial regression, reproducible at any precision.
"""
import os as _os, sys as _sys
_sys.path += [_os.path.normpath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", _d)) for _d in ('src', 'experiments')]
from math import comb
import numpy as np
from sklearn.preprocessing import PolynomialFeatures


def feature_count(d, p):
    """Theoretical D_feat = C(d+p, d), computable even when actually fitting is
    intractable -- used for the scaling curve across (d, p) combinations we don't fit."""
    return comb(d + p, p)


class PolyPropLite:
    """Normal equations are accumulated over row chunks, so memory is O(chunk x features +
    features^2) instead of O(rows x features): the same regression, without materialising
    the full dense feature matrix (2.6 GB+ for degree 4 on 450k stencil samples)."""

    CHUNK_ELEMENTS = 2e7  # rows per chunk = CHUNK_ELEMENTS / features (~160 MB of features)
    # how fit_ridge_path (and gscn's closed-loop trend path) solve the least-squares problem: "svd", the
    # stable ridge path of linsolve.RidgePath; "normal", the normal equations of the paper's first runs,
    # whose solution at ridges below ~1e-12 is at the level of rounding (see linsolve)
    SOLVER = "svd"

    def __init__(self, degree=2, ridge=1e-8):
        self.degree = degree
        self.ridge = ridge
        self.poly = PolynomialFeatures(degree=degree, include_bias=True)
        self.mu = self.sd = None  # input standardisation, set by fit_ridge_path

    def _phi(self, X):
        return self.poly.transform(X if self.mu is None else (X - self.mu) / self.sd)

    @classmethod
    def fit_ridge_path(cls, X, Y, Xv, Yv, degree, ridges):
        """Standardised inputs, ridge relative to the mean Gram eigenvalue, picked on
        validation: one pass over the data gives the fit at every ridge (_ridge_path).
        Returns (val MSE, model)."""
        m = cls(degree=degree)
        m.mu, m.sd = X.mean(0), np.maximum(X.std(0), 1e-12)
        m.poly.fit(X[:1])
        nf = m.poly.n_output_features_
        Y2, Yv2 = Y.reshape(len(Y), -1), Yv.reshape(len(Yv), -1)
        Pv = m._phi(Xv)
        best = None
        for lam, coef in m._ridge_path(X, Y2, ridges):
            v = float(np.mean((Pv @ coef - Yv2) ** 2))
            if best is None or v < best[0]:
                best = (v, lam, coef)
        m.ridge = best[1]
        m.coef = best[2][:, 0] if Y.ndim == 1 else best[2]
        return best[0], m

    def _chunks(self, n, min_rows=1):
        step = max(min_rows, int(self.CHUNK_ELEMENTS // self.poly.n_output_features_))
        return range(0, n, step), step

    def _ridge_path(self, X, Y2, ridges):
        """[(ridge, coef)] on the standardised features of X (mu, sd and poly already set)."""
        nf = self.poly.n_output_features_
        if self.SOLVER == "normal":
            A, B = np.zeros((nf, nf)), np.zeros((nf, Y2.shape[1]))
            starts, step = self._chunks(len(X))
            for s in starts:
                Phi = self._phi(X[s:s + step])
                A += Phi.T @ Phi
                B += Phi.T @ Y2[s:s + step]
            out = []
            for lam in ridges:
                try:
                    out.append((lam, np.linalg.solve(A + lam * np.trace(A) / nf * np.eye(nf), B)))
                except np.linalg.LinAlgError:
                    continue
            return out
        from linsolve import RidgePath
        path = RidgePath("svd")
        starts, step = self._chunks(len(X), min_rows=nf)  # QR blocks at least as tall as the factor
        for s in starts:
            path.add(self._phi(X[s:s + step]), Y2[s:s + step])
        return path.solutions(ridges)

    def fit(self, X, Y):
        self.poly.fit(X[:1])
        Y2 = Y.reshape(len(Y), -1)
        nf = self.poly.n_output_features_
        A, B = np.zeros((nf, nf)), np.zeros((nf, Y2.shape[1]))
        starts, step = self._chunks(len(X))
        for s in starts:
            Phi = self.poly.transform(X[s:s + step])
            A += Phi.T @ Phi
            B += Phi.T @ Y2[s:s + step]
        A[np.diag_indices_from(A)] += self.ridge
        coef = np.linalg.solve(A, B)
        self.coef = coef[:, 0] if Y.ndim == 1 else coef
        return self

    def predict(self, X):
        starts, step = self._chunks(len(X))
        return np.concatenate([self._phi(X[s:s + step]) @ self.coef for s in starts])

    @property
    def n_features(self):
        return self.poly.n_output_features_

    @property
    def n_params(self):
        return self.coef.size
