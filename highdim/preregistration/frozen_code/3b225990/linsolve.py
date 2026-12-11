"""Least squares with a trace-relative ridge, ridge * trace(F^T F) / n_features, at every ridge of a grid,
accumulated over row chunks of the features F and targets Y. Shared by ChaosSplat's polynomial trend
(polyprop_lite, gscn) and the baselines (hard_baselines, baselines_local).

  "svd"     a QR factor of the rows, updated chunk by chunk (TSQR), then one SVD of it: the accuracy
            depends on the condition number of F
  "normal"  the normal equations F^T F (the first runs): their condition number is the square of F's,
            so at ridges below ~1e-12 the solution is at the level of rounding -- on Lorenz-63 the same
            model and data gave forecasts between 12.0 and 14.2 Lyapunov times depending only on the
            number of BLAS threads (probes/probe_solver_rounding.py)
"""
import numpy as np


class RidgePath:
    """Least squares with a trace-relative ridge (ridge * trace(F^T F) / n_features) at every ridge of a
    grid, accumulated over row chunks of F and Y (see SOLVER)."""

    def __init__(self, solver="svd"):
        self.solver, self.R, self.QtY, self.rows = solver, None, None, 0

    def add(self, F, Y):
        F = np.asarray(F, np.float64)
        Y = np.asarray(Y, np.float64).reshape(len(F), -1)
        self.rows += len(F)
        if self.solver == "normal":
            A, B = F.T @ F, F.T @ Y
            self.R, self.QtY = (A, B) if self.R is None else (self.R + A, self.QtY + B)
            return self
        # TSQR on [F | Y]: the triangular factor of every row so far, with Q^T Y in its last columns,
        # without ever forming Q (memory ~ (rows in the block + features)^2, not a multiple of it)
        nf = F.shape[1]
        Z = np.hstack([F, Y])
        if self.R is not None:
            Z = np.vstack([np.hstack([self.R, self.QtY]), Z])
        from scipy.linalg import qr
        Raug = qr(Z, mode="r", overwrite_a=True, check_finite=False)[0]
        r = min(len(Raug), nf)
        self.R, self.QtY = Raug[:r, :nf], Raug[:r, nf:]
        return self

    def solutions(self, ridges):
        """[(ridge, W)]; at ridge 0 the minimum-norm least-squares solution (numpy's lstsq cut-off)."""
        if self.solver == "normal":
            return [(lam, ridge_solve_normal(self.R, self.QtY, lam)) for lam in ridges]
        nf = self.R.shape[1]
        U, s, Vt = np.linalg.svd(self.R, full_matrices=False)
        UtY, scale = U.T @ self.QtY, float(np.sum(s ** 2)) / nf
        out = []
        for lam in ridges:
            if lam == 0:
                keep = s > s[0] * max(self.rows, nf) * np.finfo(np.float64).eps
                d = np.where(keep, 1.0 / np.where(keep, s, 1.0), 0.0)
            else:
                d = s / (s ** 2 + lam * scale)
            out.append((lam, Vt.T @ (d[:, None] * UtY)))
        return out


def ridge_solve_normal(A, B, lam):
    """Trace-relative ridge solve; at lam = 0 a singular system falls back to least squares."""
    n = A.shape[0]
    M = A + lam * np.trace(A) / n * np.eye(n)
    try:
        W = np.linalg.solve(M, B)
    except np.linalg.LinAlgError:
        W = np.linalg.lstsq(M, B, rcond=None)[0]
    return W
