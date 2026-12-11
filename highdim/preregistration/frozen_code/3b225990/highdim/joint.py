"""Joint least-squares solve for an additive model of SplatFields (highdim, exploratory).

Backfitting fits each component to a residual that still holds the other components' errors, so its accuracy stalls
at their level. Here the splats every component has placed are kept and ALL coefficients are solved at once:
min_c || sum_k D_k c_k - (y - sum_k trend_k) ||^2 + ridge, with D_k each field's blended design matrix (gscn.SplatField
._design). Component output clips and outlier guards (calibrated on the backfitted residual targets) are switched off,
since the joint solve moves constants between components.
"""
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import splu


def joint_solve(comps, W, w, ridge=1e-12):
    blocks, trend = [], np.zeros(len(w))
    for k, g in enumerate(comps):
        Xk = W[:, k:k + 1]
        idx, F, a = g._local(Xk)
        blocks.append(g._design(idx, F, a))
        if g.trend is not None:
            trend += np.asarray(g._trend(Xk, np.zeros((len(Xk), 1)))).reshape(-1)
    D = sparse.hstack(blocks).tocsc()
    G = (D.T @ D).tocsc()
    b = D.T @ (w - trend)
    lam = ridge * float(G.diagonal().mean())
    c = splu(G + lam * sparse.identity(G.shape[0], format="csc")).solve(b)
    s = 0
    for g, B in zip(comps, blocks):
        n = B.shape[1]
        g.coef = c[s:s + n].reshape(-1, 1)
        s += n
        g.guard = False
        for att in ("_out_lo", "_out_hi", "_full_lo", "_full_hi"):
            if hasattr(g, att):
                setattr(g, att, np.array([-np.inf]) if "lo" in att else np.array([np.inf]))
    return comps
