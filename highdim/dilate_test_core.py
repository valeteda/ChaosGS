import numpy as np
import ladder as L


def locquad_val(tr, va, lags, k=50):
    """Validation MSE of a local quadratic (k neighbours) on the given lags: resolves smaller gains than local-linear."""
    from scipy.spatial import cKDTree
    t, tv = np.arange(L.LMAX, len(tr) - 1), np.arange(L.LMAX, len(va) - 1)
    X, y, Xv, yv = L.lagged(tr, lags, t), tr[t + 1], L.lagged(va, lags, tv), va[tv + 1]
    _, nb = cKDTree(X).query(Xv, k)
    iu = np.triu_indices(X.shape[1])
    p = np.empty(len(Xv))
    for i, (q, ii) in enumerate(zip(Xv, nb)):
        U = X[ii] - q
        A = np.hstack([np.ones((k, 1)), U, (U[:, :, None] * U[:, None, :])[:, iu[0], iu[1]]])
        p[i] = np.linalg.lstsq(A, y[ii], rcond=None)[0][0]
    return float(np.mean((p - yv) ** 2))


