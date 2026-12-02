"""Global kink lines from the gradient field (training data only), for hinges shared by every splat a line crosses.

On S sampled training inputs (2-D: the selected lags), the local gradient is the slope of a linear fit to the K
nearest neighbours; a point's jump is the largest gradient difference to its 8 nearest sampled points. The top 1% of
jumps are kink candidates; RANSAC finds the line holding most of them (tolerance TOL x the input range), refined by
total least squares on its inliers. Lines are returned as rows (n_1, n_2, c) with n . x = c, |n| = 1, while the
remaining candidates still hold a line with at least MIN_INLIERS points.
"""
import numpy as np
from scipy.spatial import cKDTree

S, K, TOL, MIN_INLIERS, MAX_LINES = 20_000, 24, 2e-3, 30, 3


def kink_lines(X, y, seed=0):
    rng = np.random.default_rng(seed)
    pick = rng.choice(len(X), min(S, len(X)), replace=False)
    _, nb = cKDTree(X).query(X[pick], K)
    G = np.empty((len(pick), X.shape[1]))
    for i, idx in enumerate(nb):
        A = np.hstack([np.ones((K, 1)), X[idx] - X[pick[i]]])
        G[i] = np.linalg.lstsq(A, y[idx], rcond=None)[0][1:]
    _, nb2 = cKDTree(X[pick]).query(X[pick], 8)
    jump = np.max(np.linalg.norm(G[nb2] - G[:, None, :], axis=2), 1)
    P = X[pick][jump > np.quantile(jump, 0.99)]
    tol = TOL * float(np.ptp(X, 0).max())
    lines = []
    while len(P) >= MIN_INLIERS and len(lines) < MAX_LINES:
        best = None
        for _ in range(2000):
            i, j = rng.choice(len(P), 2, replace=False)
            dv = P[j] - P[i]
            if not np.linalg.norm(dv):
                continue
            nr = np.array([-dv[1], dv[0]]) / np.linalg.norm(dv)
            inl = np.abs((P - P[i]) @ nr) < tol
            if best is None or inl.sum() > best.sum():
                best = inl
        if best is None or best.sum() < MIN_INLIERS:
            break
        Q = P[best]
        cq = Q.mean(0)
        v = np.linalg.svd(Q - cq, full_matrices=False)[2][0]
        nr = np.array([-v[1], v[0]])
        lines.append([nr[0], nr[1], float(nr @ cq)])
        P = P[~best]
    return np.array(lines).reshape(-1, X.shape[1] + 1)
