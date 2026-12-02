"""Parallel (local) reservoir computing for lattices, after Pathak et al. (PRL 2018): one reservoir per site, driven
by the site's stencil (x_{i-r}..x_{i+r}), weights shared by all sites (translation invariance, as every stencil model
here), ridge readout of the site's next increment from [1, inputs, states, squared even states] (hard_baselines.ESN's
features). Teacher forcing on the training series; spectral radius, input scale, leak and ridge chosen on validation
(one-step MSE after a 100-step washout); closed loop on test after a 100-step warm-up. Angle lattices: inputs embedded
as (cos, sin) and the target the lifted next angle (the targets HD-CGS fits), forecasts wrapped.
    used by lattice_esn.py"""
import os as _os, sys as _sys
_sys.path += [_os.path.normpath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", _d)) for _d in ('src',)]
import itertools
import numpy as np
from linsolve import RidgePath

RIDGES = (1e-10, 1e-8, 1e-6, 1e-4, 1e-2)
WASHOUT = 100


class ParallelESN:
    def __init__(self, n_in, n_res, rho, sigma, leak, seed=0):
        rng = np.random.default_rng(seed)
        W = rng.uniform(-1, 1, (n_res, n_res)) * (rng.uniform(size=(n_res, n_res)) < 6 / n_res)
        W *= rho / max(np.abs(np.linalg.eigvals(W)).max(), 1e-12)
        self.W, self.Win = W, rng.uniform(-sigma, sigma, (n_res, n_in))
        self.leak, self.n_res = leak, n_res

    def step(self, R, U):
        return (1 - self.leak) * R + self.leak * np.tanh(R @ self.W.T + U @ self.Win.T)

    @staticmethod
    def feats(R, U):
        R2 = R.copy()
        R2[..., ::2] = R[..., ::2] ** 2
        return np.concatenate([np.ones(R.shape[:-1] + (1,)), U, R2], -1)


def fit_select(U, Y, n_tr, n_res=300, grid=None, log=print, max_rows=400_000, seed=0):
    """U (T, d, n_in) inputs, Y (T, d) targets for each step (target of row t is the value at t+1 or its lift);
    rows < n_tr train, the rest validate. Returns (val MSE, model, W_out, params)."""
    rhos, sigmas, leaks = grid or ((0.3, 0.6, 0.9), (0.1, 0.5, 1.0), (0.3, 1.0))
    T, d, _ = U.shape
    rng = np.random.default_rng(seed)
    best = None
    for rho, sigma, leak in itertools.product(rhos, sigmas, leaks):
        m = ParallelESN(U.shape[-1], n_res, rho, sigma, leak)
        R = np.zeros((d, n_res))
        path, Fv, Yv = RidgePath(), [], []
        keep = min(1.0, max_rows / max(1, (n_tr - WASHOUT) * d))
        for t in range(T):
            R = m.step(R, U[t])
            if t < WASHOUT:
                continue
            F = ParallelESN.feats(R, U[t])
            if t < n_tr:
                sel = rng.uniform(size=d) < keep
                if sel.any():
                    path.add(F[sel], Y[t][sel])
            else:
                Fv.append(F); Yv.append(Y[t])
        Fv, Yv = np.concatenate(Fv), np.concatenate(Yv)
        for lam, Wo in path.solutions(RIDGES):
            v = float(np.mean((Fv @ Wo.reshape(-1) - Yv) ** 2))
            if np.isfinite(v) and (best is None or v < best[0]):
                best = (v, m, Wo.reshape(-1), dict(rho=rho, sigma=sigma, leak=leak, ridge=lam, n_res=n_res))
        log(f"    parallel ESN rho {rho} sigma {sigma} leak {leak}: best so far val {best[0]:.3e} {best[3]}")
    return best
