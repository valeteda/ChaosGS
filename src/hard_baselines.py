"""Baselines for run_hard_benchmark.py. Every model maps a history window H (N, k, d),
oldest..newest, to the next state (N, d), and picks its hyperparameters by one-step MSE on
the validation segment (the same criterion GS-CN uses).

  - PolyReg : global polynomial map (PolyProp's model class), degree and ridge chosen on
              validation
  - NGRC    : next-generation reservoir computing (Gauthier et al. 2021): constant + linear
              terms of k delayed states + their unique quadratic (optionally also cubic)
              monomials, ridge readout, predicts the increment x_{t+1} - x_t; k up to 8 and
              the degree are chosen on validation (the same search GS-CN gets)
  - ESN     : echo state network with a multivariate input (Pathak et al. 2018 readout:
              [1, u, r, r^2 on even units]); spectral radius, input scale, leak and ridge
              chosen on validation, teacher-forced through train into validation
"""
import os as _os, sys as _sys
_sys.path += [_os.path.normpath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", _d)) for _d in ('src', 'experiments')]
import itertools
import numpy as np
from linsolve import RidgePath as _RidgePath, ridge_solve_normal as _ridge_solve

# Ridge grid for every baseline, down to an unregularised fit: on noise-free data the
# best ridge is often below 1e-10, and a grid that stops there leaves the baselines at its edge.
RIDGES = (0.0, 1e-14, 1e-12, 1e-10, 1e-8, 1e-6, 1e-4, 1e-2, 1.0)
RIDGES_LEGACY = (1e-10, 1e-8, 1e-6, 1e-4, 1e-2, 1.0)  # the earlier grid (results files from before)
# NG-RC windows and ESN reservoir settings, widened after selections were found on the edges of the
# first grids (windows up to 8; spectral radius 0.2-1.2, input scale 0.1-1); the leak rate 1 is its natural
# maximum and cubic monomials are NG-RC's definition, so those edges stay.
NGRC_KS = (1, 2, 3, 4, 6, 8, 12, 16)
ESN_RHOS = (0.05, 0.1, 0.2, 0.5, 0.9, 1.2)
ESN_SIGMAS = (0.02, 0.05, 0.1, 0.5, 1.0, 2.0)
ESN_LEAKS = (0.3, 1.0)
ESN_GRID_V1 = ((0.2, 0.5, 0.9, 1.2), (0.1, 0.5, 1.0), (0.3, 1.0))
# how far ESN.select extends a selection on an edge: spectral radius and input scale (lower, upper)
ESN_LIMITS = ((1e-3, 3.0), (1e-3, 20.0))
ESN_LEAK_MIN = 0.01
CHUNK = 50_000  # rows per chunk when accumulating the ESN least-squares problem
# NG-RC's window search stops where training points x features exceed the cost budget of ChaosSplat's
# polynomial trend (gscn.TREND_COST_BUDGET), so neither model class is searched further than the other
COST_BUDGET = 1.5e9
# How every readout here is solved. "svd": a QR factor of the feature rows, updated chunk by chunk, then
# one SVD of it gives the solution at every ridge of the grid; its accuracy depends on the condition number
# of the features F. "normal": the normal equations F^T F of the first runs, whose condition number is the
# square of F's: at ridges below ~1e-12 their solution is at the level of rounding (NG-RC on Lorenz-63
# moved between 12.0 and 14.2 Lyapunov times with the number of BLAS threads alone), and a stable solve
# also finds better fits there .
SOLVER = "svd"


def RidgePath(solver=None):
    return _RidgePath(solver or SOLVER)


def windows(S, k):
    """S (T, d) -> H (T-k, k, d), Y (T-k, d)."""
    from numpy.lib.stride_tricks import sliding_window_view
    H = sliding_window_view(S, k, axis=0)[:-1].transpose(0, 2, 1)
    return H, S[k:]


class PolyReg:
    """Global degree-p polynomial of the z-scored state predicting the increment, with a
    trace-relative ridge (so the ridge grid means the same thing at every degree)."""
    k = 1

    def __init__(self, degree, mu, sd):
        from sklearn.preprocessing import PolynomialFeatures
        self.pf = PolynomialFeatures(degree).fit(np.zeros((1, len(mu))))
        self.mu, self.sd = mu, sd

    def feats(self, X):
        return self.pf.transform(((X - self.mu) / self.sd).astype(np.float64))

    @classmethod
    def select(cls, tr, va, max_degree=10, max_features=3000, log=print, ridges=RIDGES):
        X, Y = tr[:-1].astype(np.float64), tr[1:].astype(np.float64)
        Xv, Yv = np.r_[tr[-1:], va[:-1]].astype(np.float64), va.astype(np.float64)
        mu, sd = X.mean(0), X.std(0)
        best = None
        for p in range(1, max_degree + 1):
            m = cls(p, mu, sd)
            if m.pf.n_output_features_ > max_features:
                break
            F, Fv = m.feats(X), m.feats(Xv)
            for lam, W in RidgePath().add(F, Y - X).solutions(ridges):
                v = float(np.mean((Xv + Fv @ W - Yv) ** 2))
                if np.isfinite(v) and (best is None or v < best[0]):
                    best = (v, p, lam, W)
        log(f"    poly: degree {best[1]}, ridge {best[2]:g}, val MSE {best[0]:.3e}")
        m = cls(best[1], mu, sd)
        m.W, m.params, m.val_mse = best[3], dict(degree=best[1], ridge=best[2], solver=SOLVER), best[0]
        return m

    def predict(self, H):
        X = H[:, -1].astype(np.float64)
        return X + self.feats(X) @ self.W


class NGRC:
    def __init__(self, k, mu, sd, degree=2):
        from sklearn.preprocessing import PolynomialFeatures
        self.k, self.mu, self.sd, self.degree = k, mu, sd, degree
        self.pf = PolynomialFeatures(degree).fit(np.zeros((1, k * len(mu))))

    def feats(self, H):
        Z = ((H - self.mu) / self.sd).reshape(len(H), -1).astype(np.float64)
        return self.pf.transform(Z)

    @classmethod
    def select(cls, tr, va, ks=NGRC_KS, degrees=(2, 3), log=print, max_features=None,
               ridges=RIDGES, extend=True):
        """Window k, degree and ridge on validation. extend: a window on the upper edge of ks is
        followed by longer ones (x1.5) while they still fit (features <= half the training points)."""
        from math import comb
        mu, sd = tr.mean(0), tr.std(0)
        best = None

        def feasible(k, deg):
            nf = comb(k * tr.shape[1] + deg, deg)  # counted before building PolynomialFeatures (huge at high d)
            return (nf <= len(tr) // 2 and (max_features is None or nf <= max_features)
                    and nf * len(tr) <= COST_BUDGET)

        def try_k(k, deg):
            nonlocal best
            m = cls(k, mu, sd, deg)
            H, Y = windows(tr, k)
            Hv, Yv = windows(np.r_[tr[-k:], va], k)  # validation continues the training series
            nf = comb(k * tr.shape[1] + deg, deg)
            step = max(nf, int(2e7 // nf))  # feature blocks of ~160 MB: 10^6-point series never hold F whole
            path = RidgePath()
            for s in range(0, len(H), step):
                path.add(m.feats(H[s:s + step]), Y[s:s + step] - H[s:s + step, -1])
            sols = path.solutions(ridges)
            sse = np.zeros(len(sols))
            for s in range(0, len(Hv), step):
                Fv, hv, yv = m.feats(Hv[s:s + step]), Hv[s:s + step, -1], Yv[s:s + step]
                sse += [float(np.sum((hv + Fv @ W - yv) ** 2)) for _, W in sols]
            for (lam, W), e in zip(sols, sse):
                v = e / Yv.size
                if np.isfinite(v) and (best is None or v < best[0]):
                    best = (v, (k, deg), lam, W)

        tried = [(k, deg) for k, deg in itertools.product(ks, degrees) if feasible(k, deg)]
        for k, deg in tried:
            try_k(k, deg)
        while extend:
            k, deg = best[1]
            nxt = max(k + 1, int(1.5 * k))
            if k < max(kk for kk, d in tried if d == deg) or not feasible(nxt, deg):
                break
            tried.append((nxt, deg))
            try_k(nxt, deg)
        (k, deg), lam = best[1], best[2]
        log(f"    ngrc: k={k}, degree {deg}, ridge {lam:g}, val MSE {best[0]:.3e}")
        m = cls(k, mu, sd, deg)
        m.W, m.params, m.val_mse = best[3], dict(k=k, degree=deg, ridge=lam, solver=SOLVER), best[0]
        return m

    def predict(self, H):
        return H[:, -1].astype(np.float64) + self.feats(H) @ self.W


class ESN:
    """Stateful: predict() runs the reservoir over the whole supplied history, so VPT
    evaluation passes the full teacher-forced warm-up once and then steps one at a time
    (see run_hard_benchmark.vpt_rollout)."""
    k = None  # uses the whole history

    def __init__(self, d, n_res, rho, sigma, leak, mu, sd, seed=0):
        rng = np.random.default_rng(seed)
        W = rng.uniform(-1, 1, (n_res, n_res)) * (rng.uniform(size=(n_res, n_res)) < 6 / n_res)
        W *= rho / max(np.abs(np.linalg.eigvals(W)).max(), 1e-12)
        Win = np.zeros((n_res, d))
        Win[np.arange(n_res), rng.integers(0, d, n_res)] = rng.uniform(-sigma, sigma, n_res)
        self.W, self.Win, self.leak, self.mu, self.sd = W, Win, leak, mu, sd

    def run(self, U, r):
        """U (T, N, d) normalised inputs, r (N, n_res) -> states (T, N, n_res)."""
        out = np.empty((len(U),) + r.shape)
        for t in range(len(U)):
            r = (1 - self.leak) * r + self.leak * np.tanh(r @ self.W.T + U[t] @ self.Win.T)
            out[t] = r
        return out

    @staticmethod
    def feats(R, U):
        R2 = R.copy()
        R2[..., ::2] = R[..., ::2] ** 2
        return np.concatenate([np.ones(R.shape[:-1] + (1,)), U, R2], -1)

    @classmethod
    def select(cls, tr, va, n_res=500, washout=100, log=print, ridges=RIDGES, grid=None, extend=None,
               closed_loop_top=None):
        """Spectral radius, input scale, leak and ridge on validation. extend (default: when no grid is
        given): a selection on an edge of the radius or input-scale range adds the next value beyond it
        (/2.5 below; x1.5 radius, x2.5 input scale above) across the other settings, and a leak rate on
        the lower edge adds leak / 3, until the selection is interior or reaches ESN_LIMITS / ESN_LEAK_MIN
        (leak 1, no leak, is the natural upper limit). closed_loop_top: choose instead, among the
        closed_loop_top best settings by one-step error and every ridge of each, the one with the longest
        validation forecast horizon (val_horizon), the criterion of gscn.fit_state_map_closed_loop."""
        d = tr.shape[1]
        mu, sd = tr.mean(0), tr.std(0)
        S = ((np.r_[tr, va] - mu) / sd).astype(np.float64)
        n_tr = len(tr)
        extend = grid is None if extend is None else extend
        rhos, sigmas, leaks = (sorted(g) for g in (grid or (ESN_RHOS, ESN_SIGMAS, ESN_LEAKS)))
        tried = {}

        def score(rho, sigma, leak, path_only=False):
            m = cls(d, n_res, rho, sigma, leak, mu, sd)
            # the least-squares problem is accumulated in chunks, so long series (10^6 points) never hold
            # the full (T, n_res) feature matrix; the result equals the one-shot computation
            path = RidgePath()
            Fv_parts, r = [], np.zeros((1, n_res))
            for c0 in range(0, len(S) - 1, CHUNK):
                c1 = min(c0 + CHUNK, len(S) - 1)
                R = m.run(S[c0:c1, None], r)
                r = R[-1]
                F = cls.feats(R[:, 0], S[c0:c1])
                D = S[c0 + 1:c1 + 1] - S[c0:c1]  # predict the normalised increment
                lo, hi = max(c0, washout), min(c1, n_tr - 1)  # training rows in this chunk
                if hi > lo:
                    path.add(F[lo - c0:hi - c0], D[lo - c0:hi - c0])
                if c1 > n_tr - 1:
                    v0 = max(c0, n_tr - 1)
                    Fv_parts.append((F[v0 - c0:], D[v0 - c0:]))
            Fv = np.concatenate([f for f, _ in Fv_parts]); Dv = np.concatenate([g for _, g in Fv_parts])
            sols = [(lam, float(np.mean(((Fv @ Wo - Dv) * sd) ** 2)), Wo) for lam, Wo in path.solutions(ridges)]
            if path_only:
                return sols
            out = (np.inf, None, None)
            for lam, v, Wo in sols:
                if np.isfinite(v) and v < out[0]:
                    out = (v, lam, Wo)
            return out

        def run(configs):
            for c in configs:
                if c not in tried:
                    tried[c] = score(*c)

        run(itertools.product(rhos, sigmas, leaks))
        (lo_r, hi_r), (lo_s, hi_s) = ESN_LIMITS
        while extend:
            rho, sigma, _ = min(tried, key=lambda c: tried[c][0])
            new = []
            if rho == rhos[0] and rho / 2.5 >= lo_r:
                rhos.insert(0, rho / 2.5); new += itertools.product(rhos[:1], sigmas, leaks)
            if rho == rhos[-1] and rho * 1.5 <= hi_r:
                rhos.append(rho * 1.5); new += itertools.product(rhos[-1:], sigmas, leaks)
            if sigma == sigmas[0] and sigma / 2.5 >= lo_s:
                sigmas.insert(0, sigma / 2.5); new += itertools.product(rhos, sigmas[:1], leaks)
            if sigma == sigmas[-1] and sigma * 2.5 <= hi_s:
                sigmas.append(sigma * 2.5); new += itertools.product(rhos, sigmas[-1:], leaks)
            leak = min(tried, key=lambda c: tried[c][0])[2]
            if leak == leaks[0] and leak / 3 >= ESN_LEAK_MIN:  # leak 1 (no leak) is the natural upper limit
                leaks.insert(0, leak / 3); new += itertools.product(rhos, sigmas, leaks[:1])
            if not new:
                break
            run(new)
        (rho, sigma, leak) = min(tried, key=lambda c: tried[c][0])
        v, lam, Wo = tried[(rho, sigma, leak)]
        extra = {}
        if closed_loop_top:  # validation forecast horizon over the best settings' whole ridge paths
            best_cl = None
            for c in sorted(tried, key=lambda c: tried[c][0])[:closed_loop_top]:
                for lam_, v_, Wo_ in score(*c, path_only=True):
                    if not np.isfinite(v_):
                        continue
                    m = cls(d, n_res, *c, mu, sd)
                    m.Wo = Wo_
                    h = m.val_horizon(tr, va)
                    if best_cl is None or (h, -v_) > (best_cl[0], -best_cl[1]):
                        best_cl = (h, v_, c, lam_, Wo_)
            h, v, (rho, sigma, leak), lam, Wo = best_cl
            extra = dict(val_horizon=h, closed_loop_top=closed_loop_top)
        log(f"    esn: rho={rho:g} sigma={sigma:g} leak={leak} ridge {lam:g}, val MSE {v:.3e} ({len(tried)} settings)")
        m = cls(d, n_res, rho, sigma, leak, mu, sd)
        m.Wo, m.val_mse = Wo, v
        m.params = dict(rho=rho, sigma=sigma, leak=leak, ridge=lam, n_res=n_res, solver=SOLVER,
                        settings=len(tried), leaks=sorted(leaks), **extra)
        m.val_horizon = extra.get("val_horizon")
        return m

    def val_horizon(self, S, Sv, eps=0.5, stride=10, max_h=2000, min_left=20):
        """gscn.val_forecast_horizon for this stateful model (clean data): the reservoir is teacher-forced
        through the training and validation series, and closed-loop forecasts start at every stride-th
        validation step, running until their error exceeds eps x the series' standard deviation.
        Mean valid time in steps."""
        full = np.r_[S, Sv].astype(np.float64)
        sigma = full.std()
        U = (full - self.mu) / self.sd
        starts = np.arange(len(S), len(full) - min_left, stride)
        cap = np.minimum(len(full) - 1 - starts, max_h)
        states, r = np.empty((len(starts), self.W.shape[0])), np.zeros((1, self.W.shape[0]))
        for c0 in range(0, starts[-1] + 1, CHUNK):
            c1 = min(c0 + CHUNK, starts[-1] + 1)
            R = self.run(U[c0:c1, None], r)
            r = R[-1]
            sel = (starts >= c0) & (starts < c1)
            states[sel] = R[starts[sel] - c0, 0]
        self.r, self.u = states, U[starts]
        alive, vt = np.ones(len(starts), bool), np.zeros(len(starts))
        for h in range(1, cap.max() + 1):
            with np.errstate(all="ignore"):
                x = self._out()
            x = np.clip(np.where(np.isfinite(x), x, 1e6), -1e6, 1e6)
            ok = h <= cap
            err = np.linalg.norm(x - full[np.minimum(starts + h, len(full) - 1)], axis=1) / sigma
            dead = alive & ok & (err > eps)
            vt[dead] = h - 1
            alive &= ~dead
            vt[alive & (h == cap)] = h
            if not (alive & (h < cap)).any():
                break
            with np.errstate(all="ignore"):
                self.step(x)
        return float(vt.mean())

    # batched closed-loop interface used by vpt_rollout
    def warm(self, H):
        """Run the reservoir over histories H (N, T, d), keeping only the final state (storing
        every intermediate state would need T x N x n_res floats), and return the next value."""
        U = ((H - self.mu) / self.sd).transpose(1, 0, 2).astype(np.float64)
        r = np.zeros((H.shape[0], self.W.shape[0]))
        for t in range(len(U)):
            r = (1 - self.leak) * r + self.leak * np.tanh(r @ self.W.T + U[t] @ self.Win.T)
        self.r, self.u = r, U[-1]
        return self._out()

    def _out(self):
        return (self.u + self.feats(self.r, self.u) @ self.Wo) * self.sd + self.mu

    def step(self, x):
        self.u = ((x - self.mu) / self.sd).astype(np.float64)
        self.r = self.run(self.u[None], self.r)[-1]
        return self._out()
