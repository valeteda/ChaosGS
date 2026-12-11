"""Closed-loop selection on KS (development, seed 0): stencil polynomials (radius 1-4, degree 1-4, ridge on validation)
chosen by validation forecast horizon instead of one-step MSE (LD-CGS's closed-loop selection for full-state series).
Horizon: steps until ||x_hat - x|| / sigma > 0.5, mean over 20 starts in the validation segment (rollouts of 600 steps).
    python highdim/ks_closedloop.py"""
import os, sys, json, time
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.dirname(HERE), HERE]
import numpy as np
from sklearn.preprocessing import PolynomialFeatures
import ks_hd as K
import chaos_data_extra as E
from vpt_eval import vpt

K.SYSTEM = "ks"
tr, tests = K.load(0)
ntr = int(0.9 * len(tr))
X, y = K.rows(tr[:ntr], 100_000, 0)
Xv, yv = K.rows(tr[ntr:], 30_000, 1)
mu, sd = X.mean(0), X.std(0)
sig = tr.std()
starts = np.linspace(ntr, len(tr) - 601, 20).astype(int)
lam = E.lyapunov_lattice(K.exact_step(), tr[-1], n_steps=2000)


def horizon(inc):
    S = tr[starts].copy()
    alive, h = np.ones(len(S), bool), np.full(len(S), 600)
    for t in range(1, 600):
        S = S + inc(K.stencil(S).reshape(-1, len(K.OFFS))).reshape(S.shape)
        S = np.where(np.isfinite(S), np.clip(S, -50, 50), 50)
        err = np.linalg.norm(S - tr[starts + t], axis=1) / (sig * np.sqrt(S.shape[1]))
        bad = alive & (err > 0.5)
        h[bad] = t - 1; alive &= ~bad
        if not alive.any():
            break
    return float(h.mean())


best = None
for r in (1, 2, 3, 4):
    cols = [K.OFFS.index(o) for o in range(-r, r + 1)]
    for q in (1, 2, 3, 4):
        pf = PolynomialFeatures(q).fit(np.zeros((1, len(cols))))
        if pf.n_output_features_ > 2500:
            continue
        F = pf.transform((X[:, cols] - mu[cols]) / sd[cols]); Fv = pf.transform((Xv[:, cols] - mu[cols]) / sd[cols])
        U, s, Vt = np.linalg.svd(F, full_matrices=False)
        Uy = U.T @ y
        for lam_r in (1e-10, 1e-8, 1e-6, 1e-4):
            w = Vt.T @ (s / (s ** 2 + lam_r * (s ** 2).mean()) * Uy)
            one = float(np.mean((Fv @ w - yv) ** 2))
            inc = lambda Z, w=w, pf=pf, cols=cols: pf.transform((Z[:, cols] - mu[cols]) / sd[cols]) @ w
            h = horizon(inc)
            print(f"  r={r} q={q} ridge {lam_r:g}: one-step val {one:.2e}  validation horizon {h:.0f} steps", flush=True)
            if best is None or h > best[0]:
                best = (h, r, q, lam_r, inc, one)
h, r, q, lam_r, inc, one = best
step = lambda s: s + inc(K.stencil(s.astype(np.float64)).reshape(-1, len(K.OFFS))).reshape(s.shape)
v = vpt(step, tests, lam, 1.0)
res = dict(system="ks", seed=0, selection="closed-loop", radius=r, degree=q, ridge=lam_r, val_one_step=one, val_horizon=h, vpt=v)
print(f"CL KS NG-RC closed-loop selected r={r} q={q} ridge {lam_r:g}: val horizon {h:.0f} steps, test VPT {v['mean']:.2f} +- {v['std']:.2f}", flush=True)
with open(os.path.join(HERE, "results", "ks_closedloop.jsonl"), "a") as fh:
    fh.write(json.dumps(res) + "\n")
