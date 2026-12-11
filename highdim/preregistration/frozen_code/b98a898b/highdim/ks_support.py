"""Closed-loop stability on Kuramoto-Sivashinsky through attractor support (development study, seed 0 only; no
confirmation data are used).

HD-CGS on KS selects the stencil polynomial (local NG-RC), whose one-step error is small but whose rollouts leave the
attractor within a fraction of a Lyapunov time (VPT ~0.04). Patch idea: the training stencil windows define where the
model has support. During a rollout, a site whose stencil window is farther from every training window than training
windows are from each other (leave-one-out nearest distance above its q-quantile) takes its increment from its k
nearest training windows instead (their mean increment, or a local linear fit), which pulls the state back to where
the data are. Variants: q in {0.99, 0.999, max} x fallback in {knn mean, local linear}; reference: the unguarded
polynomial and the exact solver. Scores: one-step test MSE and VPT (eps = 0.5) in Lyapunov times, as ks_hd.py.

    python highdim/ks_support.py [radius]      -> highdim/results/ks_support.jsonl
"""
import os, sys, json, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.dirname(HERE), HERE]
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import numpy as np
from scipy.spatial import cKDTree
import ks_hd as K
import chaos_data_extra as E
from gscn import fit_trend
from vpt_eval import vpt

OUT = os.path.join(HERE, "results", "ks_support.jsonl")
KNN = 16


def main(r=3):
    K.SYSTEM = "ks"
    log = lambda s: print(s, flush=True)
    tr, tests = K.load(0)
    ntr = int(0.9 * len(tr))
    X, y = K.rows(tr[:ntr], K.MAX_TRAIN, 0)
    Xv, yv = K.rows(tr[ntr:], K.MAX_VAL, 1)
    stp = K.exact_step()
    lam = E.lyapunov_lattice(stp, tr[-1], n_steps=4000)
    cols = [K.OFFS.index(o) for o in range(-r, r + 1)]
    v, dg, pr = fit_trend(X[:, cols], y, Xv[:, cols], yv, log=lambda s: None)
    Xc = X[:, cols]
    T = cKDTree(Xc)
    loo = T.query(Xc[:50_000], 2)[0][:, 1]
    te = tests.astype(np.float64)
    Xt = K.stencil(te[:, :-1]).reshape(-1, len(K.OFFS))[:, cols]
    Yt = te[:, 1:].reshape(-1); Ct = te[:, :-1].reshape(-1)
    R = dict(system="ks", seed=0, radius=r, degree=dg, val=v, lambda_per_step=lam, variants={})

    def run(name, guard=None, fb=None):
        t0 = time.time()
        stats = dict(steps=0, flagged=0)

        def inc(Z):
            out = np.asarray(pr.predict(Z)).reshape(-1)
            if guard is not None:
                d, nb = T.query(Z, KNN)
                far = d[:, 0] > guard
                if far.any():
                    if fb == "knn":
                        out[far] = y[nb[far]].mean(1)
                    else:
                        for i in np.flatnonzero(far):
                            A = np.c_[np.ones(KNN), Xc[nb[i]] - Z[i]]
                            out[i] = np.linalg.lstsq(A, y[nb[i]], rcond=None)[0][0]
                stats["flagged"] += int(far.sum())
            stats["steps"] += len(Z)
            return out

        one = float(np.mean((Ct + inc(Xt) - Yt) ** 2))
        stats["steps"] = stats["flagged"] = 0

        def step(s):
            Zs = K.stencil(s.astype(np.float64)).reshape(-1, len(K.OFFS))[:, cols]
            return s + inc(Zs).reshape(s.shape)
        vv = vpt(step, tests, lam, 1.0)
        R["variants"][name] = dict(test_mse=one, vpt=vv, flagged_share=stats["flagged"] / max(stats["steps"], 1),
                                   seconds=time.time() - t0)
        log(f"KS support r={r} {name:22s} one-step {one:.2e}  VPT {vv['mean']:.2f} +- {vv['std']:.2f}  "
            f"flagged {R['variants'][name]['flagged_share']:.1e}")

    R["exact_vpt"] = vpt(lambda s: stp(s.astype(np.float64)), tests, lam, 1.0)["mean"]
    log(f"KS support r={r}: exact VPT {R['exact_vpt']:.2f}, polynomial degree {dg}")
    run("polynomial")
    for qn, thr in (("q99", np.quantile(loo, 0.99)), ("q999", np.quantile(loo, 0.999)), ("max", loo.max())):
        for fb in ("knn", "loclin"):
            run(f"guard_{qn}_{fb}", thr, fb)
    with open(OUT, "a") as fh:
        fh.write(json.dumps(R) + "\n")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 3)
