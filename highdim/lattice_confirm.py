"""Additive HD-CGS on coupled map lattices (seed >= 1): three 1-D splat components on the radius-1 stencil, 8 backfitting sweeps, joint
least-squares solve (additive_cml.py). Baselines on the same data and the same training rows (stencil samples, at most
2e5): the best of the local polynomial and the S-map on the stencil (radius 1 or 2, chosen on validation), and the
validated global polynomial on the stencil. Scores: one-step test MSE over the 40 test trajectories and every site;
valid prediction time (eps = 0.5) in Lyapunov times.
    python highdim/lattice_confirm.py <d> <seed>"""
import os as _os, sys as _sys
_sys.path += [_os.path.normpath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", _d)) for _d in ('src',)]
import json, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path[:0] = [REPO, HERE]
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import numpy as np
from scipy.stats import wilcoxon
import chaos_data_extra as E
import baselines_local as BL
import gscn
from gscn import stencil_samples, fit_trend, StencilModel
from bench_common import GSCN_CONFIG
from joint import joint_solve
from additive_cml import Additive
from vpt_eval import vpt

MAX_TRAIN, MAX_VAL, SWEEPS = 200_000, 50_000, 8
OUT = os.path.join(HERE, "results", "lattice_confirm.jsonl")


def load(d, seed):
    os.makedirs(os.path.join(HERE, "data"), exist_ok=True)
    f = os.path.join(HERE, "data", f"cml{d}_s{seed}.npz")
    if not os.path.exists(f):
        tr, te = E.cml(d, seed=seed)
        np.savez(f, train=tr, test=te)
    z = np.load(f)
    return z["train"].astype(np.float64), z["test"]


def score(predict, tests, lam):
    X = tests[:, :-1].reshape(-1, tests.shape[-1]).astype(np.float64)
    Y = tests[:, 1:].reshape(-1, tests.shape[-1]).astype(np.float64)
    mse = float(np.mean((np.asarray(predict(X)).reshape(Y.shape) - Y) ** 2))
    v = vpt(lambda s: np.asarray(predict(s.astype(np.float64))).reshape(s.shape).astype(np.float32), tests, lam, 1.0)
    return dict(test_mse=mse, vpt=v)


def main(d, seed):
    log = lambda s: print(s, flush=True)
    tr, tests = load(d, seed)
    ntr = int(0.9 * len(tr))
    X, Y, Xv, Yv = tr[:ntr - 1], tr[1:ntr], tr[ntr:-1], tr[ntr + 1:]
    lam = E.lyapunov_lattice(lambda x: E.cml_map(np.asarray(x, np.float64), 0.3), tr[-1], n_steps=5000)
    R = dict(d=d, seed=seed, lambda_per_step=lam)
    R["exact"] = score(lambda S: E.cml_map(np.asarray(S, np.float64), 0.3), tests, lam)
    log(f"LATTICE d={d} seed={seed} lambda {lam:.3f}: exact {R['exact']['test_mse']:.2e} VPT {R['exact']['vpt']['mean']:.2f}")

    # HD-CGS: additive components on the radius-1 stencil
    t0 = time.time()
    W, w = stencil_samples(X, Y, 1, MAX_TRAIN)
    Wv, wv = stencil_samples(Xv, Yv, 1, MAX_VAL)
    comps = [None] * 3
    model = Additive(comps)
    for s in range(SWEEPS):
        for k in range(3):
            comps[k] = None
            rest, restv = model.stencil_predict(W), model.stencil_predict(Wv)
            gscn.SEED = 0
            comps[k] = gscn.fit_splat_field(W[:, k:k + 1], w - rest, Wv[:, k:k + 1], wv - restv, GSCN_CONFIG["rounds"],
                                            GSCN_CONFIG["Kmax"], lambda x: None, solver="auto")
        log(f"  d={d} sweep {s + 1}: val {np.mean((model.stencil_predict(Wv) - wv) ** 2):.3e}  {time.time() - t0:.0f} s")
    joint_solve(comps, W, w)
    R["hdcgs"] = dict(rows=len(W), splats=[len(g.mu) for g in comps], fit_seconds=time.time() - t0,
                      **score(model.predict, tests, lam))
    log(f"LATTICE d={d} seed={seed} hdcgs {R['hdcgs']['test_mse']:.2e} VPT {R['hdcgs']['vpt']['mean']:.2f}")

    # baselines on the same rows
    best_lp, best_poly = None, None
    for r in (1, 2):
        Wr, wr = stencil_samples(X, Y, r, MAX_TRAIN)
        Wvr, wvr = stencil_samples(Xv, Yv, r, MAX_VAL, seed=1)
        cands = BL.classical_candidates(2 * r + 1)
        for fam in ("Farmer-Sidorowich local polynomial", "S-map (Sugihara)"):
            t0 = time.time()
            v, m_ = BL.fit_validated(cands[fam], Wr, wr, Wvr, wvr, log=lambda s: None)
            if best_lp is None or v < best_lp[0]:
                best_lp = (v, r, fam, m_, time.time() - t0)
        t0 = time.time()
        v, dg, pr = fit_trend(Wr, wr, Wvr, wvr, log=lambda s: None)
        if best_poly is None or v < best_poly[0]:
            best_poly = (v, r, dg, pr, time.time() - t0)
    v, r, fam, m_, ft = best_lp
    R["local"] = dict(radius=r, method=fam, model=repr(m_), rows=int(len(m_.X)), fit_seconds=ft,
                      **score(StencilModel(m_, r).predict, tests, lam))
    v, r, dg, pr, ft = best_poly
    R["poly_stencil"] = dict(radius=r, degree=dg, fit_seconds=ft, **score(StencilModel(pr, r).predict, tests, lam))
    a = np.array(R["hdcgs"]["vpt"]["per_traj"])
    for k in ("local", "poly_stencil"):
        b = np.array(R[k]["vpt"]["per_traj"])
        R[f"vpt vs {k}"] = dict(better=int((a > b).sum()), worse=int((a < b).sum()),
                                wilcoxon_p=float(wilcoxon(a, b).pvalue) if np.any(a != b) else 1.0)
    for k in ("exact", "hdcgs", "local", "poly_stencil"):
        log(f"LATTICE d={d} seed={seed} {k:12s} one-step {R[k]['test_mse']:.2e}  VPT {R[k]['vpt']['mean']:.2f} +- {R[k]['vpt']['std']:.2f}")
    with open(OUT, "a") as fh:
        fh.write(json.dumps(R) + "\n")


if __name__ == "__main__":
    main(int(sys.argv[1]), int(sys.argv[2]))
