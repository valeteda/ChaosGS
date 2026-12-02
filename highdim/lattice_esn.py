"""Parallel reservoir (parallel_esn.py) on the coupled map lattice of lattice_confirm.py (same data, seed).
Inputs: the radius-r stencil of the z-scored state; target: the site's next value. One-step test MSE (teacher forced
after a 100-step warm-up per test trajectory) and VPT (eps = 0.5) from step 100 in closed loop.
    python highdim/lattice_esn.py <d> <seed> [r]"""
import os as _os, sys as _sys
_sys.path += [_os.path.normpath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", _d)) for _d in ('src',)]
import json, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path[:0] = [REPO, HERE]
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import numpy as np
import chaos_data_extra as E
from lattice_confirm import load
from parallel_esn import fit_select, ParallelESN, WASHOUT
from vpt_eval import vpt

OUT = os.path.join(HERE, "results", "lattice_esn.jsonl")


def stencil_inputs(S, r, mu, sd):
    Z = (S - mu) / sd
    return np.stack([np.roll(Z, -o, -1) for o in range(-r, r + 1)], -1)  # (..., d, 2r+1); offset o -> x_{i+o}


def main(d, seed, r, n_res=300, grid=None):
    tr, tests = load(d, seed)
    mu, sd = tr.mean(), tr.std()
    U = stencil_inputs(tr[:-1], r, mu, sd)
    Y = tr[1:]
    n_tr = int(0.9 * len(U))
    t0 = time.time()
    v, m, Wo, prm = fit_select(U, Y, n_tr, n_res=n_res, grid=grid)
    ft = time.time() - t0
    lam = E.lyapunov_lattice(lambda x: E.cml_map(np.asarray(x, np.float64), 0.3), tr[-1], n_steps=5000)
    te = tests.astype(np.float64)
    n, T, _ = te.shape
    R = np.zeros((n, d, m.n_res))
    for t in range(WASHOUT):
        R = m.step(R, stencil_inputs(te[:, t], r, mu, sd))
    # one-step (teacher forced) over the rest
    Rt, se, cnt = R.copy(), 0.0, 0
    for t in range(WASHOUT, T - 1):
        Ut = stencil_inputs(te[:, t], r, mu, sd)
        Rt = m.step(Rt, Ut)
        se += float(np.sum((ParallelESN.feats(Rt, Ut) @ Wo - te[:, t + 1]) ** 2)); cnt += n * d
    mse = se / cnt
    # closed loop from step WASHOUT (state after the warm-up includes input WASHOUT-1)
    state = {"R": R}

    def step(x):
        Ux = stencil_inputs(x.astype(np.float64), r, mu, sd)
        state["R"] = m.step(state["R"], Ux)
        return ParallelESN.feats(state["R"], Ux) @ Wo
    v_ = vpt(step, tests[:, WASHOUT:], lam, 1.0)
    res = dict(d=d, seed=seed, r=r, params=prm, val_mse=v, fit_seconds=ft, test_mse=mse, vpt=v_, vpt_start=WASHOUT)
    print(f"LATTICE-ESN d={d} seed={seed} r={r}: one-step {mse:.2e}  VPT {v_['mean']:.2f} +- {v_['std']:.2f}  {prm}  {ft:.0f} s", flush=True)
    with open(OUT, "a") as fh:
        fh.write(json.dumps(res) + "\n")


if __name__ == "__main__":
    # optional: n_res and a single (rho, sigma, leak) setting, e.g. the best of the 300-node grid at a larger size
    nr = int(sys.argv[4]) if len(sys.argv) > 4 else 300
    grid = tuple((float(x),) for x in sys.argv[5:8]) if len(sys.argv) > 7 else None
    main(int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]) if len(sys.argv) > 3 else 2, nr, grid)
