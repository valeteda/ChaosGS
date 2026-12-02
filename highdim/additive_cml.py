"""Additive ChaosSplat on a coupled map lattice.

The kinked coupled map lattice (a ring of d logistic-tent maps, series 6's map,
eps = 0.3) has  x_i(t+1) = (1 - eps) f(x_i) + eps/2 (f(x_{i-1}) + f(x_{i+1})):  a SUM of one-dimensional kinked
functions of the stencil's entries. A 3-D stencil model must learn that sum as a general 3-D surface (the pilot:
compact ChaosSplat 3.0e-5, local polynomial 2.0e-6 at d = 32, float32 floor 2.7e-15); a sum of three 1-D ChaosSplat
fields can represent it exactly, and 1-D kinked maps are where ChaosSplat reaches the floor.

Model: y = g_-1(x_{i-1}) + g_0(x_i) + g_+1(x_{i+1}), each g a 1-D ChaosSplat field (gscn.fit_splat_field, the paper's
settings), shared by all sites, fitted by backfitting (each component on the residual of the others), SWEEPS sweeps,
validation MSE reported after every sweep. Data, split and scoring as run_cml_pilot.py (one-step MSE over all pairs of
the 40 test trajectories, every site).

    python highdim/additive_cml.py <d> [sweeps]
"""
import os as _os, sys as _sys
_sys.path += [_os.path.normpath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", _d)) for _d in ('src',)]
import json, os, sys, time
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import numpy as np
import chaos_data_extra as E
import gscn
from joint import joint_solve
from gscn import stencil_samples
from bench_common import GSCN_CONFIG

DATA = os.path.join(REPO, "highdim", "data")
OUT = os.path.join(REPO, "highdim", "results")
MAX_TRAIN, MAX_VAL, R = 200_000, 50_000, 1


def load(d):
    os.makedirs(DATA, exist_ok=True)
    f = os.path.join(DATA, f"cml{d}.npz")
    if not os.path.exists(f):
        tr, te = E.cml(d)
        np.savez(f, train=tr, test=te)
    z = np.load(f)
    return z["train"].astype(np.float64), z["test"].astype(np.float64)


class Additive:
    def __init__(self, comps):
        self.comps = comps  # one 1-D field per stencil offset (or None)

    def stencil_predict(self, W):
        out = np.zeros(len(W))
        for k, g in enumerate(self.comps):
            if g is not None:
                out += np.asarray(g.predict(W[:, k:k + 1])).reshape(-1)
        return out

    def predict(self, S):
        S = np.atleast_2d(S)
        return self.stencil_predict(gscn.stencil(S, R)).reshape(S.shape)


def main(d, sweeps):
    tr, te = load(d)
    ntr = int(0.9 * len(tr))
    X, Y, Xv, Yv = tr[:ntr - 1], tr[1:ntr], tr[ntr:-1], tr[ntr + 1:]
    W, w = stencil_samples(X, Y, R, MAX_TRAIN)
    Wv, wv = stencil_samples(Xv, Yv, R, MAX_VAL)
    comps = [None] * W.shape[1]
    model = Additive(comps)
    log = dict(d=d, rows=len(W), sweeps=[])
    t0 = time.time()
    for s in range(sweeps):
        for k in range(W.shape[1]):
            comps[k] = None
            rest, restv = model.stencil_predict(W), model.stencil_predict(Wv)
            gscn.SEED = 0
            comps[k] = gscn.fit_splat_field(W[:, k:k + 1], w - rest, Wv[:, k:k + 1], wv - restv,
                                            GSCN_CONFIG["rounds"], GSCN_CONFIG["Kmax"], lambda x: None, solver="auto")
        v = float(np.mean((model.stencil_predict(Wv) - wv) ** 2))
        log["sweeps"].append(dict(sweep=s + 1, val_mse=v, splats=[len(g.mu) for g in comps], seconds=time.time() - t0))
        print(f"d={d} sweep {s + 1}: val {v:.3e}  splats {[len(g.mu) for g in comps]}  {time.time() - t0:.0f} s", flush=True)
    Xt, Yt = te[:, :-1].reshape(-1, d), te[:, 1:].reshape(-1, d)
    log["test_mse_backfit"] = float(np.mean((model.predict(Xt) - Yt) ** 2))
    print(f"d={d} backfitted: test {log['test_mse_backfit']:.3e}", flush=True)
    joint_solve(comps, W, w)
    log["val_mse_joint"] = float(np.mean((model.stencil_predict(Wv) - wv) ** 2))
    print(f"d={d} joint solve: val {log['val_mse_joint']:.3e}", flush=True)
    log["test_mse"] = float(np.mean((model.predict(Xt) - Yt) ** 2))
    log["fit_seconds"] = time.time() - t0
    print(f"d={d} additive ChaosSplat: test one-step MSE {log['test_mse']:.3e}  ({log['fit_seconds']:.0f} s)", flush=True)
    os.makedirs(OUT, exist_ok=True)
    json.dump(log, open(os.path.join(OUT, f"additive_cml{d}.json"), "w"), indent=1)


if __name__ == "__main__":
    main(int(sys.argv[1]), int(sys.argv[2]) if len(sys.argv) > 2 else 4)
