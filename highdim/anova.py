"""ANOVA splat models for HD-CGS: a sum of splat fields on subsets of the inputs (1-D main effects, 2-D pairs),
fitted by backfitting and one joint least-squares solve; pairs added greedily by a local-linear screen of the residual.
Generalises additive_cml.py / joint.py (one column per component) to components on column lists."""
import os as _os, sys as _sys
_sys.path += [_os.path.normpath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", _d)) for _d in ('src',)]
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import splu
from scipy.spatial import cKDTree
import gscn
from bench_common import GSCN_CONFIG


class Anova:
    def __init__(self):
        self.cols, self.comps = [], []

    def predict(self, W):
        out = np.zeros(len(W))
        for c, g in zip(self.cols, self.comps):
            if g is not None:
                out += np.asarray(g.predict(W[:, c])).reshape(-1)
        return out


def backfit(model, W, w, Wv, wv, sweeps, log=print, kmax=None):
    for s in range(sweeps):
        for k, c in enumerate(model.cols):
            model.comps[k] = None
            rest, restv = model.predict(W), model.predict(Wv)
            gscn.SEED = 0
            model.comps[k] = gscn.fit_splat_field(W[:, c], w - rest, Wv[:, c], wv - restv, GSCN_CONFIG["rounds"],
                                                  kmax or GSCN_CONFIG["Kmax"], lambda x: None, solver="auto")
        v = float(np.mean((model.predict(Wv) - wv) ** 2))
        log(f"    sweep {s + 1}: val {v:.3e}  components {model.cols}  splats {[len(g.mu) for g in model.comps]}")
    return v


def joint_solve(model, W, w, ridge=1e-12):
    blocks, trend = [], np.zeros(len(w))
    for c, g in zip(model.cols, model.comps):
        Xk = W[:, c]
        idx, F, a = g._local(Xk)
        blocks.append(g._design(idx, F, a))
        if g.trend is not None:
            trend += np.asarray(g._trend(Xk, np.zeros((len(Xk), 1)))).reshape(-1)
    D = sparse.hstack(blocks).tocsc()
    G = (D.T @ D).tocsc()
    lam = ridge * float(G.diagonal().mean())
    coef = splu(G + lam * sparse.identity(G.shape[0], format="csc")).solve(D.T @ (w - trend))
    s = 0
    for g, B in zip(model.comps, blocks):
        g.coef = coef[s:s + B.shape[1]].reshape(-1, 1)
        s += B.shape[1]
        g.guard = False
        for att in ("_out_lo", "_out_hi", "_full_lo", "_full_hi"):
            if hasattr(g, att):
                setattr(g, att, np.array([-np.inf]) if "lo" in att else np.array([np.inf]))


def loclin(X, y, Xv, yv, k=20):
    _, nb = cKDTree(X).query(Xv, k)
    p = np.empty(len(Xv))
    for i, (q, ii) in enumerate(zip(Xv, nb)):
        A = np.hstack([np.ones((k, 1)), X[ii] - q])
        p[i] = np.linalg.lstsq(A, y[ii], rcond=None)[0][0]
    return float(np.mean((p - yv) ** 2))


def screen_pairs(model, W, w, Wv, wv, inputs, n_fit=50_000, n_val=5_000, log=print):
    """Validation MSE of a 2-D local-linear fit of the current residual on each pair of inputs (subsampled)."""
    r, rv = w - model.predict(W), wv - model.predict(Wv)
    i, iv = slice(0, n_fit), slice(0, n_val)
    base = float(np.mean(rv[iv] ** 2))
    out = {}
    for a in range(len(inputs)):
        for b in range(a + 1, len(inputs)):
            c = [inputs[a], inputs[b]]
            if c in model.cols:
                continue
            out[(inputs[a], inputs[b])] = loclin(W[i][:, c], r[i], Wv[iv][:, c], rv[iv])
    log(f"    pair screen (residual val MSE {base:.2e}): " + ", ".join(f"{p}: {v:.2e}" for p, v in sorted(out.items(), key=lambda x: x[1])[:4]))
    return base, out


def fit_anova(W, w, Wv, wv, inputs, sweeps=4, max_pairs=4, log=print):
    """Main effects on every input; then pairs while the screen lowers the residual's validation MSE by >= 10%;
    backfitting after each addition; finally the joint solve."""
    model = Anova()
    model.cols = [[j] for j in inputs]
    model.comps = [None] * len(inputs)
    backfit(model, W, w, Wv, wv, sweeps, log)
    for _ in range(max_pairs):
        base, sc = screen_pairs(model, W, w, Wv, wv, inputs, log=log)
        if not sc:
            break
        p = min(sc, key=sc.get)
        if sc[p] > 0.9 * base:
            break
        log(f"    add pair {p}")
        model.cols.append(list(p)); model.comps.append(None)
        backfit(model, W, w, Wv, wv, sweeps, log)
    joint_solve(model, W, w)
    v = float(np.mean((model.predict(Wv) - wv) ** 2))
    log(f"    joint solve: val {v:.3e}")
    return model, v
