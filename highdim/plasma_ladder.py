"""Standard-map ladder: HD-CGS's median rule vs LP_sel / S-map_sel on a wrapped angle series.

Variants (applied to every method alike):
  raw     fit the wrapped target theta_{t+1} directly
  unwrap  2-D phase unwrapping of the training targets on the selected lags: BFS along the minimum spanning tree of
          the kNN graph assigns each target the 2 pi branch closest to its tree parent, so the target becomes the
          continuous lift F (theta_{t+1} = F mod 2 pi). Validation targets take the branch of their nearest training
          neighbour. Predictions are wrapped back.
Lag selection: forward greedy (local linear K = 20, circular validation error) on the wrapped targets, since the lift
needs a lag set that contains the true inputs (on one that misses an input the target is not a function of the set);
then backward elimination on the lifted targets, dropping a lag while the lifted local-linear validation error does
not rise by more than 10% (the wrap jumps can make forward selection add spurious lags). Both variants use these lags.
Scores: one-step and 5-step closed-loop circular MSE on test (angles wrapped each step).

    python highdim/plasma_ladder.py <std6|std2|std1.2> <ic> <n>
"""
import os as _os, sys as _sys
_sys.path += [_os.path.normpath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", _d)) for _d in ('src',)]
import os, sys, json, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import minimum_spanning_tree, breadth_first_order, connected_components
import ladder as L, gen_plasma, gscn
from bench_common import GSCN_CONFIG

TWO_PI, KNN = 2 * np.pi, 10
OUT = os.path.join(HERE, "results", "plasma_ladder.jsonl")


def circ(e):
    return (np.asarray(e) + np.pi) % TWO_PI - np.pi


def unwrap_mst(X, y):
    n = len(X)
    dist, nb = cKDTree(X).query(X, KNN + 1)
    r, c, w = np.repeat(np.arange(n), KNN), nb[:, 1:].ravel(), dist[:, 1:].ravel() + 1e-12
    G = minimum_spanning_tree(coo_matrix((w, (r, c)), (n, n)).tocsr())
    G = G + G.T
    u = y.copy()
    ncomp, lab = connected_components(G, directed=False)
    for comp in range(ncomp):
        root = int(np.flatnonzero(lab == comp)[0])
        order, pred = breadth_first_order(G, root, directed=False)
        for v in order[1:]:
            pa = pred[v]
            u[v] = y[v] + TWO_PI * np.round((u[pa] - y[v]) / TWO_PI)
    return u


def unwrap_to(Xq, yq, X, u):
    _, nb = cKDTree(X).query(Xq, 1)
    return yq + TWO_PI * np.round((u[nb] - yq) / TWO_PI)


def design(tr, va, lags, mode):
    t, tv = np.arange(L.LMAX, len(tr) - 1), np.arange(L.LMAX, len(va) - 1)
    X, y, Xv, yv = L.lagged(tr, lags, t), tr[t + 1], L.lagged(va, lags, tv), va[tv + 1]
    if mode == "unwrap":
        y = unwrap_mst(X, y)
        yv = unwrap_to(Xv, yv, X, y)
    return X, y, Xv, yv


def loclin_circ(X, y, Xv, yv):
    _, nb = cKDTree(X).query(Xv, L.K)
    p = np.empty(len(Xv))
    for i, (q, ii) in enumerate(zip(Xv, nb)):
        A = np.hstack([np.ones((L.K, 1)), X[ii] - q])
        p[i] = np.linalg.lstsq(A, y[ii], rcond=None)[0][0]
    return float(np.mean(circ(p - yv) ** 2))


def select_lags(tr, va, mode):
    chosen, best = [], np.inf
    while len(chosen) < 6:
        trials = {l: loclin_circ(*design(tr, va, chosen + [l], mode)) for l in range(L.LMAX) if l not in chosen}
        l = min(trials, key=trials.get)
        if trials[l] > 0.9 * best:
            break
        chosen, best = chosen + [l], trials[l]
    return sorted(chosen)


def hinged(X, y, Xv, yv, seed, P):
    sys.path.insert(0, os.path.join(L.REPO, "prototypes"))
    import probe_candidate
    probe_candidate.FALLBACK = False
    gscn.SEED = seed
    kmax = max(16, len(X) // P)
    f = gscn.fit_splat_field(X, y, Xv, yv, GSCN_CONFIG["rounds"], kmax, lambda s: None, solver="auto")
    f.mark_support(X)
    km, _ = probe_candidate._hinges(f, X, y, Xv, yv)
    km.mark_support(X)
    return km


class Med:
    def __init__(self, ms):
        self.ms = ms

    def predict(self, X):
        return np.median(np.stack([np.asarray(m.predict(X)).reshape(-1) for m in self.ms], 1), 1)


def hdcgs_v0(X, y, Xv, yv):
    pool = []
    for P in (20, 30, 40):
        for seed in range(4):
            g = hinged(X, y, Xv, yv, seed, P)
            pool.append((float(np.mean(circ(g.predict(Xv) - yv) ** 2)), g))
    best = min(v for v, _ in pool)
    kept = [g for v, g in pool if v <= 10 * best]
    return Med(kept), len(kept)


def classical(X, y, Xv, yv, nm):
    from baselines_local import fit_validated_adaptive, classical_candidates
    cands = [c for c in classical_candidates(X.shape[1])[nm] if getattr(c, "k", 0) < len(X) - 1]
    return fit_validated_adaptive(cands, X.shape[1], X, y, Xv, yv, log=lambda s: None)[1]


def score(f, lags, te, steps=5):
    t = np.arange(L.T0, len(te) - steps)
    hist = {l: te[t - l].copy() for l in range(max(lags) + 1)}
    errs = []
    for s in range(steps):
        p = np.asarray(f.predict(np.stack([hist[l] for l in lags], 1))).reshape(-1) % TWO_PI
        errs.append(float(np.mean(circ(p - te[t + 1 + s]) ** 2)))
        hist = {l: (p if l == 0 else hist[l - 1]) for l in hist}
    return dict(mse1=errs[0], mse5=errs[-1])


if __name__ == "__main__":
    kind, ic, n = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    tr, va, te = gen_plasma.load(kind, ic)
    tr, va = tr[:n], va[:max(250, n // 4)]
    Kp = float(kind[3:])
    exact = type("E", (), {"predict": staticmethod(lambda Z: 2 * Z[:, 0] - Z[:, 1] + Kp * np.sin(Z[:, 0]))})()
    res = dict(kind=kind, ic=ic, n=n, exact=score(exact, [0, 1], te))
    print(f"{kind} ic={ic} n={n} exact floor {res['exact']['mse1']:.2e}/{res['exact']['mse5']:.2e}", flush=True)
    from backward_lift import backward
    fwd = select_lags(tr, va, "raw")
    lags = backward(tr, va, fwd)
    res["lags_forward"] = fwd
    for mode in ("raw", "unwrap"):
        X, y, Xv, yv = design(tr, va, lags, mode)
        res[mode] = dict(lags=lags)
        for meth in ("hdcgs_v0", "lp_sel", "smap_sel"):
            t0 = time.time()
            if meth == "hdcgs_v0":
                f, k = hdcgs_v0(X, y, Xv, yv)
            else:
                f = classical(X, y, Xv, yv, "S-map (Sugihara)" if meth == "smap_sel" else "Farmer-Sidorowich local polynomial")
            res[mode][meth] = dict(score(f, lags, te), seconds=time.time() - t0)
            print(f"{kind} ic={ic} n={n} {mode:6s} lags {lags} {meth:8s} 1-step {res[mode][meth]['mse1']:.2e}  "
                  f"5-step {res[mode][meth]['mse5']:.2e}  {res[mode][meth]['seconds']:.0f} s", flush=True)
    with open(OUT, "a") as fh:
        fh.write(json.dumps(res) + "\n")
