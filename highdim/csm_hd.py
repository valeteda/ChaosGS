"""HD-CGS on coupled standard maps. Rows: the 6-input stencil
(theta_{i-1}, theta_i, theta_{i+1}) at t and t-1 -> theta_i(t+1), shared by all sites.
  1. inputs: backward elimination on the lifted targets from the full stencil (which contains the true inputs);
  2. lift the targets on the selected inputs (MST, Proposition 6);
  3. ANOVA splat model: 1-D main effects, 2-D pairs added by the residual screen, backfitting, joint solve;
baselines: local polynomial / S-map on the selected inputs and lifted targets (and on the full stencil); wrapped
predictions. Scores: one-step circular test MSE, VPT (circular distance, eps = 0.5) in Lyapunov times.
    python highdim/csm_hd.py <d> <seed> [max_train]"""
import os as _os, sys as _sys
_sys.path += [_os.path.normpath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", _d)) for _d in ('src',)]
import json, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path[:0] = [REPO, HERE]
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import numpy as np
import gen_csm as G
import plasma_ladder as P
import anova as A
from hd_select import fit_validated_adaptive
from baselines_local import classical_candidates

TWO_PI = 2 * np.pi
OUT = os.path.join(HERE, "results", "csm.jsonl")
NAMES = ["th_{i-1}(t)", "th_i(t)", "th_{i+1}(t)", "th_{i-1}(t-1)", "th_i(t-1)", "th_{i+1}(t-1)"]


def rows(S, n, seed):
    """Stencil rows from a (T, d) angle series: inputs (T-2)*d x 6, targets."""
    cur, prev, nxt = S[1:-1], S[:-2], S[2:]
    X = np.stack([np.roll(cur, 1, 1), cur, np.roll(cur, -1, 1), np.roll(prev, 1, 1), prev, np.roll(prev, -1, 1)], -1).reshape(-1, 6)
    y = nxt.reshape(-1)
    if n is not None and len(X) > n:
        sel = np.sort(np.random.default_rng(seed).choice(len(X), n, replace=False))
        X, y = X[sel], y[sel]
    return X, y


def circ(e):
    return (np.asarray(e) + np.pi) % TWO_PI - np.pi


def loclin_circ(X, y, Xv, yv):
    return P.loclin_circ(X, y, Xv, yv)


def select_inputs(X, y, Xv, yv, log):
    """Backward elimination on lifted targets from the full stencil, which contains the true inputs by construction
    (so its lift is valid; forward selection on wrapped targets misses the weaker neighbour terms). Lifts on all
    training rows; the lifted local-linear error on a subsample (3e4 fit, 3e3 validation)."""
    def lifted(c):
        u = P.unwrap_mst(X[:, c], y)
        uv = P.unwrap_to(Xv[:3000][:, c], yv[:3000], X[:, c], u)
        return loclin_circ(X[:30_000][:, c], u[:30_000], Xv[:3000][:, c], uv)
    cur = list(range(6))
    e = lifted(cur)
    log(f"  full stencil lifted loclin {e:.2e}")
    while len(cur) > 1:
        tr = {j: lifted([x for x in cur if x != j]) for j in cur}
        j = min(tr, key=tr.get)
        log(f"  drop {NAMES[j]}? {tr[j]:.2e}")
        if tr[j] > 1.1 * e:
            break
        cur, e = [x for x in cur if x != j], min(e, tr[j])
    log(f"  backward on lifted: {[NAMES[j] for j in cur]}")
    return sorted(cur)


def vpt_circ(step, tests, lam, eps=0.5):
    """VPT with the circular distance (angles); step maps (theta(t), theta(t-1)) -> theta(t+1)."""
    n, T, d = tests.shape
    sigma = np.sqrt(np.mean(circ(tests - np.angle(np.mean(np.exp(1j * tests)))) ** 2))
    cur, prev = tests[:, 1].astype(np.float64), tests[:, 0].astype(np.float64)
    valid, out = np.ones(n, bool), np.full(n, T - 2)
    for t in range(2, T):
        nxt = np.asarray(step(cur, prev)).reshape(n, d) % TWO_PI
        nxt = np.round(nxt.astype(np.float32).astype(np.float64), 7)
        err = np.linalg.norm(circ(nxt - tests[:, t]), axis=1) / (sigma * np.sqrt(1))
        bad = valid & (err > eps * np.sqrt(d) / np.sqrt(d))
        out[bad] = t - 2
        valid &= ~bad
        prev, cur = cur, nxt
        if not valid.any():
            break
    v = out * lam
    return dict(mean=float(v.mean()), std=float(v.std()), median=float(np.median(v)), per_traj=v.tolist())


def lyapunov(d, seed=0, n=5000):
    rng = np.random.default_rng(seed)
    th, p = rng.uniform(0, 0.2, d), rng.uniform(0, 0.2, d)
    for _ in range(2000):
        th, p = G.step(th, p)
    v = rng.standard_normal(2 * d); v /= np.linalg.norm(v)
    d0, s = 1e-8, 0.0
    th2, p2 = th + d0 * v[:d], p + d0 * v[d:]
    for _ in range(n):
        th, p = G.step(th, p); th2, p2 = G.step(th2, p2)
        dv = np.concatenate([circ(th2 - th), circ(p2 - p)])
        dist = np.linalg.norm(dv); s += np.log(dist / d0)
        th2, p2 = th + d0 * dv[:d] / dist, p + d0 * dv[d:] / dist
    return s / n


def main(d, seed, max_train):
    log = lambda s: print(s, flush=True)
    tr, tests = G.load(d, seed)
    ntr = int(0.9 * len(tr))
    X, y = rows(tr[:ntr], max_train, 0)
    Xv, yv = rows(tr[ntr:], 50_000, 1)
    lam = lyapunov(d)
    R = dict(d=d, seed=seed, K=G.K, beta=G.BETA, rows=len(X), lambda_per_step=lam)
    Xt, yt = rows(tests.reshape(-1, d)[:, :], None, 0)  # note: crosses trajectory joins; rebuilt below per trajectory
    Xt = np.concatenate([rows(tests[k].astype(np.float64), None, 0)[0] for k in range(len(tests))])
    yt = np.concatenate([rows(tests[k].astype(np.float64), None, 0)[1] for k in range(len(tests))])
    ex = G.exact_next
    R["exact"] = dict(test_mse=float(np.mean(circ((2 * Xt[:, 1] - Xt[:, 4] + G.K * np.sin(Xt[:, 1]) + G.BETA * (np.sin(Xt[:, 0] - Xt[:, 1]) + np.sin(Xt[:, 2] - Xt[:, 1]))) - yt) ** 2)),
                      vpt=vpt_circ(lambda c, p_: ex(c, p_), tests, lam))
    log(f"CSM d={d} seed={seed} lambda {lam:.3f} rows {len(X)}: exact {R['exact']['test_mse']:.2e} VPT {R['exact']['vpt']['mean']:.2f}")

    t0 = time.time()
    inp = select_inputs(X, y, Xv, yv, log)
    R["inputs"] = [NAMES[j] for j in inp]
    u = P.unwrap_mst(X[:, inp], y)
    uv = P.unwrap_to(Xv[:, inp], yv, X[:, inp], u)

    def stencil_step(f, cols):
        def step(cur, prev):
            Z = np.stack([np.roll(cur, 1, 1), cur, np.roll(cur, -1, 1), np.roll(prev, 1, 1), prev, np.roll(prev, -1, 1)], -1).reshape(-1, 6)
            return np.asarray(f(Z[:, cols] if cols is not None else Z)).reshape(cur.shape)
        return step

    def evaluate(name, f, cols, extra):
        p = np.asarray(f(Xt[:, cols])).reshape(-1)
        R[name] = dict(test_mse=float(np.mean(circ(p - yt) ** 2)), vpt=vpt_circ(stencil_step(f, cols), tests, lam), **extra)
        log(f"CSM d={d} seed={seed} {name:10s} one-step {R[name]['test_mse']:.2e}  VPT {R[name]['vpt']['mean']:.2f} +- {R[name]['vpt']['std']:.2f}  {extra.get('seconds', 0):.0f} s")

    # HD-CGS: ANOVA splat model on the lifted targets, inputs renumbered 0..len(inp)-1
    m, v = A.fit_anova(X[:, inp], u, Xv[:, inp], uv, list(range(len(inp))), log=log)
    evaluate("hdcgs", m.predict, inp, dict(components=[[R["inputs"][j] for j in c] for c in m.cols], val=v, seconds=time.time() - t0))
    for meth, nm in (("lp_sel", "Farmer-Sidorowich local polynomial"), ("smap_sel", "S-map (Sugihara)")):
        t1 = time.time()
        cands = [c for c in classical_candidates(len(inp))[nm] if getattr(c, "k", 0) < len(X) - 1]
        _, g, _ = fit_validated_adaptive(cands, len(inp), X[:, inp], u, Xv[:, inp], uv, log=lambda s: None)
        evaluate(meth, g.predict, inp, dict(seconds=time.time() - t1))
    with open(OUT, "a") as fh:
        fh.write(json.dumps(R) + "\n")


if __name__ == "__main__":
    main(int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]) if len(sys.argv) > 3 else 100_000)
