"""Development test on the coupled Chua chain (chua.py, seed 0 only): do splat components help where the vector field
has kinks? Every field is shared by the 16 circuits, takes each circuit's stencil (x_i, y_i, z_i, x_{i-1}, x_{i+1}) and
is fitted through the integrator by v3's fixed-point fit (confirm_v3.picard: RK4 with 10 substeps per sample, the
stage states held fixed, linear least squares in the coefficients, at most 80 iterations, best validation iterate):

  poly3          a polynomial of degree 3 of the stencil (v3's generator family on flows)
  poly3+oracle   the same plus |x_i + 1| and |x_i - 1| (the true breakpoints given: a reference, not a method)
  splat          linear terms of the stencil plus a 1-D splat field of x_i (LD's splats, geometry fitted to the
                 derivative residual of the linear part), all coefficients refitted through the integrator
  splat+kinks    the same plus hinges |x_i - k| at kinks located from the data, not given: greedy hinge search on the
                 derivative residual (hinge_search; second version, after the first screen's locator, peaks of the
                 fitted field's second difference, missed the kinks at +-1; first screen in chua_dev.jsonl)
  kinks only     linear terms plus the located hinges, no splats (to show what the splats add)
plus the exact solver from float32 states (the ceiling). Scores: one-step test MSE and VPT (eps 0.5) on the 40 test
trajectories.

    python highdim/chua_dev.py              -> highdim/results/chua_dev.jsonl
"""
import json, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path[:0] = [HERE, REPO, os.path.join(REPO, "probes"), os.path.join(REPO, "prototypes")]
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "4")
import numpy as np


def stencil(S):                       # (..., 3N) -> (..., N, 5): x_i, y_i, z_i, x_{i-1}, x_{i+1}
    import chua as C
    T = S.reshape(S.shape[:-1] + (C.N, 3))
    x = T[..., 0]
    return np.stack([x, T[..., 1], T[..., 2], np.roll(x, 1, -1), np.roll(x, -1, -1)], -1)


def poly(Z, deg):
    import confirm_v3 as V
    return V.polyd(Z, deg)


def lin(Z):
    return np.concatenate([np.ones(Z.shape[:-1] + (1,)), Z], -1)


# refine_kink: the function the development runs used (reduction.py at f26b1a78, identical to
# reduction_v2_rejected.py), copied here because reduction.py was restored to its first version, which lacks it
# (the v4.0 confirmation crashed on the Chua chain for this reason; PROTOCOL_V4_1.md)
def refine_kink(k0, width, loss):
    """The kink position minimising loss(k) (a least-squares residual, linear in everything else): a grid over
    k0 +- 2 width, then golden-section search on the best bracket."""
    grid = np.linspace(k0 - 2 * width, k0 + 2 * width, 41)
    vals = [loss(k) for k in grid]
    j = int(np.argmin(vals)); a, b = grid[max(0, j - 1)], grid[min(len(grid) - 1, j + 1)]
    r = (np.sqrt(5) - 1) / 2
    c, d = b - r * (b - a), a + r * (b - a)
    fc, fd = loss(c), loss(d)
    for _ in range(60):
        if fc < fd:
            b, d, fd = d, c, fc; c = b - r * (b - a); fc = loss(c)
        else:
            a, c, fc = c, d, fd; d = a + r * (b - a); fd = loss(d)
    return float((a + b) / 2)


def hinge_search(x, F0, y, max_hinges=4, gain=0.10, n_grid=400, drop_factor=2.0):
    """Kinks of y in x by greedy search (MARS-style, as LD-CGS's hinge step): each candidate position k on a grid over
    the central 99% of x adds the column |x - k| to the features F0; the k with the lowest residual on a held-out
    fifth of the rows is refined by golden-section search and kept while it lowers that residual by at least `gain`."""
    import reduction as RD
    n = len(y); va = np.arange(n) % 5 == 0; tr_ = ~va
    def resid(cols):
        A = np.column_stack([F0] + cols)
        w = np.linalg.lstsq(A[tr_], y[tr_], rcond=None)[0]
        return float(np.mean((A[va] @ w - y[va]) ** 2))
    ks, best = [], resid([])
    grid = np.linspace(np.quantile(x, 0.005), np.quantile(x, 0.995), n_grid)
    for _ in range(max_hinges):
        cols = [np.abs(x - k) for k in ks]
        sc = [resid(cols + [np.abs(x - g)]) for g in grid]
        j = int(np.argmin(sc))
        k = refine_kink(float(grid[j]), float(grid[1] - grid[0]), lambda kk: resid(cols + [np.abs(x - kk)]))
        r = resid(cols + [np.abs(x - k)])
        if r > (1 - gain) * best:
            break
        ks.append(k); best = r
    # backward elimination: a hinge stays only if removing it at least doubles the held-out residual (on development
    # seeds 0-1, removing a true kink multiplied it by 13-180, a spurious one by 1.4-1.7); then the survivors' positions
    # are refined again, one at a time
    while ks:
        full = resid([np.abs(x - k) for k in ks])
        ratios = [resid([np.abs(x - q) for q in ks if q != k]) / full for k in ks]
        j = int(np.argmin(ratios))
        if ratios[j] >= drop_factor:
            break
        ks.pop(j)
    for i in range(len(ks)):
        others = lambda kk, i=i: [np.abs(x - q) for q in ks[:i] + [kk] + ks[i + 1:]]
        ks[i] = refine_kink(ks[i], float(grid[1] - grid[0]), lambda kk: resid(others(kk)))
    return sorted(ks)


def main(seed=0):
    import chua as C, confirm_v3 as V, generator as Gn
    from vpt_eval import vpt
    from chaos_data_extra import lyapunov_lattice
    t0 = time.time()
    tr, tests = C.load(seed)
    N = C.N
    ntr = int(0.9 * len(tr))
    h, sub = float(C.H), C.EVERY
    lam = lyapunov_lattice(C.exact_step, tr[-1], n_steps=3000)
    rng = np.random.default_rng(0)
    rr = np.sort(rng.choice(ntr - 1, 20_000, replace=False))
    iv = np.sort(rng.choice(np.arange(ntr, len(tr) - 1), 2000, replace=False))
    U, dY = tr[rr], tr[rr + 1] - tr[rr]
    D = Gn.deriv(tr[:ntr], C.EVERY * h)                         # 8th-order differences, rows 4..ntr-5
    sr = np.sort(rng.choice(len(D), 8000, replace=False))
    te = tests.astype(np.float64)
    Xt, Yt = te[:, :-1].reshape(-1, 3 * N), te[:, 1:].reshape(-1, 3 * N)
    res = dict(seed=seed, dev=True, lambda_per_step=lam)

    def score(step):
        with np.errstate(all="ignore"):
            one = float(np.mean((step(Xt[::20]) - Yt[::20]) ** 2))
            return dict(test_mse=one if np.isfinite(one) else None, vpt=vpt(lambda s: step(s.astype(np.float64)), tests, lam, 1.0))
    res["exact"] = score(C.exact_step)
    print(f"CHUA exact: VPT {res['exact']['vpt']['mean']:.2f}, one-step {res['exact']['test_mse']:.2e}", flush=True)

    def fit(name, feats):
        """feats: (..., 3N) -> (..., N, p); field = feats @ W, W (p, 3); fitted on derivatives, then through RK4."""
        field = lambda W, S: (feats(S) @ W).reshape(S.shape)
        A0 = feats(tr[4:ntr - 4][sr]).reshape(-1, feats(tr[:1]).shape[-1])
        Y0 = D[sr].reshape(-1, 3)
        sc = np.maximum(np.abs(A0).max(0), 1e-300)
        W0 = np.linalg.lstsq(A0 / sc, Y0, rcond=None)[0] / sc[:, None]
        val = lambda W: float(np.mean((V.rk4_step(field, W, h, sub)(tr[iv]) - tr[iv + 1]) ** 2))

        def solve(Psi, dY_):
            A = Psi.reshape(-1, Psi.shape[-1]); Y = dY_.reshape(-1, 3)
            s_ = np.maximum(np.abs(A).max(0), 1e-300)
            return np.linalg.lstsq(A / s_, Y, rcond=None)[0] / s_[:, None]
        with np.errstate(all="ignore"):
            W, hist, kept = V.picard(W0, feats, field, h, sub, U, dY.reshape(dY.shape), val, apply_w=solve)
        R = dict(score(V.rk4_step(field, W, h, sub)), terms=int(W.shape[0]), kept=kept, val_best=float(min(hist)))
        res[name] = R
        print(f"CHUA {name}: {W.shape[0]} terms, VPT {R['vpt']['mean']:.2f}, one-step {R['test_mse']}, kept {kept}", flush=True)

    fit("poly3", lambda S: poly(stencil(S), 3))
    fit("poly3+oracle", lambda S: np.concatenate([poly(stencil(S), 3), np.abs(stencil(S)[..., :1] + 1),
                                                   np.abs(stencil(S)[..., :1] - 1)], -1))
    # the 1-D splat component of x_i: geometry from the derivative residual of the linear part of the x equation
    import reduction as RD
    Zs = stencil(tr[4:ntr - 4][sr]); Ls = lin(Zs).reshape(-1, 6); dx = D[sr].reshape(-1, N, 3)[..., 0].reshape(-1)
    wl = np.linalg.lstsq(Ls, dx, rcond=None)[0]
    xr = Zs[..., 0].reshape(-1); resid = dx - Ls @ wl
    k = len(xr) // 5
    f1 = RD._field_1d(xr[k:], resid[k:], xr[:k], resid[:k])
    P = lambda S: RD._phi(f1, stencil(S)[..., 0].reshape(-1)).toarray().reshape(S.shape[:-1] + (N, -1))
    fit("splat", lambda S: np.concatenate([lin(stencil(S)), P(S)], -1))
    kinks = hinge_search(xr, Ls, dx)
    res["kinks_found"] = kinks
    print(f"CHUA kinks located by hinge search: {np.round(kinks, 5).tolist()} (true: -1, 1)", flush=True)
    K = np.array(sorted(kinks))
    fit("splat+kinks", lambda S: np.concatenate([lin(stencil(S)), P(S), np.abs(stencil(S)[..., :1] - K)], -1))
    if len(K):
        fit("kinks only", lambda S: np.concatenate([lin(stencil(S)), np.abs(stencil(S)[..., :1] - K)], -1))
    res["seconds"] = time.time() - t0
    res["version"] = "hinge search"
    with open(os.environ.get("CHUA_OUT") or os.path.join(HERE, "results", "chua_dev2.jsonl"), "a") as fh:
        fh.write(json.dumps(res) + "\n")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 0)
