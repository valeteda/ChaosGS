"""SINDy baseline for the flows, beside the base pool's generator mode.

Sparse identification of nonlinear dynamics (Brunton, Proctor & Kutz 2016; for PDEs, PDE-FIND, Rudy et al. 2017): the
time derivative regressed on a library of candidate terms by sequentially thresholded least squares (STLSQ), then
integrated. Everything else is what the base pool's generator mode gets on the same unit:
  data       the same training series (first 90%; the last 10% validates), test trajectories, scoring and Lyapunov time
             (the exponent recorded in the base pool's row for the unit, as hd_references.flowexact)
  derivative the same 8th-order central time differences (generator.deriv) as the base pool's generator (Lorenz-96, Sabra)
  integrator the one the base pool uses on the system: ETDRK4 at the sample step (KS, the learned linear terms as its symbol),
             RK4 at the sample step (Lorenz-96), RK4 with 10 substeps per sample (Sabra)
Libraries (the standard ones, no knowledge of the system's locality):
  ks     PDE-FIND: {1, u, u^2} x {1, u_x, u_xx, u_xxx, u_xxxx} (15 terms; spatial derivatives spectral), one model for
         every grid point
  l96    all monomials of degree <= 2 of the 40 sites (861 terms), one model per site
  sabra  all monomials of degree <= 2 of the 32 real coordinates (Re, Im of 16 shells; 561 terms), one model per
         coordinate
Two forms of the regression, both standard:
  strong  the time derivative from the 8th-order central differences of the samples (as the base pool's generator)
  weak    weak SINDy in time (Messenger & Bortz 2021): the equation integrated against test functions
          phi(t) = (1 - s^2)^8 on windows of m samples (m in 9, 25, 49), with the time derivative moved onto phi by
          parts, so no derivative of the data is taken (spatial derivatives of KS stay spectral, exact on the grid)
STLSQ on columns scaled to unit RMS (so the threshold is relative), ridge alpha, threshold, at most 20 iterations, then
an unregularised refit on the selected terms (pysindy.STLSQ's algorithm with unbias=True, run on the normal equations
because the libraries have up to 861 terms; checked against pysindy 2.1.0, see check_against_pysindy). Form, window,
threshold and alpha are chosen on the validation one-step error of the integrated model.

    python highdim/sindy_flows.py <ks|l96|sabra> <seed>     -> highdim/results/sindy_flows.jsonl (or $SINDY_OUT)
    python highdim/sindy_flows.py check                      STLSQ here == pysindy.STLSQ on a random problem
"""
import os as _os, sys as _sys
_sys.path += [_os.path.normpath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", _d)) for _d in ('src',)]
import os, sys, json, time
HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path[:0] = [HERE, REPO]
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import numpy as np

OUT = os.environ.get("SINDY_OUT") or os.path.join(HERE, "results", "sindy_flows.jsonl")
THRESHOLDS = (0.0, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 3e-2, 1e-1)
ALPHAS = (1e-10, 1e-6)          # ridge, relative to the unit diagonal of the scaled normal matrix
MAX_ITER = 20


def stlsq(G, b, thr, alpha, max_iter=MAX_ITER):
    """STLSQ for every target column of b, on the normal equations G = A'A / n, b = A'Y / n of scaled columns.
    Per target: ridge on the active terms, drop |w| < thr, repeat until the support is stable; then refit the support
    without regularisation (pysindy.STLSQ with unbias=True)."""
    p, m = b.shape
    W = np.zeros((p, m))
    I = np.eye(p)
    for j in range(m):
        act = np.ones(p, bool)
        for _ in range(max_iter):
            idx = np.flatnonzero(act)
            if not len(idx):
                break
            w = np.linalg.solve(G[np.ix_(idx, idx)] + alpha * I[:len(idx), :len(idx)], b[idx, j])
            keep = np.abs(w) >= thr
            if keep.all():
                break
            act[idx[~keep]] = False
        idx = np.flatnonzero(act)
        if len(idx):
            W[idx, j] = np.linalg.lstsq(G[np.ix_(idx, idx)], b[idx, j], rcond=None)[0]
    return W


def normal_equations(chunks):
    """Scaled normal equations of library rows A against targets Y, accumulated over (A, Y) chunks: returns
    (G, b, column RMS, target RMS)."""
    G = b = yy = None
    n = 0
    for A, y in chunks:
        G = A.T @ A if G is None else G + A.T @ A
        b = A.T @ y if b is None else b + A.T @ y
        yy = (y ** 2).sum(0) if yy is None else yy + (y ** 2).sum(0)
        n += len(A)
    G, b = G / n, b / n
    sx = np.sqrt(np.maximum(np.diag(G), 1e-300))
    sy = np.sqrt(np.maximum(yy / n, 1e-300))
    return G / np.outer(sx, sx), b / np.outer(sx, sy), sx, sy


def strong_chunks(feats, X, D, chunk=20_000):
    for s in range(0, len(X), chunk):
        yield feats(X[s:s + chunk]), D[s:s + chunk]


WINDOWS, P_TEST = (9, 25, 49), 8


def test_function(m, dt):
    """phi(t) = (1 - s^2)^P on m samples, s from -1 to 1, and d phi / dt; phi and its first P - 1 derivatives vanish
    at both ends, so the sum over samples times dt is an accurate quadrature."""
    s_ = np.linspace(-1.0, 1.0, m)
    phi = (1 - s_ ** 2) ** P_TEST
    dphi = -2 * P_TEST * s_ * (1 - s_ ** 2) ** (P_TEST - 1) * 2.0 / ((m - 1) * dt)
    return phi, dphi


def weak_chunks(feats, X, m, dt, n_windows, chunk=200):
    """Weak form in time: for windows of m consecutive samples of the series X (rows: time), the library integrated
    against phi and the state against -phi' (integration by parts): sum_t phi_t feats(X_t) dt . W = -sum_t phi'_t X_t dt.
    feats maps (..., state) -> (..., terms); fields (KS) give one row per grid point."""
    phi, dphi = test_function(m, dt)
    starts = np.linspace(0, len(X) - m, n_windows).astype(int)
    for c in range(0, len(starts), chunk):
        Xw = np.stack([X[s0:s0 + m] for s0 in starts[c:c + chunk]])            # (w, m, ...)
        A = np.tensordot(phi * dt, feats(Xw), axes=([0], [1]))                   # (w, ..., terms)
        y = -np.tensordot(dphi * dt, Xw, axes=([0], [1]))                        # (w, ...)
        yield A.reshape(-1, A.shape[-1]), y.reshape(len(A.reshape(-1, A.shape[-1])), -1)


def select(forms, make_step, val_one_step, log):
    """forms: {label: (G, b, sx, sy)}. Every form, threshold and alpha: STLSQ, coefficients in the original units, the
    integrated model's validation one-step MSE; the best kept."""
    grid, best = [], None
    for form, (G, b, sx, sy) in forms.items():
        for thr in THRESHOLDS:
            for alpha in ALPHAS:
                W = stlsq(G, b, thr, alpha) * sy[None, :] / sx[:, None]
                with np.errstate(all="ignore"):
                    v = val_one_step(make_step(W))
                v = float(v) if np.isfinite(v) else float("inf")
                nnz = int((W != 0).sum())
                grid.append(dict(form=form, threshold=thr, alpha=alpha, val_one_step=v, terms=nnz))
                log(f"    {form} threshold {thr:g} alpha {alpha:g}: {nnz} terms, validation one-step {v:.3e}")
                if best is None or v < best[0]:
                    best = (v, W, thr, alpha, nnz, form)
    return best, grid


def forms_for(feats, X, D, dt, n_windows, strong_rows=None):
    """The strong form (rows strong_rows of the series, derivatives D for rows 4..T-5) and the weak form at each
    window length, as normal equations."""
    F = {}
    U = X[4:len(X) - 4]
    if strong_rows is not None:
        U, D = U[strong_rows], D[strong_rows]
    F["strong"] = normal_equations(strong_chunks(feats, U, D))
    for m in WINDOWS:
        F[f"weak m={m}"] = normal_equations(weak_chunks(feats, X, m, dt, n_windows))
    return F


def poly2(X):
    """Constant, linear and all quadratic monomials (i <= j) of the last axis: pysindy's PolynomialLibrary(degree=2)."""
    m = X.shape[-1]
    iu, ju = np.triu_indices(m)
    return np.concatenate([np.ones(X.shape[:-1] + (1,)), X, X[..., iu] * X[..., ju]], -1)


def rk4(rhs, h, substeps=1):
    def step(x):
        x = np.asarray(x, np.float64)
        for _ in range(substeps):
            k1 = rhs(x); k2 = rhs(x + 0.5 * h * k1); k3 = rhs(x + 0.5 * h * k2); k4 = rhs(x + h * k3)
            x = x + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        return x
    return step


def lattice(system, seed, log):
    """KS (PDE-FIND library, ETDRK4) or Lorenz-96 (degree-2 library of all sites, RK4), scored as hd_base.run_flow."""
    import ks_hd as K, chaos_data_extra as E, generator as Gn
    from vpt_eval import vpt
    from hd_references import v2_lambda
    K.SYSTEM = system
    tr, tests = K.load(seed)
    ntr = int(0.9 * len(tr))
    lam_v2 = v2_lambda(system, seed)
    lam = lam_v2 if lam_v2 is not None else E.lyapunov_lattice(K.exact_step(), tr[-1], n_steps=4000)
    te = tests.astype(np.float64)
    Ng = te.shape[-1]
    Xt, Yt = te[:, :-1].reshape(-1, Ng), te[:, 1:].reshape(-1, Ng)
    rng = np.random.default_rng(0)
    iv = np.sort(rng.choice(np.arange(ntr, len(tr) - 1), 2000 if system == "l96" else 500, replace=False))
    val_one_step = lambda step: np.mean((step(tr[iv]) - tr[iv + 1]) ** 2)
    if system == "l96":
        dt = 0.01
        D = Gn.deriv(tr[:ntr], dt)
        forms = forms_for(poly2, tr[:ntr], D, dt, 4000)
        make_step = lambda W: rk4(lambda x: poly2(x) @ W, dt)
        library = "all monomials of degree <= 2 of the 40 sites (861 terms), one model per site"
    else:
        dt = 0.25
        k = 2 * np.pi / K.L_ * np.fft.fftfreq(Ng, 1.0 / Ng); k[Ng // 2] = 0.0
        dk = lambda V, n: np.real(np.fft.ifft((1j * k) ** n * np.fft.fft(V, axis=-1), axis=-1))
        F = [("1", lambda V: np.ones_like(V)), ("u", lambda V: V), ("u^2", lambda V: V ** 2)]
        names = [(f, n) for f, _ in F for n in range(5)]

        def jets(V):
            return [dk(V, n) if n else V for n in range(5)]

        def feats_field(V):                                  # (..., Ng) -> (..., Ng, 15)
            J = jets(V); Fv = {f: fn(V) for f, fn in F}
            return np.stack([Fv[f] * (J[n] if n else 1.0) for f, n in names], -1)
        D = Gn.deriv(tr[:ntr], dt)
        snap = np.sort(rng.choice(np.arange(4, ntr - 4), 3000, replace=False))
        forms = {"strong": normal_equations([(feats_field(tr[snap]).reshape(-1, len(names)), D[snap - 4].reshape(-1, 1))])}
        for m in WINDOWS:
            forms[f"weak m={m}"] = normal_equations(weak_chunks(feats_field, tr[:ntr], m, dt, 400, chunk=50))
        lin = {("u", 0): 0, ("1", 1): 1, ("1", 2): 2, ("1", 3): 3, ("1", 4): 4}   # linear terms: the ETDRK4 symbol

        def make_step(W):
            c = dict(zip(names, W[:, 0]))
            lamk = sum(c[t] * (1j * k) ** n for t, n in lin.items()).astype(np.complex128) + 0j
            nl = [(f, n, c[(f, n)]) for f, n in names if (f, n) not in lin and c[(f, n)] != 0]

            def Nfun(V):
                if not nl:
                    return np.zeros_like(V)
                J = jets(V); Fv = {f: fn(V) for f, fn in F}
                return sum(cc * Fv[f] * (J[n] if n else 1.0) for f, n, cc in nl)
            return Gn.LearnedETD(lamk, Nfun, dt).step
        library = "PDE-FIND: {1, u, u^2} x {1, u_x, u_xx, u_xxx, u_xxxx} (15 terms), one model for every grid point"
    t0 = time.time()
    (v, W, thr, alpha, nnz, form), grid = select(forms, make_step, val_one_step, log)
    step = make_step(W)
    res = dict(system=system, seed=seed, method="SINDy (STLSQ)", library=library, form=form, threshold=thr, alpha=alpha, terms=nnz,
               val_one_step=v, grid=grid, lambda_per_step=lam, lambda_source="v2 row" if lam_v2 is not None else "computed here")
    with np.errstate(all="ignore"):
        one = float(np.mean((step(Xt[::10]) - Yt[::10]) ** 2))
        res["sindy"] = dict(test_mse=one if np.isfinite(one) else None, vpt=vpt(lambda s: step(s.astype(np.float64)), tests, lam, 1.0))
    if system == "ks":
        res["coefficients"] = {f"{f}*d{n}": float(w) for (f, n), w in zip(names, W[:, 0]) if w != 0}
    res["seconds"] = time.time() - t0
    return res


def sabra(seed, log, n_climate=50_000):
    """Sabra shell model: data, test trajectories, one-step and VPT scoring, Lyapunov exponent and free-run statistics
    exactly as shell_hd.main; the exponent of the exact model from shell_hd's row for the seed."""
    import shell as S, shell_hd as H
    from generator import deriv
    from vpt_eval import vpt
    from chaos_data_extra import lyapunov_lattice
    tr = S.generate(seed, T=2000.0, every=H.EVERY)
    te = S.generate(seed + 1000, T_transient=500.0, T=1200.0, every=H.EVERY).reshape(40, 3000, H.N)
    ntr = int(0.9 * len(tr))
    tests = H.to_real(te).astype(np.float32)
    lam = None
    p = os.path.join(HERE, "results", "shell_hd.jsonl")
    if os.path.exists(p):
        for line in open(p):
            r = json.loads(line)
            if r.get("seed") == seed:
                lam = r["lambda_per_step"]
    src = "shell_hd row" if lam is not None else "computed here"
    if lam is None:
        lam = lyapunov_lattice(H.real_step(H.exact_step), H.to_real(tr[-1]), n_steps=4000, transient=200)
    Xt, Yt = te[:, :-1].reshape(-1, H.N)[::5], te[:, 1:].reshape(-1, H.N)[::5]
    En = (np.abs(tr) ** 2).mean(0)
    D = H.to_real(deriv(tr[:ntr], H.DTS))
    rng = np.random.default_rng(0)
    rows = np.sort(rng.choice(len(D), min(60_000, len(D)), replace=False))
    forms = forms_for(poly2, H.to_real(tr[:ntr]), D, H.DTS, 6000, strong_rows=rows)
    iv = np.sort(rng.choice(np.arange(ntr, len(tr) - 1), 2000, replace=False))
    Xv, Yv = H.to_real(tr[iv]), H.to_real(tr[iv + 1])
    make_step = lambda W: rk4(lambda x: poly2(x) @ W, S.DT, H.EVERY)
    val_one_step = lambda step: np.mean((step(Xv) - Yv) ** 2)
    t0 = time.time()
    (v, W, thr, alpha, nnz, form), grid = select(forms, make_step, val_one_step, log)
    rstep = make_step(W)
    cstep = lambda Uc: H.to_cplx(rstep(H.to_real(np.atleast_2d(np.asarray(Uc, np.complex128)))))
    res = dict(system="sabra", seed=seed, method="SINDy (STLSQ)", form=form, threshold=thr, alpha=alpha, terms=nnz, val_one_step=v,
               grid=grid, library="all monomials of degree <= 2 of the 32 real coordinates (561 terms), one model per coordinate",
               lambda_per_step=lam, lambda_source=src)
    with np.errstate(all="ignore"):
        P = cstep(Xt)
        e = np.abs(P - Yt) ** 2
        R = dict(test_mse=float(np.mean(H.to_real(P - Yt) ** 2)), rel_shell_median=float(np.median(e.mean(0) / En)),
                 vpt=vpt(H.real_step(cstep), tests, lam, 1.0))
        try:
            R["lyapunov_per_sample"] = lyapunov_lattice(H.real_step(cstep), H.to_real(te[0, 0]), n_steps=4000, transient=200)
        except FloatingPointError:
            R["lyapunov_per_sample"] = None
        run, ok = H.free_run(cstep, te[0, 0], n_climate)
        ok = ok and bool(np.isfinite(run).all())
        R["climate_stable"] = ok
        R["climate"] = H.stats(run) if ok else dict(steps_before_divergence=len(run))
    res["sindy"] = R
    res["seconds"] = time.time() - t0
    return res


def check_against_pysindy():
    """The STLSQ above against pysindy.STLSQ (unbias=True) on one random sparse problem, scaled columns."""
    import pysindy as ps
    rng = np.random.default_rng(1)
    X = rng.standard_normal((4000, 30)); X /= np.sqrt(np.mean(X ** 2, 0))
    Wt = np.where(rng.random((30, 3)) < 0.2, rng.standard_normal((30, 3)), 0.0)
    Y = X @ Wt + 1e-3 * rng.standard_normal((4000, 3))
    n, thr, alpha = len(X), 0.05, 1e-6
    ours = stlsq(X.T @ X / n, X.T @ Y / n, thr, alpha)
    opt = ps.STLSQ(threshold=thr, alpha=alpha * n, unbias=True).fit(X, Y)
    dif = float(np.max(np.abs(ours - opt.coef_.T)))
    same = bool(((ours != 0) == (opt.coef_.T != 0)).all())
    print(f"pysindy {ps.__version__}: same support {same}, max coefficient difference {dif:.2e}", flush=True)
    return same and dif < 1e-8


if __name__ == "__main__":
    log = lambda s: print(s, flush=True)
    a = sys.argv[1:]
    if a[0] == "check":
        sys.exit(0 if check_against_pysindy() else 1)
    system, seed = a[0], int(a[1])
    t0 = time.time()
    res = sabra(seed, log) if system == "sabra" else lattice(system, seed, log)
    res["seconds_total"] = time.time() - t0
    s = res["sindy"]
    log(f"SINDy {system} seed {seed}: {res['form']}, {res['terms']} terms (threshold {res['threshold']:g}), one-step {s['test_mse']}, "
        f"VPT {s['vpt']['mean']:.2f} (lambda from {res['lambda_source']})")
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "a") as fh:
        fh.write(json.dumps(res) + "\n")
