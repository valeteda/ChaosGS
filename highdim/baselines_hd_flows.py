"""Three baselines on the flow units (seeds 5-6), with the same training series, test trajectories and Lyapunov
exponent (lambda_per_step of the noise-gated pool's row) as the noise-gated pool, SINDy and local NG-RC.

  sindyi <l96|sabra> <seed> <global|local>   STLSQ fitted through the integrator (hd_rule.picard), on SINDy's global
  sindyi ks <seed> pdefind                   library or on the noise-gated pool's stencil library; KS: PDE-FIND through one ETDRK4 step
  resv <ks|l96> <seed>                       grouped sparse reservoir (Pathak et al. 2018), selected on closed loop
  timegs <ks|l96|sabra> <seed>               TimeGS (authors' model code at b794d5b), every coordinate a channel

    python highdim/baselines_hd_flows.py sindyi l96 5 global      -> highdim/results/baselines_hd_flows.jsonl (or $EXT4_OUT)
"""
import os as _os, sys as _sys
_sys.path += [_os.path.normpath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", _d)) for _d in ('src',)]
import glob, json, os, re, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path[:0] = [HERE, REPO, os.path.join(REPO, "prototypes"), os.path.join(REPO, "probes")]
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import numpy as np

OUT = os.environ.get("EXT4_OUT") or os.path.join(HERE, "results", "baselines_hd_flows.jsonl")
WORKERS = int(os.environ.get("EXT4_WORKERS", "8"))
THRESHOLDS = (0.0, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 3e-2, 1e-1)
ALPHAS = (1e-10, 1e-6)
WARM = 100                      # reservoir and TimeGS: forecasts start at step 100 of each test trajectory
N_VAL_FC, VAL_LT = 20, 20.0     # closed-loop validation: 20 forecasts of at most 20 Lyapunov times


QUICK = os.environ.get("EXT4_QUICK") == "1"     # a smoke test with tiny grids; never used for results
if QUICK:
    THRESHOLDS, ALPHAS, N_VAL_FC, VAL_LT = (0.0, 1e-3), (1e-10,), 4, 3.0


def write(res):
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "a") as fh:
        fh.write(json.dumps(res) + "\n")


def v3_row(system, seed):
    for f in sorted(glob.glob(os.path.join(HERE, "results", "**", "hd_rule.jsonl"), recursive=True)):
        for l in open(f):
            r = json.loads(l)
            if (r.get("part"), r.get("system"), r.get("seed")) == ("flow_v3", system, seed):
                return r
    raise SystemExit(f"no v3 flow row for {system} seed {seed}")


def flow_data(system, seed):
    """(training series (T, d) float64 in real coordinates, tests (40, T, d) float32, lambda per sample)."""
    lam = v3_row(system, seed)["lambda_per_step"]
    if system == "sabra":
        import shell as S, shell_hd as H
        tr = S.generate(seed, T=2000.0, every=H.EVERY)
        te = S.generate(seed + 1000, T_transient=500.0, T=1200.0, every=H.EVERY).reshape(40, 3000, H.N)
        return H.to_real(tr), H.to_real(te).astype(np.float32), lam, tr, te
    import ks_hd as K
    K.SYSTEM = system
    tr, tests = K.load(seed)
    return tr.astype(np.float64), tests, lam, None, None


def valid_time(pred, true, sigma, steps_per_lyap):
    """vpt_eval's rule on precomputed forecasts: pred, true (n, T, d) for steps 1..T; the first step whose normalised error
    exceeds 0.5 (or is not finite) ends validity; returns valid times in Lyapunov times."""
    err = np.linalg.norm(pred - true, axis=-1) / sigma
    bad = ~(err <= 0.5)
    first = np.where(bad.any(1), bad.argmax(1) + 1, pred.shape[1] + 1)
    return (first - 1) / steps_per_lyap


# ====================================================================== 1. SINDy fitted through the integrator
def _stlsq_global(Psi, dY, thr, alpha):
    import sindy_flows as SF
    G, b, sx, sy = SF.normal_equations([(Psi.reshape(-1, Psi.shape[-1]), dY.reshape(len(Psi.reshape(-1, Psi.shape[-1])), -1))])
    return SF.stlsq(G, b, thr, alpha) * sy[None, :] / sx[:, None]


_G = {}   # data shared with the forked grid workers


def _picard_one(args):
    """One (family, threshold, alpha): derivative-fitted STLSQ start, then hd_rule.picard with STLSQ as its solver."""
    import hd_rule as V
    fam, thr, alpha = args
    g = _G[fam]
    w0 = g["solve"](g["A0"], g["D0"], thr, alpha)
    with np.errstate(all="ignore"):
        try:
            w, hist, kept = V.picard(w0, g["feats"], g["field"], g["h"], g["sub"], g["U"], g["dY"], g["val"],
                                     apply_w=lambda P, d: g["solve"](P, d, thr, alpha))
        except (FloatingPointError, np.linalg.LinAlgError, ValueError):
            return None
    v = min(h for h in hist if np.isfinite(h)) if any(np.isfinite(h) for h in hist) else float("inf")
    return dict(family=fam, threshold=thr, alpha=alpha, val=float(v), kept=kept, val_hist=[float(h) for h in hist],
                terms=int(np.count_nonzero(w)), w=w)


def _grid(fams):
    from multiprocessing import get_context
    jobs = [(f, t, a) for f in fams for t in THRESHOLDS for a in ALPHAS]
    with get_context("fork").Pool(min(WORKERS, len(jobs))) as pool:
        out = pool.map(_picard_one, jobs)
    return [o for o in out if o is not None]


def sindyi_l96(seed, library):
    import hd_rule as V, generator as Gn, sindy_flows as SF
    from vpt_eval import vpt
    tr, tests, lam, _, _ = flow_data("l96", seed)
    ntr, dt = int(0.9 * len(tr)), 0.01
    rng = np.random.default_rng(0)
    iv = np.sort(rng.choice(np.arange(ntr, len(tr) - 1), 2000, replace=False))
    rr = np.sort(rng.choice(ntr - 1, V.PICARD_ROWS, replace=False))
    U, dY = tr[rr], tr[rr + 1] - tr[rr]
    D = Gn.deriv(tr[:ntr], dt)
    sr = np.sort(rng.choice(len(D), 5000, replace=False))
    fams = []
    if library == "global":
        feats = SF.poly2
        field = lambda w, x: SF.poly2(x) @ w
        _G["global"] = dict(feats=feats, field=field, solve=_stlsq_global, A0=feats(tr[4:ntr - 4][sr]), D0=D[sr],
                            h=dt, sub=1, U=U, dY=dY,
                            val=lambda w: float(np.mean((V.rk4_step(field, w, dt, 1)(tr[iv]) - tr[iv + 1]) ** 2)))
        fams = ["global"]
        lib = "all monomials of degree <= 2 of the 40 sites (861 terms), one model per site"
    else:
        for offs in ((-2, -1, 0, 1), (-2, -1, 0, 1, 2)):
            for deg in (2, 3):
                feats = lambda S, offs=offs, deg=deg: V.polyd(np.stack([np.roll(S, -o, -1) for o in offs], -1), deg)
                field = lambda w, x, feats=feats: feats(x) @ w
                solve = lambda P, d, thr, alpha: _stlsq_global(P.reshape(-1, P.shape[-1]), d.reshape(-1, 1), thr, alpha)[:, 0]
                name = f"offsets {offs[0]}..{offs[-1]}, degree {deg}"
                _G[name] = dict(feats=feats, field=field, solve=solve, A0=feats(tr[4:ntr - 4][sr]), D0=D[sr], h=dt, sub=1,
                                U=U, dY=dY,
                                val=lambda w, field=field: float(np.mean((V.rk4_step(field, w, dt, 1)(tr[iv]) - tr[iv + 1]) ** 2)))
                fams.append(name)
        lib = "v3's site stencils (offsets -2..1 or -2..2, degree 2 or 3), one model shared by all sites"
    t0 = time.time()
    grid = _grid(fams)
    best = min(grid, key=lambda g: g["val"])
    step = V.rk4_step(_G[best["family"]]["field"], best["w"], dt, 1)
    te = tests.astype(np.float64); Ng = te.shape[-1]
    Xt, Yt = te[:, :-1].reshape(-1, Ng), te[:, 1:].reshape(-1, Ng)
    with np.errstate(all="ignore"):
        one = float(np.mean((step(Xt[::10]) - Yt[::10]) ** 2))
        vv = vpt(lambda s: step(s.astype(np.float64)), tests, lam, 1.0)
    return dict(library=lib, family=best["family"], threshold=best["threshold"], alpha=best["alpha"], terms=best["terms"],
                val=best["val"], kept=best["kept"], test_mse=one if np.isfinite(one) else None, vpt=vv,
                grid=[{k: v for k, v in g.items() if k != "w"} for g in grid], seconds=time.time() - t0)


def sindyi_sabra(seed, library):
    import hd_rule as V, shell as S, shell_hd as H, sindy_flows as SF
    from generator import deriv
    from vpt_eval import vpt
    trR, tests, lam, tr, te = flow_data("sabra", seed)
    ntr, N, h, r = int(0.9 * len(tr)), H.N, S.DT, 2
    rng = np.random.default_rng(0)
    rr = np.sort(rng.choice(ntr - 1, V.PICARD_ROWS, replace=False))
    iv = np.sort(rng.choice(np.arange(ntr, len(tr) - 1), 2000, replace=False))
    Dc = deriv(tr[:ntr], H.DTS)
    sr = np.sort(rng.choice(len(Dc), 20_000, replace=False))
    Xt, Yt = te[:, :-1].reshape(-1, N)[::5], te[:, 1:].reshape(-1, N)[::5]
    if library == "global":                                  # real coordinates, SINDy's library
        field = lambda w, x: SF.poly2(x) @ w
        _G["global"] = dict(feats=SF.poly2, field=field, solve=_stlsq_global, A0=SF.poly2(trR[4:ntr - 4][sr]),
                            D0=H.to_real(Dc[sr]), h=h, sub=H.EVERY, U=trR[rr], dY=trR[rr + 1] - trR[rr],
                            val=lambda w: float(np.mean((V.rk4_step(field, w, h, H.EVERY)(trR[iv]) - trR[iv + 1]) ** 2)))
        lib = "all monomials of degree <= 2 of the 32 real coordinates (561 terms), one model per coordinate"

        def make(w):
            st = V.rk4_step(field, w, h, H.EVERY)
            return lambda Uc: H.to_cplx(st(H.to_real(np.atleast_2d(np.asarray(Uc, np.complex128)))))
    else:                                                    # complex states, the noise-gated pool's per-shell stencil library
        feats = lambda u: H.poly(H.stencil(u, r), 2)
        field = lambda W, u: H.apply(W, u, r, 2)

        def solve(Psi, dY, thr, alpha):
            W = np.empty((N, Psi.shape[-1], 2))
            for n in range(N):
                W[n] = _stlsq_global(Psi[:, n], np.stack([dY[:, n].real, dY[:, n].imag], 1), thr, alpha)
            return W
        _G["local"] = dict(feats=feats, field=field, solve=solve, A0=feats(tr[4:ntr - 4][sr]), D0=Dc[sr], h=h, sub=H.EVERY,
                           U=tr[rr], dY=tr[rr + 1] - tr[rr],
                           val=lambda W: float(np.mean(H.to_real(V.rk4_step(field, W, h, H.EVERY)(tr[iv]) - tr[iv + 1]) ** 2)))
        lib = "v3's per-shell stencil (degree-2 polynomial of the radius-2 scale stencil), one model per shell"

        def make(W):
            st = V.rk4_step(field, W, h, H.EVERY)
            return lambda Uc: st(np.atleast_2d(np.asarray(Uc, np.complex128)))
    t0 = time.time()
    grid = _grid([library])
    best = min(grid, key=lambda g: g["val"])
    cst = make(best["w"])
    with np.errstate(all="ignore"):
        one = float(np.mean(H.to_real(cst(Xt) - Yt) ** 2))
        vv = vpt(H.real_step(cst), tests, lam, 1.0)
    return dict(library=lib, family=library, threshold=best["threshold"], alpha=best["alpha"], terms=best["terms"],
                val=best["val"], kept=best["kept"], test_mse=one if np.isfinite(one) else None, vpt=vv,
                grid=[{k: v for k, v in g.items() if k != "w"} for g in grid], seconds=time.time() - t0)


def sindyi_ks(seed):
    """PDE-FIND library fitted through one ETDRK4 step (Levenberg-Marquardt on 400 training snapshots, as the base pool/the noise-gated pool's KS
    generator), thresholded on the scaled coefficients and refitted until the support is stable."""
    import ks_hd as K, generator as Gn
    from scipy.optimize import least_squares
    from vpt_eval import vpt
    tr, tests, lam, _, _ = flow_data("ks", seed)
    ntr, dt, Ng = int(0.9 * len(tr)), 0.25, tr.shape[1]
    k = 2 * np.pi / K.L_ * np.fft.fftfreq(Ng, 1.0 / Ng); k[Ng // 2] = 0.0
    dk = lambda V, n: np.real(np.fft.ifft((1j * k) ** n * np.fft.fft(V, axis=-1), axis=-1))
    F = [("1", lambda V: np.ones_like(V)), ("u", lambda V: V), ("u^2", lambda V: V ** 2)]
    names = [(f, n) for f, _ in F for n in range(5)]
    lin = {("u", 0): 0, ("1", 1): 1, ("1", 2): 2, ("1", 3): 3, ("1", 4): 4}

    def feats(V):
        J = [dk(V, n) if n else V for n in range(5)]; Fv = {f: fn(V) for f, fn in F}
        return np.stack([Fv[f] * (J[n] if n else 1.0) for f, n in names], -1)

    def build(c):
        cd = dict(zip(names, c))
        lamk = sum(cd[t] * (1j * k) ** n for t, n in lin.items()).astype(np.complex128) + 0j
        nl = [(f, n, cd[(f, n)]) for f, n in names if (f, n) not in lin and cd[(f, n)] != 0]

        def Nfun(V):
            if not nl:
                return np.zeros_like(V)
            J = [dk(V, n) if n else V for n in range(5)]; Fv = {f: fn(V) for f, fn in F}
            return sum(cc * Fv[f] * (J[n] if n else 1.0) for f, n, cc in nl)
        return Gn.LearnedETD(lamk, Nfun, dt)
    rng = np.random.default_rng(0)
    it = np.sort(rng.choice(ntr - 1, 400, replace=False))
    iv = np.sort(rng.choice(np.arange(ntr, len(tr) - 1), 500, replace=False))
    D = Gn.deriv(tr[:ntr], dt)
    snap = np.sort(rng.choice(np.arange(4, ntr - 4), 3000, replace=False))
    A = feats(tr[snap]).reshape(-1, len(names)); y = D[snap - 4].reshape(-1)
    sx = np.sqrt(np.mean(A ** 2, 0)); sy = float(np.sqrt(np.mean(y ** 2)))
    c_deriv = np.linalg.lstsq(A / sx, y, rcond=None)[0] / sx            # the derivative fit, the start of every fit
    val = lambda c: float(np.mean((build(c).step(tr[iv]) - tr[iv + 1]) ** 2))
    t0 = time.time(); grid = []
    for thr in THRESHOLDS:
        for alpha in ALPHAS:
            act = np.ones(len(names), bool); c = c_deriv.copy()
            for _ in range(10):
                idx = np.flatnonzero(act)

                def resid(p):
                    cc = np.zeros(len(names)); cc[idx] = p
                    r = (build(cc).step(tr[it]) - tr[it + 1]).reshape(-1)
                    return np.concatenate([r, np.sqrt(alpha * len(r)) * p * sx[idx] / sy * np.sqrt(np.mean(r ** 2) + 1e-300)])
                with np.errstate(all="ignore"):
                    try:
                        sol = least_squares(resid, c[idx], method="lm", x_scale="jac", max_nfev=200)
                        c = np.zeros(len(names)); c[idx] = sol.x
                    except (ValueError, FloatingPointError, np.linalg.LinAlgError):
                        break
                keep = np.abs(c * sx / sy) >= thr
                keep[~act] = False
                if (keep == act).all() or not keep.any():
                    break
                act = keep; c[~act] = 0.0
            with np.errstate(all="ignore"):
                v = val(c)
            grid.append(dict(threshold=thr, alpha=alpha, val=v if np.isfinite(v) else float("inf"),
                             terms=int(np.count_nonzero(c)), coef={f"{f}*d{n}": float(w) for (f, n), w in zip(names, c) if w}))
    best = min(grid, key=lambda g: g["val"])
    cb = np.array([best["coef"].get(f"{f}*d{n}", 0.0) for f, n in names])
    integ = build(cb)
    te = tests.astype(np.float64)
    Xt, Yt = te[:, :-1].reshape(-1, Ng), te[:, 1:].reshape(-1, Ng)
    with np.errstate(all="ignore"):
        one = float(np.mean((integ.step(Xt[::50]) - Yt[::50]) ** 2))
        vv = vpt(lambda s: integ.step(s.astype(np.float64)), tests, lam, 1.0)
    return dict(library="PDE-FIND: {1, u, u^2} x {1, u_x, u_xx, u_xxx, u_xxxx} (15 terms)", family="pdefind",
                threshold=best["threshold"], alpha=best["alpha"], terms=best["terms"], val=best["val"],
                coefficients=best["coef"], test_mse=one if np.isfinite(one) else None, vpt=vv, grid=grid,
                seconds=time.time() - t0)


def run_sindyi(system, seed, library):
    t0 = time.time()
    if system == "ks":
        R = sindyi_ks(seed)
    elif system == "l96":
        R = sindyi_l96(seed, library)
    else:
        R = sindyi_sabra(seed, library)
    print(f"EXT4 sindyi {system} seed {seed} {library}: {R['terms']} terms, one-step {R['test_mse']}, VPT "
          f"{R['vpt']['mean']:.2f}", flush=True)
    write(dict(part="sindyi", system=system, seed=seed, library_kind=library, sindyi=R,
               lambda_per_step=v3_row(system, seed)["lambda_per_step"], seconds=time.time() - t0))


# ====================================================================== 2. grouped reservoir, closed-loop selection
GROUPS_RC = {"ks": (32, 8, 6), "l96": (20, 2, 2)}       # g groups of q sites, l neighbours on each side
RHOS, SIGMAS, RIDGES_RC = (0.1, 0.4, 0.6, 0.9, 1.2), (0.1, 0.5, 1.0), (1e-8, 1e-6, 1e-4, 1e-2, 1.0)
N_SEL, N_FINAL, MAX_ROWS = 2000, 6000, 200_000
if QUICK:
    RHOS, SIGMAS, RIDGES_RC, N_SEL, N_FINAL, MAX_ROWS = (0.6,), (0.5,), (1e-6, 1e-2), 200, 300, 20_000


class GroupReservoir:
    """Pathak et al. (2018): sparse random reservoir of mean degree 3, each node driven by one input, no leak; shared by
    the groups. State R (..., g, n), input U (..., g, n_in)."""
    def __init__(self, n_in, n, rho, sigma, seed=0):
        import scipy.sparse as sp
        from scipy.sparse.linalg import eigs
        rng = np.random.default_rng(seed)
        W = sp.random(n, n, density=3.0 / n, random_state=rng, data_rvs=lambda m: rng.uniform(-1, 1, m), format="csr")
        try:
            ev = float(np.abs(eigs(W, k=1, which="LM", return_eigenvectors=False, maxiter=5000, tol=1e-6)[0]))
        except Exception:
            ev = float(np.abs(np.linalg.eigvals(W.toarray())).max())
        self.Wt = (W * (rho / max(ev, 1e-12))).T.tocsr()
        self.idx, self.val, self.n = rng.integers(0, n_in, n), rng.uniform(-sigma, sigma, n), n

    def step(self, R, U):
        sh = R.shape
        return np.tanh((R.reshape(-1, self.n) @ self.Wt).reshape(sh) + U[..., self.idx] * self.val)

    @staticmethod
    def feats(R, U):
        R2 = R.copy(); R2[..., ::2] = R[..., ::2] ** 2
        return np.concatenate([np.ones(R.shape[:-1] + (1,)), U, R2], -1)


def _rc_setup(system, x_mu, x_sd):
    g, q, l = GROUPS_RC[system]
    def gin(X):          # (..., Ng) -> inputs (..., g, q + 2l), normalised
        Ng = X.shape[-1]
        idx = (np.arange(g)[:, None] * q + np.arange(-l, q + l)[None, :]) % Ng
        return (X[..., idx] - x_mu) / x_sd
    def gout(X):         # (..., Ng) -> targets (..., g, q), normalised
        return (X.reshape(X.shape[:-1] + (g, q)) - x_mu) / x_sd
    return g, q, l, gin, gout


def _rc_train(system, tr, n_tr, n, rho, sigma, x_mu, x_sd):
    """Teacher-forced drive over tr[:n_tr]; normal equations of the readout on at most MAX_ROWS (step, group) rows."""
    g, q, l, gin, gout = _rc_setup(system, x_mu, x_sd)
    m = GroupReservoir(q + 2 * l, n, rho, sigma)
    rng = np.random.default_rng(0)
    keep = min(1.0, MAX_ROWS / max(1, (n_tr - 1 - WARM) * g))
    R = np.zeros((g, n)); p = 1 + q + 2 * l + n
    G, b, Fb, Yb = np.zeros((p, p)), np.zeros((p, q)), [], []
    for t in range(n_tr - 1):
        U = gin(tr[t]); R = m.step(R, U)
        if t < WARM:
            continue
        sel = rng.uniform(size=g) < keep
        if sel.any():
            Fb.append(GroupReservoir.feats(R, U)[sel]); Yb.append(gout(tr[t + 1])[sel])
        if len(Fb) >= 200 or (t == n_tr - 2 and Fb):
            F, Y = np.concatenate(Fb), np.concatenate(Yb); G += F.T @ F; b += F.T @ Y; Fb, Yb = [], []
    return m, G, b


def _rc_solve(G, b, ridge):
    return np.linalg.solve(G + ridge * np.trace(G) / len(G) * np.eye(len(G)), b)


def _rc_forecast(system, m, Wo, hist, n_steps, x_mu, x_sd):
    """hist (n, WARM + 1, Ng): drive with hist[:, :WARM], then closed loop from hist[:, WARM]; returns (n, n_steps, Ng)."""
    g, q, l, gin, gout = _rc_setup(system, x_mu, x_sd)
    n = len(hist)
    R = np.zeros((n, g, m.n))
    for t in range(WARM):
        R = m.step(R, gin(hist[:, t]))
    x, out = hist[:, WARM].astype(np.float64), np.empty((n, n_steps, hist.shape[-1]))
    with np.errstate(all="ignore"):
        for s in range(n_steps):
            U = gin(x); R = m.step(R, U)
            x = (GroupReservoir.feats(R, U) @ Wo).reshape(n, -1) * x_sd + x_mu
            x = np.where(np.isfinite(x), np.clip(x, -1e6, 1e6), 0.0).astype(np.float32).astype(np.float64)
            out[:, s] = x
    return out


def _val_starts(tr, n_tr, n_steps):
    lo, hi = n_tr, len(tr) - WARM - n_steps - 1
    return np.linspace(lo, max(lo, hi), N_VAL_FC).astype(int)


def run_resv(system, seed):
    from vpt_eval import vpt
    t0 = time.time()
    tr, tests, lam, _, _ = flow_data(system, seed)
    n_tr = int(0.9 * len(tr))
    x_mu, x_sd = float(tr[:n_tr].mean()), float(tr[:n_tr].std())
    spl = 1.0 / lam
    n_steps = int(np.ceil(VAL_LT * spl))
    st = _val_starts(tr, n_tr, n_steps)
    hist = np.stack([tr[s:s + WARM + 1] for s in st])
    true = np.stack([tr[s + WARM + 1:s + WARM + 1 + n_steps] for s in st])
    sigma = float(tr[:n_tr].std())

    def val_vt(m, Wo):
        return float(valid_time(_rc_forecast(system, m, Wo, hist, n_steps, x_mu, x_sd), true, sigma, spl).mean())
    grid, best = [], None
    for rho in RHOS:
        for sig in SIGMAS:
            m, G, b = _rc_train(system, tr, n_tr, N_SEL, rho, sig, x_mu, x_sd)
            for ridge in RIDGES_RC:
                try:
                    Wo = _rc_solve(G, b, ridge)
                except np.linalg.LinAlgError:
                    continue
                v = val_vt(m, Wo)
                grid.append(dict(rho=rho, sigma=sig, ridge=ridge, val_vt=v))
                print(f"  resv {system} {seed} rho {rho} sigma {sig} ridge {ridge:g}: validation valid time {v:.2f}", flush=True)
                if best is None or v > best[0]:
                    best = (v, dict(rho=rho, sigma=sig, ridge=ridge))
    prm = best[1]

    def score(n):
        m, G, b = _rc_train(system, tr, n_tr, n, prm["rho"], prm["sigma"], x_mu, x_sd)
        Wo = _rc_solve(G, b, prm["ridge"])
        g, q, l, gin, gout = _rc_setup(system, x_mu, x_sd)
        te = tests.astype(np.float64)
        nt, T, d = te.shape
        R = np.zeros((nt, g, n)); se, cnt = 0.0, 0
        for t in range(T - 1):
            U = gin(te[:, t]); R = m.step(R, U)
            if t >= WARM:
                P = (GroupReservoir.feats(R, U) @ Wo).reshape(nt, -1) * x_sd + x_mu
                se += float(np.sum((P - te[:, t + 1]) ** 2)); cnt += nt * d
        st_ = {"R": None}
        R0 = np.zeros((nt, g, n))
        for t in range(WARM):
            R0 = m.step(R0, gin(te[:, t]))
        st_["R"] = R0

        def step(x):
            U = gin(x.astype(np.float64)); st_["R"] = m.step(st_["R"], U)
            return (GroupReservoir.feats(st_["R"], U) @ Wo).reshape(len(x), -1) * x_sd + x_mu
        with np.errstate(all="ignore"):
            vv = vpt(step, tests[:, WARM:], lam, 1.0)
        return dict(n_res=n, val_vt=val_vt(m, Wo), test_mse=se / cnt, vpt=vv)
    s_sel = score(N_SEL)
    s_fin = score(N_FINAL)
    chosen = s_fin if s_fin["val_vt"] >= s_sel["val_vt"] else s_sel
    print(f"EXT4 resv {system} seed {seed}: {prm}; {N_SEL} nodes VPT {s_sel['vpt']['mean']:.2f}, {N_FINAL} nodes VPT "
          f"{s_fin['vpt']['mean']:.2f}; chosen {chosen['n_res']}", flush=True)
    write(dict(part="resv", system=system, seed=seed, groups=GROUPS_RC[system], params=prm, grid=grid,
               resv_sel=s_sel, resv_final=s_fin, chosen_nodes=chosen["n_res"], lambda_per_step=lam, vpt_start=WARM,
               seconds=time.time() - t0))


# ====================================================================== 3. TimeGS on the flows
TIMEGS_COMMIT = "b794d5bd096742f5186b74e1ac3af2933cff8791"
TG_LENGTHS, MAX_WIN, MAX_VAL_WIN = (96, 24), 8000, 2000
if QUICK:
    TG_LENGTHS, MAX_WIN, MAX_VAL_WIN = (24,), 64, 64


def timegs_dir():
    d = os.environ.get("TIMEGS_DIR") or os.path.join(os.path.expanduser("~"), "cgs_runs", "TimeGS")
    if not os.path.exists(os.path.join(d, "models", "TimeGS.py")):
        import subprocess
        subprocess.run(["git", "clone", "-q", "https://github.com/yixinwang1/TimeGS.git", d], check=True)
    import subprocess
    subprocess.run(["git", "-C", d, "checkout", "-q", TIMEGS_COMMIT], check=True)
    return d


def timegs_args(tg, enc_in, pred_len):
    """run.py's argument parser (only its argparse section, so that no data code is imported), fed the first run.py
    call of the authors' ETTh1 script with its shell variables filled in, then our channel count and forecast length."""
    import argparse, shlex
    src = open(os.path.join(tg, "run.py")).read()
    a, b = src.index("parser = argparse.ArgumentParser"), src.index("args = parser.parse_args()")
    body = "\n".join(l[4:] if l.startswith("    ") else l for l in src[a:b].splitlines())
    ns = {"argparse": argparse}
    exec(body, ns)
    sh = open(os.path.join(tg, "scripts", "long_term_forecast", "ETTh1.sh")).read()
    var = dict(re.findall(r"^(\w+)=(\S+)\s*$", sh, re.M))
    block = sh[sh.index("python -u run.py"):]
    block = block[:block.index("\n\n")] if "\n\n" in block else block
    block = re.sub(r"\$\{?(\w+)\}?", lambda m: var.get(m.group(1), m.group(0)), block.replace("\\\n", " "))
    toks = shlex.split(block)[3:]
    over = {"--enc_in": str(enc_in), "--dec_in": str(enc_in), "--c_out": str(enc_in), "--pred_len": str(pred_len),
            "--features": "M", "--data": "chaos", "--model_id": "flow"}
    out, i = [], 0
    while i < len(toks):
        k = toks[i]
        if i + 1 < len(toks) and not toks[i + 1].startswith("--"):
            out += [k, over.pop(k, toks[i + 1])]; i += 2
        else:
            out.append(k); i += 1
    for k, v in over.items():
        out += [k, v]
    return ns["parser"].parse_args(out), out


def run_timegs(system, seed):
    import torch
    tg = timegs_dir()
    sys.path.insert(0, tg)
    from models.TimeGS import Model
    from utils.losses import mse_mae_loss
    t0 = time.time()
    tr, tests, lam, _, _ = flow_data(system, seed)
    if QUICK:
        tests = tests[:4, :300]
    n_tr = int(0.9 * len(tr)); d = tr.shape[1]
    mu, sd = tr[:n_tr].mean(0), tr[:n_tr].std(0) + 1e-12      # Dataset_Custom's StandardScaler on the training part
    Z = ((tr - mu) / sd).astype(np.float32)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(int(os.environ.get("EXT4_TORCH_THREADS", "8")))   # CPU only; the BLAS default above is 1
    # TimeGS is channel-independent: a batch of B windows of C channels is B*C series through its image encoder, which
    # does not fit in a 16 GB GPU for KS (C = 256) at B = 32. The batch of 32 windows is therefore processed in
    # micro-batches whose gradients are accumulated (each weighted by its share of the batch), which gives the same
    # gradient as the whole batch; forecasts without gradients are chunked the same way.
    MICRO = max(1, int(os.environ.get("EXT4_SERIES_PER_PASS", "1024")) // d)

    def fwd(model, x):
        with torch.no_grad():
            return torch.cat([model(x[i:i + 2 * MICRO]) for i in range(0, len(x), 2 * MICRO)], 0)
    torch.manual_seed(2); np.random.seed(2)                  # run.py's default seed
    spl = 1.0 / lam
    n_steps = int(np.ceil(VAL_LT * spl))
    vst = _val_starts(tr, n_tr, n_steps)

    def forecast(model, args, hist, n):
        """hist (B, >= seq_len, d) normalised; closed loop in blocks of pred_len; returns (B, n, d) normalised."""
        L, P = args.seq_len, args.pred_len
        buf = torch.tensor(hist[:, -L:], dtype=torch.float32, device=dev)
        outs = []
        with torch.no_grad():
            while sum(o.shape[1] for o in outs) < n:
                y = fwd(model, buf)[:, -P:, :]
                y = torch.nan_to_num(y, nan=0.0, posinf=1e3, neginf=-1e3).clamp(-1e3, 1e3)
                outs.append(y); buf = torch.cat([buf, y], 1)[:, -L:]
        return torch.cat(outs, 1)[:, :n].cpu().numpy().astype(np.float64)

    def val_vt(model, args):
        hist = np.stack([Z[s + WARM + 1 - args.seq_len:s + WARM + 1] for s in vst])
        pred = forecast(model, args, hist, n_steps) * sd + mu
        true = np.stack([tr[s + WARM + 1:s + WARM + 1 + n_steps] for s in vst])
        return float(valid_time(pred, true, float(tr[:n_tr].std()), spl).mean())

    fits = []
    for P in TG_LENGTHS:
        args, argv = timegs_args(tg, d, P)
        args.device, args.multi_gpu = dev, False
        L = args.seq_len
        model = Model(args).float().to(dev)
        opt = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
        crit = mse_mae_loss(args.mse_weight)
        starts_tr = np.arange(0, n_tr - L - P + 1)
        starts_va = np.arange(n_tr, len(Z) - L - P + 1)
        rng = np.random.default_rng(2)
        sva = rng.choice(starts_va, min(MAX_VAL_WIN, len(starts_va)), replace=False)
        best_loss, best_state, bad, hist_ = float("inf"), None, 0, []
        for epoch in range(args.train_epochs):
            model.train()
            ep = rng.choice(starts_tr, min(MAX_WIN, len(starts_tr)), replace=False)
            for i in range(0, len(ep), args.batch_size):
                s = ep[i:i + args.batch_size]
                x = torch.tensor(np.stack([Z[j:j + L] for j in s]), device=dev)
                y = torch.tensor(np.stack([Z[j + L:j + L + P] for j in s]), device=dev)
                opt.zero_grad()
                for i0 in range(0, len(x), MICRO):
                    xm, ym = x[i0:i0 + MICRO], y[i0:i0 + MICRO]
                    (crit(model(xm)[:, -P:, :], ym) * (len(xm) / len(x))).backward()
                opt.step()
            model.eval(); vl = []
            with torch.no_grad():
                for i in range(0, len(sva), args.batch_size):
                    s = sva[i:i + args.batch_size]
                    x = torch.tensor(np.stack([Z[j:j + L] for j in s]), device=dev)
                    y = torch.tensor(np.stack([Z[j + L:j + L + P] for j in s]), device=dev)
                    vl.append(float(crit(fwd(model, x)[:, -P:, :], y)))
            vloss = float(np.mean(vl)); hist_.append(vloss)
            print(f"  timegs {system} {seed} P {P} epoch {epoch + 1}: validation loss {vloss:.4e}", flush=True)
            if vloss < best_loss:                             # utils.tools.EarlyStopping (delta 0)
                best_loss, bad = vloss, 0
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            else:
                bad += 1
                if bad >= args.patience:
                    break
            if args.lradj == "type1":                         # utils.tools.adjust_learning_rate(epoch + 1)
                for g_ in opt.param_groups:
                    g_["lr"] = args.learning_rate * 0.5 ** epoch
        model.load_state_dict(best_state); model.eval()
        fits.append(dict(P=P, model=model, args=args, argv=argv, val_loss=best_loss, loss_hist=hist_, val_vt=val_vt(model, args)))
        print(f"  timegs {system} {seed} P {P}: validation valid time {fits[-1]['val_vt']:.2f}", flush=True)
    res = dict(part="timegs", system=system, seed=seed, timegs_commit=TIMEGS_COMMIT, device=str(dev), lambda_per_step=lam,
               vpt_start=WARM, max_windows_per_epoch=MAX_WIN)
    te = tests.astype(np.float64); nt, T, _ = te.shape
    Zt = ((te - mu) / sd).astype(np.float32)
    sigma = float(te[:, WARM:].reshape(-1, d).std())
    for f in fits:
        model, args, L, P = f["model"], f["args"], f["args"].seq_len, f["P"]
        pos = np.arange(WARM, T - 1, 10)
        se, cnt = 0.0, 0
        with torch.no_grad():
            for t in pos:
                x = torch.tensor(Zt[:, t + 1 - L:t + 1], device=dev)
                y1 = fwd(model, x)[:, -P, :].cpu().numpy().astype(np.float64) * sd + mu
                se += float(np.sum((y1 - te[:, t + 1]) ** 2)); cnt += nt * d
        pred = forecast(model, args, Zt[:, WARM + 1 - L:WARM + 1], T - 1 - WARM) * sd + mu
        vt = valid_time(pred, te[:, WARM + 1:], sigma, spl)
        res[f"timegs_P{P}"] = dict(val_vt=f["val_vt"], val_loss=f["val_loss"], loss_hist=f["loss_hist"], test_mse=se / cnt,
                                   vpt=dict(mean=float(vt.mean()), std=float(vt.std()), median=float(np.median(vt)),
                                            n_traj=nt, eps=0.5, per_traj=vt.tolist()), argv=f["argv"])
    best = max(fits, key=lambda f: f["val_vt"])
    res["chosen_P"] = best["P"]; res["seconds"] = time.time() - t0
    print(f"EXT4 timegs {system} seed {seed}: " + "  ".join(f"P {f['P']} VPT {res[f'timegs_P{f[chr(80)]}']['vpt']['mean']:.2f}"
                                                         for f in fits) + f"; chosen P {best['P']}", flush=True)
    write(res)


if __name__ == "__main__":
    a = sys.argv[1:]
    if QUICK:
        import hd_rule as _V
        _V.PICARD_ROWS, _V.PICARD_ITERS = 2000, 3
        OUT = os.path.join(os.environ.get("TMPDIR", "/tmp"), "ext4_quick.jsonl")
    if a[0] == "sindyi":
        run_sindyi(a[1], int(a[2]), a[3] if len(a) > 3 else "pdefind")
    elif a[0] == "resv":
        run_resv(a[1], int(a[2]))
    elif a[0] == "timegs":
        run_timegs(a[1], int(a[2]))
