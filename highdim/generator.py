"""Generator (vector-field) learning for lattice flows.

Lorenz-96 (one RK4 step of dt = 0.01 per sample): the time derivative of every site is estimated from the series by the
8th-order central difference; a shared scalar field f(stencil) is fitted to it (HD-CGS's validated polynomial trend on
the stencil, plus a splat field on its residual when that lowers the validation error); forecasts step the learned
field with RK4 (dt = 0.01). Scores as ks_hd.py: one-step test MSE and VPT (eps = 0.5).

Kuramoto-Sivashinsky (ETDRK4, dt = 0.25 per sample): u_t from the same time differences, regressed on a local linear
operator (spatial derivatives up to order 6: its symbol is a polynomial in k, so fitting the well-sampled large scales
fixes how the fine scales are damped) and a local quadratic of the jet (u, u_x, u_xx, u_xxx); stepped with ETDRK4 using
the learned symbol, as the true solver steps the true one.

    python highdim/generator.py l96|ks      -> highdim/results/generator.jsonl
"""
import os as _os, sys as _sys
_sys.path += [_os.path.normpath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", _d)) for _d in ('src',)]
import os, sys, json, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.dirname(HERE), HERE]
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import numpy as np
import ks_hd as K
import chaos_data_extra as E
from gscn import fit_trend, fit_splat_field
from bench_common import GSCN_CONFIG
from vpt_eval import vpt

OUT = os.path.join(HERE, "results", "generator.jsonl")
FD8 = np.array([1 / 280, -4 / 105, 1 / 5, -4 / 5, 0, 4 / 5, -1 / 5, 4 / 105, -1 / 280])


def deriv(S, dt):
    """8th-order central difference along time (rows); returns derivatives at rows 4..T-5."""
    T = len(S)
    return sum(c * S[4 + o:T - 4 + o] for c, o in zip(FD8, range(-4, 5)) if c) / dt


def l96(max_rows=200_000):
    K.SYSTEM = "l96"
    tr, tests = K.load(0)
    ntr = int(0.9 * len(tr)); dt = 0.01
    lam = E.lyapunov_lattice(K.exact_step(), tr[-1], n_steps=4000)
    te = tests.astype(np.float64)
    R = dict(system="l96", seed=0, lambda_per_step=lam, variants={})
    for offs in ((-2, -1, 0, 1), (-2, -1, 0, 1, 2)):
        cols = [K.OFFS.index(o) for o in offs]
        D, Dv = deriv(tr[:ntr], dt), deriv(tr[ntr:], dt)
        X = K.stencil(tr[4:ntr - 4]).reshape(-1, len(K.OFFS))[:, cols]; y = D.reshape(-1)
        Xv = K.stencil(tr[ntr + 4:len(tr) - 4]).reshape(-1, len(K.OFFS))[:, cols]; yv = Dv.reshape(-1)
        rng = np.random.default_rng(0)
        if len(X) > max_rows:
            s = np.sort(rng.choice(len(X), max_rows, replace=False)); X, y = X[s], y[s]
        if len(Xv) > max_rows // 4:
            s = np.sort(rng.choice(len(Xv), max_rows // 4, replace=False)); Xv, yv = Xv[s], yv[s]
        t0 = time.time()
        v, dg, pr = fit_trend(X, y, Xv, yv, log=lambda s: None)
        models = {"poly": (pr.predict, v, dict(degree=dg))}
        f = fit_splat_field(X, y, Xv, yv, GSCN_CONFIG["rounds"], GSCN_CONFIG["Kmax"], lambda s: None, solver="auto")
        vs = float(np.mean((np.asarray(f.predict(Xv)).reshape(-1) - yv) ** 2))
        models["splat"] = (lambda Z, f=f: np.asarray(f.predict(Z)).reshape(-1), vs, dict(splats=len(f.mu)))
        for name, (fp, val, info) in models.items():
            def field(x, fp=fp):
                return np.asarray(fp(K.stencil(x).reshape(-1, len(K.OFFS))[:, cols])).reshape(x.shape)

            def step(x, h=dt, field=field):
                x = np.asarray(x, np.float64)
                k1 = field(x); k2 = field(x + 0.5 * h * k1); k3 = field(x + 0.5 * h * k2); k4 = field(x + h * k3)
                return x + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
            Xt, Yt = te[:, :-1].reshape(-1, te.shape[-1]), te[:, 1:].reshape(-1, te.shape[-1])
            one = float(np.mean((step(Xt) - Yt) ** 2))
            vv = vpt(lambda s: step(s.astype(np.float64)), tests, lam, 1.0)
            key = f"gen_{name}_r{len(offs)}"
            R["variants"][key] = dict(offsets=list(offs), val_field_mse=val, test_mse=one, vpt=vv, seconds=time.time() - t0, **info)
            print(f"L96 generator {key}: field val {val:.2e}  one-step test {one:.2e}  VPT {vv['mean']:.2f} +- {vv['std']:.2f}", flush=True)
    with open(OUT, "a") as fh:
        fh.write(json.dumps(R) + "\n")


class LearnedETD:
    """ETDRK4 (Kassam & Trefethen) for u_t = L u + N(u) with a learned linear symbol lam(k) and a learned local N."""
    def __init__(self, lam, N, dt, M=32):
        self.N, self.dt = N, dt
        self.E, self.E2 = np.exp(dt * lam), np.exp(dt * lam / 2)
        r = np.exp(1j * np.pi * (np.arange(1, M + 1) - 0.5) / M)
        LR = dt * lam[:, None] + r[None, :]
        self.Q = dt * np.mean((np.exp(LR / 2) - 1) / LR, axis=1)
        self.f1 = dt * np.mean((-4 - LR + np.exp(LR) * (4 - 3 * LR + LR ** 2)) / LR ** 3, axis=1)
        self.f2 = dt * np.mean((2 + LR + np.exp(LR) * (-2 + LR)) / LR ** 3, axis=1)
        self.f3 = dt * np.mean((-4 - 3 * LR - LR ** 2 + np.exp(LR) * (4 - LR)) / LR ** 3, axis=1)

    def step(self, u):
        Nf = lambda v: np.fft.fft(self.N(np.real(np.fft.ifft(v, axis=-1))), axis=-1)
        v = np.fft.fft(u, axis=-1)
        Nv = Nf(v); a = self.E2 * v + self.Q * Nv
        Na = Nf(a); b = self.E2 * v + self.Q * Na
        Nb = Nf(b); c = self.E2 * a + self.Q * (2 * Nb - Nv)
        Nc = Nf(c)
        v = self.E * v + Nv * self.f1 + 2 * (Na + Nb) * self.f2 + Nc * self.f3
        return np.real(np.fft.ifft(v, axis=-1))


def ks(max_rows=400_000, lin_order=6, jet=3):
    """KS: u_t (8th-order central difference in time) regressed on a local linear operator (spatial derivatives of
    orders 0..lin_order, i.e. a symbol polynomial in k) and a local quadratic of the jet (u, u_x, ..., d^jet u);
    stepped with ETDRK4 using the learned symbol, so the fine scales are damped by the learned operator itself."""
    K.SYSTEM = "ks"
    tr, tests = K.load(0)
    ntr, dt, Ng = int(0.9 * len(tr)), 0.25, tr.shape[1]
    k = 2 * np.pi / K.L_ * np.fft.fftfreq(Ng, 1.0 / Ng); k[Ng // 2] = 0.0
    lam_true = E.lyapunov_lattice(K.exact_step(), tr[-1], n_steps=4000)
    dk = lambda U, n: np.real(np.fft.ifft((1j * k) ** n * np.fft.fft(U, axis=-1), axis=-1))
    def features(U):
        lin = [dk(U, n) for n in range(lin_order + 1)]
        J = lin[:jet + 1]
        quad = [J[i] * J[j] for i in range(len(J)) for j in range(i, len(J))]
        return lin, quad
    def design(S):
        lin, quad = features(S)
        return np.stack([f.reshape(-1) for f in lin + quad], 1)
    rng = np.random.default_rng(0)
    idx = np.sort(rng.choice(np.arange(4, ntr - 4), max_rows // Ng, replace=False))
    Ut = deriv(tr[:ntr], dt)[idx - 4]
    A = design(tr[idx]); y = Ut.reshape(-1)
    iv = np.arange(ntr + 4, len(tr) - 4, 7)
    Av, yv = design(tr[iv]), deriv(tr[ntr:], dt)[iv - ntr - 4].reshape(-1)
    R = dict(system="ks", seed=0, lambda_per_step=lam_true, variants={})
    te = tests.astype(np.float64)
    for ridge in (0.0, 1e-10, 1e-8, 1e-6):
        G = A.T @ A; G[np.diag_indices_from(G)] += ridge * np.trace(G) / len(G)
        w = np.linalg.solve(G, A.T @ y)
        val = float(np.mean((Av @ w - yv) ** 2))
        nl = lin_order + 1
        lam = sum(w[n] * (1j * k) ** n for n in range(nl))
        wq = w[nl:]
        def Nfun(U, wq=wq):
            _, quad = features(U)
            return sum(c * q for c, q in zip(wq, quad))
        integ = LearnedETD(lam, Nfun, dt)
        Xt, Yt = te[:, :-1].reshape(-1, Ng), te[:, 1:].reshape(-1, Ng)
        one = float(np.mean((integ.step(Xt[::50]) - Yt[::50]) ** 2))
        vv = vpt(lambda s: integ.step(s.astype(np.float64)), tests, lam_true, 1.0)
        key = f"etd_lin{lin_order}_jet{jet}_ridge{ridge:g}"
        R["variants"][key] = dict(val_ut_mse=val, test_mse=one, vpt=vv, max_growth=float(np.max(np.real(lam))),
                                  coef_linear=np.real(w[:nl]).tolist(), coef_quad=np.real(wq).tolist())
        print(f"KS generator {key}: u_t val {val:.2e}  one-step test {one:.2e}  VPT {vv['mean']:.2f} +- {vv['std']:.2f}  "
              f"max Re(lam) {np.max(np.real(lam)):.3f}  lin coef {np.round(np.real(w[:nl]), 4).tolist()}", flush=True)
    with open(OUT, "a") as fh:
        fh.write(json.dumps(R) + "\n")


def ks_consistent(n_fit=400, jet=1, lin_order=4, seed=0):
    """KS generator fitted THROUGH the integrator: the symbol coefficients (orders 0..lin_order) and the local quadratic
    of the jet are chosen so that one learned ETDRK4 step reproduces the next snapshot (least squares over n_fit
    training snapshots, Gauss-Newton from the finite-difference fit). Validation snapshots decide among variants."""
    from scipy.optimize import least_squares
    K.SYSTEM = "ks"
    tr, tests = K.load(seed)
    ntr, dt, Ng = int(0.9 * len(tr)), 0.25, tr.shape[1]
    k = 2 * np.pi / K.L_ * np.fft.fftfreq(Ng, 1.0 / Ng); k[Ng // 2] = 0.0
    lam_true = E.lyapunov_lattice(K.exact_step(), tr[-1], n_steps=4000)
    dk = lambda U, n: np.real(np.fft.ifft((1j * k) ** n * np.fft.fft(U, axis=-1), axis=-1))
    nl, nq = lin_order + 1, (jet + 1) * (jet + 2) // 2

    def build(p):
        lam = sum(p[n] * (1j * k) ** n for n in range(nl))
        wq = p[nl:]
        def Nfun(U):
            J = [dk(U, n) for n in range(jet + 1)]
            return sum(c * J[i] * J[j] for c, (i, j) in zip(wq, [(i, j) for i in range(jet + 1) for j in range(i, jet + 1)]))
        return LearnedETD(lam, Nfun, dt)
    rng = np.random.default_rng(seed)
    it = np.sort(rng.choice(ntr - 1, n_fit, replace=False))
    iv = np.arange(ntr, len(tr) - 1, 25)
    def resid(p, I):
        return (build(p).step(tr[I]) - tr[I + 1]).reshape(-1)
    p0 = np.zeros(nl + nq); p0[2], p0[4] = -0.9, -0.9  # (1j k)^2 = -k^2: coefficient -1 gives +k^2 growth, as a start
    sol = least_squares(resid, p0, args=(it,), method="lm", x_scale="jac", max_nfev=200)
    integ = build(sol.x)
    val = float(np.mean(resid(sol.x, iv) ** 2))
    te = tests.astype(np.float64)
    Xt, Yt = te[:, :-1].reshape(-1, Ng), te[:, 1:].reshape(-1, Ng)
    one = float(np.mean((integ.step(Xt[::50]) - Yt[::50]) ** 2))
    vv = vpt(lambda s: integ.step(s.astype(np.float64)), tests, lam_true, 1.0)
    print(f"KS consistent lin{lin_order} jet{jet}: one-step val {val:.2e}  test {one:.2e}  VPT {vv['mean']:.2f} +- {vv['std']:.2f}  "
          f"coef {np.round(sol.x, 4).tolist()}", flush=True)
    return dict(lin_order=lin_order, jet=jet, val=val, test_mse=one, vpt=vv, coef=sol.x.tolist())


def climate_stats(traj, k_spec=None):
    """Long-run statistics of a free run (T, N): pooled site values, mean spatial power spectrum, site autocorrelation."""
    vals = traj.reshape(-1)
    P = (np.abs(np.fft.rfft(traj - traj.mean(), axis=1)) ** 2).mean(0)
    x = traj - traj.mean(0)
    ac = np.array([np.mean(x[:len(x) - l] * x[l:]) for l in range(0, 201, 5)]) / np.mean(x * x)
    return vals, P, ac


def compare(a, b):
    from scipy.stats import wasserstein_distance
    (va, Pa, aa), (vb, Pb, ab) = a, b
    rng = np.random.default_rng(0)
    sa, sb = rng.choice(va, 200_000), rng.choice(vb, 200_000)
    keep = Pb > 1e-6 * Pb.max()  # wavenumbers carrying the field's energy
    return dict(wasserstein=float(wasserstein_distance(sa, sb)), mean_diff=float(va.mean() - vb.mean()),
                std_ratio=float(va.std() / vb.std()),
                spectrum_log10_err=float(np.median(np.abs(np.log10(Pa[keep] / Pb[keep])))),
                acf_rmse=float(np.sqrt(np.mean((aa - ab) ** 2))))


def climate(system, T=20_000):
    """Long free runs of the learned generator (and the one-step stencil polynomial) against the exact solver, from the
    training series' last state; a second exact run from a perturbed start gives the statistics' own sampling floor."""
    K.SYSTEM = system
    tr, tests = K.load(0)
    ntr = int(0.9 * len(tr)); exact = K.exact_step()
    def run(step, x0):
        out = np.empty((T, len(x0))); x = x0.copy()
        for i in range(T):
            x = step(x); x = np.where(np.isfinite(x), x, np.nan)
            out[i] = x
            if not np.isfinite(x).all():
                return out[:i]
        return out
    x0 = tr[-1].astype(np.float64)
    truth = run(exact, x0)
    ref = run(exact, x0 + 1e-6 * np.random.default_rng(1).standard_normal(len(x0)))
    S_truth = climate_stats(truth)
    R = dict(system=system, seed=0, T=T, models={"exact_second_run": compare(climate_stats(ref), S_truth)})
    models = {}
    if system == "l96":
        cols = [K.OFFS.index(o) for o in (-2, -1, 0, 1)]
        D = deriv(tr[:ntr], 0.01)
        X = K.stencil(tr[4:ntr - 4]).reshape(-1, len(K.OFFS))[:, cols]; y = D.reshape(-1)
        Dv = deriv(tr[ntr:], 0.01); Xv = K.stencil(tr[ntr + 4:len(tr) - 4]).reshape(-1, len(K.OFFS))[:, cols]; yv = Dv.reshape(-1)
        s = np.sort(np.random.default_rng(0).choice(len(X), 200_000, replace=False))
        _, _, pr = fit_trend(X[s], y[s], Xv[::8], yv[::8], log=lambda s_: None)
        field = lambda x: np.asarray(pr.predict(K.stencil(x).reshape(-1, len(K.OFFS))[:, cols])).reshape(x.shape)
        def gstep(x, h=0.01):
            k1 = field(x); k2 = field(x + 0.5 * h * k1); k3 = field(x + 0.5 * h * k2); k4 = field(x + h * k3)
            return x + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        models["generator"] = gstep
    else:
        fit = ks_consistent(jet=1, lin_order=4)
        Ng = tr.shape[1]; k = 2 * np.pi / K.L_ * np.fft.fftfreq(Ng, 1.0 / Ng); k[Ng // 2] = 0.0
        p = np.array(fit["coef"]); lam = sum(p[n] * (1j * k) ** n for n in range(5))
        dk = lambda U, n: np.real(np.fft.ifft((1j * k) ** n * np.fft.fft(U, axis=-1), axis=-1))
        def Nfun(U, wq=p[5:]):
            J = [dk(U, 0), dk(U, 1)]
            return wq[0] * J[0] * J[0] + wq[1] * J[0] * J[1] + wq[2] * J[1] * J[1]
        models["generator"] = LearnedETD(lam, Nfun, 0.25).step
    # the one-step stencil polynomial (local NG-RC), radius 4, for comparison
    X1, y1 = K.rows(tr[:ntr], 200_000, 0); Xv1, yv1 = K.rows(tr[ntr:], 50_000, 1)
    c4 = [K.OFFS.index(o) for o in range(-4, 5)]
    _, _, p1 = fit_trend(X1[:, c4], y1, Xv1[:, c4], yv1, log=lambda s_: None)
    models["one_step_polynomial"] = lambda x: x + np.asarray(p1.predict(K.stencil(x).reshape(-1, len(K.OFFS))[:, c4])).reshape(x.shape)
    for name, st in models.items():
        traj = run(st, x0)
        if len(traj) < T:
            R["models"][name] = dict(diverged_after_steps=int(len(traj)))
            print(f"{system} climate {name}: DIVERGED after {len(traj)} steps", flush=True)
            continue
        R["models"][name] = compare(climate_stats(traj), S_truth)
        print(f"{system} climate {name}: {R['models'][name]}", flush=True)
    print(f"{system} climate exact second run (sampling floor): {R['models']['exact_second_run']}", flush=True)
    with open(OUT.replace("generator.jsonl", "climate.jsonl"), "a") as fh:
        fh.write(json.dumps(R) + "\n")


if __name__ == "__main__":
    a = sys.argv[1]
    if a == "climate":
        climate(sys.argv[2])
    elif a == "ks_consistent":
        r = ks_consistent(jet=int(sys.argv[2]) if len(sys.argv) > 2 else 1)
        with open(OUT, "a") as fh:
            fh.write(json.dumps(dict(system="ks", seed=0, variant="consistent", **r)) + "\n")
    else:
        {"l96": l96, "ks": ks}[a]()
