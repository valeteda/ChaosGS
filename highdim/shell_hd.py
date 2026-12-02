"""HD-CGS on the Sabra shell model of turbulence (shell.py): Navier-Stokes reduced to 16 complex shell velocities,
each coupled to its two nearest neighbours in scale on either side.

Data: one trajectory per seed, sampled every 0.01 time units (10 integrator steps); 2e5 training samples (last 10%
validation); 40 test trajectories of 3000 samples (about 21 Lyapunov times) from an independent run. States are real vectors (Re u, Im u).

Models (every choice on validation):
  exact      the integrator itself (float64), the reference.
  generator  HD-CGS generator mode, as for Lorenz-96 in hd_base.py: the vector field of each shell from
             8th-order time differences, fitted as a polynomial (degree 2) of its stencil in scale (radius 1 or 2,
             chosen on the validation MSE of the field; one coefficient set per shell, since shells are not
             translation invariant), stepped with RK4 at the integrator's step (10 substeps per sample).
  ngrc       one-step stencil polynomial (local NG-RC analogue): the increment of each shell over one sample as a
             polynomial (degree 2 or 3) of the same stencil (radius 1 or 2), chosen on validation.
Scores: one-step MSE (pooled, and the median over shells of the MSE relative to <|u_n|^2>); valid prediction time
(vpt_eval, eps 0.5, Lyapunov times of the exact model); long free runs: energy spectrum <|u_n|^2>, structure-function
exponents zeta_p (p = 1..6, slope of log2 <|u_n|^p> against n over the inertial shells 2-11, K41: p/3) and the
largest Lyapunov exponent of each model.

    python highdim/shell_hd.py <seed>       -> highdim/results/shell_hd.jsonl
"""
import os as _os, sys as _sys
_sys.path += [_os.path.normpath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", _d)) for _d in ('src',)]
import os, sys, json, time
HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path[:0] = [HERE, REPO]
import numpy as np
import shell as S
from generator import deriv
from vpt_eval import vpt
from chaos_data_extra import lyapunov_lattice

OUT = os.environ.get("SHELL_OUT") or os.path.join(HERE, "results", "shell_hd.jsonl")
N, EVERY = S.N, 10
DTS = EVERY * S.DT
INERTIAL = np.arange(2, 12)
PS = (1, 2, 3, 4, 5, 6)
RIDGES = (0.0, 1e-12, 1e-9, 1e-6)


def to_real(U):
    return np.concatenate([U.real, U.imag], -1)


def to_cplx(X):
    X = np.asarray(X, np.float64)
    return X[..., :N] + 1j * X[..., N:]


def stencil(U, r):
    """(..., N) complex -> (..., N, 2(2r+1)) real: Re and Im of u_{n-r..n+r}, zero outside the shells."""
    pad = np.zeros(U.shape[:-1] + (r,), U.dtype)
    P = np.concatenate([pad, U, pad], -1)
    Z = np.stack([P[..., r + o:r + o + N] for o in range(-r, r + 1)], -1)
    return np.concatenate([Z.real, Z.imag], -1)


def poly(Z, deg):
    """All monomials of degree <= deg of the last axis (constant first)."""
    m = Z.shape[-1]
    cols = [np.ones(Z.shape[:-1])]
    cols += [Z[..., i] for i in range(m)]
    if deg >= 2:
        cols += [Z[..., i] * Z[..., j] for i in range(m) for j in range(i, m)]
    if deg >= 3:
        cols += [Z[..., i] * Z[..., j] * Z[..., k] for i in range(m) for j in range(i, m) for k in range(j, m)]
    return np.stack(cols, -1)


def fit_shells(U, Y, Uv, Yv, r, deg):
    """Per shell, least squares of the complex target Y (as Re, Im) on poly(stencil); ridge on validation.
    Returns (coefficients (N, p, 2), validation MSE pooled over shells)."""
    Z, Zv = stencil(U, r), stencil(Uv, r)
    W, vs = [], 0.0
    for n in range(N):  # one shell at a time: the features of all shells at degree 3 would need several GB
        A, Av = poly(Z[:, n], deg), poly(Zv[:, n], deg)
        sc = np.maximum(np.abs(A).max(0), 1e-300)
        T, Tv = np.stack([Y[:, n].real, Y[:, n].imag], 1), np.stack([Yv[:, n].real, Yv[:, n].imag], 1)
        As, Avs = A / sc, Av / sc
        G, b = As.T @ As, As.T @ T
        best = None
        for lam in RIDGES:
            try:
                w = np.linalg.solve(G + lam * np.trace(G) / len(G) * np.eye(len(G)), b) if lam else np.linalg.lstsq(As, T, rcond=None)[0]
            except np.linalg.LinAlgError:
                continue
            v = float(np.mean((Avs @ w - Tv) ** 2))
            if best is None or v < best[0]:
                best = (v, w)
        W.append(best[1] / sc[:, None]); vs += best[0] / N
    return np.stack(W), vs


def apply(W, U, r, deg):
    o = np.einsum("...np,npk->...nk", poly(stencil(U, r), deg), W)
    return o[..., 0] + 1j * o[..., 1]


def exact_step(U):
    U = np.atleast_2d(np.asarray(U, np.complex128))
    return np.stack([S.run(u, EVERY, EVERY, S.KN, S.NU, S.DT, S.F1)[-1] for u in U])


def real_step(cstep):
    def f(X):
        X = np.asarray(X, np.float64)
        Y = to_real(cstep(to_cplx(np.atleast_2d(X))))
        return Y.reshape(X.shape)
    return f


def stats(traj):
    """Energy spectrum and structure-function exponents of a (T, N) complex trajectory."""
    A = np.abs(traj)
    E = (A ** 2).mean(0)
    zeta = {p: float(-np.polyfit(INERTIAL, np.log2((A[:, INERTIAL] ** p).mean(0)), 1)[0]) for p in PS}
    return dict(spectrum=E.tolist(), zeta=zeta)


def free_run(cstep, u0, n):
    out = np.empty((n, N), np.complex128); u = np.atleast_2d(u0)
    for t in range(n):
        u = cstep(u)
        if not np.isfinite(u).all():
            return out[:t], False
        out[t] = u[0]
    return out, True


def main(seed, n_climate=50_000):
    t0 = time.time()
    tr = S.generate(seed, T=2000.0, every=EVERY)                       # 2e5 samples
    te = S.generate(seed + 1000, T_transient=500.0, T=1200.0, every=EVERY).reshape(40, 3000, N)
    ntr = int(0.9 * len(tr))
    tests = to_real(te).astype(np.float32)
    lam = lyapunov_lattice(real_step(exact_step), to_real(tr[-1]), n_steps=4000, transient=200)
    res = dict(system="sabra", N=N, nu=S.NU, seed=seed, dt_sample=DTS, lambda_per_step=lam,
               lyapunov_time_samples=1 / lam, n_train=ntr)
    print(f"sabra seed {seed}: lambda {lam:.4f} per sample ({1 / lam:.1f} samples per Lyapunov time)", flush=True)
    Xt, Yt = te[:, :-1].reshape(-1, N)[::5], te[:, 1:].reshape(-1, N)[::5]
    En = (np.abs(tr) ** 2).mean(0)

    def score(name, cstep, extra):
        P = cstep(Xt)
        e = np.abs(P - Yt) ** 2
        R = dict(test_mse=float(np.mean(to_real(P - Yt) ** 2)), rel_shell_median=float(np.median(e.mean(0) / En)),
                 rel_shell=(e.mean(0) / En).tolist(), vpt=vpt(real_step(cstep), tests, lam, 1.0), **extra)
        try:
            R["lyapunov_per_sample"] = lyapunov_lattice(real_step(cstep), to_real(te[0, 0]), n_steps=4000, transient=200)
        except FloatingPointError:
            R["lyapunov_per_sample"] = None
        run, ok = free_run(cstep, te[0, 0], n_climate)
        R["climate_stable"] = ok
        R["climate"] = stats(run) if ok else dict(steps_before_divergence=len(run))
        res[name] = R
        print(f"  {name}: one-step {R['test_mse']:.2e} (median rel. per shell {R['rel_shell_median']:.1e})  "
              f"VPT {R['vpt']['mean']:.2f} +- {R['vpt']['std']:.2f}  lambda {R['lyapunov_per_sample']}  "
              f"zeta {R['climate'].get('zeta')}  ({time.time() - t0:.0f} s)", flush=True)

    score("exact", exact_step, {})
    # generator: field from time differences of the samples (rows 4..T-5), stencil polynomial of degree 2
    D, Dv = deriv(tr[:ntr], DTS), deriv(tr[ntr:], DTS)
    U, Uv = tr[4:ntr - 4], tr[ntr + 4:len(tr) - 4]
    true_field = lambda V: S.nonlin(V, S.KN) - S.NU * S.KN ** 2 * V + np.where(np.arange(N) == 1, S.F1, 0)
    fd_err = float(np.median([np.mean(np.abs(D[i] - true_field(U[i])) ** 2) / np.mean(np.abs(true_field(U[i])) ** 2)
                              for i in range(0, len(U), 997)]))
    gbest = None
    for r in (1, 2):
        W, v = fit_shells(U, D, Uv, Dv, r, 2)
        print(f"  generator radius {r}: field val {v:.3e}", flush=True)
        if gbest is None or v < gbest[0]:
            gbest = (v, W, r)
    v, Wg, rg = gbest
    h = S.DT

    def gen_step(Uin):
        u = np.atleast_2d(np.asarray(Uin, np.complex128))
        for _ in range(EVERY):
            k1 = apply(Wg, u, rg, 2); k2 = apply(Wg, u + 0.5 * h * k1, rg, 2)
            k3 = apply(Wg, u + 0.5 * h * k2, rg, 2); k4 = apply(Wg, u + h * k3, rg, 2)
            u = u + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        return u
    score("generator", gen_step, dict(radius=rg, val_field=v, fd_rel_error_median=fd_err))
    # one-step stencil polynomial (local NG-RC analogue) on the increment
    rng = np.random.default_rng(0)
    it = np.sort(rng.choice(ntr - 1, min(100_000, ntr - 1), replace=False))
    U1, Y1 = tr[it], tr[it + 1] - tr[it]
    iv = np.arange(ntr, len(tr) - 1)
    U1v, Y1v = tr[iv], tr[iv + 1] - tr[iv]
    nbest = None
    for r in (1, 2):
        for deg in (2, 3):
            W, v = fit_shells(U1, Y1, U1v, Y1v, r, deg)
            print(f"  ngrc radius {r} degree {deg}: increment val {v:.3e}", flush=True)
            if nbest is None or v < nbest[0]:
                nbest = (v, W, r, deg)
    v, Wn, rn, dn = nbest
    score("ngrc", lambda Uin: np.atleast_2d(Uin) + apply(Wn, np.atleast_2d(np.asarray(Uin, np.complex128)), rn, dn),
          dict(radius=rn, degree=dn, val_increment=v))
    res["seconds"] = time.time() - t0
    with open(OUT, "a") as fh:
        fh.write(json.dumps(res) + "\n")


if __name__ == "__main__":
    np.seterr(over="ignore", invalid="ignore")
    main(int(sys.argv[1]), *(int(a) for a in sys.argv[2:3]))
