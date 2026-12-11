"""v3 development, flows (development seeds only; the v2 flow confirmation used seeds 3-4).

v2's generator mode fits the local stencil field to finite-difference derivatives (8th-order central differences of
the float32 series). The weak form (Messenger & Bortz 2021; the SINDy baseline's winning form on Lorenz-96 and Sabra)
integrates the equation against smooth test functions instead, so no derivative is estimated. Here: HD-CGS's
translation-invariant stencil field (one shared scalar field of the neighbouring sites), a full polynomial of degree
2 or 3 on offsets (-2..1) or (-2..2), fitted in strong form (v2's targets) and in weak form (windows of 9, 25, 49
samples), ridge on validation one-step error of the integrated model; no sparsity thresholding.

    python highdim/v3_flow_dev.py l96 <seed>      -> results/v3_flow_dev.jsonl
"""
import os, sys, json, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.dirname(HERE)]
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import numpy as np
import sindy_flows as SF

ALPHAS = (0.0, 1e-12, 1e-10, 1e-8, 1e-6)


def polyd(Z, deg):
    m = Z.shape[-1]
    cols = [np.ones(Z.shape[:-1] + (1,)), Z]
    iu, ju = np.triu_indices(m)
    cols.append(Z[..., iu] * Z[..., ju])
    if deg >= 3:
        tri = [(i, j, k) for i in range(m) for j in range(i, m) for k in range(j, m)]
        cols.append(np.stack([Z[..., i] * Z[..., j] * Z[..., k] for i, j, k in tri], -1))
    return np.concatenate(cols, -1)


def l96(seed):
    import ks_hd as K, chaos_data_extra as E, generator as Gn
    from vpt_eval import vpt
    K.SYSTEM = "l96"
    tr, tests = K.load(seed)
    ntr = int(0.9 * len(tr))
    lam = E.lyapunov_lattice(K.exact_step(), tr[-1], n_steps=4000)
    te = tests.astype(np.float64)
    Ng = te.shape[-1]
    Xt, Yt = te[:, :-1].reshape(-1, Ng), te[:, 1:].reshape(-1, Ng)
    rng = np.random.default_rng(0)
    iv = np.sort(rng.choice(np.arange(ntr, len(tr) - 1), 2000, replace=False))
    val_one_step = lambda step: float(np.mean((step(tr[iv]) - tr[iv + 1]) ** 2))
    dt = 0.01
    D = Gn.deriv(tr[:ntr], dt)
    out = []
    for offs in ((-2, -1, 0, 1), (-2, -1, 0, 1, 2)):
        for deg in (2, 3):
            feats = lambda S, offs=offs, deg=deg: polyd(np.stack([np.roll(S, -o, -1) for o in offs], -1), deg)
            strong_rows = np.sort(rng.choice(len(D), min(5000, len(D)), replace=False))
            forms = {"strong": SF.normal_equations([(feats(tr[4:ntr - 4][strong_rows]).reshape(-1, feats(tr[:1]).shape[-1]),
                                                     D[strong_rows].reshape(-1, 1))])}
            for m in SF.WINDOWS:
                forms[f"weak m={m}"] = SF.normal_equations(SF.weak_chunks(feats, tr[:ntr], m, dt, 4000))
            for form, (G, b, sx, sy) in forms.items():
                for a in ALPHAS:
                    W = np.linalg.solve(G + a * np.eye(len(G)), b) * sy[None, :] / sx[:, None]
                    step = SF.rk4(lambda x, W=W, f=feats: (f(x) @ W)[..., 0], dt)
                    with np.errstate(all="ignore"):
                        v = val_one_step(step)
                    out.append((v if np.isfinite(v) else np.inf, dict(offs=list(offs), deg=deg, form=form, alpha=a), step))
                    print(f"  offs {offs} deg {deg} {form} alpha {a:g}: val {v:.3e}", flush=True)
    v, cfg, step = min(out, key=lambda t: t[0])
    one = float(np.mean((step(Xt[::10]) - Yt[::10]) ** 2))
    vp = vpt(lambda s: step(s.astype(np.float64)), tests, lam, 1.0)
    # the best strong-form (v2-style targets) model of the same family, for comparison
    vs, cs, ss = min((t for t in out if t[1]["form"] == "strong"), key=lambda t: t[0])
    vps = vpt(lambda s: ss(s.astype(np.float64)), tests, lam, 1.0)
    res = dict(system="l96", seed=seed, lambda_per_step=lam, chosen=cfg, val=v, test_mse=one, vpt=vp["mean"],
               strong=dict(cfg=cs, val=vs, test_mse=float(np.mean((ss(Xt[::10]) - Yt[::10]) ** 2)), vpt=vps["mean"]))
    print(json.dumps(res), flush=True)
    open(os.path.join(HERE, "results", "v3_flow_dev.jsonl"), "a").write(json.dumps(res) + "\n")


if __name__ == "__main__" and len(sys.argv) == 3:
    l96(int(sys.argv[2]))


def stepfit(seed, iters=8, n_rows=20_000):
    """Integrator-consistent fit: start from the weak-form local stencil polynomial (offsets -2..1, degree 2, m = 25,
    the development choice), then Gauss-Newton on the coefficients so that one RK4 step of the field reproduces the
    next state on training rows (jax, float64). Validation one-step error and VPT, as l96()."""
    import jax, jax.numpy as jnp
    jax.config.update("jax_enable_x64", True)
    import ks_hd as K, chaos_data_extra as E
    from vpt_eval import vpt
    K.SYSTEM = "l96"
    tr, tests = K.load(seed)
    ntr = int(0.9 * len(tr)); dt = 0.01
    lam = E.lyapunov_lattice(K.exact_step(), tr[-1], n_steps=4000)
    te = tests.astype(np.float64); Ng = te.shape[-1]
    Xt, Yt = te[:, :-1].reshape(-1, Ng), te[:, 1:].reshape(-1, Ng)
    rng = np.random.default_rng(0)
    iv = np.sort(rng.choice(np.arange(ntr, len(tr) - 1), 2000, replace=False))
    offs = (-2, -1, 0, 1)
    feats_np = lambda S: polyd(np.stack([np.roll(S, -o, -1) for o in offs], -1), 2)
    G, b, sx, sy = SF.normal_equations(SF.weak_chunks(feats_np, tr[:ntr], 25, dt, 4000))
    W0 = (np.linalg.solve(G, b) * sy[None, :] / sx[:, None])[:, 0]
    m = len(offs); iu, ju = np.triu_indices(m)

    def field(w, x):
        Z = jnp.stack([jnp.roll(x, -o, -1) for o in offs], -1)
        F = jnp.concatenate([jnp.ones(Z.shape[:-1] + (1,)), Z, Z[..., iu] * Z[..., ju]], -1)
        return F @ w

    def rk4(w, x):
        k1 = field(w, x); k2 = field(w, x + 0.5 * dt * k1); k3 = field(w, x + 0.5 * dt * k2); k4 = field(w, x + dt * k3)
        return x + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    rows = np.sort(rng.choice(ntr - 1, n_rows, replace=False))
    X, Y = jnp.asarray(tr[rows]), jnp.asarray(tr[rows + 1])
    res_fn = jax.jit(lambda w: (rk4(w, X) - Y).reshape(-1))
    jac_fn = jax.jit(jax.jacfwd(lambda w: (rk4(w, X) - Y).reshape(-1)))
    w = jnp.asarray(W0)
    val = lambda w: float(np.mean((np.asarray(rk4(w, jnp.asarray(tr[iv]))) - tr[iv + 1]) ** 2))
    hist = [("weak", val(w))]
    for it in range(iters):
        r, J = res_fn(w), jac_fn(w)
        w = w - jnp.linalg.lstsq(J, r)[0]
        hist.append((f"gn{it}", val(w)))
        print(f"  GN {it}: train {float(jnp.mean(res_fn(w) ** 2)):.3e} val {hist[-1][1]:.3e}", flush=True)
    step = lambda s: np.asarray(rk4(w, jnp.asarray(np.asarray(s, np.float64))))
    one = float(np.mean((step(Xt[::10]) - Yt[::10]) ** 2))
    vp = vpt(step, tests, lam, 1.0)["mean"]
    true = np.zeros(15); true[0] = 8.0; true[1 + 2] = -1.0                       # const 8, -x_0
    names = ["1"] + [f"x{o}" for o in offs] + [f"x{offs[i]}x{offs[j]}" for i, j in zip(iu, ju)]
    res = dict(system="l96", seed=seed, method="stepfit (Gauss-Newton through RK4, from weak m=25)", val_hist=hist,
               test_mse=one, vpt=vp, coef=dict(zip(names, np.asarray(w).round(9).tolist())))
    print(json.dumps(res), flush=True)
    open(os.path.join(HERE, "results", "v3_flow_dev.jsonl"), "a").write(json.dumps(res) + "\n")


if __name__ == "__main__" and len(sys.argv) > 3 and sys.argv[3] == "stepfit":
    stepfit(int(sys.argv[2]))


def sabra_stepfit(seed, iters=12, n_rows=3000, chunk=500, r=2):
    """Sabra: v2's generator (per-shell degree-2 polynomial of the scale stencil, radius r, from 8th-order time
    differences, 10 RK4 substeps per sample), then Levenberg-Marquardt on its coefficients so that the 10 RK4
    substeps reproduce the next sample on training rows (jax, float64). Scores as shell_hd (one-step MSE, VPT)."""
    import jax, jax.numpy as jnp
    jax.config.update("jax_enable_x64", True)
    import shell as S, shell_hd as H
    from generator import deriv
    from vpt_eval import vpt
    t0 = time.time()
    tr = S.generate(seed, T=2000.0, every=H.EVERY)
    te = S.generate(seed + 1000, T_transient=500.0, T=1200.0, every=H.EVERY).reshape(40, 3000, H.N)
    ntr = int(0.9 * len(tr)); tests = H.to_real(te).astype(np.float32)
    lam = [json.loads(l)["lambda_per_step"] for l in open(os.path.join(HERE, "results", "shell_hd.jsonl"))
           if json.loads(l)["seed"] == seed][0]
    D, Dv = deriv(tr[:ntr], H.DTS), deriv(tr[ntr:], H.DTS)
    W0, v0 = H.fit_shells(tr[4:ntr - 4], D, tr[ntr + 4:len(tr) - 4], Dv, r, 2)          # (N, p, 2): v2's start
    N, p = W0.shape[0], W0.shape[1]
    m = 2 * (2 * r + 1); iu, ju = np.triu_indices(m)
    h = S.DT

    def field(w, u):                                       # u: (B, N) complex
        W = w.reshape(N, p, 2)
        pad = jnp.zeros(u.shape[:-1] + (r,), u.dtype)
        P = jnp.concatenate([pad, u, pad], -1)
        Z = jnp.stack([P[..., r + o:r + o + N] for o in range(-r, r + 1)], -1)
        Z = jnp.concatenate([Z.real, Z.imag], -1)              # (B, N, m)
        F = jnp.concatenate([jnp.ones(Z.shape[:-1] + (1,)), Z, Z[..., iu] * Z[..., ju]], -1)
        o = jnp.einsum("bnp,npk->bnk", F, W)
        return o[..., 0] + 1j * o[..., 1]

    def step(w, u):
        for _ in range(H.EVERY):
            k1 = field(w, u); k2 = field(w, u + 0.5 * h * k1); k3 = field(w, u + 0.5 * h * k2); k4 = field(w, u + h * k3)
            u = u + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        return u
    rng = np.random.default_rng(0)
    rows = np.sort(rng.choice(ntr - 1, n_rows, replace=False))
    iv = np.sort(rng.choice(np.arange(ntr, len(tr) - 1), 2000, replace=False))
    resid = lambda w, U, Y: jnp.concatenate([(step(w, U) - Y).real, (step(w, U) - Y).imag], -1).reshape(-1)
    resid_j = jax.jit(resid)
    P_ = N * p * 2
    E = jnp.eye(P_)

    @jax.jit
    def normal(w, U, Y):
        rr, f_jvp = jax.linearize(lambda w_: resid(w_, U, Y), w)
        J = jax.lax.map(lambda Eb: jax.vmap(f_jvp)(Eb), E.reshape(-1, 66, P_) if P_ % 66 == 0 else E[None]).reshape(P_, -1)
        return J @ J.T, J @ rr, rr @ rr
    w = jnp.asarray(W0.reshape(-1))
    val = lambda w: float(np.mean(np.asarray(resid_j(w, jnp.asarray(tr[iv]), jnp.asarray(tr[iv + 1]))) ** 2))
    hist = [("v2 start", val(w))]
    print(f"  start val {hist[-1][1]:.3e} ({time.time() - t0:.0f} s)", flush=True)
    mu = 1e-3
    for it in range(iters):
        A = jnp.zeros((P_, P_)); g = jnp.zeros(P_); ss = 0.0
        for c in range(0, n_rows, chunk):
            U, Y = jnp.asarray(tr[rows[c:c + chunk]]), jnp.asarray(tr[rows[c:c + chunk] + 1])
            a, b, s_ = normal(w, U, Y); A, g, ss = A + a, g + b, ss + s_
        d = jnp.sqrt(jnp.maximum(jnp.diag(A), 1e-300))
        while True:
            dw = -jnp.linalg.solve(A / jnp.outer(d, d) + mu * jnp.eye(P_), g / d) / d
            s_new = sum(float(jnp.sum(resid_j(w + dw, jnp.asarray(tr[rows[c:c + chunk]]), jnp.asarray(tr[rows[c:c + chunk] + 1])) ** 2))
                        for c in range(0, n_rows, chunk))
            if np.isfinite(s_new) and s_new < float(ss):
                w, mu = w + dw, max(mu / 10, 1e-12); break
            mu *= 10
            if mu > 1e6:
                break
        hist.append((f"lm{it}", val(w)))
        print(f"  LM {it}: train {s_new / (n_rows * 2 * N):.3e} val {hist[-1][1]:.3e} mu {mu:g} ({time.time() - t0:.0f} s)", flush=True)
        if mu > 1e6:
            break
    stepj = jax.jit(step)
    cstep = lambda Uc: np.asarray(stepj(w, jnp.asarray(np.atleast_2d(np.asarray(Uc, np.complex128)))))
    Xt, Yt = te[:, :-1].reshape(-1, H.N)[::5], te[:, 1:].reshape(-1, H.N)[::5]
    one = float(np.mean(H.to_real(cstep(Xt) - Yt) ** 2))
    vp = vpt(H.real_step(cstep), tests, lam, 1.0)["mean"]
    res = dict(system="sabra", seed=seed, method=f"stepfit (LM through 10 RK4 substeps, from v2's generator, radius {r})",
               val_hist=hist, test_mse=one, vpt=vp, seconds=time.time() - t0)
    print(json.dumps(res), flush=True)
    open(os.path.join(HERE, "results", "v3_flow_dev.jsonl"), "a").write(json.dumps(res) + "\n")


if __name__ == "__main__" and len(sys.argv) > 3 and sys.argv[3] == "sabra":
    sabra_stepfit(int(sys.argv[2]))


def sabra_picard(seed, iters=40, n_rows=20_000, r=2, tol=0.01):
    """Sabra: integrator-consistent fit by fixed-point iteration. The field is linear in its coefficients W, and one
    sample is 10 RK4 substeps: u_{t+1} - u_t = sum over substeps and stages of h b_s Phi(stage state) W. With the stage
    states taken from the current model's own path from u_t (held fixed), that is a linear least-squares problem for W,
    per shell; solve it (ridge on validation), recompute the paths, repeat. Start: v2's generator (time differences).
    The validation one-step error decides the iteration kept."""
    import shell as S, shell_hd as H
    from generator import deriv
    from vpt_eval import vpt
    t0 = time.time()
    tr = S.generate(seed, T=2000.0, every=H.EVERY)
    te = S.generate(seed + 1000, T_transient=500.0, T=1200.0, every=H.EVERY).reshape(40, 3000, H.N)
    ntr = int(0.9 * len(tr)); tests = H.to_real(te).astype(np.float32)
    lam = [json.loads(l)["lambda_per_step"] for l in open(os.path.join(HERE, "results", "shell_hd.jsonl"))
           if json.loads(l)["seed"] == seed][0]
    D, Dv = deriv(tr[:ntr], H.DTS), deriv(tr[ntr:], H.DTS)
    W, _ = H.fit_shells(tr[4:ntr - 4], D, tr[ntr + 4:len(tr) - 4], Dv, r, 2)
    N, h = H.N, S.DT
    feats = lambda u: H.poly(H.stencil(u, r), 2)                                   # (B, N, p)
    f = lambda W, u: H.apply(W, u, r, 2)

    def step(W, u):
        u = np.atleast_2d(np.asarray(u, np.complex128))
        for _ in range(H.EVERY):
            k1 = f(W, u); k2 = f(W, u + 0.5 * h * k1); k3 = f(W, u + 0.5 * h * k2); k4 = f(W, u + h * k3)
            u = u + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        return u

    def integrated_feats(W, u):
        u = np.atleast_2d(np.asarray(u, np.complex128)); Psi = 0.0
        for _ in range(H.EVERY):
            k1 = f(W, u); s2 = u + 0.5 * h * k1; k2 = f(W, s2); s3 = u + 0.5 * h * k2; k3 = f(W, s3); s4 = u + h * k3
            Psi = Psi + h / 6 * (feats(u) + 2 * feats(s2) + 2 * feats(s3) + feats(s4))
            u = u + h / 6 * (k1 + 2 * k2 + 2 * k3 + f(W, s4))
        return Psi                                                                  # (B, N, p)
    rng = np.random.default_rng(0)
    rows = np.sort(rng.choice(ntr - 1, n_rows, replace=False))
    iv = np.sort(rng.choice(np.arange(ntr, len(tr) - 1), 2000, replace=False))
    val = lambda W: float(np.mean(H.to_real(step(W, tr[iv]) - tr[iv + 1]) ** 2))
    hist = [("v2 start", val(W))]; best = (hist[0][1], W)
    print(f"  start val {hist[0][1]:.3e} ({time.time() - t0:.0f} s)", flush=True)
    U, dY = tr[rows], tr[rows + 1] - tr[rows]
    for it in range(iters):
        Psi = np.concatenate([integrated_feats(W, U[c:c + 2000]) for c in range(0, n_rows, 2000)])
        Wn = np.empty_like(W)
        for n in range(N):
            A = Psi[:, n]; sc = np.maximum(np.abs(A).max(0), 1e-300); As = A / sc
            T = np.stack([dY[:, n].real, dY[:, n].imag], 1)
            Wn[n] = np.linalg.lstsq(As, T, rcond=None)[0] / sc[:, None]
        W = Wn
        v = val(W); hist.append((f"it{it}", v))
        stop = v > (1 - tol) * best[0]
        if v < best[0]:
            best = (v, W)
        print(f"  iteration {it}: val {v:.3e} ({time.time() - t0:.0f} s)", flush=True)
        if stop:
            break
    W = best[1]
    Xt, Yt = te[:, :-1].reshape(-1, N)[::5], te[:, 1:].reshape(-1, N)[::5]
    cstep = lambda Uc: step(W, Uc)
    one = float(np.mean(H.to_real(cstep(Xt) - Yt) ** 2))
    vp = vpt(H.real_step(cstep), tests, lam, 1.0)["mean"]
    res = dict(system="sabra", seed=seed, method=f"picard stepfit (integrated features along the model path, radius {r})",
               val_hist=hist, test_mse=one, vpt=vp, seconds=time.time() - t0)
    print(json.dumps(res), flush=True)
    open(os.path.join(HERE, "results", "v3_flow_dev.jsonl"), "a").write(json.dumps(res) + "\n")


if __name__ == "__main__" and len(sys.argv) > 3 and sys.argv[3] == "picard":
    sabra_picard(int(sys.argv[2]))


def l96_picard(seed, iters=40, n_rows=20_000, tol=0.01):
    """Lorenz-96 with the fixed-point integrator-consistent fit (as sabra_picard; one shared stencil field): for each
    (offsets, degree) in (-2..1)/(-2..2) x 2/3, start from the strong-form (time-difference) fit, iterate, keep the best
    iteration by validation one-step error; the best family by the same error."""
    import ks_hd as K, chaos_data_extra as E, generator as Gn
    from vpt_eval import vpt
    K.SYSTEM = "l96"
    tr, tests = K.load(seed)
    ntr = int(0.9 * len(tr)); dt = 0.01
    lam = E.lyapunov_lattice(K.exact_step(), tr[-1], n_steps=4000)
    te = tests.astype(np.float64); Ng = te.shape[-1]
    Xt, Yt = te[:, :-1].reshape(-1, Ng), te[:, 1:].reshape(-1, Ng)
    rng = np.random.default_rng(0)
    iv = np.sort(rng.choice(np.arange(ntr, len(tr) - 1), 2000, replace=False))
    rows = np.sort(rng.choice(ntr - 1, n_rows, replace=False))
    D = Gn.deriv(tr[:ntr], dt)
    U, dY = tr[rows], tr[rows + 1] - tr[rows]
    out = []
    for offs in ((-2, -1, 0, 1), (-2, -1, 0, 1, 2)):
        for deg in (2, 3):
            feats = lambda S, offs=offs, deg=deg: polyd(np.stack([np.roll(S, -o, -1) for o in offs], -1), deg)
            f = lambda w, x, feats=feats: feats(x) @ w

            def step(w, x, f=f):
                x = np.asarray(x, np.float64)
                k1 = f(w, x); k2 = f(w, x + 0.5 * dt * k1); k3 = f(w, x + 0.5 * dt * k2); k4 = f(w, x + dt * k3)
                return x + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)

            def ifeats(w, x, f=f, feats=feats):
                k1 = f(w, x); s2 = x + 0.5 * dt * k1; k2 = f(w, s2); s3 = x + 0.5 * dt * k2; k3 = f(w, s3); s4 = x + dt * k3
                return dt / 6 * (feats(x) + 2 * feats(s2) + 2 * feats(s3) + feats(s4))
            sr = np.sort(rng.choice(len(D), 5000, replace=False))
            A = feats(tr[4:ntr - 4][sr]).reshape(-1, feats(tr[:1]).shape[-1]); sc = np.abs(A).max(0)
            w = np.linalg.lstsq(A / sc, D[sr].reshape(-1), rcond=None)[0] / sc
            val = lambda w, step=step: float(np.mean((step(w, tr[iv]) - tr[iv + 1]) ** 2))
            best = (val(w), w, "strong"); hist = [best[0]]
            for it in range(iters):
                Ps = ifeats(w, U).reshape(-1, len(w)); sc = np.abs(Ps).max(0)
                w = np.linalg.lstsq(Ps / sc, dY.reshape(-1), rcond=None)[0] / sc
                v = val(w); hist.append(v)
                stop = v > (1 - tol) * best[0]
                if v < best[0]:
                    best = (v, w, f"it{it}")
                if stop:
                    break
            print(f"  offs {offs} deg {deg}: strong {hist[0]:.3e} -> best {best[0]:.3e} ({best[2]}, {len(hist) - 1} iterations)", flush=True)
            out.append((best[0], best[1], step, dict(offs=list(offs), deg=deg, kept=best[2], hist=hist)))
    v, w, step, cfg = min(out, key=lambda t: t[0])
    one = float(np.mean((step(w, Xt[::10]) - Yt[::10]) ** 2))
    vp = vpt(lambda s: step(w, s.astype(np.float64)), tests, lam, 1.0)["mean"]
    res = dict(system="l96", seed=seed, method="picard stepfit", chosen=cfg, val=v, test_mse=one, vpt=vp)
    print(json.dumps(res), flush=True)
    open(os.path.join(HERE, "results", "v3_flow_dev.jsonl"), "a").write(json.dumps(res) + "\n")


if __name__ == "__main__" and len(sys.argv) > 3 and sys.argv[3] == "l96picard":
    l96_picard(int(sys.argv[2]))
