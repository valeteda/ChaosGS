"""HD-CGS's noise-gated pool: The base pool (hd_base.py) with a second, "wide" pool that competes only when the data
are noisy, and vector fields fitted through the integrator.

The map rule (pool_v3):
  1. The base pool: 12 hinged splat fields (caps 20/30/40 x seeds 0-3) with crease occlusion, the members within 10x
     of the best validation MSE, pointwise median.
  2. Noise gate: the wide pool is fitted only if the base model's validation MSE exceeds ROUND_FACTOR = 1000 times the
     float32 rounding floor of the validation targets (mean of spacing(float32 |y|)^2 / 12). Noise-free readings sit
     within a few times that floor (5-9x on three noise-free maps); observation noise puts the error orders of
     magnitude above it (3e9-3e11x). At the floor, validation cannot tell the two pools apart (Lozi d = 5, IC 10,
     noise-free: validation preferred the wide pool and its test MSE was 7x higher).
  3. Wide pool: K0 in (16, 32) initial splats placed on min(128, K0) k-means cells of the transition network (the base
     initialiser always uses 128 cells, so its fields never have fewer than ~128 splats), seeds 0-3, cap 30, the base
     pool's hinge step and crease occlusion; members within 10x of the pool's best validation MSE, pointwise median.
  4. The forecast is whichever of the two medians has the lower validation MSE.
Flows (generator mode): the Lorenz-96 and Sabra vector fields are fitted THROUGH the integrator, as the base generator
already does for Kuramoto-Sivashinsky (generator.ks_consistent):
  5. The field is linear in its coefficients W (Lorenz-96: one shared polynomial of the site stencil, offsets -2..1 or
     -2..2, degree 2 or 3; Sabra: a per-shell degree-2 polynomial of the scale stencil, radius 2). One sample is
     S RK4 substeps (Lorenz-96 S = 1, Sabra S = 10), so u_{t+1} - u_t = sum over substeps and stages of
     h b_s Phi(stage state) W. Holding the stage states at the current model's own path from u_t, that is a linear
     least-squares problem for W; solve it on PICARD_ROWS training pairs, recompute the paths, repeat (at most
     PICARD_ITERS times; stop at the first iteration that lowers the validation one-step MSE by less than 1%).
     Start: the fit to 8th-order time differences. Kept: the iterate (start included) with the lowest validation
     one-step MSE of the integrated model; on Lorenz-96 the family with the lowest such MSE.
  Kuramoto-Sivashinsky: The base generator.
Everything else is the base pool's: delay selection (with delay dilation on Mackey-Glass), the noise and measured-data
rule (state cleaning kept only if it lowers the validation MSE, forecast inputs cleaned causally), data, splits and
scoring.

    python highdim/hd_rule.py noise <lozi|henon> <d> <ic>     (sigma 0.01 and 0.001; baselines on the same series)
    python highdim/hd_rule.py map <lozi|henon|mg> <d> <ic>
    python highdim/hd_rule.py flow <l96|sabra|ks> <seed>      (the time-difference fit, the integrated fit and the
                                                               exact solver; VPT and one-step)
    python highdim/hd_rule.py laser
    python highdim/hd_rule.py pendulum <double|triple>
    -> highdim/results/hd_rule.jsonl
"""
import os as _os, sys as _sys
_sys.path += [_os.path.normpath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", _d)) for _d in ('src',)]
import os, sys, json, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.dirname(HERE), os.path.join(os.path.dirname(HERE), "prototypes"),
                os.path.join(os.path.dirname(HERE), "probes")]
import numpy as np
import hd_base as C

ROUND_FACTOR = 1000
WIDE_K0, WIDE_SEEDS, WIDE_CAP = (16, 32), (0, 1, 2, 3), 30
PICARD_ITERS, PICARD_ROWS, PICARD_TOL = 80, 20_000, 0.01
OUT = os.environ.get("CONFIRM_OUT") or os.path.join(HERE, "results", "hd_rule.jsonl")
POOL_V2 = C.pool_v2
LAST = []          # pool_v3's record of each call (base model, validation MSEs, gate, choice), for the result rows


def write(res):
    with open(OUT, "a") as fh:
        fh.write(json.dumps(res) + "\n")


def rounding_floor(y):
    y = np.asarray(y, np.float32)
    return float(np.mean(np.spacing(np.abs(y)).astype(np.float64) ** 2) / 12)


def wide_member(L, tr, va, lags, K0, seed):
    import gscn, crease
    orig = gscn.transition_network_init
    gscn.transition_network_init = lambda X, y, n_nodes=None, K0_=None, seed=None, **kw: orig(
        X, y, n_nodes=min(128, K0), K0=K0, seed=seed)
    try:
        g = L.hinge_on(tr, va, L.splat_on(tr, va, lags, seed, WIDE_CAP))[0]
    finally:
        gscn.transition_network_init = orig
    return L.OnLags(crease.Occluded(g.f), lags), len(g.f.mu)


def pool_v3(L, tr, va, lags):
    """Same interface as hd_base.pool_v2: [(median-rule model, kept), (noise-gated model, kept)]."""
    tv = np.arange(L.LMAX, len(va) - 1)
    Hv = np.stack([va[tv - j] for j in range(max(lags) + 1)], 1)
    yv = va[tv + 1]
    vmse = lambda m: float(np.mean((np.asarray(m.predict(Hv)).reshape(-1) - yv) ** 2))
    (m0, k0), (m2, k2) = POOL_V2(L, tr, va, lags)
    v2v, floor = vmse(m2), rounding_floor(yv)
    rec = dict(v2=m2, val_v2=v2v, rounding_floor=floor, gate_open=bool(v2v > ROUND_FACTOR * floor), wide_chosen=False)
    m3, k3 = m2, k2
    if rec["gate_open"]:
        pool, sizes = [], []
        for K0 in WIDE_K0:
            for seed in WIDE_SEEDS:
                m, n = wide_member(L, tr, va, lags, K0, seed)
                pool.append((vmse(m), m)); sizes.append(n)
        best = min(v for v, _ in pool)
        kept = [m for v, m in pool if v <= 10 * best]
        mw = L.Median(kept)
        rec.update(val_wide=vmse(mw), wide_sizes=sizes, wide_kept=len(kept))
        if rec["val_wide"] < v2v:
            m3, k3, rec["wide_chosen"] = mw, len(kept), True
    LAST.append(rec)
    return [(m0, k0), (m3, k3)]


def info(rec):
    return {k: v for k, v in rec.items() if k != "v2"}


def exact_next(kind, d, s, t):
    import gen_maps
    a, b = (float(v) for v in gen_maps.PARAMS[kind])
    x, y = s[t - (d - 2)], s[t - (d - 1)]
    return a - x * x - b * y if kind == "henon" else 1 - a * np.abs(x) + b * y


def run_noise(kind, d, ic, sigmas=(0.01, 0.001)):
    """hd_base.run_noise for Lozi or Henon, with pool_v3, and the four baselines on the same noisy series (as
    hd_references.run_noise_base). The base model is scored too (ablation)."""
    import gen_maps
    from noise_dev import project
    L = C.setup_map(kind, d)
    tr0, va0, te0 = gen_maps.load(kind, d, ic)
    tr0, va0, te0 = tr0[:10_000], va0[:2500], te0[:20_000]
    s = np.std(tr0)
    W = L.LMAX
    for sig in sigmas:
        t0 = time.time()
        rng = np.random.default_rng(int(1e6 * sig) + d + 7 * ic)
        tr, va, te = (x + sig * s * rng.standard_normal(len(x)) for x in (tr0, va0, te0))
        t, tv = np.arange(L.T0, len(te) - 1), np.arange(L.T0, len(va) - 1)
        H = lambda S: np.stack([S[t - j] for j in range(W)], 1)
        Hv = lambda S: np.stack([S[tv - j] for j in range(W)], 1)
        clean = te0[t + 1]
        lags = L.select_lags(tr, va)
        LAST.clear()
        (m0, _), (m3, _) = pool_v3(L, tr, va, lags)
        trc, vac = tr.copy(), va.copy()
        for _ in range(3):
            trc, vac = project(trc, lags), project(vac, lags, ref=trc)
        m3c = pool_v3(L, trc, vac, lags)[1][0]
        raw, cln = LAST
        v_raw = float(np.mean((m3.predict(Hv(va)) - va[tv + 1]) ** 2))
        v_cln = float(np.mean((m3c.predict(Hv(C.causal_clean(va, lags, trc))) - va[tv + 1]) ** 2))
        use = v_cln < v_raw
        tec = C.causal_clean(te, lags, trc)
        mse = lambda m, S: float(np.mean((m.predict(H(S)) - clean) ** 2))
        res = dict(part="noise", kind=kind, d=d, ic=ic, sigma=sig, lags=lags, cleaning_chosen=bool(use),
                   val_raw=v_raw, val_cleaned=v_cln, exact_noisy_inputs=float(np.mean((exact_next(kind, d, te, t) - clean) ** 2)),
                   hdcgs_v0=mse(m0, te), hdcgs_v2_raw=mse(raw["v2"], te), hdcgs_v3_raw=mse(m3, te),
                   hdcgs_v3_cleaned=mse(m3c, tec), pool_raw=info(raw), pool_cleaned=info(cln))
        res["hdcgs_v3"] = res["hdcgs_v3_cleaned"] if use else res["hdcgs_v3_raw"]
        res.update(C.baselines(L, tr, va, lags, lambda m: dict(mse=mse(m, te))))
        res["seconds"] = time.time() - t0
        best = min(res[k]["mse"] for k in ("lp_sel", "smap_sel", "lolimot_sel", "lolimotq_sel"))
        print(f"V3 noise {kind}{d} ic{ic} sigma {sig:g}: exact(noisy in) {res['exact_noisy_inputs']:.2e}  v3 {res['hdcgs_v3']:.2e} "
              f"(wide {'yes' if raw['wide_chosen'] else 'no'})  v2 {res['hdcgs_v2_raw']:.2e}  best baseline {best:.2e}", flush=True)
        write(res)


def run_map(kind, d, ic):
    L = C.setup_map(kind, d)
    tr, va, te = C.load_map(kind, d, ic)
    t0 = time.time()
    lags = C.lags_for(L, kind, tr, va)
    LAST.clear()
    (m0, k0), (m3, k3) = pool_v3(L, tr, va, lags)
    rec = LAST[0]
    res = dict(part="map", kind=kind, d=d, ic=ic, n=10_000, lags=lags, hdcgs_v3=dict(L.score(m3, te), kept=k3),
               hdcgs_v2=L.score(rec["v2"], te), hdcgs_v0=dict(L.score(m0, te), kept=k0), pool=info(rec),
               seconds_v3=time.time() - t0)
    res.update(C.baselines(L, tr, va, lags, lambda m: L.score(m, te)))
    best = min(res[k]["mse"] for k in ("lp_sel", "smap_sel", "lolimot_sel", "lolimotq_sel"))
    print(f"V3 {kind}{d} ic{ic} lags {lags}: v3 {res['hdcgs_v3']['mse']:.2e} (gate {'open' if rec['gate_open'] else 'shut'}, "
          f"wide {'yes' if rec['wide_chosen'] else 'no'})  v2 {res['hdcgs_v2']['mse']:.2e}  best baseline {best:.2e}", flush=True)
    write(res)


def run_measured(which, system=None):
    """hd_base.run_laser / hd_references.run_pendulum, unchanged, with pool_v3 in place of pool_v2; the rows'
    hdcgs_v2* entries are the noise-gated pool's and are renamed hdcgs_v3*."""
    import hd_references as E
    C.pool_v2 = pool_v3
    E.C.pool_v2 = pool_v3

    def w(res):
        res = {(k.replace("hdcgs_v2", "hdcgs_v3") if k.startswith("hdcgs_v2") else k): v for k, v in res.items()}
        res["pool_raw"], res["pool_cleaned"] = info(LAST[0]), info(LAST[1])
        write(res)
    C.write = w
    LAST.clear()
    if which == "laser":
        C.run_laser()
    else:
        E.run_pendulum(system)


# ------------------------------------------------------------------ flows: generator fitted through the integrator
def picard(w, feats, field, h, substeps, U, dY, val, apply_w=None):
    """Fixed-point integrator-consistent fit (rule step 5). feats(u) -> (..., p) features (shared field) or
    (..., N, p) (per-shell field); field(w, u) the vector field; returns (best w, history of validation MSEs, kept)."""
    best, hist = (val(w), w, "start"), []
    hist.append(best[0])
    for it in range(PICARD_ITERS):
        Psi = 0.0
        for c in range(0, len(U), 2000):
            u = np.array(U[c:c + 2000]); P = 0.0
            for _ in range(substeps):
                k1 = field(w, u); s2 = u + 0.5 * h * k1; k2 = field(w, s2); s3 = u + 0.5 * h * k2; k3 = field(w, s3)
                s4 = u + h * k3
                P = P + h / 6 * (feats(u) + 2 * feats(s2) + 2 * feats(s3) + feats(s4))
                u = u + h / 6 * (k1 + 2 * k2 + 2 * k3 + field(w, s4))
            Psi = P if c == 0 else np.concatenate([Psi, P])
        w = apply_w(Psi, dY) if apply_w else _lstsq(Psi.reshape(-1, Psi.shape[-1]), dY.reshape(-1))
        v = val(w); hist.append(v)
        stop = not (v < (1 - PICARD_TOL) * best[0])
        if v < best[0]:
            best = (v, w, f"iteration {it}")
        if stop:
            break
    return best[1], hist, best[2]


def _lstsq(A, y):
    sc = np.maximum(np.abs(A).max(0), 1e-300)
    return np.linalg.lstsq(A / sc, y, rcond=None)[0] / sc


def polyd(Z, deg):
    m = Z.shape[-1]
    iu, ju = np.triu_indices(m)
    cols = [np.ones(Z.shape[:-1] + (1,)), Z, Z[..., iu] * Z[..., ju]]
    if deg >= 3:
        tri = [(i, j, k) for i in range(m) for j in range(i, m) for k in range(j, m)]
        cols.append(np.stack([Z[..., i] * Z[..., j] * Z[..., k] for i, j, k in tri], -1))
    return np.concatenate(cols, -1)


def rk4_step(field, w, h, substeps):
    def step(u):
        u = np.asarray(u, np.float64) if not np.iscomplexobj(u) else np.asarray(u, np.complex128)
        for _ in range(substeps):
            k1 = field(w, u); k2 = field(w, u + 0.5 * h * k1); k3 = field(w, u + 0.5 * h * k2); k4 = field(w, u + h * k3)
            u = u + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        return u
    return step


def flow_l96(seed):
    import ks_hd as K, generator as Gn
    from vpt_eval import vpt
    rows = []
    C.write = rows.append
    C.run_flow("l96", seed)                                   # the base pool's generator and the local NG-RC, unchanged
    res = dict(rows[0], part="flow_v3")
    lam = res["lambda_per_step"]
    K.SYSTEM = "l96"
    tr, tests = K.load(seed)
    ntr, dt = int(0.9 * len(tr)), 0.01
    te = tests.astype(np.float64); Ng = te.shape[-1]
    Xt, Yt = te[:, :-1].reshape(-1, Ng), te[:, 1:].reshape(-1, Ng)
    rng = np.random.default_rng(0)
    iv = np.sort(rng.choice(np.arange(ntr, len(tr) - 1), 2000, replace=False))
    rr = np.sort(rng.choice(ntr - 1, PICARD_ROWS, replace=False))
    U, dY = tr[rr], tr[rr + 1] - tr[rr]
    D = Gn.deriv(tr[:ntr], dt)
    t0 = time.time(); fams = []
    for offs in ((-2, -1, 0, 1), (-2, -1, 0, 1, 2)):
        for deg in (2, 3):
            feats = lambda S, offs=offs, deg=deg: polyd(np.stack([np.roll(S, -o, -1) for o in offs], -1), deg)
            field = lambda w, x, feats=feats: feats(x) @ w
            sr = np.sort(rng.choice(len(D), 5000, replace=False))
            w0 = _lstsq(feats(tr[4:ntr - 4][sr]).reshape(-1, feats(tr[:1]).shape[-1]), D[sr].reshape(-1))
            val = lambda w, field=field: float(np.mean((rk4_step(field, w, dt, 1)(tr[iv]) - tr[iv + 1]) ** 2))
            w, hist, kept = picard(w0, feats, field, dt, 1, U, dY, val)
            fams.append((min(hist), w, field, dict(offsets=list(offs), degree=deg, kept=kept, val_hist=hist)))
    v, w, field, info_ = min(fams, key=lambda t: t[0])
    step = rk4_step(field, w, dt, 1)
    ex = K.exact_step()
    res["hdcgs_v3_generator"] = dict(test_mse=float(np.mean((step(Xt[::10]) - Yt[::10]) ** 2)),
                                     vpt=vpt(lambda s: step(s.astype(np.float64)), tests, lam, 1.0), val=v,
                                     seconds=time.time() - t0, **info_)
    res["exact"] = dict(test_mse=float(np.mean((ex(Xt[::10]) - Yt[::10]) ** 2)),
                        vpt=vpt(lambda s: ex(s.astype(np.float64)), tests, lam, 1.0))
    return res


def flow_sabra(seed):
    import shell as S, shell_hd as H
    from generator import deriv
    from vpt_eval import vpt
    from chaos_data_extra import lyapunov_lattice
    t0 = time.time()
    tr = S.generate(seed, T=2000.0, every=H.EVERY)
    te = S.generate(seed + 1000, T_transient=500.0, T=1200.0, every=H.EVERY).reshape(40, 3000, H.N)
    ntr = int(0.9 * len(tr)); tests = H.to_real(te).astype(np.float32)
    lam = lyapunov_lattice(H.real_step(H.exact_step), H.to_real(tr[-1]), n_steps=4000, transient=200)
    Xt, Yt = te[:, :-1].reshape(-1, H.N)[::5], te[:, 1:].reshape(-1, H.N)[::5]
    N, h, r = H.N, S.DT, 2
    D, Dv = deriv(tr[:ntr], H.DTS), deriv(tr[ntr:], H.DTS)
    W0, _ = H.fit_shells(tr[4:ntr - 4], D, tr[ntr + 4:len(tr) - 4], Dv, r, 2)        # the base pool's generator (radius 2)
    feats = lambda u: H.poly(H.stencil(u, r), 2)
    field = lambda W, u: H.apply(W, u, r, 2)
    rng = np.random.default_rng(0)
    rr = np.sort(rng.choice(ntr - 1, PICARD_ROWS, replace=False))
    iv = np.sort(rng.choice(np.arange(ntr, len(tr) - 1), 2000, replace=False))
    U, dY = tr[rr], tr[rr + 1] - tr[rr]
    val = lambda W: float(np.mean(H.to_real(rk4_step(field, W, h, H.EVERY)(tr[iv]) - tr[iv + 1]) ** 2))

    def per_shell(Psi, dY):
        W = np.empty((N, Psi.shape[-1], 2))
        for n in range(N):
            T = np.stack([dY[:, n].real, dY[:, n].imag], 1)
            A = Psi[:, n]; sc = np.maximum(np.abs(A).max(0), 1e-300)
            W[n] = np.linalg.lstsq(A / sc, T, rcond=None)[0] / sc[:, None]
        return W
    W, hist, kept = picard(W0, feats, field, h, H.EVERY, U, dY, val, apply_w=per_shell)
    res = dict(part="flow_v3", system="sabra", seed=seed, lambda_per_step=lam)

    def score(Wx):
        st = rk4_step(field, Wx, h, H.EVERY)
        cst = lambda Uc: st(np.atleast_2d(np.asarray(Uc, np.complex128)))
        return dict(test_mse=float(np.mean(H.to_real(cst(Xt) - Yt) ** 2)), vpt=vpt(H.real_step(cst), tests, lam, 1.0))
    res["hdcgs_v2_generator"] = dict(score(W0), radius=r)
    res["hdcgs_v3_generator"] = dict(score(W), radius=r, kept=kept, val_hist=hist, seconds=time.time() - t0)
    res["exact"] = dict(vpt=vpt(H.real_step(H.exact_step), tests, lam, 1.0))
    return res


def run_flow(system, seed):
    if system == "ks":                                        # the noise-gated pool = the base pool on Kuramoto-Sivashinsky
        rows = []
        C.write = rows.append
        C.run_flow("ks", seed)
        res = dict(rows[0], part="flow_v3")
        res["hdcgs_v3_generator"] = res["hdcgs_v2_generator"]
    else:
        res = flow_l96(seed) if system == "l96" else flow_sabra(seed)
    g3, g2 = res["hdcgs_v3_generator"], res["hdcgs_v2_generator"]
    print(f"V3 flow {system} seed {seed}: v3 VPT {g3['vpt']['mean']:.2f} (one-step {g3['test_mse']:.2e})  v2 VPT "
          f"{g2['vpt']['mean']:.2f}" + (f"  exact {res['exact']['vpt']['mean']:.2f}" if "exact" in res else ""), flush=True)
    write(res)


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "noise":
        run_noise(a[1], int(a[2]), int(a[3]))
    elif a[0] == "map":
        run_map(a[1], int(a[2]), int(a[3]))
    elif a[0] == "flow":
        run_flow(a[1], int(a[2]))
    elif a[0] == "laser":
        run_measured("laser")
    elif a[0] == "pendulum":
        run_measured("pendulum", a[1])
