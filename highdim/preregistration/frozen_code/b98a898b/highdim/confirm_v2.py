"""Confirmation of HD-CGS v2 (frozen 2026-11-07, before any of these initial conditions or seeds existed).

Frozen rules (developed on ICs 10-19 of the maps and seed 0 of the flows only; PLAN in the paper, Sec. 7):
  maps   v2 = v0 (delay selection; 12 hinged splat fields, caps 20/30/40 x seeds 0-3; v1 delay dilation for
         Mackey-Glass) with crease occlusion (crease.py) on every member; v0's filter (validation <= 10 x best) on the
         occluded members, pointwise median. Reported beside v0, LP_sel, S-map_sel, LOLIMOT and LOLIMOT-Q on the same
         delays.
  noise  state cleaning (noise_dev.project, 3 passes, 30 neighbours) of the training and validation series (offline
         smoothing); the forecast inputs are cleaned CAUSALLY (causal_clean: each value corrected only through the
         triple it is the newest member of, so a forecast never uses the observation it predicts; noise_dev.py's
         test-time cleaning was acausal and is reported here only as a labelled diagnostic). Cleaning is kept when it
         lowers the validation MSE (causally cleaned validation inputs, noisy next values); scored on clean next values.
  flows  generator mode. Lattices of discrete sites (Lorenz-96): the field of each site from 8th-order time
         differences, fitted on the stencil (offsets -2..1 or -2..2, polynomial trend or splat field, chosen on the
         validation MSE of the field), stepped with RK4. Fields on a grid (Kuramoto-Sivashinsky): local linear
         operator (symbol of order 4) plus a local quadratic of the jet (order 1 or 2, chosen on validation), fitted
         through one ETDRK4 step. Reported beside local NG-RC (validated stencil polynomial, ks_hd.py).
Fresh data: map ICs 20-22; noise ICs 20-21; flow seeds 3-4.

    python highdim/confirm_v2.py map <kind> <d> <ic>       kind lozi|henon|mg (mg: d = tau = 100)
    python highdim/confirm_v2.py noise <d> <ic>
    python highdim/confirm_v2.py flow <l96|ks> <seed>
    python highdim/confirm_v2.py laser      # Santa Fe A (far-infrared laser, 10,093 8-bit samples): chronological split
                                            # 0-6000 train, 6000-7500 validation, 7500- test; the map rule plus the noise
                                            # rule (cleaning kept only if it lowers the validation MSE); observed targets
    -> highdim/results/confirm_v2.jsonl
"""
import os, sys, json, time
HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path[:0] = [HERE, REPO, os.path.join(REPO, "prototypes"), os.path.join(REPO, "probes")]
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import numpy as np

OUT = os.environ.get("CONFIRM_OUT") or os.path.join(HERE, "results", "confirm_v2.jsonl")
CAPS, SEEDS = (20, 30, 40), (0, 1, 2, 3)


def write(res):
    with open(OUT, "a") as fh:
        fh.write(json.dumps(res) + "\n")


def pool_v2(L, tr, va, lags):
    """v0's 12 members; returns (v0 model, v2 model, kept counts)."""
    import crease
    tv = np.arange(L.LMAX, len(va) - 1)
    Hv = np.stack([va[tv - j] for j in range(max(lags) + 1)], 1)
    yv = va[tv + 1]
    p0, p2 = [], []
    for P in CAPS:
        for seed in SEEDS:
            g = L.hinge_on(tr, va, L.splat_on(tr, va, lags, seed, P))[0]
            o = L.OnLags(crease.Occluded(g.f), lags)
            for pool, m in ((p0, g), (p2, o)):
                pool.append((float(np.mean((np.asarray(m.predict(Hv)).reshape(-1) - yv) ** 2)), m))
    out = []
    for pool in (p0, p2):
        best = min(v for v, _ in pool)
        kept = [m for v, m in pool if v <= 10 * best]
        out.append((L.Median(kept), len(kept)))
    return out


def setup_map(kind, d):
    import ladder as L, run_learning_curve as RLC
    if kind == "mg":
        L.LMAX, L.T0 = d + 6, d + 20
    else:
        L.LMAX, L.T0 = max(25, d + 5), max(40, d + 20)
    RLC.HIST = max(RLC.HIST, L.LMAX)
    return L


def load_map(kind, d, ic):
    import gen_maps, gen_mg
    tr, va, te = gen_mg.load(d, ic) if kind == "mg" else gen_maps.load(kind, d, ic)
    return tr[:10_000], va[:2500], te


def lags_for(L, kind, tr, va):
    lags = L.select_lags(tr, va)
    if kind != "mg":
        return lags
    from dilate_test_core import locquad_val  # v1's dilation, as confirm_v1.py
    cur = sorted(lags); e = locquad_val(tr, va, cur)
    while len(cur) < 8:
        cands = [c for c in sorted({l + s for l in cur for s in (-1, 1)} - set(cur)) if 0 <= c < L.LMAX]
        if not cands:
            break
        sc = {c: locquad_val(tr, va, sorted(cur + [c])) for c in cands}
        c = min(sc, key=sc.get)
        if sc[c] > 0.98 * e:
            break
        cur, e = sorted(cur + [c]), sc[c]
    return cur


def baselines(L, tr, va, lags, score):
    import lolimot
    from confirm_v0 import fit_validated_adaptive
    from baselines_local import classical_candidates
    t, tv = np.arange(L.LMAX, len(tr) - 1), np.arange(L.LMAX, len(va) - 1)
    X, y, Xv, yv = L.lagged(tr, lags, t), tr[t + 1], L.lagged(va, lags, tv), va[tv + 1]
    res = {}
    for meth, nm in (("lp_sel", "Farmer-Sidorowich local polynomial"), ("smap_sel", "S-map (Sugihara)")):
        cands = [c for c in classical_candidates(len(lags))[nm] if getattr(c, "k", 0) < len(t) - 1]
        _, g, _ = fit_validated_adaptive(cands, len(lags), X, y, Xv, yv, log=lambda s: None)
        res[meth] = score(L.OnLags(g, lags))
    for deg, key in ((1, "lolimot_sel"), (2, "lolimotq_sel")):
        m = lolimot.Lolimot(degree=deg).fit(X, y, Xv, yv)
        res[key] = dict(score(L.OnLags(m, lags)), models=m.n_models, capped=bool(m.capped))
    return res


def run_map(kind, d, ic):
    L = setup_map(kind, d)
    tr, va, te = load_map(kind, d, ic)
    t0 = time.time()
    lags = lags_for(L, kind, tr, va)
    (m0, k0), (m2, k2) = pool_v2(L, tr, va, lags)
    res = dict(part="map", kind=kind, d=d, ic=ic, n=10_000, lags=lags,
               hdcgs_v2=dict(L.score(m2, te), kept=k2), hdcgs_v0=dict(L.score(m0, te), kept=k0), seconds_v2=time.time() - t0)
    res.update(baselines(L, tr, va, lags, lambda m: L.score(m, te)))
    best = min(res[k]["mse"] for k in ("lp_sel", "smap_sel", "lolimot_sel", "lolimotq_sel"))
    print(f"V2 {kind}{d} ic{ic} lags {lags}: v2 {res['hdcgs_v2']['mse']:.2e}  v0 {res['hdcgs_v0']['mse']:.2e}  best baseline {best:.2e}",
          flush=True)
    write(res)


def causal_clean(s, lags, ref, passes=3, k=None):
    """Causal local projection: value s_i is moved by the first coordinate of the projection of its own triple
    (s_i, s_{i-1-l1}, ...) onto the local tangent plane of the k nearest reference triples. Only indices <= i are
    used, and earlier values are corrected first, so the cleaned inputs of a forecast at time t never see s_{t+1}."""
    from noise_dev import triples, KNN
    from scipy.spatial import cKDTree
    k = k or KNN
    q, R = len(lags), triples(ref, lags)[0]
    tree = cKDTree(R)
    s = np.array(s, dtype=np.float64)
    for _ in range(passes):
        W, cols = triples(s, lags)
        _, nb = tree.query(W, k)
        new = s.copy()
        for i in range(len(W)):
            P = R[nb[i]]; c = P.mean(0)
            V = np.linalg.svd(P - c, full_matrices=False)[2][:q]
            new[cols[0][i]] = (c + (W[i] - c) @ V.T @ V)[0]
        s = new
    return s


def run_noise(d, ic, sigmas=(0.01, 0.001)):
    import gen_maps
    from noise_dev import project
    L = setup_map("lozi", d)
    a, b = (float(v) for v in gen_maps.PARAMS["lozi"])
    tr0, va0, te0 = gen_maps.load("lozi", d, ic)
    tr0, va0, te0 = tr0[:10_000], va0[:2500], te0[:20_000]
    s = np.std(tr0)
    W = L.LMAX  # history width: a selected lag can exceed d
    for sig in sigmas:
        t0 = time.time()
        rng = np.random.default_rng(int(1e6 * sig) + d + 7 * ic)
        tr, va, te = (x + sig * s * rng.standard_normal(len(x)) for x in (tr0, va0, te0))
        t, tv = np.arange(L.T0, len(te) - 1), np.arange(L.T0, len(va) - 1)
        H = lambda S: np.stack([S[t - j] for j in range(W)], 1)
        Hv = lambda S: np.stack([S[tv - j] for j in range(W)], 1)
        clean = te0[t + 1]
        lags = L.select_lags(tr, va)
        (m0, _), (m2, _) = pool_v2(L, tr, va, lags)
        trc, vac = tr.copy(), va.copy()
        for _ in range(3):
            trc, vac = project(trc, lags), project(vac, lags, ref=trc)
        m2c = pool_v2(L, trc, vac, lags)[1][0]
        vac_causal, tec_causal = causal_clean(va, lags, trc), causal_clean(te, lags, trc)
        v_raw = float(np.mean((m2.predict(Hv(va)) - va[tv + 1]) ** 2))
        v_cln = float(np.mean((m2c.predict(Hv(vac_causal)) - va[tv + 1]) ** 2))
        tec = te.copy()
        for _ in range(3):
            tec = project(tec, lags, ref=trc)  # acausal (uses s_{t+1}): diagnostic only
        use = v_cln < v_raw
        mse = lambda m, S: float(np.mean((m.predict(H(S)) - clean) ** 2))
        res = dict(part="noise", kind="lozi", d=d, ic=ic, sigma=sig, lags=lags, cleaning_chosen=bool(use),
                   val_raw=v_raw, val_cleaned=v_cln,
                   exact_noisy_inputs=float(np.mean((1 - a * np.abs(te[t - (d - 2)]) + b * te[t - (d - 1)] - clean) ** 2)),
                   hdcgs_v0=mse(m0, te), hdcgs_v2_raw=mse(m2, te), hdcgs_v2_cleaned=mse(m2c, tec_causal),
                   diag_cleaned_acausal_inputs=mse(m2c, tec),
                   test_noise_left_causal=float(np.std(tec_causal[t] - te0[t]) / (sig * s)), seconds=time.time() - t0)
        res["hdcgs_v2"] = res["hdcgs_v2_cleaned"] if use else res["hdcgs_v2_raw"]
        print(f"V2 noise lozi{d} ic{ic} sigma {sig:g}: exact(noisy in) {res['exact_noisy_inputs']:.2e}  v0 {res['hdcgs_v0']:.2e}  "
              f"v2 {res['hdcgs_v2']:.2e} (cleaning {'on' if use else 'off'}; causal-clean {res['hdcgs_v2_cleaned']:.2e}, "
              f"acausal diag {res['diag_cleaned_acausal_inputs']:.2e})", flush=True)
        write(res)


def run_flow(system, seed):
    import ks_hd as K, chaos_data_extra as E
    import generator as G
    from gscn import fit_trend, fit_splat_field
    from bench_common import GSCN_CONFIG
    from vpt_eval import vpt
    K.SYSTEM = system
    tr, tests = K.load(seed)
    ntr = int(0.9 * len(tr))
    lam = E.lyapunov_lattice(K.exact_step(), tr[-1], n_steps=4000)
    te = tests.astype(np.float64)
    Ng = te.shape[-1]
    Xt, Yt = te[:, :-1].reshape(-1, Ng), te[:, 1:].reshape(-1, Ng)
    res = dict(part="flow", system=system, seed=seed, lambda_per_step=lam)
    t0 = time.time()
    if system == "l96":
        dt, best = 0.01, None
        D, Dv = G.deriv(tr[:ntr], dt), G.deriv(tr[ntr:], dt)
        rng = np.random.default_rng(0)
        for offs in ((-2, -1, 0, 1), (-2, -1, 0, 1, 2)):
            cols = [K.OFFS.index(o) for o in offs]
            X = K.stencil(tr[4:ntr - 4]).reshape(-1, len(K.OFFS))[:, cols]; y = D.reshape(-1)
            Xv = K.stencil(tr[ntr + 4:len(tr) - 4]).reshape(-1, len(K.OFFS))[:, cols]; yv = Dv.reshape(-1)
            s = np.sort(rng.choice(len(X), min(200_000, len(X)), replace=False)); X, y = X[s], y[s]
            s = np.sort(rng.choice(len(Xv), min(50_000, len(Xv)), replace=False)); Xv, yv = Xv[s], yv[s]
            v, dg, pr = fit_trend(X, y, Xv, yv, log=lambda s_: None)
            cands = [(v, "poly", pr.predict)]
            f = fit_splat_field(X, y, Xv, yv, GSCN_CONFIG["rounds"], GSCN_CONFIG["Kmax"], lambda s_: None, solver="auto")
            cands.append((float(np.mean((np.asarray(f.predict(Xv)).reshape(-1) - yv) ** 2)), "splat",
                          lambda Z, f=f: np.asarray(f.predict(Z)).reshape(-1)))
            for c in cands:
                if best is None or c[0] < best[0]:
                    best = (c[0], c[1], c[2], cols, offs)
        v, kind, fp, cols, offs = best
        field = lambda x: np.asarray(fp(K.stencil(x).reshape(-1, len(K.OFFS))[:, cols])).reshape(x.shape)

        def step(x, h=dt):
            x = np.asarray(x, np.float64)
            k1 = field(x); k2 = field(x + 0.5 * h * k1); k3 = field(x + 0.5 * h * k2); k4 = field(x + h * k3)
            return x + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        info = dict(field=kind, offsets=list(offs), val_field=v)
    else:
        fits = [G.ks_consistent(jet=j, lin_order=4, seed=seed) for j in (1, 2)]
        fit = min(fits, key=lambda r: r["val"])
        k = 2 * np.pi / K.L_ * np.fft.fftfreq(Ng, 1.0 / Ng); k[Ng // 2] = 0.0
        p = np.array(fit["coef"]); jet = fit["jet"]
        lamk = sum(p[n] * (1j * k) ** n for n in range(5))
        dk = lambda U, n: np.real(np.fft.ifft((1j * k) ** n * np.fft.fft(U, axis=-1), axis=-1))
        pairs = [(i, j) for i in range(jet + 1) for j in range(i, jet + 1)]

        def Nfun(U, wq=p[5:]):
            J = [dk(U, n) for n in range(jet + 1)]
            return sum(c * J[i] * J[j] for c, (i, j) in zip(wq, pairs))
        step = G.LearnedETD(lamk, Nfun, 0.25).step
        info = dict(jet=jet, val=fit["val"], coef=fit["coef"])
    one = float(np.mean((step(Xt[::10]) - Yt[::10]) ** 2))
    res["hdcgs_v2_generator"] = dict(test_mse=one, vpt=vpt(lambda s: step(s.astype(np.float64)), tests, lam, 1.0),
                                     seconds=time.time() - t0, **info)
    # local NG-RC, as ks_hd.py: validated stencil polynomial on the increment, radius chosen on validation
    X1, y1 = K.rows(tr[:ntr], K.MAX_TRAIN, 0); Xv1, yv1 = K.rows(tr[ntr:], K.MAX_VAL, 1)
    nb = None
    for r in K.RADII_NGRC[system]:
        c = [K.OFFS.index(o) for o in range(-r, r + 1)]
        v, dg, pr = fit_trend(X1[:, c], y1, Xv1[:, c], yv1, log=lambda s_: None)
        if nb is None or v < nb[0]:
            nb = (v, r, pr, c)
    _, r, pr, c = nb
    st1 = lambda s: s + np.asarray(pr.predict(K.stencil(np.asarray(s, np.float64)).reshape(-1, len(K.OFFS))[:, c])).reshape(np.shape(s))
    res["ngrc_local"] = dict(radius=r, test_mse=float(np.mean((st1(Xt[::10]) - Yt[::10]) ** 2)),
                             vpt=vpt(lambda s: st1(s.astype(np.float64)), tests, lam, 1.0))
    print(f"V2 flow {system} seed {seed}: generator one-step {one:.2e} VPT {res['hdcgs_v2_generator']['vpt']['mean']:.2f} | "
          f"NG-RC {res['ngrc_local']['test_mse']:.2e} VPT {res['ngrc_local']['vpt']['mean']:.2f}", flush=True)
    write(res)


def run_laser():
    from noise_dev import project
    L = setup_map("lozi", 20)                      # window LMAX = 25, T0 = 40, as the d = 20 maps
    x = np.load(os.path.join(HERE, "data", "santafe_A.npy"))
    x = (x - x[:6000].mean()) / x[:6000].std()     # training statistics only
    tr, va, te = x[:6000], x[6000 - L.T0:7500], x[7500 - L.T0:]   # validation/test keep their own history window
    t0 = time.time()
    lags = L.select_lags(tr, va)
    (m0, k0), (m2, k2) = pool_v2(L, tr, va, lags)
    trc, vac = tr.copy(), va.copy()
    for _ in range(3):
        trc, vac = project(trc, lags), project(vac, lags, ref=trc)
    m2c = pool_v2(L, trc, vac, lags)[1][0]
    W = L.LMAX
    tv = np.arange(L.T0, len(va) - 1)
    Hv = lambda S: np.stack([S[tv - j] for j in range(W)], 1)
    v_raw = float(np.mean((m2.predict(Hv(va)) - va[tv + 1]) ** 2))
    v_cln = float(np.mean((m2c.predict(Hv(causal_clean(va, lags, trc))) - va[tv + 1]) ** 2))
    use = v_cln < v_raw
    tec = causal_clean(te, lags, trc)

    t = np.arange(L.T0, len(te) - 1)
    H = lambda S: np.stack([S[t - j] for j in range(W)], 1)
    y = te[t + 1]
    mse = lambda m, S: float(np.mean((m.predict(H(S)) - y) ** 2))
    res = dict(part="laser", system="santafe_A", n_train=6000, n_val=1500, n_test=len(t), lags=lags,
               cleaning_chosen=bool(use), val_raw=v_raw, val_cleaned=v_cln, series_var_test=float(np.var(y)),
               hdcgs_v0=dict(mse=mse(m0, te), kept=k0), hdcgs_v2_raw=dict(mse=mse(m2, te), kept=k2),
               hdcgs_v2_cleaned=dict(mse=mse(m2c, tec)), persistence=dict(mse=float(np.mean((te[t] - y) ** 2))))
    res["hdcgs_v2"] = res["hdcgs_v2_cleaned"] if use else res["hdcgs_v2_raw"]
    sc = lambda m: dict(mse=mse(m, te))
    res.update(baselines(L, tr, va, lags, sc))
    res["seconds"] = time.time() - t0
    best = min(res[k]["mse"] for k in ("lp_sel", "smap_sel", "lolimot_sel", "lolimotq_sel"))
    print(f"V2 laser lags {lags}: v2 {res['hdcgs_v2']['mse']:.3e} (cleaning {'on' if use else 'off'})  v0 {res['hdcgs_v0']['mse']:.3e}  "
          f"best baseline {best:.3e}  (normalised units; test variance {res['series_var_test']:.2f})", flush=True)
    write(res)


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "map":
        run_map(a[1], int(a[2]), int(a[3]))
    elif a[0] == "laser":
        run_laser()
    elif a[0] == "noise":
        run_noise(int(a[1]), int(a[2]))
    else:
        run_flow(a[1], int(a[2]))
