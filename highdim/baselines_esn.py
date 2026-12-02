"""A reservoir baseline on the flows and a scalar Lorenz-96 test.

  esn <ks|l96> <seed> <r>   the parallel reservoir computer (parallel_esn.py, after Pathak et al. 2018, as on the
                            lattice) on the flow seeds 5-6: one reservoir per site driven by its
                            radius-r stencil, weights shared by all sites; spectral radius, input scale and leak on a
                            3 x 3 x 2 grid and the ridge on parallel_esn's path, chosen on the one-step validation MSE
                            (last 10% of the training series, 100-step washout) with 300 nodes per site; the best
                            setting is then refitted with 1000 nodes. Test: one-step MSE (teacher forced after a
                            100-step warm-up) and the VPT (eps = 0.5, Lyapunov times) in closed loop from step 100 of
                            the 40 test trajectories that the noise-gated pool, SINDy and NG-RC were scored on (they start at step 0).
                            Training rows are subsampled to 400 000 (parallel_esn), validation rows to 100 000.
  l96x <seed>               one coordinate of Lorenz-96 (d = 40, F = 8; extended-precision RK4 at h = 0.01, sampled
                            every 0.05 time units, x_1 observed, float32 storage; transient 100 time units, then
                            10^4 training, 2500 validation and 5*10^4 test values), fresh seeds 1-2: The noise-gated pool map rule
                            (hd_rule.pool_v3 on hd_base's delay selection, window L = 45) and the base pool's map baselines
                            on the selected delays (local polynomial, S-map, LOLIMOT, LOLIMOT-Q), the local polynomial
                            and the S-map on the full window, and persistence. Scores as for the maps: one-step test
                            MSE (from the 60th test value) and the unexplained variance after 5 closed-loop steps.
The globally coupled networks run with gcm_test.py <system> <site> <seed> (fresh network seeds 1-2).

    python highdim/baselines_esn.py esn ks 5 2        -> highdim/results/baselines_esn.jsonl
    python highdim/baselines_esn.py l96x 1
"""
import os as _os, sys as _sys
_sys.path += [_os.path.normpath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", _d)) for _d in ('src',)]
import itertools, json, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path[:0] = [HERE, REPO, os.path.join(REPO, "prototypes"), os.path.join(REPO, "probes")]
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import numpy as np

OUT = os.environ.get("EXT3_OUT") or os.path.join(HERE, "results", "baselines_esn.jsonl")
WORKERS = int(os.environ.get("EXT3_WORKERS", "6"))   # processes for the reservoir's grid within one job
GRID = list(itertools.product((0.3, 0.6, 0.9), (0.1, 0.5, 1.0), (0.3, 1.0)))   # rho, sigma, leak (parallel_esn's)
MAX_VAL_ROWS = 100_000


def write(res):
    with open(OUT, "a") as fh:
        fh.write(json.dumps(res) + "\n")


# ---------------------------------------------------------------- parallel reservoir on the flows
def _flow(system, seed):
    import ks_hd as K
    K.SYSTEM = system
    tr, tests = K.load(seed)
    return K, tr, tests


def stencil_inputs(S, r, mu, sd):
    Z = (S - mu) / sd
    return np.stack([np.roll(Z, -o, -1) for o in range(-r, r + 1)], -1)   # (..., N, 2r+1); offset o -> x_{i+o}


def _fit_one(args):
    """One grid setting: parallel_esn.fit_select's loop for a single (rho, sigma, leak), validation rows subsampled."""
    system, seed, r, n_res, rho, sigma, leak = args
    from parallel_esn import ParallelESN, RIDGES, WASHOUT
    from linsolve import RidgePath
    K, tr, _ = _flow(system, seed)
    mu, sd = tr.mean(), tr.std()
    Y = tr[1:]
    T, d = Y.shape
    n_tr = int(0.9 * T)
    rng = np.random.default_rng(0)
    m = ParallelESN(2 * r + 1, n_res, rho, sigma, leak)
    R = np.zeros((d, n_res))
    path, Fv, Yv = RidgePath(), [], []
    keep = min(1.0, 400_000 / max(1, (n_tr - WASHOUT) * d))
    keep_v = min(1.0, MAX_VAL_ROWS / max(1, (T - n_tr) * d))
    for t in range(T):
        Ut = stencil_inputs(tr[t], r, mu, sd)            # (d, 2r+1), built step by step (no (T, d, 2r+1) array)
        R = m.step(R, Ut)
        if t < WASHOUT:
            continue
        F = ParallelESN.feats(R, Ut)
        if t < n_tr:
            sel = rng.uniform(size=d) < keep
            if sel.any():
                path.add(F[sel], Y[t][sel])
        else:
            sel = rng.uniform(size=d) < keep_v
            if sel.any():
                Fv.append(F[sel]); Yv.append(Y[t][sel])
    Fv, Yv = np.concatenate(Fv), np.concatenate(Yv)
    best = None
    for lam, Wo in path.solutions(RIDGES):
        v = float(np.mean((Fv @ Wo.reshape(-1) - Yv) ** 2))
        if np.isfinite(v) and (best is None or v < best[0]):
            best = (v, dict(rho=rho, sigma=sigma, leak=leak, ridge=lam, n_res=n_res), Wo.reshape(-1))
    return best


def _score(system, seed, r, prm, Wo):
    from parallel_esn import ParallelESN, WASHOUT
    import chaos_data_extra as E
    from vpt_eval import vpt
    K, tr, tests = _flow(system, seed)
    mu, sd = tr.mean(), tr.std()
    m = ParallelESN(2 * r + 1, prm["n_res"], prm["rho"], prm["sigma"], prm["leak"])
    lam = E.lyapunov_lattice(K.exact_step(), tr[-1], n_steps=4000)   # per sample, as hd_base.run_flow
    te = tests.astype(np.float64)
    n, T, d = te.shape
    R = np.zeros((n, d, m.n_res))
    for t in range(WASHOUT):
        R = m.step(R, stencil_inputs(te[:, t], r, mu, sd))
    Rt, se, cnt = R.copy(), 0.0, 0
    for t in range(WASHOUT, T - 1):
        Ut = stencil_inputs(te[:, t], r, mu, sd)
        Rt = m.step(Rt, Ut)
        se += float(np.sum((ParallelESN.feats(Rt, Ut) @ Wo - te[:, t + 1]) ** 2)); cnt += n * d
    state = {"R": R}

    def step(x):
        Ux = stencil_inputs(x.astype(np.float64), r, mu, sd)
        state["R"] = m.step(state["R"], Ux)
        return ParallelESN.feats(state["R"], Ux) @ Wo
    return dict(test_mse=se / cnt, vpt=vpt(step, tests[:, WASHOUT:], lam, 1.0), lambda_per_step=lam, vpt_start=WASHOUT)


def run_esn(system, seed, r):
    from multiprocessing import Pool
    t0 = time.time()
    _flow(system, seed)                                  # generate the data once, before the workers read it
    with Pool(min(WORKERS, len(GRID))) as pool:
        fits = pool.map(_fit_one, [(system, seed, r, 300, *g) for g in GRID])
    fits = [f for f in fits if f is not None]
    v300, prm300, W300 = min(fits, key=lambda f: f[0])
    s300 = _score(system, seed, r, prm300, W300)
    print(f"EXT3 esn {system} seed {seed} r {r} n 300: val {v300:.3e} {prm300}  one-step {s300['test_mse']:.2e}  "
          f"VPT {s300['vpt']['mean']:.2f}", flush=True)
    big = _fit_one((system, seed, r, 1000, prm300["rho"], prm300["sigma"], prm300["leak"]))
    s1000 = _score(system, seed, r, big[1], big[2])
    print(f"EXT3 esn {system} seed {seed} r {r} n 1000: val {big[0]:.3e}  one-step {s1000['test_mse']:.2e}  "
          f"VPT {s1000['vpt']['mean']:.2f}", flush=True)
    write(dict(part="esn", system=system, seed=seed, r=r, val_300=v300, params_300=prm300, esn_300=s300,
               val_1000=big[0], params_1000=big[1], esn_1000=s1000, grid=GRID, seconds=time.time() - t0))


# ---------------------------------------------------------------- one coordinate of Lorenz-96
D96, F96, H96, EVERY, TRANS = 40, 8, 0.01, 5, 100.0
NTR, NVA, NTE = 10_000, 2_500, 50_000


def l96_scalar(seed):
    """x_1 of Lorenz-96 every EVERY * H96 time units; float128 RK4 (chaos_data_lorenz96.rk4_step); float32 storage."""
    f = os.path.join(HERE, "data", f"l96x_{D96}_s{seed}.npz")
    if os.path.exists(f):
        z = np.load(f)
        return z["train"].astype(np.float64), z["val"].astype(np.float64), z["test"].astype(np.float64)
    import chaos_data_lorenz96 as L96
    LD = np.longdouble
    rng = np.random.default_rng(1000 + seed)
    x = (F96 + LD("0.01") * rng.standard_normal(D96)).astype(LD)
    for _ in range(int(round(TRANS / H96))):
        x = L96.rk4_step(x, LD(H96), LD(F96))
    s = np.empty(NTR + NVA + NTE, dtype=LD)
    for i in range(len(s)):
        s[i] = x[0]
        for _ in range(EVERY):
            x = L96.rk4_step(x, LD(H96), LD(F96))
    s = s.astype(np.float32)
    os.makedirs(os.path.dirname(f), exist_ok=True)
    np.savez(f, train=s[:NTR], val=s[NTR:NTR + NVA], test=s[NTR + NVA:])
    return s[:NTR].astype(np.float64), s[NTR:NTR + NVA].astype(np.float64), s[NTR + NVA:].astype(np.float64)


def run_l96x(seed):
    import hd_base as C, hd_rule as V
    L = C.setup_map("l96x", D96)                 # window L = max(25, d + 5) = 45, first scored value T0 = 60
    tr, va, te = l96_scalar(seed)
    t0 = time.time()
    lags = C.lags_for(L, "l96x", tr, va)
    V.LAST.clear()
    (m0, k0), (m3, k3) = V.pool_v3(L, tr, va, lags)
    rec = V.LAST[0]
    res = dict(part="l96x", seed=seed, d=D96, every=EVERY * H96, n=NTR, lags=lags,
               hdcgs_v3=dict(L.score(m3, te), kept=k3), hdcgs_v2=L.score(rec["v2"], te), pool=V.info(rec),
               seconds_v3=time.time() - t0, series_var=float(np.var(te)))
    res.update(C.baselines(L, tr, va, lags, lambda m: L.score(m, te)))
    # the local methods on the full window, and persistence
    from hd_select import fit_validated_adaptive
    from baselines_local import classical_candidates
    full = list(range(L.LMAX))
    t, tv = np.arange(L.LMAX, len(tr) - 1), np.arange(L.LMAX, len(va) - 1)
    X, y, Xv, yv = L.lagged(tr, full, t), tr[t + 1], L.lagged(va, full, tv), va[tv + 1]
    for meth, nm in (("lp_full", "Farmer-Sidorowich local polynomial"), ("smap_full", "S-map (Sugihara)")):
        cands = [c for c in classical_candidates(len(full))[nm] if getattr(c, "k", 0) < len(t) - 1]
        _, g, _ = fit_validated_adaptive(cands, len(full), X, y, Xv, yv, log=lambda s: None)
        res[meth] = L.score(L.OnLags(g, full), te)
    res["persistence"] = L.score(L.OnLags(type("P", (), {"predict": staticmethod(lambda Z: Z[:, 0])})(), [0]), te)
    best = min(res[k]["mse"] for k in ("lp_sel", "smap_sel", "lolimot_sel", "lolimotq_sel", "lp_full", "smap_full"))
    print(f"EXT3 l96x seed {seed} lags {lags}: v3 {res['hdcgs_v3']['mse']:.2e} (gate {'open' if rec['gate_open'] else 'shut'})"
          f"  best baseline {best:.2e}  persistence {res['persistence']['mse']:.2e}  var {res['series_var']:.2e}", flush=True)
    res["seconds"] = time.time() - t0
    write(res)


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "esn":
        run_esn(a[1], int(a[2]), int(a[3]))
    elif a[0] == "l96x":
        run_l96x(int(a[1]))
    else:
        sys.exit(__doc__)
