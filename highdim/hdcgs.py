"""HD-CGS: splat fields on selected inputs, with local, reduction and vector-field candidates chosen on validation data
behind a noise gate.

The gate: a candidate is considered only where the base pool's validation MSE is above ROUND_FACTOR (1000) times the
float32 rounding floor of the validation targets, and replaces the base only if its validation MSE is at least 5% below
the base's. Where the base sits at the floor, the model is the base.

  map      (scalar series)       the base map pool (hd_rule.pool_v3) + the nested local method (nested_local.py): the
                                 local polynomial and the S-map on the selected delays and on the full window
  network  (multi-site maps,     the base map pool on the selected inputs (gcm_test.hdcgs) + the reduction components
            every site observed) (reduction.py): mean field y_i = h(x_i) + mean_j g(x_j), projection y_i = H(a_i . x)

  flow     (real-valued stencil  the generator families fitted through the integrator (hd_rule.flow_l96) + a splat
            flows: Lorenz-96)    vector field: the best family's features plus a 1-D splat field of the site's own
                                 value and hinges |x_i - k| at kinks located by hinge search on the derivative residual
                                 (chua_dev.py), fitted through the integrator by the same fixed-point fit. Not offered on
                                 Kuramoto--Sivashinsky (spectral integrator) or the shell model (complex field).

    python highdim/hdcgs.py map <lozi|henon|mg|l96x|kinkd> <d> <ic>     (kinkd: d = D, ic = starting point)
    python highdim/hdcgs.py network <gcm_logistic|gcm_tent|rand_tent> <site> <seed>
    python highdim/hdcgs.py flow l96 <seed>
    python highdim/hdcgs.py flow chua <seed>
    -> highdim/results/hdcgs.jsonl (or $HDCGS_OUT); HDCGS_BASELINES=1 also runs the local baselines on map units
"""
import os as _os, sys as _sys
_sys.path += [_os.path.normpath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", _d)) for _d in ('src',)]
import os, sys, json, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.dirname(HERE)]
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import numpy as np

ROUND_FACTOR = 1000.0
MARGIN = 0.95
BASELINES = os.environ.get("HDCGS_BASELINES") == "1"
OUT = os.environ.get("HDCGS_OUT") or os.path.join(HERE, "results", "hdcgs.jsonl")


def write(res):
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "a") as fh:
        fh.write(json.dumps(res, default=float) + "\n")


def gate_choice(v3_val, floor, cands):
    """cands: {name: validation MSE}. The model's choice: 'base' unless the gate is open and a candidate is >= 5% better."""
    gate = bool(v3_val > ROUND_FACTOR * floor)
    if not gate or not cands:
        return gate, "base"
    name = min(cands, key=cands.get)
    return gate, (name if cands[name] < MARGIN * v3_val else "base")


def run_map(kind, d, ic):
    import hd_base as C, hd_rule as V, nested_local as NL
    t0 = time.time()
    if kind == "kinkd":                          # the kinked delay maps: d = D active delays
        import gen_kinkd as GK
        L = C.setup_map("kinkd", 20)
        tr, va, te = GK.load(d, ic)
        tr, va = tr[:10_000], va[:2500]
    else:
        L, tr, va, te = NL.load(kind, d, ic)
    lags = C.lags_for(L, kind, tr, va)
    V.LAST.clear()
    _, (m3, k3) = V.pool_v3(L, tr, va, lags)
    rec = V.LAST[0]
    m4, info = NL.nested(L, tr, va, lags, m3, rec)
    res = dict(rule="map", kind=kind, d=d, ic=ic, lags=lags, base=L.score(m3, te), model=L.score(m4, te),
               gate=info["gate"], chosen=info["chosen"], val_v3=info["val_v3"], val_candidates=info.get("val_local"),
               rounding_floor=rec["rounding_floor"], seconds=time.time() - t0)
    if BASELINES:
        res.update(C.baselines(L, tr, va, lags, lambda m: L.score(m, te)))
    print(f"map {kind}{d} ic{ic}: gate {'open' if res['gate'] else 'shut'}, chosen {res['chosen']}; test MSE base "
          f"{res['base']['mse']:.3e} model {res['model']['mse']:.3e}", flush=True)
    write(res)


def run_network(system, site, seed):
    import gcm_test as G, reduction as RD
    t0 = time.time()
    S, step = G.generate(system, seed)
    X, Y = S[:-1], S[1:]
    tr, va = slice(0, G.NTR), slice(G.NTR, G.NTR + G.NVA)
    te = slice(G.NTR + G.NVA, G.NTR + G.NVA + G.NTE)
    Xtr, Ytr, Xva, Yva, Xte, Yte = X[tr], Y[tr], X[va], Y[va], X[te], Y[te]
    ytr, yva, yte = Ytr[:, site], Yva[:, site], Yte[:, site]
    mse = lambda p, y: float(np.mean((np.asarray(p).reshape(-1) - y) ** 2))
    cols = G.select_inputs(Xtr, ytr, Xva, yva)
    m3, info = G.hdcgs(Xtr[:, cols], ytr, Xva[:, cols], yva)
    v3_val = info["val_wide"] if info.get("wide_chosen") else info["val_v2"]
    floor = float(np.mean(np.spacing(np.abs(yva.astype(np.float32))).astype(np.float64) ** 2) / 12)
    res = dict(rule="network", system=system, site=site, seed=seed, selected=cols, base=dict(test=mse(m3.predict(Xte[:, cols]), yte),
               val=v3_val), exact=mse(np.asarray(step(Xte))[:, site], yte), rounding_floor=floor)
    cands, models = {}, {}
    if v3_val > ROUND_FACTOR * floor:
        mf, hist = RD.fit_meanfield(Xtr, Ytr, Xva, Yva, log=lambda s: None)
        cands["meanfield"] = mse(mf.predict_all(Xva)[:, site], yva)
        models["meanfield"] = lambda Z, mf=mf: mf.predict_all(Z)[:, site]
        vp, pr = RD.fit_projection(Xtr, ytr, Xva, yva, log=lambda s: None)
        cands["projection"] = mse(pr.predict(Xva), yva)
        models["projection"] = pr.predict
        res["candidates"] = {k: dict(val=v, test=mse(models[k](Xte), yte)) for k, v in cands.items()}
    res["gate"], res["chosen"] = gate_choice(v3_val, floor, cands)
    res["model"] = dict(test=res["base"]["test"] if res["chosen"] == "base" else res["candidates"][res["chosen"]]["test"])
    res["seconds"] = time.time() - t0
    print(f"network {system} site {site} seed {seed}: gate {'open' if res['gate'] else 'shut'}, chosen {res['chosen']}; "
          f"test MSE base {res['base']['test']:.3e} model {res['model']['test']:.3e} exact {res['exact']:.3e}", flush=True)
    write(res)


def run_flow_chua(seed):
    """The coupled Chua chain: chua_dev.main's families, fitted through the integrator; the base generator family is
    'poly3'; the model also offers 'splat' and 'splat+kinks' and chooses by validation."""
    import chua_dev
    rows = []
    tmp = OUT + f".chua{seed}.tmp"
    os.environ["CHUA_OUT"] = tmp
    chua_dev.main(seed)
    r = json.loads(open(tmp).read().strip().splitlines()[-1]); os.remove(tmp)
    floor = None
    cands = {k: r[k]["val_best"] for k in ("splat", "splat+kinks") if k in r}
    v3v = r["poly3"]["val_best"]
    import chua as CH
    tr, _ = CH.load(seed)
    yv = tr[int(0.9 * len(tr)):]
    floor = float(np.mean(np.spacing(np.abs(yv.astype(np.float32))).astype(np.float64) ** 2) / 12)
    gate, chosen = gate_choice(v3v, floor, cands)
    res = dict(rule="flow", system="chua", seed=seed, gate=gate, chosen=chosen, rounding_floor=floor,
               base=r["poly3"], model=r["poly3"] if chosen == "base" else r[chosen], families=r)
    print(f"flow chua seed {seed}: chosen {chosen}; VPT base {res['base']['vpt']['mean']:.2f} model {res['model']['vpt']['mean']:.2f}",
          flush=True)
    write(res)


def run_flow_l96(seed):
    """hd_rule.flow_l96's generator families (unchanged), then, behind the gate, the splat vector field family."""
    import ks_hd as K, generator as Gn, hd_rule as V, reduction as RD
    from chua_dev import hinge_search
    from vpt_eval import vpt
    from chaos_data_extra import lyapunov_lattice
    t0 = time.time()
    K.SYSTEM = "l96"
    tr, tests = K.load(seed)
    ntr, dt = int(0.9 * len(tr)), 0.01
    lam = lyapunov_lattice(K.exact_step(), tr[-1], n_steps=4000)
    te = tests.astype(np.float64); Ng = te.shape[-1]
    Xt, Yt = te[:, :-1].reshape(-1, Ng), te[:, 1:].reshape(-1, Ng)
    rng = np.random.default_rng(0)
    iv = np.sort(rng.choice(np.arange(ntr, len(tr) - 1), 2000, replace=False))
    rr = np.sort(rng.choice(ntr - 1, V.PICARD_ROWS, replace=False))
    U, dY = tr[rr], tr[rr + 1] - tr[rr]
    D = Gn.deriv(tr[:ntr], dt)
    fams = []
    for offs in ((-2, -1, 0, 1), (-2, -1, 0, 1, 2)):
        for deg in (2, 3):
            feats = lambda S, offs=offs, deg=deg: V.polyd(np.stack([np.roll(S, -o, -1) for o in offs], -1), deg)
            field = lambda w, x, feats=feats: feats(x) @ w
            sr = np.sort(rng.choice(len(D), 5000, replace=False))
            w0 = V._lstsq(feats(tr[4:ntr - 4][sr]).reshape(-1, feats(tr[:1]).shape[-1]), D[sr].reshape(-1))
            val = lambda w, field=field: float(np.mean((V.rk4_step(field, w, dt, 1)(tr[iv]) - tr[iv + 1]) ** 2))
            w, hist, kept = V.picard(w0, feats, field, dt, 1, U, dY, val)
            fams.append(dict(name=f"poly offsets {list(offs)} degree {deg}", val=min(hist), w=w, field=field, feats=feats))
    v3 = min(fams, key=lambda f: f["val"])
    floor = float(np.mean(np.spacing(np.abs(tr[iv + 1].astype(np.float32))).astype(np.float64) ** 2) / 12)

    def score(f):
        step = V.rk4_step(f["field"], f["w"], dt, 1)
        return dict(test_mse=float(np.mean((step(Xt[::10]) - Yt[::10]) ** 2)),
                    vpt=vpt(lambda s_: step(s_.astype(np.float64)), tests, lam, 1.0), val=f["val"])
    res = dict(rule="flow", system="l96", seed=seed, lambda_per_step=lam, rounding_floor=floor, base_family=v3["name"],
               base=score(v3))
    cands = {}
    if v3["val"] > ROUND_FACTOR * floor:
        sr = np.sort(rng.choice(len(D), 8000, replace=False))
        Fs = v3["feats"](tr[4:ntr - 4][sr]); p0 = Fs.shape[-1]
        F0, y0 = Fs.reshape(-1, p0), D[sr].reshape(-1)
        w_lin = V._lstsq(F0, y0)
        xr = tr[4:ntr - 4][sr].reshape(-1); resid = y0 - F0 @ w_lin
        k = len(xr) // 5
        f1 = RD._field_1d(xr[k:], resid[k:], xr[:k], resid[:k])
        kinks = np.array(sorted(hinge_search(xr, F0, y0)))
        P = lambda S: RD._phi(f1, S.reshape(-1)).toarray().reshape(S.shape + (-1,))
        feats = lambda S: np.concatenate([v3["feats"](S), P(S)] + ([np.abs(S[..., None] - kinks)] if len(kinks) else []), -1)
        field = lambda w, x: feats(x) @ w
        w0 = V._lstsq(feats(tr[4:ntr - 4][sr]).reshape(-1, feats(tr[:1]).shape[-1]), y0)
        val = lambda w: float(np.mean((V.rk4_step(field, w, dt, 1)(tr[iv]) - tr[iv + 1]) ** 2))
        w, hist, kept = V.picard(w0, feats, field, dt, 1, U, dY, val)
        sv = dict(val=min(hist), w=w, field=field)
        cands["splat vector field"] = sv["val"]
        res["candidates"] = {"splat vector field": dict(score(sv), kinks=kinks.tolist(), splats=int(len(f1.mu)))}
    res["gate"], res["chosen"] = gate_choice(v3["val"], floor, cands)
    res["model"] = res["base"] if res["chosen"] == "base" else res["candidates"][res["chosen"]]
    res["seconds"] = time.time() - t0
    print(f"flow l96 seed {seed}: gate {'open' if res['gate'] else 'shut'}, chosen {res['chosen']}; VPT base "
          f"{res['base']['vpt']['mean']:.2f} model {res['model']['vpt']['mean']:.2f}; one-step base {res['base']['test_mse']:.2e} "
          f"model {res['model']['test_mse']:.2e}", flush=True)
    write(res)


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "map":
        run_map(a[1], int(a[2]), int(a[3]))
    elif a[0] == "network":
        run_network(a[1], int(a[2]), int(a[3]))
    elif a[0] == "flow" and a[1] == "l96":
        run_flow_l96(int(a[2]))
    elif a[0] == "flow" and a[1] == "chua":
        run_flow_chua(int(a[2]))
    else:
        sys.exit(__doc__)
