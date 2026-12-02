"""Neural-network baseline for HD-CGS with a generous GPU budget (a fuller-trained alternative to the CPU MLP of
mlp_maps.py). Same data, splits, inputs and scores as each HD-CGS table; every choice on validation.

Network: a fully connected network on the inputs HD-CGS's baselines get (the selected delays; on the lattice the
radius-r stencil, r in {1, 2} chosen on validation). Inputs and target standardised. Grid: depth 3 or 4 hidden layers,
width 64 or 256, activation tanh or ReLU (8 settings, seed 0); the best setting is refitted with seeds 1 and 2, and the
network with the lowest validation MSE of all is kept. Training: full-batch Adam in float32 (15,000 steps, cosine
learning rate from 1e-3), then in float64 Adam (2,000 steps from 1e-4) and L-BFGS (up to 1,000 iterations, strong
Wolfe); the checkpoint with the lowest validation MSE along the way. The GPU is used when there is one.

    python highdim/nn_gpu.py <unit>      # units: list_units(); -> highdim/results/nn_gpu.jsonl
    python highdim/nn_gpu.py <unit> <file>   # also list_units_v2() (the base pool's map and Mackey-Glass units,
                                             # ICs 20-22, the base pool's delays); -> highdim/results/<file>
"""
import os as _os, sys as _sys
_sys.path += [_os.path.normpath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", _d)) for _d in ('src',)]
import os, sys, json, time
HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path[:0] = [HERE, REPO]
import numpy as np
import torch

OUT = os.path.join(HERE, "results", os.environ.get("NN_GPU_FILE", "nn_gpu.jsonl"))
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
GRID = [(depth, width, act) for depth in (3, 4) for width in (64, 256) for act in ("tanh", "relu")]
ADAM32, ADAM64, LBFGS = 15_000, 2_000, 1_000
CML_ROWS, CML_VAL = 100_000, 25_000  # stencil rows (the CPU baselines' cap is 2e5; full-batch training needs fewer)


def list_units():
    u = [("map", k, 20, "v0", ic) for ic in (1, 2, 3, 4, 5) for k in ("lozi", "henon")]
    u += [("mg", "mg", 100, "v1", ic) for ic in (3, 4, 5)]
    u += [("map", k, 50, "v0", ic) for ic in (1, 2, 3) for k in ("lozi", "henon")]
    u += [("cml", "cml", 32, "-", s) for s in (1, 2)]
    u += [("map", k, d, "v0", ic) for d in (100, 200) for ic in (1, 2, 3) for k in ("lozi", "henon")]
    return u


def list_units_v2():
    """The map and Mackey-Glass units of the base pool (hd_base.py). The base pool uses the selected delays on the maps and
    the dilated delays on Mackey-Glass, so rule "v0" (selected delays) / "v1" (dilated delays) gives the network the base
    pool's inputs."""
    u = [("map", k, d, "v0", ic) for d in (5, 20, 50) for ic in (20, 21, 22) for k in ("lozi", "henon")]
    return u + [("mg", "mg", 100, "v1", ic) for ic in (20, 21, 22)]


def key(u):
    return f"cml{u[2]}_seed{u[4]}" if u[0] == "cml" else f"{u[1]}{u[2]}_{u[3]}_ic{u[4]}"


def net(n_in, depth, width, act):
    A = torch.nn.Tanh if act == "tanh" else torch.nn.ReLU
    layers, k = [], n_in
    for _ in range(depth):
        layers += [torch.nn.Linear(k, width), A()]
        k = width
    return torch.nn.Sequential(*layers, torch.nn.Linear(k, 1))


def train(X, y, Xv, yv, depth, width, act, seed):
    """Returns (validation MSE in standardised units, float64 network on the CPU)."""
    torch.manual_seed(seed)
    m = net(X.shape[1], depth, width, act).to(DEV, torch.float32)
    best = [np.inf, None]

    def tensors(dtype):
        return [torch.tensor(a, dtype=dtype, device=DEV) for a in (X, y.reshape(-1, 1), Xv, yv.reshape(-1, 1))]

    def check(T):
        with torch.no_grad():
            v = float(torch.mean((m(T[2]) - T[3]) ** 2))
        if np.isfinite(v) and v < best[0]:
            best[0], best[1] = v, {k: t.detach().to("cpu", torch.float64).clone() for k, t in m.state_dict().items()}

    T = tensors(torch.float32)
    opt = torch.optim.Adam(m.parameters(), lr=1e-3)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, ADAM32)
    for it in range(ADAM32):
        opt.zero_grad(set_to_none=True)
        loss = torch.mean((m(T[0]) - T[1]) ** 2)
        loss.backward(); opt.step(); sch.step()
        if it % 250 == 249:
            check(T)
    m = m.to(torch.float64)
    T = tensors(torch.float64)
    check(T)
    opt = torch.optim.Adam(m.parameters(), lr=1e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, ADAM64)
    for it in range(ADAM64):
        opt.zero_grad(set_to_none=True)
        loss = torch.mean((m(T[0]) - T[1]) ** 2)
        loss.backward(); opt.step(); sch.step()
        if it % 100 == 99:
            check(T)
    lb = torch.optim.LBFGS(m.parameters(), max_iter=LBFGS, line_search_fn="strong_wolfe", tolerance_grad=1e-15,
                           tolerance_change=1e-18, history_size=50)

    def closure():
        lb.zero_grad(); l_ = torch.mean((m(T[0]) - T[1]) ** 2); l_.backward(); return l_
    try:
        lb.step(closure)
    except Exception:
        pass
    check(T)
    out = net(X.shape[1], depth, width, act).to(torch.float64)
    out.load_state_dict(best[1])
    return best[0], out


def fit(X, y, Xv, yv, log):
    mu, sd = X.mean(0), X.std(0) + 1e-300
    ym, ys = y.mean(), y.std()
    Z, Zv, t, tv = (X - mu) / sd, (Xv - mu) / sd, (y - ym) / ys, (yv - ym) / ys
    res = []
    for depth, width, act in GRID:
        t0 = time.time()
        v, m = train(Z, t, Zv, tv, depth, width, act, 0)
        res.append((v, (depth, width, act, 0), m))
        log(f"    depth {depth} width {width} {act}: val {v * ys ** 2:.3e} ({time.time() - t0:.0f} s)")
    bv, (depth, width, act, _), _ = min(res, key=lambda r: r[0])
    for seed in (1, 2):
        v, m = train(Z, t, Zv, tv, depth, width, act, seed)
        res.append((v, (depth, width, act, seed), m))
        log(f"    best setting, seed {seed}: val {v * ys ** 2:.3e}")
    v, cfg, m = min(res, key=lambda r: r[0])

    class Net:
        def predict(self, Q):
            Zq = (np.atleast_2d(Q) - mu) / sd
            with torch.no_grad():
                return m(torch.tensor(Zq, dtype=torch.float64)).numpy().reshape(-1) * ys + ym
    return Net(), dict(depth=cfg[0], width=cfg[1], act=cfg[2], seed=cfg[3], val=float(v * ys ** 2),
                       grid_val=[float(r[0] * ys ** 2) for r in res])


def lags_for(tr, va, rule, L):
    lags = L.select_lags(tr, va)
    if rule != "v1":
        return lags
    from dilate_test_core import locquad_val  # confirm_v1's delay dilation, exactly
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


def run(u):
    log = lambda s: print(s, flush=True)
    sysname, kind, par, rule, ic = u
    t0 = time.time()
    res = dict(unit=key(u), system=sysname, kind=kind, par=par, rule=rule, ic=ic, device=str(DEV),
               gpu=torch.cuda.get_device_name(0) if DEV.type == "cuda" else None, torch=torch.__version__)
    if sysname == "cml":
        import lattice_confirm as LC
        from gscn import stencil_samples, StencilModel
        tr, tests = LC.load(par, ic)
        ntr = int(0.9 * len(tr))
        X, Y, Xv, Yv = tr[:ntr - 1], tr[1:ntr], tr[ntr:-1], tr[ntr + 1:]
        import chaos_data_extra as E
        lam = E.lyapunov_lattice(lambda x: E.cml_map(np.asarray(x, np.float64), 0.3), tr[-1], n_steps=5000)
        best = None
        for r in (1, 2):
            W, w = stencil_samples(X, Y, r, CML_ROWS)
            Wv, wv = stencil_samples(Xv, Yv, r, CML_VAL, seed=1)
            log(f"  radius {r}: {len(W)} rows")
            f, info = fit(W, w, Wv, wv, log)
            if best is None or info["val"] < best[1]["val"]:
                best = (f, dict(info, radius=r), r)
        f, info, r = best
        res.update(nn=dict(info, **LC.score(StencilModel(f, r).predict, tests, lam)), lambda_per_step=lam)
        log(f"NN {key(u)}: one-step {res['nn']['test_mse']:.2e} VPT {res['nn']['vpt']['mean']:.2f}")
    else:
        import ladder as L, run_learning_curve as RLC
        if kind == "mg":
            import gen_mg
            L.LMAX, L.T0 = par + 6, par + 20
            tr, va, te = gen_mg.load(par, ic)
        else:
            import gen_maps
            L.LMAX, L.T0 = max(25, par + 5), max(40, par + 20)
            tr, va, te = gen_maps.load(kind, par, ic)
        RLC.HIST = max(RLC.HIST, L.LMAX)
        tr, va = tr[:10_000], va[:2500]
        lags = lags_for(tr, va, rule, L)
        t, tv = np.arange(L.LMAX, len(tr) - 1), np.arange(L.LMAX, len(va) - 1)
        f, info = fit(L.lagged(tr, lags, t), tr[t + 1], L.lagged(va, lags, tv), va[tv + 1], log)
        res.update(lags=lags, nn=dict(info, **L.score(L.OnLags(f, lags), te)))
        log(f"NN {key(u)} lags {lags}: one-step {res['nn']['mse']:.2e}  5-step {res['nn']['unexpl5']:.2e}")
    res["seconds"] = time.time() - t0
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "a") as fh:
        fh.write(json.dumps(res) + "\n")


if __name__ == "__main__":
    want = sys.argv[1]
    if len(sys.argv) > 2:
        OUT = os.path.join(HERE, "results", sys.argv[2])
    run(next(u for u in list_units() + list_units_v2() if key(u) == want))
