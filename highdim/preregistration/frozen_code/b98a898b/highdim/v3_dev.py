"""v3 development (development data only; the v2 confirmation data, map ICs 20-22 and noise ICs 20-21, are not used).

v3 candidate = v2 + a "wide" pool. v2's splat initialiser always starts from 128 k-means cells (at least one splat
each), so no member can have fewer than ~128 splats; under observation noise that is too many (LOLIMOT's validation
picks 11-20 local models on noisy Lozi). The wide pool uses K0 in (16, 32) initial splats on min(128, K0) cells, seeds
0-3, cap 30, v2's hinge step and crease occlusion; its members within 10x of its best validation MSE are combined by
the median (v2's filter). The forecast is whichever of the two pool medians, v2's or the wide one, has the lower
validation MSE.

    python highdim/v3_dev.py noise <d> <ic> <sigma>     (Lozi with observation noise; LOLIMOT on the same lags)
    python highdim/v3_dev.py map <kind> <d> <ic>        (noise-free map: must keep v2)
    -> results/v3_dev.jsonl
"""
import os, sys, json, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.dirname(HERE), os.path.join(os.path.dirname(HERE), "prototypes"),
                os.path.join(os.path.dirname(HERE), "probes")]
import numpy as np
import confirm_v2 as C

WIDE_K0, WIDE_SEEDS, WIDE_CAP = (16, 32), (0, 1, 2, 3), 30
OUT = os.environ.get("V3_OUT") or os.path.join(HERE, "results", "v3_dev.jsonl")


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


def pools_v3(L, tr, va, lags):
    """-> dict(v0, v2, wide, v3 models, validation MSEs, sizes)."""
    tv = np.arange(L.LMAX, len(va) - 1)
    Hv = np.stack([va[tv - j] for j in range(max(lags) + 1)], 1)
    yv = va[tv + 1]
    vmse = lambda m: float(np.mean((np.asarray(m.predict(Hv)).reshape(-1) - yv) ** 2))
    (m0, k0), (m2, k2) = C.pool_v2(L, tr, va, lags)
    pool, sizes = [], []
    for K0 in WIDE_K0:
        for seed in WIDE_SEEDS:
            m, n = wide_member(L, tr, va, lags, K0, seed)
            pool.append((vmse(m), m)); sizes.append(n)
    best = min(v for v, _ in pool)
    mw = L.Median([m for v, m in pool if v <= 10 * best])
    v2v, vwv = vmse(m2), vmse(mw)
    return dict(v0=m0, v2=m2, wide=mw, v3=mw if vwv < v2v else m2, val_v2=v2v, val_wide=vwv,
                wide_chosen=bool(vwv < v2v), wide_sizes=sizes, wide_member_val=[v for v, _ in pool])


def run_noise(d, ic, sig):
    import gen_maps, lolimot
    L = C.setup_map("lozi", d)
    a, b = (float(v) for v in gen_maps.PARAMS["lozi"])
    tr0, va0, te0 = gen_maps.load("lozi", d, ic)
    tr0, va0, te0 = tr0[:10_000], va0[:2500], te0[:20_000]
    s = np.std(tr0)
    rng = np.random.default_rng(int(1e6 * sig) + d + 7 * ic)          # as confirm_v2.run_noise
    tr, va, te = (x + sig * s * rng.standard_normal(len(x)) for x in (tr0, va0, te0))
    t = np.arange(L.T0, len(te) - 1)
    H = np.stack([te[t - j] for j in range(L.LMAX)], 1); clean = te0[t + 1]
    t0 = time.time()
    lags = L.select_lags(tr, va)
    P = pools_v3(L, tr, va, lags)
    mse = lambda m: float(np.mean((m.predict(H) - clean) ** 2))
    tl, tv = np.arange(L.LMAX, len(tr) - 1), np.arange(L.LMAX, len(va) - 1)
    lo = lolimot.Lolimot(1).fit(L.lagged(tr, lags, tl), tr[tl + 1], L.lagged(va, lags, tv), va[tv + 1])
    res = dict(part="noise", d=d, ic=ic, sigma=sig, lags=lags,
               floor=float(np.mean((1 - a * np.abs(te[t - (d - 2)]) + b * te[t - (d - 1)] - clean) ** 2)),
               v0=mse(P["v0"]), v2=mse(P["v2"]), wide=mse(P["wide"]), v3=mse(P["v3"]), lolimot=mse(L.OnLags(lo, lags)),
               lolimot_models=lo.n_models, **{k: P[k] for k in ("val_v2", "val_wide", "wide_chosen", "wide_sizes",
                                                                 "wide_member_val")}, seconds=time.time() - t0)
    print(json.dumps(res), flush=True)
    open(OUT, "a").write(json.dumps(res) + "\n")


def run_map(kind, d, ic):
    L = C.setup_map(kind, d)
    tr, va, te = C.load_map(kind, d, ic)
    t0 = time.time()
    lags = C.lags_for(L, kind, tr, va)
    P = pools_v3(L, tr, va, lags)
    res = dict(part="map", kind=kind, d=d, ic=ic, lags=lags, v0=L.score(P["v0"], te)["mse"],
               v2=L.score(P["v2"], te)["mse"], wide=L.score(P["wide"], te)["mse"], v3=L.score(P["v3"], te)["mse"],
               **{k: P[k] for k in ("val_v2", "val_wide", "wide_chosen", "wide_sizes")}, seconds=time.time() - t0)
    print(json.dumps(res), flush=True)
    open(OUT, "a").write(json.dumps(res) + "\n")


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "noise":
        run_noise(int(a[1]), int(a[2]), float(a[3]))
    else:
        run_map(a[1], int(a[2]), int(a[3]))
