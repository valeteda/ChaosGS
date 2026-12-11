"""v3 development, step 1 (development data only: Lozi ICs 10-11; the v2 confirmation used ICs 20-21).
Does a splat field with fewer initial splats (K0) reach the noise floor where LOLIMOT does?
One member (cap P = 30, seed 0) per K0, with v2's hinge step and crease occlusion; LOLIMOT on the same lags.

    python highdim/v3_noise_pilot.py <d> <ic> <sigma> [K0 ...]   -> results/v3_noise_pilot.jsonl
"""
import os, sys, json, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.dirname(HERE), os.path.join(os.path.dirname(HERE), "prototypes"),
                os.path.join(os.path.dirname(HERE), "probes")]
import numpy as np
import confirm_v2 as C

def main(d, ic, sig, k0s):
    import gen_maps, gscn, crease, lolimot
    L = C.setup_map("lozi", d)
    tr0, va0, te0 = gen_maps.load("lozi", d, ic)
    tr0, va0, te0 = tr0[:10_000], va0[:2500], te0[:20_000]
    s = np.std(tr0)
    rng = np.random.default_rng(int(1e6 * sig) + d + 7 * ic)
    tr, va, te = (x + sig * s * rng.standard_normal(len(x)) for x in (tr0, va0, te0))
    t = np.arange(L.T0, len(te) - 1)
    H = np.stack([te[t - j] for j in range(L.LMAX)], 1); clean = te0[t + 1]
    tv = np.arange(L.LMAX, len(va) - 1)
    Hv = np.stack([va[tv - j] for j in range(L.LMAX)], 1); yv = va[tv + 1]
    lags = L.select_lags(tr, va)
    a, b = (float(v) for v in gen_maps.PARAMS["lozi"])
    floor = float(np.mean((1 - a * np.abs(te[t - (d - 2)]) + b * te[t - (d - 1)] - clean) ** 2))
    base = dict(d=d, ic=ic, sigma=sig, lags=lags, floor=floor)
    orig = gscn.transition_network_init
    for K0 in k0s:
        t0 = time.time()
        gscn.transition_network_init = lambda X, y, K0_=None, _k=K0, **kw: orig(X, y, n_nodes=min(128, _k), K0=_k)
        g = L.hinge_on(tr, va, L.splat_on(tr, va, lags, 0, 30))[0]
        o = L.OnLags(crease.Occluded(g.f), lags)
        gscn.transition_network_init = orig
        for nm, m in (("plain", g), ("occluded", o)):
            row = dict(base, method=f"splat K0={K0} {nm}", n_splats=int(len(g.f.mu)),
                       val=float(np.mean((m.predict(Hv) - yv) ** 2)), test=float(np.mean((m.predict(H) - clean) ** 2)),
                       seconds=time.time() - t0)
            print(json.dumps(row), flush=True)
            open(os.path.join(HERE, "results", os.environ.get("PILOT_OUT", "v3_noise_pilot.jsonl")), "a").write(json.dumps(row) + "\n")
    tl, tvl = np.arange(L.LMAX, len(tr) - 1), tv
    m = lolimot.Lolimot(1).fit(L.lagged(tr, lags, tl), tr[tl + 1], L.lagged(va, lags, tvl), yv)
    mm = L.OnLags(m, lags)
    row = dict(base, method="lolimot", n_models=m.n_models, val=float(np.mean((mm.predict(Hv) - yv) ** 2)),
               test=float(np.mean((mm.predict(H) - clean) ** 2)))
    print(json.dumps(row), flush=True)
    open(os.path.join(HERE, "results", os.environ.get("PILOT_OUT", "v3_noise_pilot.jsonl")), "a").write(json.dumps(row) + "\n")

if __name__ == "__main__":
    a = sys.argv[1:]
    main(int(a[0]), int(a[1]), float(a[2]), [int(k) for k in a[3:]] or [192, 64, 24, 8])
