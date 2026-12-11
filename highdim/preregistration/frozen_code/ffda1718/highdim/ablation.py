"""Ablation of HD-CGS on the confirmation data (generalised Lozi, n = 10^4): each row adds one element.
  full_window_lp     LP on the full delay window (no selection)            [own window, run_heldout.own_window]
  splat_sel          one splat field (seed 0, no cap, no hinges) on the selected delays
  hinged             + hinges (LD-CGS hinge step)
  hinged_cap30       + support cap P = 30
  median_all         + pool (P in 20, 30, 40 x 4 seeds), median of all 12
  hdcgs_v0           + validation filter (the frozen v0 rule)
  hdcgs_v2           + crease occlusion on every member, filter and median on the occluded members (the frozen v2
                     rule's map part, as confirm_v2.pool_v2)
    python highdim/ablation.py <d> <ic> [<ic> ...]"""
import os, sys, json, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np
import ladder as L, gen_maps

OUT = os.path.join(HERE, "results", "ablation.jsonl")
d = int(sys.argv[1])
for ic in map(int, sys.argv[2:]):
    tr, va, te = gen_maps.load("lozi", d, ic)
    tr, va = tr[:10_000], va[:2500]
    res = dict(kind="lozi", d=d, ic=ic, n=10_000)
    from run_heldout import own_window
    t0 = time.time()
    g, m, _ = own_window("Farmer-Sidorowich local polynomial", tr, va, lambda s: None)
    res["full_window_lp"] = dict(L.score(L.OnLags(g, list(range(m))), te), seconds=time.time() - t0)
    lags = L.select_lags(tr, va)
    res["lags"] = lags
    tv = np.arange(L.LMAX, len(va) - 1)
    Hv = np.stack([va[tv - j] for j in range(max(lags) + 1)], 1)
    base = L.splat_on(tr, va, lags, 0)
    res["splat_sel"] = L.score(base, te)
    res["hinged"] = L.score(L.hinge_on(tr, va, base)[0], te)
    res["hinged_cap30"] = L.score(L.hinge_on(tr, va, L.splat_on(tr, va, lags, 0, 30))[0], te)
    pool = []
    for P in (20, 30, 40):
        for s in range(4):
            g = L.hinge_on(tr, va, L.splat_on(tr, va, lags, s, P))[0]
            pool.append((float(np.mean((g.predict(Hv) - va[tv + 1]) ** 2)), g))
    res["median_all"] = L.score(L.Median([g for _, g in pool]), te)
    b = min(v for v, _ in pool)
    res["hdcgs_v0"] = L.score(L.Median([g for v, g in pool if v <= 10 * b]), te)
    import crease
    occ = []
    for _, g in pool:
        o = L.OnLags(crease.Occluded(g.f), lags)
        occ.append((float(np.mean((np.asarray(o.predict(Hv)).reshape(-1) - va[tv + 1]) ** 2)), o))
    b2 = min(v for v, _ in occ)
    res["hdcgs_v2"] = dict(L.score(L.Median([o for v, o in occ if v <= 10 * b2]), te), kept=sum(v <= 10 * b2 for v, _ in occ))
    print(f"ABLATION lozi d={d} ic={ic}: " + "  ".join(f"{k} {res[k]['mse']:.2e}" for k in
          ("full_window_lp", "splat_sel", "hinged", "hinged_cap30", "median_all", "hdcgs_v0", "hdcgs_v2")), flush=True)
    with open(OUT, "a") as fh:
        fh.write(json.dumps(res) + "\n")
