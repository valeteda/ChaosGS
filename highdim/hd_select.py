"""The median rule of HD-CGS (delay selection, then the median of hinged splat fields) on given ICs. No choice is made
on test.
Usage: python hd_select.py KIND IC [IC ...]; d in (5, 10, 20), n = 10^4."""
import os as _os, sys as _sys
_sys.path += [_os.path.normpath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", _d)) for _d in ('src',)]
import os, sys, json, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np
import ladder as L, gen_maps
import baselines_local as BL
from baselines_local import classical_candidates

_edge = BL.edge_candidates


def fit_validated_adaptive(cands, m, X, y, Xv, yv, log=print):
    """baselines_local.fit_validated_adaptive with the grid's edge extension capped at k < N - 1 neighbours: on smooth
    maps the extension otherwise grows k past the training size (IndexError). Same for LP and S-map."""
    cap = len(X) - 1
    BL.edge_candidates = lambda lead, group, mm: [c for c in _edge(lead, group, mm) if getattr(c, "k", 0) < cap]
    try:
        return BL.fit_validated_adaptive(cands, m, X, y, Xv, yv, log=log)
    finally:
        BL.edge_candidates = _edge

OUT = os.path.join(HERE, "results", "hd_select.jsonl")


def hdcgs_v0(tr, va, lags):
    tv = np.arange(L.LMAX, len(va) - 1)
    Hv = np.stack([va[tv - j] for j in range(max(lags) + 1)], 1)
    pool = []
    for P in (20, 30, 40):
        for seed in range(4):
            g = L.hinge_on(tr, va, L.splat_on(tr, va, lags, seed, P))[0]
            pool.append((float(np.mean((g.predict(Hv) - va[tv + 1]) ** 2)), g))
    best = min(v for v, _ in pool)
    kept = [g for v, g in pool if v <= 10 * best]
    return L.Median(kept), len(kept)


if __name__ == "__main__":
    kind, ics = sys.argv[1], list(map(int, sys.argv[2:]))
    for ic in ics:
        for d in (5, 10, 20):
            tr, va, te = gen_maps.load(kind, d, ic)
            tr, va = tr[:10_000], va[:2500]
            lags = L.select_lags(tr, va)
            res = dict(kind=kind, d=d, ic=ic, n=10_000, lags=lags)
            t0 = time.time()
            f, k = hdcgs_v0(tr, va, lags)
            res["hdcgs_v0"] = dict(L.score(f, te), kept=k, seconds=time.time() - t0)
            t, tv = np.arange(L.LMAX, len(tr) - 1), np.arange(L.LMAX, len(va) - 1)
            for meth, nm in (("lp_sel", "Farmer-Sidorowich local polynomial"), ("smap_sel", "S-map (Sugihara)")):
                t0 = time.time()
                cands = [c for c in classical_candidates(len(lags))[nm] if getattr(c, "k", 0) < len(t) - 1]
                _, g, _ = fit_validated_adaptive(cands, len(lags), L.lagged(tr, lags, t), tr[t + 1], L.lagged(va, lags, tv), va[tv + 1],
                                                 log=lambda s: None)
                res[meth] = dict(L.score(L.OnLags(g, lags), te), seconds=time.time() - t0)
            print(f"CONFIRM {kind} d={d} ic={ic} lags {lags}: " + "  ".join(
                f"{m} {res[m]['mse']:.2e}/{res[m]['unexpl5']:.2e}" for m in ("hdcgs_v0", "lp_sel", "smap_sel")), flush=True)
            with open(OUT, "a") as fh:
                fh.write(json.dumps(res) + "\n")
