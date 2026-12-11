"""Nested local method (HD-CGS v4 development; V4_PLAN.md). A splat field of one splat per training point with a local
polynomial is the Farmer-Sidorowich predictor, so the local polynomial and the S-map are limits of the splat field;
v4 makes them explicit candidates of the map rule, as LD-CGS nests polynomial regression as its trend-only limit.

Rule: after v3's map rule (delay selection, pool, occlusion, filter, median, noise gate and wide pool), the local
polynomial and the S-map are fitted on the selected delays and on the full window, each with LD-CGS's validated grids
(confirm_v0.fit_validated_adaptive, as v2's baselines); the full-window candidates on a fixed random subsample of
FULL_ROWS training rows (a cost cap, added after the first screen's full-window fits on windows of 45 and 106 values
ran for over 15 hours without finishing). The best of them replaces v3's forecast only if
  (i)  v3's validation MSE is above ROUND_FACTOR (1000) times the rounding floor of the validation targets (v3's noise
       gate: where v3 sits at the floor, nothing changes), and
  (ii) its validation MSE is at least 5% below v3's.

    python highdim/nested_local.py <l96x|lozi|henon|mg> <d> <ic>     (development units only; V4_PLAN.md)
"""
import json, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path[:0] = [HERE, REPO, os.path.join(REPO, "prototypes"), os.path.join(REPO, "probes")]
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import numpy as np

MARGIN = 0.95
FULL_ROWS = 2000      # the full-window candidates are fitted on a random subsample of the training rows (cost cap)
DEV = {"l96x": (10,), "lozi": tuple(range(10, 20)), "henon": tuple(range(10, 20)), "mg": tuple(range(10, 20))}


def local_candidates(L, tr, va, lags):
    """The local polynomial and the S-map on the selected delays and on the full window: {name: (val MSE, model)}."""
    from confirm_v0 import fit_validated_adaptive
    from baselines_local import classical_candidates
    out = {}
    for tag, cols in (("sel", list(lags)), ("full", list(range(L.LMAX)))):
        t, tv = np.arange(L.LMAX, len(tr) - 1), np.arange(L.LMAX, len(va) - 1)
        if tag == "full" and len(t) > FULL_ROWS:       # cost cap: a fixed random subsample of the training rows
            t = np.sort(np.random.default_rng(0).choice(t, FULL_ROWS, replace=False))
        X, y, Xv, yv = L.lagged(tr, cols, t), tr[t + 1], L.lagged(va, cols, tv), va[tv + 1]
        for meth, nm in (("lp", "Farmer-Sidorowich local polynomial"), ("smap", "S-map (Sugihara)")):
            cands = [c for c in classical_candidates(len(cols))[nm] if getattr(c, "k", 0) < len(t) - 1]
            _, g, _ = fit_validated_adaptive(cands, len(cols), X, y, Xv, yv, log=lambda s: None)
            m = L.OnLags(g, cols)
            out[f"{meth}_{tag}"] = (float(np.mean((np.asarray(g.predict(Xv)).reshape(-1) - yv) ** 2)), m)
    return out


def nested(L, tr, va, lags, m3, rec):
    """v4's map forecast from v3's (m3 and pool_v3's record rec): (model, info)."""
    import confirm_v3 as V
    v3v = rec["val_wide"] if rec.get("wide_chosen") else rec["val_v2"]
    info = dict(val_v3=v3v, gate=bool(v3v > V.ROUND_FACTOR * rec["rounding_floor"]), chosen="v3")
    if not info["gate"]:
        return m3, info
    cands = local_candidates(L, tr, va, lags)
    info["val_local"] = {k: v for k, (v, _) in cands.items()}
    name = min(cands, key=lambda k: cands[k][0])
    if cands[name][0] < MARGIN * v3v:
        info["chosen"] = name
        return cands[name][1], info
    return m3, info


def load(kind, d, ic):
    import confirm_v2 as C
    if kind == "l96x":
        import ext3
        tr, va, te = ext3.l96_scalar(ic)
        return C.setup_map("l96x", d), tr, va, te
    L = C.setup_map(kind, d)
    tr, va, te = C.load_map(kind, d, ic)
    return L, tr, va, te


def main(kind, d, ic):
    import confirm_v2 as C, confirm_v3 as V
    assert ic in DEV[kind], f"{kind} IC {ic} is not a development unit (V4_PLAN.md)"
    t0 = time.time()
    L, tr, va, te = load(kind, d, ic)
    lags = C.lags_for(L, kind, tr, va)
    V.LAST.clear()
    _, (m3, k3) = V.pool_v3(L, tr, va, lags)
    rec = V.LAST[0]
    m4, info = nested(L, tr, va, lags, m3, rec)
    res = dict(kind=kind, d=d, ic=ic, dev=True, full_rows=FULL_ROWS, lags=lags, hdcgs_v3=L.score(m3, te), hdcgs_v4_local=L.score(m4, te),
               nested=info, seconds=time.time() - t0)
    print(f"NESTED {kind}{d} ic{ic}: gate {'open' if info['gate'] else 'shut'}, chosen {info['chosen']}; test MSE v3 "
          f"{res['hdcgs_v3']['mse']:.2e}, v4 {res['hdcgs_v4_local']['mse']:.2e}", flush=True)
    with open(os.environ.get("NESTED_OUT") or os.path.join(HERE, "results", "nested_dev.jsonl"), "a") as fh:
        fh.write(json.dumps(res, default=float) + "\n")


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]))
