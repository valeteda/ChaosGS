"""Nested local method: the local polynomial and the S-map as candidates of the map rule. A splat field of one splat
per training point with a local polynomial is the Farmer-Sidorowich predictor, so the local polynomial and the S-map
are limits of the splat field; the model makes them explicit candidates, as LD-CGS nests polynomial regression as its
trend-only limit.

Rule: after the noise-gated pool (delay selection, pool, occlusion, filter, median, noise gate and wide pool), the
local polynomial and the S-map are fitted on the selected delays and on the full window, each with LD-CGS's validated
grids (hd_select.fit_validated_adaptive); the full-window candidates on a fixed random subsample of FULL_ROWS
training rows (a cost cap: full-window fits on windows of 45 and 106 values otherwise run for over 15 hours). The
best of them replaces the pool's forecast only if
  (i)  the pool's validation MSE is above ROUND_FACTOR (1000) times the rounding floor of the validation targets (the
       noise gate: where the pool sits at the floor, nothing changes), and
  (ii) its validation MSE is at least 5% below the pool's.

    python highdim/nested_local.py <l96x|lozi|henon|mg> <d> <ic>
"""
import os as _os, sys as _sys
_sys.path += [_os.path.normpath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", _d)) for _d in ('src',)]
import json, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path[:0] = [HERE, REPO, os.path.join(REPO, "prototypes"), os.path.join(REPO, "probes")]
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import numpy as np

MARGIN = 0.95
FULL_ROWS = 2000      # the full-window candidates are fitted on a random subsample of the training rows (cost cap)


def local_candidates(L, tr, va, lags):
    """The local polynomial and the S-map on the selected delays and on the full window: {name: (val MSE, model)}."""
    from hd_select import fit_validated_adaptive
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
    """The model's map forecast from the noise-gated pool's (m3 and pool_v3's record rec): (model, info)."""
    import hd_rule as V
    v3v = rec["val_wide"] if rec.get("wide_chosen") else rec["val_v2"]
    info = dict(val_v3=v3v, gate=bool(v3v > V.ROUND_FACTOR * rec["rounding_floor"]), chosen="base")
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
    import hd_base as C
    if kind == "l96x":
        import baselines_esn
        tr, va, te = baselines_esn.l96_scalar(ic)
        return C.setup_map("l96x", d), tr, va, te
    L = C.setup_map(kind, d)
    tr, va, te = C.load_map(kind, d, ic)
    return L, tr, va, te


def main(kind, d, ic):
    import hd_base as C, hd_rule as V
    t0 = time.time()
    L, tr, va, te = load(kind, d, ic)
    lags = C.lags_for(L, kind, tr, va)
    V.LAST.clear()
    _, (m3, k3) = V.pool_v3(L, tr, va, lags)
    rec = V.LAST[0]
    m4, info = nested(L, tr, va, lags, m3, rec)
    res = dict(kind=kind, d=d, ic=ic, full_rows=FULL_ROWS, lags=lags, base=L.score(m3, te), model=L.score(m4, te),
               nested=info, seconds=time.time() - t0)
    print(f"nested {kind}{d} ic{ic}: gate {'open' if info['gate'] else 'shut'}, chosen {info['chosen']}; test MSE base "
          f"{res['base']['mse']:.2e}, model {res['model']['mse']:.2e}", flush=True)
    with open(os.environ.get("NESTED_OUT") or os.path.join(HERE, "results", "nested_local.jsonl"), "a") as fh:
        fh.write(json.dumps(res, default=float) + "\n")


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]))
