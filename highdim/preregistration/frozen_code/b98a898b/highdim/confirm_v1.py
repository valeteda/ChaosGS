"""Confirmation of the frozen HD-CGS v1 rule on fresh initial conditions (ICs 3, 4: never used): v0 (delay selection,
validation-filtered median of hinged splat fields) plus delay dilation (a selected delay's neighbour is added while a
local-quadratic validation fit improves by >= 2%). LP_sel / S-map_sel get the same (dilated) delays. The v0 delays and
v0 model are also reported, so the effect of dilation is measured on the same data. n = 10^4.
    python highdim/confirm_v1.py <mg|lozi|henon> <tau or d> <ic> [<ic> ...]"""
import os, sys, json, time
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
os.environ["DILATE_SCORER"] = "quad"
import numpy as np
import ladder as L, gen_maps, gen_mg
import confirm_v0 as C
import run_learning_curve as RLC
from baselines_local import classical_candidates
OUT = os.path.join(HERE, "results", "confirm_v1.jsonl")

kind, par = sys.argv[1], int(sys.argv[2])
if kind == "mg":
    L.LMAX, L.T0 = par + 6, par + 20
else:
    L.LMAX, L.T0 = max(25, par + 5), max(40, par + 20)
RLC.HIST = max(RLC.HIST, L.LMAX)


def dilate(tr, va, lags, gain=0.98):
    from dilate_test_core import locquad_val
    cur = sorted(lags)
    e = locquad_val(tr, va, cur)
    while len(cur) < 8:
        cands = [c for c in sorted({l + s for l in cur for s in (-1, 1)} - set(cur)) if 0 <= c < L.LMAX]
        if not cands:
            break
        sc = {c: locquad_val(tr, va, sorted(cur + [c])) for c in cands}
        c = min(sc, key=sc.get)
        if sc[c] > gain * e:
            break
        cur, e = sorted(cur + [c]), sc[c]
    return cur


for ic in map(int, sys.argv[3:]):
    tr, va, te = gen_mg.load(par, ic) if kind == "mg" else gen_maps.load(kind, par, ic)
    tr, va = tr[:10_000], va[:2500]
    v0 = L.select_lags(tr, va)
    v1 = dilate(tr, va, v0)
    res = dict(kind=kind, par=par, ic=ic, lags_v0=v0, lags_v1=v1)
    t0 = time.time()
    f, k = C.hdcgs_v0(tr, va, v1)
    res["hdcgs_v1"] = dict(L.score(f, te), kept=k, seconds=time.time() - t0)
    if v1 != v0:
        res["hdcgs_v0"] = dict(L.score(C.hdcgs_v0(tr, va, v0)[0], te))
    else:
        res["hdcgs_v0"] = res["hdcgs_v1"]
    t, tv = np.arange(L.LMAX, len(tr) - 1), np.arange(L.LMAX, len(va) - 1)
    for meth, nm in (("lp_sel", "Farmer-Sidorowich local polynomial"), ("smap_sel", "S-map (Sugihara)")):
        cands = [c for c in classical_candidates(len(v1))[nm] if getattr(c, "k", 0) < len(t) - 1]
        _, g, _ = C.fit_validated_adaptive(cands, len(v1), L.lagged(tr, v1, t), tr[t + 1], L.lagged(va, v1, tv), va[tv + 1],
                                           log=lambda s: None)
        res[meth] = dict(L.score(L.OnLags(g, v1), te))
    print(f"V1 {kind} {par} ic={ic} lags v0 {v0} v1 {v1}: hd_v1 {res['hdcgs_v1']['mse']:.2e} hd_v0 {res['hdcgs_v0']['mse']:.2e} "
          f"lp {res['lp_sel']['mse']:.2e} smap {res['smap_sel']['mse']:.2e}", flush=True)
    with open(OUT, "a") as fh:
        fh.write(json.dumps(res) + "\n")
