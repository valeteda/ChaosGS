"""Third extension of the v3 confirmation (EXTENSION_V5.md, declared before any of these runs): the frozen v3 map rule
on curved, obliquely kinked delay maps with D = 3, 4, 5 active delays (gen_kinkd.py), fresh starting points 1-3,
n = 10^4, against v2's map baselines on HD-CGS's selected delays and the local methods on the full window.

    python highdim/ext5.py <D> <ic>          -> highdim/results/ext5.jsonl (or $EXT5_OUT)
"""
import json, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path[:0] = [HERE, REPO, os.path.join(REPO, "prototypes"), os.path.join(REPO, "probes")]
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import numpy as np

OUT = os.environ.get("EXT5_OUT") or os.path.join(HERE, "results", "ext5.jsonl")


def run(D, ic):
    import confirm_v2 as C, confirm_v3 as V, gen_kinkd as G
    L = C.setup_map("kinkd", 20)                 # window L = max(25, 20 + 5) = 25, first scored value T0 = 40
    tr, va, te = G.load(D, ic)
    tr, va = tr[:10_000], va[:2500]
    t0 = time.time()
    lags = C.lags_for(L, "kinkd", tr, va)
    V.LAST.clear()
    (m0, k0), (m3, k3) = V.pool_v3(L, tr, va, lags)
    rec = V.LAST[0]
    t = np.arange(L.T0, len(te) - 1)
    H = np.stack([te[t - j] for j in range(L.LMAX)], 1)
    floor = float(np.mean((G.f(H, D) - te[t + 1]) ** 2))         # the exact map on the float32 history
    res = dict(part="kinkd", D=D, ic=ic, n=10_000, true_delays=list(G.TAUS[D]), lags=lags,
               lags_contain_true=bool(set(G.TAUS[D]) <= set(lags)), exact_mse=floor, series_var=float(np.var(te)),
               hdcgs_v3=dict(L.score(m3, te), kept=k3), hdcgs_v2=L.score(rec["v2"], te), hdcgs_v0=dict(L.score(m0, te), kept=k0),
               pool=V.info(rec), seconds_v3=time.time() - t0)
    res.update(C.baselines(L, tr, va, lags, lambda m: L.score(m, te)))
    from confirm_v0 import fit_validated_adaptive
    from baselines_local import classical_candidates
    full = list(range(L.LMAX))
    tt, tv = np.arange(L.LMAX, len(tr) - 1), np.arange(L.LMAX, len(va) - 1)
    X, y, Xv, yv = L.lagged(tr, full, tt), tr[tt + 1], L.lagged(va, full, tv), va[tv + 1]
    for meth, nm in (("lp_full", "Farmer-Sidorowich local polynomial"), ("smap_full", "S-map (Sugihara)")):
        cands = [c for c in classical_candidates(len(full))[nm] if getattr(c, "k", 0) < len(tt) - 1]
        _, g, _ = fit_validated_adaptive(cands, len(full), X, y, Xv, yv, log=lambda s: None)
        res[meth] = L.score(L.OnLags(g, full), te)
    best = min(res[k]["mse"] for k in ("lp_sel", "smap_sel", "lolimot_sel", "lolimotq_sel", "lp_full", "smap_full"))
    res["seconds"] = time.time() - t0
    print(f"EXT5 kinkd D={D} ic{ic} lags {lags} (true {G.TAUS[D]}): v3 {res['hdcgs_v3']['mse']:.2e}  best baseline "
          f"{best:.2e}  exact {floor:.2e}", flush=True)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "a") as fh:
        fh.write(json.dumps(res) + "\n")


if __name__ == "__main__":
    run(int(sys.argv[1]), int(sys.argv[2]))
