"""Observation noise on the generalised Lozi maps (IC 1, n = 10^4): Gaussian noise of standard deviation
sigma * std(series) added to every observation (training, validation and test). The frozen HD-CGS rule (delay selection
and the validation-filtered median, confirm_v0.hdcgs_v0) and LP_sel / S-map_sel, all on the noisy data. Scores: one-step
MSE of the forecast from noisy inputs against the CLEAN next value, and the same for the exact map applied to the
noisy inputs (the noise floor of a perfect model without denoising).
    python highdim/noise_sweep.py <d> <sigma> [<sigma> ...]"""
import os, sys, json, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np
import ladder as L, gen_maps
from confirm_v0 import hdcgs_v0, fit_validated_adaptive
from baselines_local import classical_candidates

OUT = os.path.join(HERE, "results", "noise.jsonl")
a, b = (float(v) for v in gen_maps.PARAMS["lozi"])

d = int(sys.argv[1])
tr0, va0, te0 = gen_maps.load("lozi", d, 1)
tr0, va0 = tr0[:10_000], va0[:2500]
s = np.std(tr0)
for sig in map(float, sys.argv[2:]):
    rng = np.random.default_rng(int(1e6 * sig) + d)
    tr, va, te = (x + sig * s * rng.standard_normal(len(x)) for x in (tr0, va0, te0))
    t = np.arange(L.T0, len(te) - 1)
    H = np.stack([te[t - j] for j in range(d)], 1)
    clean = te0[t + 1]
    res = dict(kind="lozi", d=d, ic=1, n=10_000, sigma=sig)
    res["exact_noisy_inputs"] = float(np.mean((1 - a * np.abs(H[:, d - 2]) + b * H[:, d - 1] - clean) ** 2))
    lags = L.select_lags(tr, va)
    res["lags"] = lags
    t0 = time.time()
    f, k = hdcgs_v0(tr, va, lags)
    res["hdcgs_v0"] = dict(mse=float(np.mean((f.predict(H) - clean) ** 2)), kept=k, seconds=time.time() - t0)
    tt, tv = np.arange(L.LMAX, len(tr) - 1), np.arange(L.LMAX, len(va) - 1)
    for meth, nm in (("lp_sel", "Farmer-Sidorowich local polynomial"), ("smap_sel", "S-map (Sugihara)")):
        cands = [c for c in classical_candidates(len(lags))[nm] if getattr(c, "k", 0) < len(tt) - 1]
        _, g, _ = fit_validated_adaptive(cands, len(lags), L.lagged(tr, lags, tt), tr[tt + 1], L.lagged(va, lags, tv), va[tv + 1],
                                         log=lambda s_: None)
        res[meth] = dict(mse=float(np.mean((L.OnLags(g, lags).predict(H) - clean) ** 2)))
    print(f"NOISE lozi d={d} sigma={sig:g} lags {lags}: exact(noisy in) {res['exact_noisy_inputs']:.2e}  "
          + "  ".join(f"{m} {res[m]['mse']:.2e}" for m in ("hdcgs_v0", "lp_sel", "smap_sel")), flush=True)
    with open(OUT, "a") as fh:
        fh.write(json.dumps(res) + "\n")
