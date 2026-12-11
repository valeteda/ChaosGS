"""Patch-based noise reduction for HD-CGS (development ICs 10-19, never used for v0 or its confirmation).

Generalised Lozi map, Gaussian observation noise sigma x std on every value (training, validation, test); scores as
noise_sweep.py: one-step MSE of the forecast from noisy inputs against the CLEAN next value, and the floor of the exact
map applied to the noisy inputs. Noise reduction by iterated local projection (Grassberger, Kantz, Schreiber): each
delay window of m values is moved onto the q-dimensional tangent plane of its k nearest windows (local PCA), the
corrections averaged per value. The points projected are the triples (s_{t+1}, s_{t-l1}, s_{t-l2}) for the selected
delays: they lie on the graph of the map, a surface of dimension 2, so each triple is moved onto the local tangent
plane of its neighbours.
  noisy        v0 on the noisy series
  clean_train  v0 on the noise-reduced training and validation series, noisy test inputs
  clean_all    as clean_train, and every test input window projected onto the cleaned training manifold first

    python highdim/noise_dev.py <d> <ic> <sigma> [<sigma> ...]       (development ICs 10-19)      -> highdim/results/noise_dev.jsonl
"""
import os, sys, json, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import numpy as np
from scipy.spatial import cKDTree
import ladder as L, gen_maps
from confirm_v0 import hdcgs_v0

OUT = os.path.join(HERE, "results", "noise_dev.jsonl")
KNN, ITERS = 30, 3


def triples(s, lags):
    """Points (s_{t+1}, s_{t-l1}, s_{t-l2}, ...) on the graph of the map: a surface of dimension len(lags)."""
    t = np.arange(max(lags), len(s) - 1)
    cols = [t + 1] + [t - l for l in lags]
    return np.stack([s[c] for c in cols], 1), cols


def project(s, lags, ref=None, k=KNN):
    """One pass of local projection: every triple moved onto the tangent plane (dimension len(lags)) of its k nearest
    triples (from ref, default s itself); each value takes the mean of the corrections of the triples it belongs to."""
    q = len(lags)
    W, cols = triples(s, lags)
    R = W if ref is None else triples(ref, lags)[0]
    _, nb = cKDTree(R).query(W, k + (1 if ref is None else 0))
    nb = nb[:, 1:] if ref is None else nb
    corr, cnt = np.zeros(len(s)), np.zeros(len(s))
    for i in range(len(W)):
        P = R[nb[i]]; c = P.mean(0)
        V = np.linalg.svd(P - c, full_matrices=False)[2][:q]
        dlt = c + (W[i] - c) @ V.T @ V - W[i]
        for j, cj in enumerate(cols):
            corr[cj[i]] += dlt[j]; cnt[cj[i]] += 1
    return s + corr / np.maximum(cnt, 1)


def main(d, ic, sigmas):
    a, b = (float(v) for v in gen_maps.PARAMS["lozi"])
    L.LMAX, L.T0 = max(25, d + 5), max(40, d + 20)
    tr0, va0, te0 = gen_maps.load("lozi", d, ic)
    tr0, va0 = tr0[:10_000], va0[:2500]
    te0 = te0[:20_000]
    s = np.std(tr0)
    for sig in sigmas:
        t0 = time.time()
        rng = np.random.default_rng(int(1e6 * sig) + d + 1000)
        tr, va, te = (x + sig * s * rng.standard_normal(len(x)) for x in (tr0, va0, te0))
        t = np.arange(L.T0, len(te) - 1)
        clean = te0[t + 1]
        H = lambda S: np.stack([S[t - j] for j in range(d)], 1)
        res = dict(kind="lozi", d=d, ic=ic, sigma=sig)
        res["exact_noisy_inputs"] = float(np.mean((1 - a * np.abs(H(te)[:, d - 2]) + b * H(te)[:, d - 1] - clean) ** 2))
        lags = L.select_lags(tr, va)
        res["lags"] = lags
        f, _ = hdcgs_v0(tr, va, lags)
        res["noisy"] = float(np.mean((f.predict(H(te)) - clean) ** 2))
        trc, vac = tr.copy(), va.copy()
        for _ in range(ITERS):
            trc, vac = project(trc, lags), project(vac, lags, ref=trc)
        res["train_noise_left"] = float(np.std(trc - tr0) / (sig * s))
        fc, _ = hdcgs_v0(trc, vac, lags)
        res["clean_train"] = float(np.mean((fc.predict(H(te)) - clean) ** 2))
        tec = te.copy()
        for _ in range(ITERS):
            tec = project(tec, lags, ref=trc)
        res["test_noise_left"] = float(np.std(tec[t] - te0[t]) / (sig * s))
        res["clean_all"] = float(np.mean((fc.predict(H(tec)) - clean) ** 2))
        res["exact_on_projected_inputs"] = float(np.mean((1 - a * np.abs(H(tec)[:, d - 2]) + b * H(tec)[:, d - 1] - clean) ** 2))
        res["seconds"] = time.time() - t0
        print(f"NOISE-DEV lozi d={d} ic={ic} sigma={sig:g}: exact(noisy in) {res['exact_noisy_inputs']:.2e} | v0 noisy {res['noisy']:.2e}  "
              f"clean_train {res['clean_train']:.2e}  clean_all {res['clean_all']:.2e}  (exact on projected inputs "
              f"{res['exact_on_projected_inputs']:.2e}; noise left train {res['train_noise_left']:.2f} test {res['test_noise_left']:.2f})", flush=True)
        with open(OUT, "a") as fh:
            fh.write(json.dumps(res) + "\n")


if __name__ == "__main__":
    main(int(sys.argv[1]), int(sys.argv[2]), list(map(float, sys.argv[3:])))
