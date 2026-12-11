"""Santa Fe laser (data set A): the baselines added after the grid audit, on the same protocol as
run_santafe_competition.py (1,000 training points, the last 100 for validation, a 100-step closed-loop
forecast scored by NMSE), without refitting GS-CN:

  NG-RC (tuned)  hard_baselines.NGRC.select: windows 1-16, quadratic or cubic, ridge down to 0
  ESN (tuned)    hard_baselines.ESN.select: 500 units, spectral radius, input scaling, leak and ridge
  classical      Farmer-Sidorowich, S-map and RBF on the widened grids (baselines_local, grid v2), with
                 GS-CN's validated delay embedding; the first-grid results are kept as "... (grid v1)"

    python run_santafe_baselines_v2.py [--out FILE]   # updates results/results_santafe_competition.json
"""
import argparse, json
import numpy as np
from gscn import embed
from bench_common import data_path, results_path
from baselines_local import classical_candidates, fit_validated_adaptive, CLASSICAL_GRID
from hard_baselines import NGRC, ESN, SOLVER
from run_santafe_competition import forecast, nmse, HORIZON, VAL


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", default=results_path("results_santafe_competition.json"),
                    help="the results file of run_santafe_competition.py, updated in place")
    out = ap.parse_args().out
    res = json.load(open(out))
    a = np.loadtxt(data_path("santafe/A.dat")).astype(np.float32)
    truth = np.loadtxt(data_path("santafe/A.cont"))[:HORIZON]
    m = res["GS-CN"]["m"]
    tr, va_hist = a[:-VAL], a[-VAL - 60:]
    X, y = embed(tr, m); Xv, yv = embed(va_hist, m)
    for name, cands in classical_candidates(m).items():
        if name in res and res[name].get("grid") != CLASSICAL_GRID:
            old = res.pop(name)
            res[name + f" (grid {old.get('grid', 'v1')})"] = old
        if name in res:
            continue
        cands = [c for c in cands if getattr(c, "k", 0) < len(X) and getattr(c, "K", 0) < len(X) // 3]
        if not cands:
            continue
        _, cm, _ = fit_validated_adaptive(cands, m, X, y, Xv, yv, log=lambda s: None)
        pred = forecast(lambda Z: cm.predict(Z), a, m)
        res[name] = dict(model=repr(cm), grid=CLASSICAL_GRID, prediction=pred.tolist(), **nmse(pred, truth))
        print(f"{name}: {cm!r} NMSE(100) {res[name]['nmse_100']:.4f}", flush=True)
    for name in ("NG-RC (tuned)", "ESN (tuned)"):  # fits of the first solver kept aside
        if name in res and res[name]["params"].get("solver") != SOLVER:
            res[name + " (normal equations)"] = res.pop(name)
    tr64, va64 = a[:-VAL].astype(np.float64)[:, None], a[-VAL:].astype(np.float64)[:, None]
    ng = NGRC.select(tr64, va64, log=lambda s: None)
    pred = forecast(lambda Z: ng.predict(np.asarray(Z, np.float64)[:, :ng.k][:, ::-1, None])[:, 0], a, ng.k)
    res["NG-RC (tuned)"] = dict(params=ng.params, prediction=pred.tolist(), **nmse(pred, truth))
    print(f"NG-RC (tuned) {ng.params}: NMSE(100) {res['NG-RC (tuned)']['nmse_100']:.4f}", flush=True)
    esn = ESN.select(tr64, va64, n_res=500, washout=100, log=lambda s: None)
    preds, x = [], esn.warm(a.astype(np.float64)[None, :, None])[:, 0]
    for h in range(HORIZON):
        x = np.where(np.isfinite(x), np.clip(x, -1e6, 1e6), 1e6).astype(np.float32).astype(np.float64)
        preds.append(float(x[0]))
        if h < HORIZON - 1:
            x = esn.step(x[:, None])[:, 0]
    pred = np.array(preds)
    res["ESN (tuned)"] = dict(params=esn.params, prediction=pred.tolist(), **nmse(pred, truth))
    print(f"ESN (tuned) {esn.params}: NMSE(100) {res['ESN (tuned)']['nmse_100']:.4f}", flush=True)
    json.dump(res, open(out, "w"), indent=1)
    print("wrote", out)


if __name__ == "__main__":
    main()
