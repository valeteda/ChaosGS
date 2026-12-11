"""Learning curve, classical local methods: the Farmer-Sidorowich local polynomial, the S-map and the RBF
network (baselines_local, grid v3: stable solver, edges extended) on the first n = 10^3, 10^4, 10^5 training points of each map series,
with GS-CN's validated embedding at that size, the learning curve's validation segment (next max(250, n/4)
points) and its test windows (run_learning_curve.evaluate). Adds them to results_learning_curve.json.

    python run_learning_curve_local.py [--series 1 2 3 4 5 6] [--n 1000 10000 100000]
"""
import argparse, json, time
import numpy as np
from gscn import embed
from bench_common import results_path
from run_benchmark import load_series
from baselines_local import classical_candidates, fit_validated_adaptive, CLASSICAL_GRID
from run_learning_curve import evaluate

LABELS = {"Farmer-Sidorowich local polynomial": "local polynomial", "S-map (Sugihara)": "S-map",
          "RBF network (Casdagli)": "RBF network"}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--series", type=int, nargs="+", default=[1, 2, 3, 4, 5, 6])
    ap.add_argument("--n", type=int, nargs="+", default=[1000, 10000, 100000])
    args = ap.parse_args()
    path = results_path("results_learning_curve.json")
    for n in args.n:
        for sid in args.series:
            res = json.load(open(path))
            key = f"{sid}/{n}"
            m = res[key]["GS-CN"]["m"]
            tr_all, va_all, te = load_series(sid)
            tr, va = tr_all[:n].astype(np.float64), va_all[:max(250, n // 4)].astype(np.float64)
            X, y = embed(tr, m); Xv, yv = embed(va, m)
            for name, cands in classical_candidates(m).items():
                lab = LABELS[name]
                if lab in res[key] and res[key][lab].get("grid") != CLASSICAL_GRID:  # earlier grid or solver
                    old = res[key].pop(lab)
                    res[key][f"{lab} (grid {old.get('grid', 'v1')})"] = old
                if lab in res[key]:
                    continue
                cands = [c for c in cands if getattr(c, "k", 0) < len(X) and getattr(c, "K", 0) < len(X) // 3]
                if not cands:
                    continue
                t0 = time.time()
                _, cm, _ = fit_validated_adaptive(cands, m, X, y, Xv, yv, log=lambda s: None)
                res[key][LABELS[name]] = dict(evaluate(lambda Hh: cm.predict(Hh[:, ::-1][:, :m]), te.astype(np.float64)),
                                              model=repr(cm), grid=CLASSICAL_GRID, time=time.time() - t0)
                print(f"series {sid} n={n:>6d} {LABELS[name]:16s} {cm!r}: one-step MSE {res[key][LABELS[name]]['mse']:.2e}",
                      flush=True)
                json.dump(res, open(path, "w"), indent=1)


if __name__ == "__main__":
    main()
