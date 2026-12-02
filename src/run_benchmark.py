"""GS-CN on the Valle & Bruno (2025) discrete-map benchmark: 6 chaotic series (logistic and
Gaussian-tent-composite maps), float128-generated, float32-cast, 90/5/5 split. Compared
against the paper's best reported MSE, against the exact map ("oracle") evaluated on the
same float32 inputs (the attainable floor at float32 observation precision), and against
global polynomial regression (polyprop_lite, degree chosen on validation) on the same
embedding -- the fairness check: series 1-3 are logistic maps, i.e. exactly quadratic, so a
global polynomial reaches the floor there too.

    python run_benchmark.py              # all 6 series
    python run_benchmark.py --series 3   # one series
    python run_benchmark.py --quick      # smoke test
"""
import os as _os, sys as _sys
_sys.path += [_os.path.normpath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", _d)) for _d in ('src', 'experiments')]
import argparse, json, os, pickle, time
import numpy as np
from chaos_data import SERIES, generate, split
from gscn import train, embed
from bench_common import (GSCN_CONFIG, QUICK_TRAIN_POINTS, QUICK_ROUNDS, QUICK_CFG, data_path, save_atomic, poly_baseline,
                          results_path, rollout)

PAPER_BEST_MSE = {1: 1.89e-8, 2: 2.50e-8, 3: 2.06e-7, 4: 1.20e-6, 5: 3.64e-6, 6: 2.90e-5}


def oracle_map(sid):
    kind, mu, G, _ = SERIES[sid]; mu = float(mu); G = float(G) if G else None
    if kind == "log":
        return lambda x: mu * x * (1 - x)
    return lambda x: mu * (g := np.where(x < 0.5, G * x, G * (1 - x))) * (1 - g)


def load_series(sid):
    path = data_path(f"series{sid}.npy")
    if not os.path.exists(path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        save_atomic(path, generate(sid)[0])
    return split(np.load(path))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--series", type=int, nargs="+", default=sorted(SERIES))
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--out", default=None, help="results file (default results/results_maps[_quick].json)")
    args = ap.parse_args()
    cfg = dict(GSCN_CONFIG, **QUICK_CFG) if args.quick else dict(GSCN_CONFIG)
    out = args.out or results_path("results_maps_quick.json" if args.quick else "results_maps.json")
    results = {"config": cfg}
    if args.out and os.path.exists(out):  # an explicit results file accumulates series across invocations
        results = {**json.load(open(out)), "config": cfg}
    for sid in args.series:
        if args.out and str(sid) in results:  # an explicit results file resumes: series already fitted are kept
            print(f"Series {sid}: already in {out}", flush=True)
            continue
        t0 = time.time()
        tr, va, te = load_series(sid)
        if args.quick:
            tr = tr[-QUICK_TRAIN_POINTS:]
        print(f"Series {sid} (lambda={SERIES[sid][3]})", flush=True)
        model, m = train(tr, va, **cfg)
        train_time = time.time() - t0
        os.makedirs(results_path("models"), exist_ok=True)
        tag = "" if not args.out else "_" + os.path.splitext(os.path.basename(out))[0]  # keep the paper's models
        with open(results_path(f"models/maps_{sid}{'_quick' if args.quick else ''}{tag}_gscn.pkl"), "wb") as f:
            pickle.dump(dict(model=model, m=m), f)  # for run_invariants.py
        Xt, yt = embed(te, m)
        pt = model.predict(Xt)
        mse, mae = float(np.mean((pt - yt) ** 2)), float(np.mean(np.abs(pt - yt)))
        mse_no_guard = float(np.mean((model.predict(Xt, detect_outliers=False) - yt) ** 2))
        orc = oracle_map(sid)
        omse = float(np.mean((orc(Xt[:, 0]) - yt) ** 2))
        nw = 300 if args.quick else None
        kw = {} if nw is None else dict(n_windows=nw)
        per, cum, ad = rollout(model.predict, te, m, **kw)
        oper, ocum, _ = rollout(lambda H_: orc(H_[:, 0].astype(np.float64)), te, 1, **kw)
        Xtr, ytr = embed(tr, m)
        Xv, yv = embed(va, m)
        poly = poly_baseline(Xtr, ytr, Xv, yv, Xt, yt, te, m, **kw)
        results[sid] = dict(m=m, solver=model.solver, guard=model.guard, splats=len(model.mu), mse=mse, mse_no_guard=mse_no_guard, mae=mae,
                            oracle_mse=omse, paper_best_mse=PAPER_BEST_MSE[sid],
                            train_time=train_time, r2_step=per.tolist(), r2_cum=cum.tolist(),
                            oracle_r2_step=oper.tolist(), oracle_r2_cum=ocum.tolist(),
                            ad=ad.tolist(), trend_degree=model.trend_degree,
                            selection=model.selection, polyprop_lite=poly)
        print(f"  TEST one-step MSE={mse:.3e} [solver={model.solver}, trend={model.trend_degree}, guard={model.guard}] (guard off {mse_no_guard:.3e}) MAE={mae:.3e} | paper best {PAPER_BEST_MSE[sid]:.2e} "
              f"| oracle {omse:.2e}")
        print("  per-step R2 :", np.round(per, 3))
        print("  cum R2      :", np.round(cum, 3))
        print("  oracle step :", np.round(oper, 3))
        print(f"  global poly (deg {poly['degree']}, val-selected): MSE={poly['mse']:.3e}  "
              f"cumR2(20)={poly['r2_cum'][-1]:.4f}")
        print(f"  {time.time()-t0:.0f}s", flush=True)
        json.dump(results, open(out, "w"), indent=1)
    print(f"wrote {out}", flush=True)


if __name__ == "__main__":
    main()
