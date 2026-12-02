"""GS-CN on the float128-generated / float32-cast Lorenz-63 and Rossler benchmark series
(chaos_data_flows.py): partial observation, only the x coordinate is seen, so the model
must reconstruct the state by delay embedding. Mirrors run_benchmark.py's methodology.

A continuous flow observed through one coordinate has no closed-form one-step map, so
there is no analytic oracle. GS-CN is compared to reference forecasters fit on the same
delay embedding (persistence, linear AR(m), global polynomial regression with its degree
chosen on validation); ESN / LSTM / LSTNet baselines are in
run_baselines_flows.py, evaluated with the identical rollout.

    python run_benchmark_flows.py [--system lorenz rossler] [--quick]
"""
import os as _os, sys as _sys
_sys.path += [_os.path.normpath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", _d)) for _d in ('src', 'experiments')]
import argparse, json, os, pickle, time
import numpy as np
from chaos_data_flows import SYSTEMS, generate, split
from gscn import train, embed
from bench_common import (GSCN_CONFIG, QUICK_TRAIN_POINTS, QUICK_ROUNDS, QUICK_CFG, data_path, save_atomic, poly_baseline,
                          results_path, rollout)


def load_flow(sid, obs=None, n=None):
    """obs / n: observed coordinate and series length (default: x, 10^6 points)."""
    tag = "" if obs is None and n is None else f"_obs{obs if obs is not None else SYSTEMS[sid]['obs']}_n{n or 10**6}"
    path = data_path(f"{sid}{tag}.npy")
    if not os.path.exists(path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        save_atomic(path, generate(sid, **({} if n is None else dict(n=n)), obs=obs)[0])
    return split(np.load(path))


def fit_linear_ar(X, y):
    Xb = np.c_[np.ones(len(X)), X]
    w, *_ = np.linalg.lstsq(Xb, y, rcond=None)
    return w


def predict_linear_ar(w, X):
    return np.c_[np.ones(len(X)), X] @ w


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--system", nargs="+", default=list(SYSTEMS))
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--out", default=None, help="results file (default results/results_flows[_quick].json)")
    ap.add_argument("--obs", type=int, default=None, help="observed coordinate (default x = 0)")
    ap.add_argument("--n", type=int, default=None, help="series length (default 10^6)")
    args = ap.parse_args()
    cfg = dict(GSCN_CONFIG, **QUICK_CFG) if args.quick else dict(GSCN_CONFIG)
    out = args.out or results_path("results_flows_quick.json" if args.quick else "results_flows.json")
    kw = dict(n_windows=300) if args.quick else {}
    results = {"config": cfg}
    if args.out and os.path.exists(out):  # an explicit results file accumulates systems across invocations
        results = {**json.load(open(out)), "config": cfg}
    for sid in args.system:
        t0 = time.time()
        tr, va, te = load_flow(sid, args.obs, args.n)
        if args.quick:
            tr = tr[-QUICK_TRAIN_POINTS:]
        print(f"Series {sid}", flush=True)
        model, m = train(tr, va, **cfg)
        train_time = time.time() - t0
        os.makedirs(results_path("models"), exist_ok=True)
        tag = "" if args.obs is None and args.n is None else f"_obs{args.obs}_n{args.n}"
        if args.out:  # keep the paper's model files
            tag += "_" + os.path.splitext(os.path.basename(out))[0]
        with open(results_path(f"models/flows_{sid}{tag}{'_quick' if args.quick else ''}_gscn.pkl"), "wb") as f:
            pickle.dump(dict(model=model, m=m), f)  # for run_invariants.py

        Xt, yt = embed(te, m)
        pt = model.predict(Xt)
        mse, mae = float(np.mean((pt - yt) ** 2)), float(np.mean(np.abs(pt - yt)))
        mse_no_guard = float(np.mean((model.predict(Xt, detect_outliers=False) - yt) ** 2))
        Xtr, ytr = embed(tr, m)
        w = fit_linear_ar(Xtr, ytr)
        lin_mse = float(np.mean((predict_linear_ar(w, Xt) - yt) ** 2))
        pers_mse = float(np.mean((Xt[:, 0] - yt) ** 2))

        per, cum, ad = rollout(model.predict, te, m, **kw)
        lper, lcum, _ = rollout(lambda H_: predict_linear_ar(w, H_.astype(np.float64)), te, m, **kw)
        pper, pcum, _ = rollout(lambda H_: H_[:, 0], te, m, **kw)
        Xv, yv = embed(va, m)
        poly = poly_baseline(Xtr, ytr, Xv, yv, Xt, yt, te, m, **kw)

        results[sid] = dict(m=m, solver=model.solver, guard=model.guard, splats=len(model.mu), mse=mse, mse_no_guard=mse_no_guard, mae=mae,
                            linear_ar_mse=lin_mse, persistence_mse=pers_mse,
                            train_time=train_time, r2_step=per.tolist(), r2_cum=cum.tolist(),
                            linear_r2_step=lper.tolist(), linear_r2_cum=lcum.tolist(),
                            persistence_r2_step=pper.tolist(), persistence_r2_cum=pcum.tolist(),
                            ad=ad.tolist(), trend_degree=model.trend_degree,
                            selection=model.selection, polyprop_lite=poly)
        print(f"  TEST one-step MSE={mse:.3e} [solver={model.solver}, trend={model.trend_degree}, guard={model.guard}] (guard off {mse_no_guard:.3e}) MAE={mae:.3e} | linear-AR {lin_mse:.3e} | "
              f"persistence {pers_mse:.3e}")
        print("  GS-CN  per-step R2 :", np.round(per, 3))
        print("  GS-CN  cum R2      :", np.round(cum, 3))
        print("  linear per-step R2 :", np.round(lper, 3))
        print("  persist per-step R2:", np.round(pper, 3))
        print(f"  global poly (deg {poly['degree']}, val-selected): MSE={poly['mse']:.3e}  "
              f"cumR2(20)={poly['r2_cum'][-1]:.4f}")
        print(f"  {time.time()-t0:.0f}s", flush=True)
        json.dump(results, open(out, "w"), indent=1)
    print(f"wrote {out}", flush=True)


if __name__ == "__main__":
    main()
