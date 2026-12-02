"""Learning curve on the Valle & Bruno map benchmark: does GS-CN need the benchmark's 9 x 10^5
training points? Each series is trained on its first n points (n = 1e3, 1e4, 1e5), with a
validation segment scaled to max(250, n // 4) and the benchmark's full 50,000-point test
segment; the 9 x 10^5 point is run_benchmark.py's result.

Every model gets the same data and validation:
  GS-CN        gscn.train (embedding dimension, splats, trend, solver all chosen on validation)
  polynomial   global polynomial on GS-CN's embedding (degree, relative ridge validated)
  NG-RC        1-8 delays, quadratic or cubic, ridge (down to 0) validated (hard_baselines.NGRC)
  ESN          500 units; spectral radius, input scaling, leak, ridge (down to 0) validated
               (hard_baselines.ESN)
  exact map    the true map on float32 inputs (the precision floor)
Scored on 3,000 evenly spaced test windows with float32 feedback, as in bench_common.rollout:
one-step MSE (the first step of every window) and cumulative R^2 over 20 closed-loop steps.

    python run_learning_curve.py [--series 1 2 3] [--n 1000 10000]
"""
import os as _os, sys as _sys
_sys.path += [_os.path.normpath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", _d)) for _d in ('src', 'experiments')]
import argparse, json, os, time
import numpy as np
from bench_common import GSCN_CONFIG, results_path
from run_benchmark import load_series, oracle_map
from chaos_data import SERIES
from gscn import train, embed, fit_trend
from hard_baselines import NGRC, ESN, RIDGES, SOLVER
from polyprop_lite import PolyPropLite

H, N_WINDOWS, HIST = 20, 3000, 50


def evaluate(next_fn, te):
    """next_fn(hist (N, HIST) oldest..newest float64) -> (N,) next values."""
    starts = np.linspace(HIST, len(te) - H - 1, N_WINDOWS).astype(int)
    hist = np.stack([te[s - HIST + 1:s + 1] for s in starts]).astype(np.float64)
    truth = np.stack([te[s + 1:s + 1 + H] for s in starts]).astype(np.float64)
    preds = np.empty_like(truth)
    for h in range(H):
        with np.errstate(all="ignore"):
            p = np.asarray(next_fn(hist), dtype=np.float64).reshape(-1)
        p = np.where(np.isfinite(p), np.clip(p, -1e6, 1e6), 1e6).astype(np.float32).astype(np.float64)
        preds[:, h] = p
        hist = np.concatenate([hist[:, 1:], p[:, None]], 1)
    cum = [1 - np.sum((truth[:, :h + 1] - preds[:, :h + 1]) ** 2)
           / np.sum((truth[:, :h + 1] - truth[:, :h + 1].mean()) ** 2) for h in range(H)]
    return dict(mse=float(np.mean((preds[:, 0] - truth[:, 0]) ** 2)), cum_r2=[float(c) for c in cum])


MODELS = ("GS-CN", "polynomial", "NG-RC", "ESN", "exact map")


def run(sid, n, models=MODELS, log=print):
    tr_all, va_all, te = load_series(sid)
    tr = tr_all[:n].astype(np.float64)
    va = va_all[:max(250, n // 4)].astype(np.float64)
    te = te.astype(np.float64)
    out = {}
    if "GS-CN" in models or "polynomial" in models:
        t0 = time.time()
        model, m = train(tr, va, log=lambda s: None, **GSCN_CONFIG)
        out["GS-CN"] = dict(evaluate(lambda Hh: model.predict(Hh[:, ::-1][:, :m]), te), m=m,
                            splats=len(model.mu), trend=model.trend_degree, time=time.time() - t0)
    if "polynomial" in models:
        t0 = time.time()
        X, y = embed(tr, m)
        Xv, yv = embed(va, m)
        best = fit_trend(X, y, Xv, yv, lambda s: None)
        if best is not None:
            pp = best[2]
            out["polynomial"] = dict(evaluate(lambda Hh: pp.predict(Hh[:, ::-1][:, :m]), te), degree=best[1],
                                     ridge=pp.ridge, solver=PolyPropLite.SOLVER, time=time.time() - t0)
    if "NG-RC" in models:
        t0 = time.time()
        ng = NGRC.select(tr[:, None], va[:, None], log=lambda s: None)
        out["NG-RC"] = dict(evaluate(lambda Hh: ng.predict(Hh[:, -ng.k:, None])[:, 0], te), **ng.params,
                            ridges=list(RIDGES), time=time.time() - t0)
    if "ESN" in models:
        t0 = time.time()
        esn = ESN.select(tr[:, None], va[:, None], log=lambda s: None)
        out["ESN"] = dict(evaluate(lambda Hh: esn.warm(Hh[:, :, None])[:, 0], te), **esn.params,
                          ridges=list(RIDGES), time=time.time() - t0)
    if "exact map" in models:
        orc = oracle_map(sid)
        out["exact map"] = evaluate(lambda Hh: orc(Hh[:, -1]), te)
    for k, v in out.items():
        log(f"  series {sid} n={n:>7d} {k:11s} one-step MSE {v['mse']:.2e}  cum R2(20) {v['cum_r2'][-1]:.4f}")
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--series", type=int, nargs="+", default=sorted(SERIES))
    ap.add_argument("--n", type=int, nargs="+", default=[1000, 10000, 100000])
    ap.add_argument("--out", default=results_path("results_learning_curve.json"))
    ap.add_argument("--models", nargs="+", default=list(MODELS),
                    help="refit only these models in existing entries (earlier NG-RC/ESN results are kept "
                         "under '<model> (ridge >= 1e-10)')")
    args = ap.parse_args()
    res = json.load(open(args.out)) if os.path.exists(args.out) else {}
    for n in args.n:
        for sid in args.series:
            key = f"{sid}/{n}"
            if key not in res:
                res[key] = run(sid, n)
            else:
                def stale(m):  # fitted with the first ridge floor, or with the normal-equation solver
                    e = res[key].get(m)
                    if e is None:
                        return False
                    if m in ("NG-RC", "ESN"):
                        return e.get("ridges") != list(RIDGES) or e.get("solver") != SOLVER
                    return m == "polynomial" and e.get("solver") != PolyPropLite.SOLVER
                todo = [m for m in args.models if stale(m)]
                if not todo:
                    continue
                if "polynomial" in todo:  # run() refits GS-CN with it (the polynomial uses GS-CN's m)
                    res[key]["GS-CN (normal equations)"] = res[key]["GS-CN"]
                for m in todo:
                    e = res[key].pop(m)
                    old = " (ridge >= 1e-10)" if e.get("ridges") not in (None, list(RIDGES)) else " (normal equations)"
                    res[key][m + old] = e
                res[key].update(run(sid, n, models=todo))
            json.dump(res, open(args.out, "w"), indent=1)
    print(f"wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
