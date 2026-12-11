"""Bootstrap confidence intervals for the map benchmark (Valle & Bruno series), from the saved
GS-CN models (results/models/maps_<sid>_gscn.pkl, written by run_benchmark.py).

For GS-CN, the exact map in float32 and the validated global polynomial (refitted on the same
training data and GS-CN's embedding, as in run_benchmark.py), the closed-loop protocol of
bench_common.rollout is rerun on the same 3,000 test windows and the per-window errors are kept.
95% intervals come from a block bootstrap over windows (blocks of 20 consecutive windows, since
neighbouring windows overlap in time on the slow series), 1,000 resamples, for the one-step MSE,
the cumulative R^2 at step 20 and the per-step R^2 curve.

    python eval_errorbars.py [--series 2 3]
"""
import argparse, json, os, pickle
import numpy as np
from bench_common import results_path, H, NW, WIN
from run_benchmark import load_series, oracle_map
from gscn import embed, fit_trend

B, BLOCK = 1000, 20


def windows_rollout(step, test, m):
    starts = np.linspace(WIN, len(test) - H - 1, NW).astype(int)
    hist = np.stack([test[s - m + 1:s + 1][::-1] for s in starts]).astype(np.float32)
    truth = np.stack([test[s + 1:s + 1 + H] for s in starts]).astype(np.float64)
    preds = np.empty_like(truth)
    for h in range(H):
        with np.errstate(all="ignore"):
            p = np.asarray(step(hist), np.float64)
        # a diverging rollout (the polynomial on the kinked series) is kept as a finite, very
        # wrong forecast, so it scores as diverged instead of crashing the next step
        p = np.where(np.isfinite(p), np.clip(p, -1e3, 1e3), 1e3).astype(np.float32)
        preds[:, h] = p
        hist = np.concatenate([p[:, None], hist[:, :-1]], 1)
    return truth, preds


def stats(truth, preds):
    err2 = (truth - preds) ** 2
    mse1 = err2[:, 0].mean()
    cum = 1 - err2.sum() / ((truth - truth.mean()) ** 2).sum()
    per = 1 - err2.sum(0) / ((truth - truth.mean(0)) ** 2).sum(0)
    return mse1, cum, per


def bootstrap(truth, preds, rng):
    n = len(truth)
    nb = int(np.ceil(n / BLOCK))
    out = []
    for _ in range(B):
        blocks = rng.integers(0, n - BLOCK + 1, nb)
        idx = (blocks[:, None] + np.arange(BLOCK)[None]).ravel()[:n]
        out.append(stats(truth[idx], preds[idx]))
    mse = np.array([o[0] for o in out]); cum = np.array([o[1] for o in out])
    per = np.array([o[2] for o in out])
    q = lambda a: np.nanpercentile(a, [2.5, 97.5], axis=0)
    return q(mse), q(cum), q(per)


def entry(truth, preds, rng):
    mse, cum, per = stats(truth, preds)
    (mlo, mhi), (clo, chi), (plo, phi) = bootstrap(truth, preds, rng)
    return dict(mse=float(mse), mse_ci=[float(mlo), float(mhi)], cum_r2=float(cum), cum_r2_ci=[float(clo), float(chi)],
                r2_step=per.tolist(), r2_step_lo=plo.tolist(), r2_step_hi=phi.tolist())


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--series", type=int, nargs="+", default=list(range(1, 7)))
    ap.add_argument("--out", default=results_path("results_maps_errorbars.json"))
    args = ap.parse_args()
    res = json.load(open(args.out)) if os.path.exists(args.out) else {}
    for sid in args.series:
        path = results_path(f"models/maps_{sid}_gscn.pkl")
        if not os.path.exists(path):
            print(f"series {sid}: no saved model yet, skipped", flush=True)
            continue
        d = pickle.load(open(path, "rb"))
        model, m = d["model"], d["m"]
        tr, va, te = load_series(sid)
        rng = np.random.default_rng(sid)
        e = {"GS-CN": entry(*windows_rollout(model.predict, te, m), rng)}
        orc = oracle_map(sid)
        e["exact map"] = entry(*windows_rollout(lambda X: orc(X[:, 0].astype(np.float64)), te, 1), rng)
        X, y = embed(tr, m); Xv, yv = embed(va, m)
        best = fit_trend(X, y, Xv, yv, log=lambda s: None)
        if best is not None:
            pp = best[2]
            e["polynomial"] = dict(entry(*windows_rollout(lambda X_: pp.predict(np.asarray(X_, np.float64)), te, m), rng),
                                   degree=best[1])
        res[str(sid)] = e
        g = e["GS-CN"]
        print(f"series {sid}: GS-CN MSE {g['mse']:.3e} [{g['mse_ci'][0]:.3e}, {g['mse_ci'][1]:.3e}]  "
              f"cum R2(20) {g['cum_r2']:.4f} [{g['cum_r2_ci'][0]:.4f}, {g['cum_r2_ci'][1]:.4f}]", flush=True)
        json.dump(res, open(args.out, "w"), indent=1)
    print(f"wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
