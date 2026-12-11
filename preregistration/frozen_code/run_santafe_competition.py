"""Santa Fe Time Series Competition, data set A (far-infrared laser; Weigend & Gershenfeld,
"Time Series Prediction", 1994): train on the 1,000 points of A.dat, forecast the next 100
points closed-loop (each prediction fed back), score NMSE = mean squared error / variance of
the true continuation A.cont[:100]. For reference, the competition's best entry (Wan's FIR
network) reached NMSE 0.0273 and the runner-up (Sauer, local linear delay-coordinate
prediction) 0.077 over these 100 steps.

All models get the same 1,000 points (last 100 held out for validation / model selection) and
GS-CN's validation-selected delay embedding. Also reports NMSE over the first 25 / 50 steps,
since the 100-step window contains a laser intensity collapse that dominates the error.

    python run_santafe_competition.py
"""
import argparse, json, time
import numpy as np
from gscn import train, embed
from bench_common import GSCN_CONFIG, QUICK_CFG, data_path, results_path
from baselines_local import classical_candidates, fit_validated

HORIZON = 100
VAL = 100


def forecast(step, history, m, H=HORIZON):
    hist = list(np.asarray(history[-max(m, 1):], dtype=np.float64))
    out = []
    for _ in range(H):
        x = np.array(hist[::-1][:m])[None, :]
        with np.errstate(all="ignore"):
            p = float(np.asarray(step(x)).ravel()[0])
        if not np.isfinite(p) or abs(p) > 1e6:  # the closed-loop forecast left the data range: diverged
            return np.array(out + [np.nan] * (H - len(out)))
        out.append(p)
        hist.append(p)
    return np.array(out)


def nmse(pred, truth):
    """NMSE over the first 25 / 50 / 100 steps; inf where the forecast diverged before that step."""
    return dict({f"nmse_{h}": (float(np.mean((pred[:h] - truth[:h]) ** 2) / np.var(truth[:h]))
                               if np.all(np.isfinite(pred[:h])) else float("inf")) for h in (25, 50, 100)},
                diverged=bool(not np.all(np.isfinite(pred))))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--out", default=None, help="results file (default results/results_santafe_competition.json)")
    args = ap.parse_args()
    a = np.loadtxt(data_path("santafe/A.dat")).astype(np.float32)
    truth = np.loadtxt(data_path("santafe/A.cont"))[:HORIZON]
    tr, va = a[:-VAL], a[-VAL - 60:]  # validation windows need some history
    results = {"reference": {"Wan FIR network (winner)": 0.0273, "Sauer local linear (2nd)": 0.077}}

    t0 = time.time()
    model, m = train(tr, va, **(dict(GSCN_CONFIG, **QUICK_CFG) if args.quick else dict(GSCN_CONFIG)))
    pred = forecast(lambda X: model.predict(X), a, m)
    results["GS-CN"] = dict(m=m, solver=model.solver, trend_degree=model.trend_degree, splats=len(model.mu),
                            time=time.time() - t0, prediction=pred.tolist(), **nmse(pred, truth))
    print(f"GS-CN (m={m}): NMSE(100) {results['GS-CN']['nmse_100']:.4f}", flush=True)
    out = args.out or results_path("results_santafe_competition" + ("_quick" if args.quick else "") + ".json")
    json.dump(results, open(out, "w"), indent=1)  # saved early: the GS-CN fit is the slow part

    X, y = embed(tr, m)
    Xv, yv = embed(va, m)
    from gscn import fit_trend
    _, deg, pp = fit_trend(X, y, Xv, yv, log=lambda s: None)
    pred = forecast(lambda Z: pp.predict(Z), a, m)
    results["global polynomial (NG-RC-style)"] = dict(degree=deg, prediction=pred.tolist(), **nmse(pred, truth))

    for name, cands in classical_candidates(m).items():
        cands = [c for c in cands if getattr(c, "k", 0) < len(X) and getattr(c, "K", 0) < len(X) // 3]
        if not cands:
            continue
        _, cm = fit_validated(cands, X, y, Xv, yv, log=lambda s: None)
        pred = forecast(lambda Z: cm.predict(Z), a, m)
        results[name] = dict(model=repr(cm), prediction=pred.tolist(), **nmse(pred, truth))

    from baselines_flows import ESN, LSTMForecaster, make_windows, train_torch, torch_step_fn
    esn = ESN(n_res=400, spectral_radius=0.95, input_scale=1.0, leak=1.0, seed=0).fit(tr.astype(np.float64), washout=100)
    pred = forecast(esn.step, a, 100)
    results["ESN"] = dict(prediction=pred.tolist(), **nmse(pred, truth))

    import torch
    torch.manual_seed(0)
    np.random.seed(0)
    T = 50
    mu, sd = float(tr.mean()), float(tr.std())
    Xw, yw = make_windows(tr, T)
    Xwv, ywv = make_windows(va, T)
    net = LSTMForecaster(hidden=64)
    epochs = 5 if args.quick else 200
    train_torch(net, Xw, yw, Xwv, ywv, mu, sd, epochs=epochs, batch=64, lr=1e-3, log=lambda s: None)
    pred = forecast(torch_step_fn(net, mu, sd), a, T)
    results["LSTM"] = dict(epochs=epochs, prediction=pred.tolist(), **nmse(pred, truth))

    for k, v in results.items():
        if isinstance(v, dict) and "nmse_100" in v:
            print(f"  {k:40s} NMSE 25/50/100 steps: {v['nmse_25']:.4f} / {v['nmse_50']:.4f} / {v['nmse_100']:.4f}")
    results["truth"] = truth.tolist()
    json.dump(results, open(out, "w"), indent=1)
    print(f"wrote {out}", flush=True)


if __name__ == "__main__":
    main()
