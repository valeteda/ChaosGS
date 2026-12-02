"""Generic scalar-series benchmark: GS-CN against every baseline family on a partially observed
(delay-embedded) chaotic series, with optional observation noise.

Systems: henon, ikeda, mackey_glass, chua (chaos_data_extra.py), santafe_long (the full
10,093-point Santa Fe laser series A), and -- for the noise sweep -- series1..series6
(chaos_data.py) and lorenz / rossler (chaos_data_flows.py).

Every model sees the same float32 observations, split 90/5/5, GS-CN's validation-selected
delay embedding, and the identical evaluation: one-step test MSE and a 20-step closed-loop
rollout (bench_common.rollout). Baselines:
  oracle (exact one-step map, where known: series1-6, henon)
  global polynomial, degree chosen on validation (NG-RC-style: polynomial features of delays)
  Farmer-Sidorowich local polynomial, Sugihara S-map, Casdagli RBF network (baselines_local.py)
  ESN (400-unit reservoir, 100-step washout window) and LSTM (window 50; a fixed CPU budget of
  --lstm-epochs epochs over the last --lstm-train windows, best-validation checkpoint)
  linear AR(m), persistence
With --noise eta, Gaussian noise of std eta * std(series) is added to the observations; models
are trained and driven by noisy data and scored both against the noisy targets and against the
clean (noise-free) ones.

The Santa Fe competition setting itself (1,000 training points, 100-step forecast, NMSE) is
run_santafe_competition.py.

    python run_benchmark_series.py [--systems henon mackey_glass] [--noise 1e-3] [--quick]
"""
import os as _os, sys as _sys
_sys.path += [_os.path.normpath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", _d)) for _d in ('src', 'experiments')]
import argparse, json, os, pickle, time
import numpy as np
import chaos_data_extra as E
from gscn import train, embed
from bench_common import (GSCN_CONFIG, QUICK_TRAIN_POINTS, QUICK_ROUNDS, QUICK_CFG, data_path, save_atomic, results_path,
                          rollout, poly_baseline)
from baselines_local import classical_candidates, fit_validated

WIN, T = 100, 50  # ESN washout window, LSTM input window (as in run_baselines_flows.py)


def load_clean(name):
    """Full clean series (float64 / longdouble) and the exact oracle in delay coordinates (or
    None), plus the minimum embedding dimension the oracle needs."""
    if name.startswith("series"):
        from chaos_data import generate
        from run_benchmark import oracle_map
        sid = int(name[6:])
        path = data_path(f"series{sid}.npy")
        if not os.path.exists(path):
            save_atomic(path, generate(sid)[0])
        orc = oracle_map(sid)
        return np.load(path), (lambda X: orc(X[:, 0])), 1
    if name in ("lorenz", "rossler"):
        from chaos_data_flows import generate
        path = data_path(f"{name}.npy")
        if not os.path.exists(path):
            save_atomic(path, generate(name)[0])
        return np.load(path), None, 1
    if name == "santafe_long":
        a = np.loadtxt(data_path("santafe/A.dat"))
        c = np.loadtxt(data_path("santafe/A.cont"))
        return np.r_[a, c], None, 1
    gen, orc, m_min = E.SCALAR_SYSTEMS[name]
    path = data_path(f"{name}.npy")
    if not os.path.exists(path):
        save_atomic(path, gen())
    return np.load(path), orc, m_min


def windows_eval(step, test_obs, test_clean, m_hist, n_windows, H=20):
    """One-step MSE over all test positions + closed-loop rollout from n_windows positions, for a
    step(hist (N, m_hist), col 0 newest) -> next value predictor. Truth = clean series."""
    from numpy.lib.stride_tricks import sliding_window_view
    W = sliding_window_view(test_obs, m_hist)[:-1][:, ::-1]
    y_obs, y_clean = test_obs[m_hist:], test_clean[m_hist:]
    p = np.concatenate([np.asarray(step(W[s:s + 20000])) for s in range(0, len(W), 20000)])
    per, cum, _ = rollout(step, test_obs, m_hist, n_windows=n_windows, truth=test_clean)
    return dict(mse=float(np.mean((p - y_obs) ** 2)), mse_clean=float(np.mean((p - y_clean) ** 2)),
                r2_step=per.tolist(), r2_cum=cum.tolist())


def run_system(name, noise, quick, lstm_epochs, lstm_train, skip, model_dir):
    clean, oracle, m_min = load_clean(name)
    std = float(np.std(np.asarray(clean, dtype=np.float64)))
    obs = np.asarray(clean, dtype=np.float64)
    if noise > 0:
        obs = obs + noise * std * np.random.default_rng(0).standard_normal(len(obs))
    tr, va, te = E.split(obs)
    trc, vac, tec = E.split(clean)
    if quick:
        tr, trc = tr[-QUICK_TRAIN_POINTS:], trc[-QUICK_TRAIN_POINTS:]
    nw = min(3000 if not quick else 300, len(te) - WIN - 25)
    cfg = dict(GSCN_CONFIG, **QUICK_CFG) if quick else dict(GSCN_CONFIG)
    entry = dict(noise=noise, n_train=len(tr), std=std)
    print(f"=== {name} (noise {noise:g}, {len(tr)} training points) ===", flush=True)

    t0 = time.time()
    model, m = train(tr, va, **cfg)
    m = max(m, 1)
    entry["GS-CN"] = dict(m=m, solver=model.solver, trend_degree=model.trend_degree, guard=model.guard,
                          splats=len(model.mu), train_time=time.time() - t0,
                          **windows_eval(lambda H_: model.predict(H_.astype(np.float64)), te, tec, m, nw))
    os.makedirs(model_dir, exist_ok=True)
    with open(os.path.join(model_dir, f"{name}_noise{noise:g}{'_quick' if quick else ''}_gscn.pkl"), "wb") as f:
        pickle.dump(dict(model=model, m=m), f)
    g = entry["GS-CN"]
    print(f"  GS-CN (m={m}): test MSE {g['mse']:.3e} (vs clean {g['mse_clean']:.3e})  "
          f"1-cumR2(20) {1 - g['r2_cum'][-1]:.2e}", flush=True)

    if oracle is not None:
        mo = max(m, m_min)
        entry["oracle"] = windows_eval(lambda H_: oracle(H_.astype(np.float64)), te, tec, mo, nw)

    X, y = embed(tr, m)
    Xv, yv = embed(va, m)
    Xt, yt = embed(te, m)
    poly = poly_baseline(X, y, Xv, yv, Xt, yt, te, m, log=lambda s: None, n_windows=nw)
    entry["global polynomial (NG-RC-style)"] = dict(degree=poly["degree"], mse=poly["mse"],
                                                     r2_step=poly["r2_step"], r2_cum=poly["r2_cum"])

    for mname, cands in classical_candidates(m).items():
        if mname in skip:
            continue
        t0 = time.time()
        _, cm = fit_validated(cands, X, y, Xv, yv, log=lambda s: None)  # the whole validation segment, as GS-CN
        entry[mname] = dict(model=repr(cm), time=time.time() - t0,
                            **windows_eval(lambda H_: cm.predict(H_.astype(np.float64)), te, tec, m, nw))

    if "ESN" not in skip:
        from baselines_flows import ESN
        t0 = time.time()
        esn = ESN(n_res=400, spectral_radius=0.95, input_scale=1.0, leak=1.0, seed=0).fit(
            tr.astype(np.float64), washout=min(1000, len(tr) // 10))
        entry["ESN"] = dict(time=time.time() - t0, **windows_eval(esn.step, te, tec, WIN, nw))

    if "LSTM" not in skip:
        import torch
        from baselines_flows import LSTMForecaster, make_windows, train_torch, torch_step_fn
        torch.manual_seed(0)
        np.random.seed(0)
        t0 = time.time()
        mu, sd = float(tr.mean()), float(tr.std())
        Xw, yw = make_windows(tr[-(lstm_train + T):], T)
        Xwv, ywv = make_windows(va, T)
        net = LSTMForecaster(hidden=64)
        train_torch(net, Xw, yw, Xwv, ywv, mu, sd, epochs=1 if quick else lstm_epochs, batch=128,
                    lr=1e-3, log=lambda s: None)
        entry["LSTM"] = dict(time=time.time() - t0, epochs=lstm_epochs, train_windows=len(Xw),
                             **windows_eval(torch_step_fn(net, mu, sd), te, tec, T, nw))

    Xb = np.c_[np.ones(len(X)), X]
    w, *_ = np.linalg.lstsq(Xb, y, rcond=None)
    entry[f"linear AR({m})"] = windows_eval(lambda H_: np.c_[np.ones(len(H_)), H_.astype(np.float64)] @ w,
                                            te, tec, m, nw)
    entry["persistence"] = windows_eval(lambda H_: H_[:, 0], te, tec, 1, nw)
    for k, v in entry.items():
        if isinstance(v, dict) and "mse" in v and k != "GS-CN":
            print(f"  {k}: test MSE {v['mse']:.3e}" + (f" (vs clean {v['mse_clean']:.3e})" if "mse_clean" in v else "")
                  + f"  1-cumR2(20) {1 - v['r2_cum'][-1]:.2e}", flush=True)
    return entry


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--systems", nargs="+", default=["henon", "ikeda", "mackey_glass", "chua", "santafe_long"])
    ap.add_argument("--noise", type=float, default=0.0)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--lstm-epochs", type=int, default=5)
    ap.add_argument("--lstm-train", type=int, default=200_000)
    ap.add_argument("--skip", nargs="*", default=[])
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    tag = "quick" if args.quick else (f"noise{args.noise:g}" if args.noise > 0 else "clean")
    out = args.out or results_path(f"results_series_{tag}.json")
    results = json.load(open(out)) if os.path.exists(out) else {}
    for name in args.systems:
        # an explicit --out keeps its model files apart, so the paper's models are not overwritten
        mdir = results_path("models") if not args.out else results_path(
            os.path.join("models", os.path.splitext(os.path.basename(out))[0]))
        results[name] = run_system(name, args.noise, args.quick, args.lstm_epochs, args.lstm_train,
                                   set(args.skip), mdir)
        json.dump(results, open(out, "w"), indent=1)
    print(f"wrote {out}", flush=True)


if __name__ == "__main__":
    main()
