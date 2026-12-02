"""GS-CN vs PolyProp-lite on Lorenz-96, sweeping state dimension d (default 5/10/20/40).
Full-state observation (no delay embedding -- see chaos_data_lorenz96.py and
gscn.fit_splat_field). Metrics: VPT (Lyapunov times, PolyProp's definition) over 40
independent test trajectories, one-step MSE on those held-out trajectories, wall-clock train
time, and parameter count.

    python run_lorenz96_benchmark.py                 # full sweep
    python run_lorenz96_benchmark.py --d 5 10        # subset
"""
import os as _os, sys as _sys
_sys.path += [_os.path.normpath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", _d)) for _d in ('src',)]
import argparse, json, os, time
import numpy as np
from chaos_data_lorenz96 import generate, test_len_for, DT
from gscn import fit_splat_field, fit_state_map, state_windows
from polyprop_lite import PolyPropLite, feature_count
from hard_baselines import RIDGES
from bench_common import DATA_DIR, GSCN_CONFIG, results_path

NGRC_MAX_FEATURES = 6_000  # NG-RC feature cap (the design matrix is n_train x features)


class _StateModel:
    """Markov model behind the window interface of run_hard_benchmark.vpt_rollout."""
    k = 1

    def __init__(self, f):
        self.f = f

    def predict(self, H):
        return self.f(np.asarray(H[:, -1], np.float64))


def vpt(f_or_model, test_trajs, lam, dt):
    """Valid prediction time with the protocol of run_hard_benchmark.vpt_rollout, shared by every
    model: forecasts start after a clean 50-step warm-up (history models use it, Markov models
    only its last state), float32 feedback, eps = 0.5, in Lyapunov times."""
    from run_hard_benchmark import vpt_rollout, WARMUP, EPS
    model = f_or_model if hasattr(f_or_model, "predict") or hasattr(f_or_model, "warm") else _StateModel(f_or_model)
    v = np.asarray(vpt_rollout(model, test_trajs, lam, dt), dtype=float)
    return dict(mean=float(v.mean()), std=float(v.std()), median=float(np.median(v)), n_traj=len(v), eps=EPS,
                warmup=WARMUP, per_traj=v.tolist())

POLY_MAX_DEGREE = 8        # PolyProp-lite baseline: every degree up to this ...
MAX_FEATURES = 15_000      # ... whose feature_count(d,p) stays under this (dense
                            # (D_feat)x(D_feat) solve becomes memory/time infeasible beyond);
                            # the reported baseline is the degree with the best validation MSE
VAL_FRAC = 0.1

# GS-CN's local per-splat polynomial has the same O(d^2) feature count as PolyProp's global
# one (1 + d + d(d+1)/2 = C(d+2,d)), so a fixed splat cap across d lets total parameters
# (splats * features) explode on top of that. Scale the cap so the parameter budget stays
# roughly constant across the sweep -- each splat is more expressive at high d, so fewer are
# needed. Validation still picks the best round, so this bounds cost, not the result.
PARAM_BUDGET = 100_000
MIN_KMAX = 60


def local_feature_count(d):
    return 1 + d + d * (d + 1) // 2


def kmax_for(d):
    return max(MIN_KMAX, PARAM_BUDGET // local_feature_count(d))


def load_or_generate(d, data_dir):
    paths = [os.path.join(data_dir, f"l96_d{d}_{s}.npy") for s in ("train", "test", "lam")]
    if all(os.path.exists(p) for p in paths):
        train, tests, lam = np.load(paths[0]), np.load(paths[1]), float(np.load(paths[2]))
        if tests.shape[1] >= test_len_for(lam):
            return train, tests, lam
        # cached test windows predate TEST_LYAP_TIMES and would cap VPT: regenerate
    train, tests, lam = generate(d)
    os.makedirs(data_dir, exist_ok=True)
    for p, arr in zip(paths, (train, tests, np.array(lam))):
        np.save(p, arr)
    return train, tests, lam


def one_step_mse(predict, test_trajs):
    Xs = test_trajs[:, :-1].reshape(-1, test_trajs.shape[-1]).astype(np.float64)
    Ys = test_trajs[:, 1:].reshape(-1, test_trajs.shape[-1]).astype(np.float64)
    return float(np.mean((predict(Xs) - Ys) ** 2))


def window_mse(sm, test_trajs):
    """one-step test MSE of a window model (predict(H: (N, k, d)))"""
    err = []
    for traj in test_trajs:
        H, Y = state_windows(traj.astype(np.float64), sm.k)
        err.append(np.mean((sm.predict(H) - Y) ** 2))
    return float(np.mean(err))


def run_dimension(d, data_dir, rounds, solver, clip_radius, baselines=True):
    print(f"=== d={d} ===", flush=True)
    t0 = time.time()
    train, test_trajs, lam = load_or_generate(d, data_dir)
    print(f" data: train={train.shape} test={test_trajs.shape} lambda1={lam:.4f} "
          f"({time.time()-t0:.0f}s)", flush=True)

    n_val = int(VAL_FRAC * len(train))
    X, y = train[:-n_val - 1].astype(np.float64), train[1:-n_val].astype(np.float64)
    Xv, yv = train[-n_val - 1:-1].astype(np.float64), train[-n_val:].astype(np.float64)
    entry = dict(d=d, lam=lam, n_train=len(X), n_val=len(Xv), n_test_traj=len(test_trajs))

    kmax = kmax_for(d)
    print(f" training GS-CN (Kmax={kmax}, {local_feature_count(d)} features/splat/output)...",
          flush=True)
    t0 = time.time()
    # window of past states, trend degree and ridge chosen by closed-loop validation
    # (gscn.fit_state_map_closed_loop); splats kept only if they lengthen validation forecasts
    sm = fit_state_map(train[:-n_val].astype(np.float64), train[-n_val:].astype(np.float64),
                       closed_loop=True, rounds=rounds, solver=solver, clip_radius=clip_radius,
                       kmax_fn=lambda dim: max(MIN_KMAX, PARAM_BUDGET // (1 + dim + dim * (dim + 1) // 2)),
                       log=lambda s: print(s, flush=True) if not s.startswith("    closed-loop:") else None)
    gscn_time = time.time() - t0
    t0 = time.time()
    gscn_vpt = vpt(sm, test_trajs, lam, float(DT))
    field = getattr(sm, "field", None)
    entry["GS-CN"] = dict(variant=sm.variant, window=sm.k, trend_choice=sm.trend_choice,
                          val_horizon=sm.val_horizon, val_mse=sm.val_mse,
                          solver=None if field is None else field.solver,
                          trend_degree=sm.trend_choice["degree"],
                          splats=0 if field is None else len(field.mu),
                          train_time=gscn_time, test_mse=window_mse(sm, test_trajs),
                          vpt=gscn_vpt, vpt_eval_time=time.time() - t0)
    g = entry["GS-CN"]
    print(f" GS-CN[{g['variant']}]: splats={g['splats']} test MSE={g['test_mse']:.3e} "
          f"VPT={gscn_vpt['mean']:.2f}+-{gscn_vpt['std']:.2f} Lyap-times (train {gscn_time:.0f}s)", flush=True)

    entry["PolyProp-lite"] = {}
    for p_deg in range(1, POLY_MAX_DEGREE + 1):
        n_feat = feature_count(d, p_deg)
        if n_feat > MAX_FEATURES:
            print(f" PolyProp-lite degree={p_deg}: {n_feat} features > {MAX_FEATURES} cap, "
                  f"not fit", flush=True)
            entry["PolyProp-lite"][str(p_deg)] = dict(degree=p_deg, n_features=n_feat, fit=False)
            break
        t0 = time.time()
        # standardised inputs, relative ridge on validation (hard_baselines.RIDGES), stable solver; the
        # first runs used a fixed absolute ridge 1e-8 on raw coordinates
        _, pp = PolyPropLite.fit_ridge_path(X, y, Xv, yv, p_deg, RIDGES)
        pp_time = time.time() - t0
        pp_vpt = vpt(lambda s: pp.predict(s), test_trajs, lam, float(DT))
        entry["PolyProp-lite"][str(p_deg)] = dict(
            degree=p_deg, n_features=pp.n_features, fit=True, n_params=int(pp.n_params), ridge=pp.ridge,
            train_time=pp_time, val_mse=float(np.mean((pp.predict(Xv) - yv) ** 2)),
            test_mse=one_step_mse(pp.predict, test_trajs), vpt=pp_vpt)
        e = entry["PolyProp-lite"][str(p_deg)]
        print(f" PolyProp-lite(deg={p_deg}): features={pp.n_features} params={pp.n_params} "
              f"val MSE={e['val_mse']:.3e} test MSE={e['test_mse']:.3e} "
              f"VPT={pp_vpt['mean']:.2f}+-{pp_vpt['std']:.2f} Lyap-times (train {pp_time:.0f}s)",
              flush=True)
    fitted = {k: v for k, v in entry["PolyProp-lite"].items() if v["fit"]}
    entry["PolyProp-lite_best_degree"] = int(min(fitted, key=lambda k: fitted[k]["val_mse"]))
    print(f" PolyProp-lite best degree on validation: {entry['PolyProp-lite_best_degree']}", flush=True)

    if baselines:  # validation-tuned reservoir baselines of the full-state Lorenz-63 benchmark
        from hard_baselines import ESN, NGRC
        tr_s, va_s = train[:-n_val].astype(np.float64), train[-n_val:].astype(np.float64)
        t0 = time.time()
        ng = NGRC.select(tr_s, va_s, log=lambda s: print(s, flush=True), max_features=NGRC_MAX_FEATURES)
        entry["NG-RC"] = dict(params=ng.params, val_mse=ng.val_mse, train_time=time.time() - t0,
                              vpt=vpt(ng, test_trajs, lam, float(DT)))
        print(f" NG-RC {ng.params}: VPT={entry['NG-RC']['vpt']['mean']:.2f} ({time.time() - t0:.0f}s)", flush=True)
        t0 = time.time()
        esn = ESN.select(tr_s, va_s, n_res=max(500, 25 * d), log=lambda s: print(s, flush=True))
        entry["ESN"] = dict(params=esn.params, val_mse=esn.val_mse, train_time=time.time() - t0,
                            vpt=vpt(esn, test_trajs, lam, float(DT)))
        print(f" ESN {esn.params}: VPT={entry['ESN']['vpt']['mean']:.2f} ({time.time() - t0:.0f}s)", flush=True)
    entry["theoretical_feature_count"] = {str(p): feature_count(d, p) for p in [2, 3, 4, 6, 8]}
    return entry


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--d", type=int, nargs="+", default=[5, 10, 20, 40])
    ap.add_argument("--rounds", type=int, default=GSCN_CONFIG["rounds"])
    ap.add_argument("--solver", default=GSCN_CONFIG["solver"], choices=["auto", "global", "local"])
    ap.add_argument("--clip-radius", type=float, default=GSCN_CONFIG["clip_radius"],
                    help="<=0 disables clipping")
    ap.add_argument("--data-dir", default=DATA_DIR)
    ap.add_argument("--out", default=results_path("results_lorenz96.json"))
    ap.add_argument("--no-baselines", action="store_true", help="skip the tuned ESN and NG-RC")
    args = ap.parse_args()
    results = {}
    for d in args.d:
        clip = args.clip_radius if args.clip_radius and args.clip_radius > 0 else None
        results[str(d)] = run_dimension(d, args.data_dir, args.rounds, args.solver, clip,
                                        baselines=not args.no_baselines)
        json.dump(results, open(args.out, "w"), indent=1)
    print(f"wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
