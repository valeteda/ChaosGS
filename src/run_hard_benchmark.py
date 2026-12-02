"""Noisy / low-data benchmark: where the float32 benchmarks saturate (every competent model
reaches the precision floor), this one separates methods.

Full-state Lorenz-63 (dt=0.025) and Lorenz-96 d=10 (dt=0.05). For each training size and
observation-noise level, every model is fit on the first n_train noisy points and selects
its hyperparameters on the next n_train//4 noisy points (min 250). Scoring is on 40 clean
test trajectories: valid prediction time (Lyapunov times, eps=0.5 as in vpt_eval.py, from
a clean 50-step warm-up) and clean one-step NRMSE.

    python run_hard_benchmark.py                          # full grid
    python run_hard_benchmark.py --systems lorenz63 --n 400 --noise 0.05 --models gscn poly
"""
import os as _os, sys as _sys
_sys.path += [_os.path.normpath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", _d)) for _d in ('src',)]
import argparse, json, os, time
import numpy as np
from hard_data import load, exact_step
from hard_baselines import PolyReg, NGRC, ESN, windows
from bench_common import results_path

WARMUP = 50
EPS = 0.5


def split(train, n, noise, seed):
    n_val = max(250, n // 4)
    S = train[:n + n_val].astype(np.float64)
    rng = np.random.default_rng(seed)
    S = S + noise * train.std(0) * rng.standard_normal(S.shape)
    return S[:n], S[n:]


def vpt_rollout(model, test, lam, dt):
    """Closed loop from the clean warm-up; returns per-trajectory VPT in Lyapunov times."""
    N, T, d = test.shape
    sigma = test.reshape(-1, d).std()
    if isinstance(model, ESN):
        x = model.warm(test[:, :WARMUP].astype(np.float64))
        step = model.step
    else:
        k = model.k
        hist = test[:, WARMUP - k:WARMUP].astype(np.float64)
        x = model.predict(hist)

        def step(x):
            nonlocal hist
            hist = np.concatenate([hist[:, 1:], x[:, None]], 1)
            return model.predict(hist)
    valid_until = np.full(N, T - 1 - WARMUP)
    alive = np.ones(N, bool)
    for t in range(WARMUP, T):
        # float32 protocol; a diverged state is clamped (it already counts as invalid) so the
        # float32 cast cannot overflow to inf and crash the next step
        x = np.clip(np.where(np.isfinite(x), x, 1e6), -1e6, 1e6).astype(np.float32).astype(np.float64)
        err = np.linalg.norm(x - test[:, t], axis=1) / sigma
        dead = alive & ~(err <= EPS)
        valid_until[dead] = t - WARMUP
        alive &= ~dead
        if not alive.any() or t == T - 1:
            break
        with np.errstate(all="ignore"):
            x = step(x)
    return valid_until * dt * lam


def one_step_nrmse(model, test):
    d = test.shape[-1]
    if isinstance(model, ESN):
        errs = []
        for t in range(WARMUP, test.shape[1] - 1, 97):  # teacher-forced ESN, sampled
            model.warm(test[:, :t].astype(np.float64))
            errs.append(model._out() - test[:, t])
        e = np.concatenate(errs)
    else:
        H, Y = zip(*(windows(tr.astype(np.float64), model.k) for tr in test))
        e = model.predict(np.concatenate(H)) - np.concatenate(Y)
    return float(np.sqrt(np.mean(e ** 2)) / test.reshape(-1, d).std())


class GSCNModel:
    """variant "base": the repository's GS-CN configuration on the current state (as of the
    start of this benchmark). Any other variant: gscn.fit_state_map with a validated ridge
    path on the global trend and the given options (see MODELS)."""

    def __init__(self, tr, va, log, variant="base", **map_kw):
        from gscn import fit_splat_field, fit_state_map
        from bench_common import GSCN_CONFIG
        cfg = dict(rounds=GSCN_CONFIG["rounds"], Kmax=GSCN_CONFIG["Kmax"],
                   solver=GSCN_CONFIG["solver"], clip_radius=GSCN_CONFIG["clip_radius"],
                   log=lambda s: None)
        if variant == "base":
            self.k = 1
            self.f = fit_splat_field(tr[:-1], tr[1:], np.r_[tr[-1:], va[:-1]], va, **cfg)
            field = self.f
            self.val_mse = float(np.mean((self.f.predict(np.r_[tr[-1:], va[:-1]]) - va) ** 2))
            self._pred = lambda H: self.f.predict(H[:, -1])
        else:
            from gscn import TREND_RIDGES
            self.f = fit_state_map(tr, va, trend_ridges=TREND_RIDGES, **map_kw, **cfg)
            self.k, self.val_mse = self.f.k, getattr(self.f, "val_mse", None)
            maps = getattr(self.f, "maps", [self.f])
            field = next((m.field for m in maps if hasattr(m, "field")), None)
            self._pred = self.f.predict
        if field is None:  # trend-only candidates
            self.params = dict(variant=self.f.variant, k=self.k)
            log(f"    gscn[{variant}]: {self.params}")
            return
        self.params = dict(variant=getattr(self.f, "variant", "raw"), k=self.k, solver=field.solver, trend=field.trend_degree,
                           trend_ridge=getattr(field.trend, "ridge", None), splats=len(field.mu))
        log(f"    gscn[{variant}]: {self.params}, val MSE {self.val_mse}")

    def predict(self, H):
        return self._pred(H)


class Oracle:
    """The true map (float64), under the same float32 rollout protocol: the VPT ceiling."""
    k, params, val_mse = 1, {}, 0.0

    def __init__(self, sysname):
        self.f = exact_step(sysname)

    def predict(self, H):
        return self.f(H[:, -1])


MODELS = {
    "gscn": lambda tr, va, log: GSCNModel(tr, va, log),
    "gscn6": lambda tr, va, log: GSCNModel(tr, va, log, variant="v6", denoise=True,
                                           delay_ks=(2, 4, 6, 8), smooth_delay_ks=(2, 3)),
    # v7: as v6, and on clean data the state window, trend degree and ridge are chosen in closed loop
    # (gscn.fit_state_map_closed_loop)
    "gscn7": lambda tr, va, log: GSCNModel(tr, va, log, variant="v7", denoise=True, closed_loop=True,
                                           delay_ks=(2, 4, 6, 8), smooth_delay_ks=(2, 3)),
    "poly": lambda tr, va, log: PolyReg.select(tr, va, log=log),
    "ngrc": lambda tr, va, log: NGRC.select(tr, va, log=log),
    "esn": lambda tr, va, log: ESN.select(tr, va, log=log),
}
ALL_MODELS = list(MODELS) + ["oracle"]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--systems", nargs="+", default=["lorenz63", "lorenz96"])
    ap.add_argument("--n", type=int, nargs="+", default=[400, 2000, 10000])
    ap.add_argument("--noise", type=float, nargs="+", default=[0.0, 0.01, 0.05])
    ap.add_argument("--models", nargs="+", default=ALL_MODELS)
    ap.add_argument("--out", default=results_path("results_hard.json"))
    args = ap.parse_args()
    res = json.load(open(args.out)) if os.path.exists(args.out) else {}
    for sysname in args.systems:
        train, test, lam, dt = load(sysname)
        print(f"=== {sysname}: lambda={lam:.3f} dt={dt} test {test.shape} ===", flush=True)
        for n in args.n:
            for noise in args.noise:
                tr, va = split(train, n, noise, seed=n)
                key = f"{sysname}/n={n}/noise={noise:g}"
                print(f"  {key}", flush=True)
                for name in args.models:
                    t0 = time.time()
                    if name == "oracle" and n != args.n[0] or name == "oracle" and noise != args.noise[0]:
                        continue  # the ceiling does not depend on the training data
                    m = Oracle(sysname) if name == "oracle" else MODELS[name](tr, va, print)
                    fit_t = time.time() - t0
                    v = vpt_rollout(m, test, lam, dt)
                    res.setdefault(key, {})[name] = dict(
                        params=m.params, val_mse=m.val_mse, fit_time=fit_t,
                        nrmse=one_step_nrmse(m, test), vpt_mean=float(v.mean()),
                        vpt_median=float(np.median(v)), vpt=v.tolist())
                    r = res[key][name]
                    print(f"    -> {name:5s} VPT {r['vpt_mean']:6.2f} (median {r['vpt_median']:.2f})"
                          f"  NRMSE {r['nrmse']:.2e}  ({fit_t:.0f}s)", flush=True)
                    json.dump(res, open(args.out, "w"), indent=1)


if __name__ == "__main__":
    main()
