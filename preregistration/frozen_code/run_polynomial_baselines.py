"""The strongest global-polynomial baseline we can give each scalar benchmark, to check that the paper's
polynomial comparisons are not an artefact of the embedding or degree it was given:

  polynomial, own embedding  the window length m is searched for the polynomial itself (rather than
                             reusing GS-CN's validated m), with degree and relative ridge chosen on
                             validation for every m by gscn.fit_trend (degree 1-8 within its cost budget)
  Chebyshev, m = 1           one-dimensional maps only: a Chebyshev series of degree up to 256 (well
                             conditioned where monomials are not), degree and ridge chosen on validation

Scored like every model on the benchmark: one-step test MSE and 20-step cumulative R^2 over 3,000 windows.

    python run_polynomial_baselines.py [--maps 1 2 3 4 5 6] [--series henon] [--flows lorenz rossler]
"""
import argparse, json, os, time
import numpy as np
from numpy.polynomial import chebyshev as Ch
from gscn import embed, fit_trend
from bench_common import results_path, rollout

OUT = results_path("results_polynomial_v3.json")  # v2: the same with the normal-equation solver
M_RANGE = {"maps123": range(1, 9), "maps456": range(1, 4), "henon": range(2, 9), "flows": range(2, 13)}
CHEB_DEGREES = (8, 16, 32, 64, 128, 256)
CHEB_RIDGES = (0.0, 1e-14, 1e-12, 1e-10)


class Cheb1D:
    def __init__(self, lo, hi, coef):
        self.lo, self.hi, self.coef = lo, hi, coef

    def predict(self, X):
        x = np.asarray(X, np.float64)[:, 0]
        return Ch.chebval(np.clip(2 * (x - self.lo) / (self.hi - self.lo) - 1, -1, 1), self.coef)


def cheb_fit(x, y, xv, yv):
    lo, hi = float(x.min()), float(x.max())
    u = lambda z: np.clip(2 * (z - lo) / (hi - lo) - 1, -1, 1)
    best = None
    for q in CHEB_DEGREES:
        V, Vv = Ch.chebvander(u(x), q), Ch.chebvander(u(xv), q)
        A, b = V.T @ V, V.T @ y
        for lam in CHEB_RIDGES:
            c = np.linalg.lstsq(A + lam * np.trace(A) / len(A) * np.eye(len(A)), b, rcond=None)[0]
            v = float(np.mean((Vv @ c - yv) ** 2))
            if best is None or v < best[0]:
                best = (v, q, lam, c)
    v, q, lam, c = best
    return v, dict(degree=q, ridge=lam), Cheb1D(lo, hi, c)


def evaluate(model, te, m):
    Xt, yt = embed(te, m)
    p = np.concatenate([model.predict(Xt[s:s + 20000]) for s in range(0, len(Xt), 20000)])
    with np.errstate(all="ignore"):
        per, cum, _ = rollout(lambda H_: np.clip(np.nan_to_num(model.predict(H_.astype(np.float64)), nan=1e6), -1e6, 1e6),
                              te, m)
    return dict(mse=float(np.mean((p - yt) ** 2)), r2_cum=[float(c) for c in cum])


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--maps", type=int, nargs="*", default=[1, 2, 3, 4, 5, 6])
    ap.add_argument("--series", nargs="*", default=["henon"])
    ap.add_argument("--flows", nargs="*", default=["lorenz", "rossler"])
    args = ap.parse_args()
    res = json.load(open(OUT)) if os.path.exists(OUT) else {}
    jobs = [("maps", str(s)) for s in args.maps] + [("series", n) for n in args.series] + [("flows", f) for f in args.flows]
    for bench, sid in jobs:
        if bench == "maps":
            from run_benchmark import load_series
            tr, va, te = load_series(int(sid)); ms = M_RANGE["maps123" if sid in "123" else "maps456"]
        elif bench == "series":
            import chaos_data_extra as E
            from run_benchmark_series import load_clean
            tr, va, te = E.split(load_clean(sid)[0]); ms = M_RANGE["henon"]
        else:
            from run_benchmark_flows import load_flow
            tr, va, te = load_flow(sid); ms = M_RANGE["flows"]
        e = res.setdefault(bench, {}).setdefault(sid, {})
        if "own embedding" not in e:
            t0, per_m, best = time.time(), {}, None
            for m in ms:
                X, y = embed(tr, m); Xv, yv = embed(va, m)
                b = fit_trend(X, y, Xv, yv, log=lambda s: None)
                if b is None:
                    continue
                per_m[m] = dict(val_mse=float(b[0]), degree=int(b[1]), ridge=float(b[2].ridge))
                print(f"  {bench} {sid} m={m}: degree {b[1]} ridge {b[2].ridge:g} val MSE {b[0]:.3e}", flush=True)
                if best is None or b[0] < best[0]:
                    best = (b[0], m, b[2])
            v, m, pp = best
            e["own embedding"] = dict(m=m, **per_m[m], per_m=per_m, **evaluate(pp, te, m), time=time.time() - t0)
            print(f"{bench} {sid}: polynomial, own embedding m={m} degree {per_m[m]['degree']}: test MSE "
                  f"{e['own embedding']['mse']:.3e}, cum R2(20) {e['own embedding']['r2_cum'][-1]:.4f}", flush=True)
            json.dump(res, open(OUT, "w"), indent=1)
        if bench == "maps" and sid in "456" and "chebyshev m=1" not in e:
            t0 = time.time()
            X, y = embed(tr, 1); Xv, yv = embed(va, 1)
            v, params, model = cheb_fit(X[:, 0], y, Xv[:, 0], yv)
            e["chebyshev m=1"] = dict(**params, val_mse=v, **evaluate(model, te, 1), time=time.time() - t0)
            print(f"{bench} {sid}: Chebyshev degree {params['degree']} ridge {params['ridge']:g}: test MSE "
                  f"{e['chebyshev m=1']['mse']:.3e}, cum R2(20) {e['chebyshev m=1']['r2_cum'][-1]:.4f}", flush=True)
            json.dump(res, open(OUT, "w"), indent=1)
    print("wrote", OUT, flush=True)


if __name__ == "__main__":
    main()
