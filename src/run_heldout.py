"""Held-out kinked systems: every method of the paper on the skew tent map,
the Lozi map and the border-collision normal form (heldout_data.py), trained on the first n points of the training
segment (n = 10^3, 10^4, 10^5, 9 x 10^5), validated on the next max(250, n/4) points of the validation segment and
scored on the same 3,000 test windows (run_learning_curve.evaluate: one-step MSE of the first step of every window,
cumulative R^2 over 20 closed-loop steps with float32 feedback).

  ChaosSplat               gscn.train with the paper's configuration (bench_common.GSCN_CONFIG)
  exact map                the true map on the float32 inputs
  global polynomial        on ChaosSplat's window, degree and ridge validated (gscn.fit_trend)
  NG-RC, ESN               hard_baselines (the ESN up to n = 10^5: at 9 x 10^5 one selection takes ~7 h)
  local polynomial, S-map  on ChaosSplat's window and on a window of their own (the runner's own-window rule with
                           the window refinement); RBF network on ChaosSplat's window

Results go to results/results_heldout_v3_<system>.json, saved after every method, so a run resumes.

    python run_heldout.py --system skewtent [--n 1000 10000 100000 900000]
"""
import os as _os, sys as _sys
_sys.path += [_os.path.normpath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", _d)) for _d in ('src', 'experiments')]
import argparse, json, os, time
import numpy as np
import heldout_data
from bench_common import GSCN_CONFIG, results_path, rollout
from gscn import train, embed, fit_trend, WINDOW_REFINE_JUMP, _stability_filter
from hard_baselines import NGRC, ESN, RIDGES
from baselines_local import classical_candidates, fit_validated_adaptive, CLASSICAL_GRID
from run_learning_curve import evaluate
from run_local_reservoir_baselines import own_embedding, VALIDATION

SIZES = (1000, 10000, 100000, 900000)
ESN_MAX_N = 100000


def own_window(name, tr, va, log):
    """A classical method on a window of its own: run_local_reservoir_baselines' own-window search and refinement."""
    m_own, proxy = own_embedding(name, tr, va)
    fit_m = lambda m_: fit_validated_adaptive([c for c in classical_candidates(m_)[name] if getattr(c, "k", 0) < len(tr) - m_],
                                              m_, *embed(tr, m_), *embed(va, m_), log=lambda s: None)
    val, model, _ = fit_m(m_own)
    r_cur = rollout(lambda H_: model.predict(H_.astype(np.float64)), va, m_own)[1][-1]
    while m_own + 1 in proxy and proxy[m_own + 1] > WINDOW_REFINE_JUMP * proxy[m_own]:
        v2, mod2, _ = fit_m(m_own + 1)
        r2 = rollout(lambda H_: mod2.predict(H_.astype(np.float64)), va, m_own + 1)[1][-1]
        log(f"    window refinement: m={m_own} val {val:.3e} -> m={m_own + 1} val {v2:.3e}")
        if not (v2 < val and 1 in _stability_filter([r_cur, r2])):
            break
        val, model, m_own, r_cur = v2, mod2, m_own + 1, r2
    return model, m_own, val


def run(system, n, res, save, log=print):
    tr_all, va_all, te = heldout_data.load(system)
    tr = tr_all[:n].astype(np.float64)
    va = va_all[:max(250, n // 4)].astype(np.float64)
    te = te.astype(np.float64)
    e = res.setdefault(str(n), {})

    def put(key, fn):
        if key in e:
            return
        t0 = time.time()
        out = fn()
        if out is None:
            return
        e[key] = dict(out, time=time.time() - t0)
        log(f"  {system} n={n:>6d} {key:34s} one-step MSE {e[key]['mse']:.2e}  1-cumR2(20) {1 - e[key]['cum_r2'][-1]:.2e}")
        save()

    k_ex, orc = heldout_data.oracle(system)
    put("exact map", lambda: evaluate(lambda Hh: orc(Hh[:, ::-1][:, :k_ex]), te))
    state = {}

    def chaossplat():
        model, m = train(tr, va, log=lambda s: None, **GSCN_CONFIG)
        state["cs"] = (model, m)
        return dict(evaluate(lambda Hh: model.predict(Hh[:, ::-1][:, :m]), te), m=m, splats=len(model.mu),
                    trend=model.trend_degree, solver=model.solver)
    put("ChaosSplat", chaossplat)
    m = e["ChaosSplat"]["m"]

    def poly():
        best = fit_trend(*embed(tr, m), *embed(va, m), lambda s: None)
        if best is None:
            return None
        pp = best[2]
        return dict(evaluate(lambda Hh: pp.predict(Hh[:, ::-1][:, :m]), te), degree=best[1], ridge=pp.ridge, m=m)
    put("global polynomial", poly)

    def ngrc():
        ng = NGRC.select(tr[:, None], va[:, None], log=lambda s: None)
        return dict(evaluate(lambda Hh: ng.predict(Hh[:, -ng.k:, None])[:, 0], te), params=ng.params, ridges=list(RIDGES))
    put("NG-RC", ngrc)
    if n <= ESN_MAX_N:
        def esn():
            es = ESN.select(tr[:, None], va[:, None], log=lambda s: None)
            return dict(evaluate(lambda Hh: es.warm(Hh[:, :, None])[:, 0], te), params=es.params, ridges=list(RIDGES))
        put("ESN", esn)

    X, y = embed(tr, m)
    Xv, yv = embed(va, m)
    for name, cands in classical_candidates(m).items():
        def on_cs_window(name=name, cands=cands):
            cands = [c for c in cands if getattr(c, "k", 0) < len(X) and getattr(c, "K", 0) < len(X) // 3]
            if not cands:
                return None
            _, cm, _ = fit_validated_adaptive(cands, m, X, y, Xv, yv, log=lambda s: None)
            return dict(evaluate(lambda Hh: cm.predict(Hh[:, ::-1][:, :m]), te), model=repr(cm), m=m, grid=CLASSICAL_GRID,
                        validation=VALIDATION)
        put(name, on_cs_window)
    for name in ("Farmer-Sidorowich local polynomial", "S-map (Sugihara)"):
        def on_own(name=name):
            model, m_own, _ = own_window(name, tr, va, log)
            return dict(evaluate(lambda Hh: model.predict(Hh[:, ::-1][:, :m_own]), te), model=repr(model), m=m_own,
                        grid=CLASSICAL_GRID, validation=VALIDATION, window_rule="refine")
        put(name + " (own embedding)", on_own)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--system", required=True, choices=heldout_data.SYSTEMS)
    ap.add_argument("--n", type=int, nargs="+", default=list(SIZES))
    args = ap.parse_args()
    out = results_path(f"results_heldout_v3_{args.system}.json")
    res = json.load(open(out)) if os.path.exists(out) else {}
    save = lambda: json.dump(res, open(out, "w"), indent=1)
    for n in args.n:
        run(args.system, n, res, save, log=lambda s: print(s, flush=True))
    print("wrote", out, flush=True)


if __name__ == "__main__":
    main()
