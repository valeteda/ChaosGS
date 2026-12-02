"""Classical local-approximation and reservoir baselines on the map and partially observed flow
benchmarks, scored as GS-CN is there (run_benchmark.py, run_benchmark_flows.py).

  classical, maps and flows   Farmer-Sidorowich local polynomials, Sugihara's S-map, Casdagli's RBF
                              network (baselines_local.py) on GS-CN's final delay window (its final refit:
                              results_maps_v3*.json, results_flows_v3_*.json, results_series_v3.json),
                              or (--own-embedding) on a window each method chooses by GS-CN's rule; all
                              training points; hyperparameters chosen on the whole validation segment,
                              the data GS-CN's own selection uses
  reservoir, maps             NG-RC and the ESN, tuned on validation as in the full-state benchmarks
                              (hard_baselines.py, ridges down to 0); the flows have them in
                              run_baselines_flows.py

Scores: one-step test MSE over the test segment (the ESN after a 100-step warm-up), and the
cumulative R^2 of 20-step closed-loop forecasts from the 3,000 test windows of bench_common.rollout,
with float32 feedback. Results are saved after every method, so an interrupted run resumes.

    python run_local_reservoir_baselines.py [--maps 1 2 3 4 5 6] [--flows lorenz rossler]
                                            [--methods classical reservoir]
"""
import os as _os, sys as _sys
_sys.path += [_os.path.normpath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", _d)) for _d in ('src', 'experiments')]
import argparse, json, os, time
import numpy as np
from gscn import embed
from baselines_local import classical_candidates, fit_validated_adaptive, CLASSICAL_GRID
from bench_common import results_path, rollout, H, NW, WIN
from hard_baselines import NGRC, ESN, RIDGES, SOLVER
from gscn import WINDOW_REFINE_JUMP
RESERVOIR_GRID = "v2"  # NG-RC windows up to 16, ESN spectral radius and input scale widened (hard_baselines)
# The classical methods are selected on the whole validation segment, as GS-CN is (train, search_dim). The
# the first runs used its first 20,000 points (the own-window proxy 5,000); their entries lack this marker and
# are set aside when met.
VALIDATION = "full"

OUT = results_path("results_local_reservoir.json")


def esn_rollout(esn, te):
    """bench_common.rollout's windows for a stateful model: warm the reservoir on the WIN values up to
    each start, then step it H times on its own float32 forecasts."""
    starts = np.linspace(WIN, len(te) - H - 1, NW).astype(int)
    hist = np.stack([te[s - WIN + 1:s + 1] for s in starts]).astype(np.float64)[:, :, None]
    truth = np.stack([te[s + 1:s + 1 + H] for s in starts]).astype(np.float64)
    preds = np.empty_like(truth)
    with np.errstate(all="ignore"):
        x = esn.warm(hist)[:, 0]
        for h in range(H):
            x = np.where(np.isfinite(x), np.clip(x, -1e6, 1e6), 1e6).astype(np.float32).astype(np.float64)
            preds[:, h] = x
            if h < H - 1:
                x = esn.step(x[:, None])[:, 0]
    err2 = (truth - preds) ** 2
    cum = [1 - err2[:, :h + 1].sum() / ((truth[:, :h + 1] - truth[:, :h + 1].mean()) ** 2).sum() for h in range(H)]
    return np.asarray(cum)


def esn_one_step(esn, te):
    """Teacher-forced one-step MSE over the test segment after a WIN-step warm-up."""
    U = ((te[:, None] - esn.mu) / esn.sd)[:, None, :].astype(np.float64)  # (T, 1, 1)
    R = esn.run(U[:-1], np.zeros((1, esn.W.shape[0])))
    pred = ((U[:-1] + ESN.feats(R, U[:-1]) @ esn.Wo) * esn.sd + esn.mu)[:, 0, 0]
    return float(np.mean((pred[WIN:] - te[1:][WIN:]) ** 2))


def own_embedding(name, tr, va, m_max=16, patience=2, proxy=300_000, n_val=None):
    """The delay length a classical method would choose for itself, by GS-CN's own rule (gscn.search_dim):
    every candidate of the method's first grid fitted on the last `proxy` training points at m = 1, 2, ...,
    scored on validation, until `patience` consecutive lengths fail to improve on the best."""
    from baselines_local import fit_validated
    scores, since = {}, 0
    for m in range(1, m_max + 1):
        X, y = embed(tr[-proxy:], m)
        Xv, yv = embed(va, m)
        cands = [c for c in classical_candidates(m)[name] if getattr(c, "k", 0) < len(X)]
        scores[m] = fit_validated(cands, X, y, Xv[:n_val], yv[:n_val], log=lambda s: None)[0]
        print(f"    own embedding, {name}: m={m} proxy val MSE {scores[m]:.3e}", flush=True)
        best_before = min((v for k, v in scores.items() if k != m), default=np.inf)
        since = 0 if scores[m] < best_before else since + 1
        if since >= patience:
            break
    return min(scores, key=scores.get), scores


def chaossplat_window(bench, sid):
    """GS-CN's final delay window (its final refit), or None while that refit is not in."""
    f = {"maps": "results_maps_v3_456.json" if sid in ("4", "5", "6") else "results_maps_v3.json",
         "flows": f"results_flows_v3_{sid}.json", "series": "results_series_v3.json"}[bench]
    try:
        e = json.load(open(results_path(f))).get(sid)
    except (OSError, ValueError):  # not there yet, or being written / pulled at this instant
        return None
    if e is None:
        return None
    return e["GS-CN"]["m"] if bench == "series" else e["m"]


def wait_window(bench, sid, hours):
    """chaossplat_window, polling every 5 minutes for up to `hours` (the refit may run elsewhere and arrive
    with a pull)."""
    t0 = time.time()
    while True:
        m = chaossplat_window(bench, sid)
        if m is not None or time.time() - t0 > hours * 3600:
            return m
        time.sleep(300)


def set_aside(entry, key, why):
    """Keep a superseded entry under another name (never overwritten, never used by the tables)."""
    new, i = f"{key} ({why})", 2
    while new in entry:
        new, i = f"{key} ({why}, {i})", i + 1
    entry[new] = entry.pop(key)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--maps", type=int, nargs="*", default=[1, 2, 3, 4, 5, 6])
    ap.add_argument("--flows", nargs="*", default=["lorenz", "rossler"])
    ap.add_argument("--methods", nargs="+", default=["classical", "reservoir"])
    ap.add_argument("--series", nargs="*", default=[], help="scalar series of run_benchmark_series.py (henon)")
    ap.add_argument("--no-esn", action="store_true", help="skip the (slow) ESN in the reservoir pass")
    ap.add_argument("--classical", nargs="+", default=["F-S", "S-map", "RBF"],
                    help="which classical methods (RBF networks are by far the slowest)")
    ap.add_argument("--own-embedding", action="store_true",
                    help="classical methods also choose their own delay length m, as GS-CN does (search_dim: a "
                         "proxy search from m = 1 on the last 300,000 training points, patience 2, m <= 16), "
                         "stored as '<method> (own embedding)'; the methods on GS-CN's embedding are then skipped")
    ap.add_argument("--wait-window", type=float, default=0, metavar="HOURS",
                    help="methods on GS-CN's window: wait up to HOURS for its refit's result (default: skip if absent)")
    ap.add_argument("--out", default=OUT, help="results file (parallel runs: one file each, merged afterwards)")
    args = ap.parse_args()
    res = json.load(open(args.out)) if os.path.exists(args.out) else {}
    save = lambda: json.dump(res, open(args.out, "w"), indent=1)
    jobs = [("maps", str(s)) for s in args.maps] + [("flows", f) for f in args.flows] + [("series", n) for n in args.series]
    for bench, sid in jobs:
        if bench == "maps":
            from run_benchmark import load_series
            tr, va, te = load_series(int(sid))
            m = json.load(open(results_path("results_maps_final.json")))[sid]["m"]
        elif bench == "flows":
            from run_benchmark_flows import load_flow
            tr, va, te = load_flow(sid)
            m = json.load(open(results_path("results_flows_final.json")))[sid]["m"]
        else:
            import chaos_data_extra as E
            from run_benchmark_series import load_clean
            tr, va, te = E.split(load_clean(sid)[0])
            m = json.load(open(results_path("results_series_clean.json")))[sid]["GS-CN"]["m"]
        entry = res.setdefault(bench, {}).setdefault(sid, {"m": m})
        X, y = embed(tr, m)
        Xv, yv = embed(va, m)
        Xt, yt = embed(te, m)
        print(f"=== {bench} {sid} (m={m}, {len(X)} training points) ===", flush=True)
        if "classical" in args.methods and not args.own_embedding:
            short = {"Farmer-Sidorowich local polynomial": "F-S", "S-map (Sugihara)": "S-map", "RBF network (Casdagli)": "RBF"}
            mw = wait_window(bench, sid, args.wait_window) if args.wait_window else chaossplat_window(bench, sid)
            if mw is None:
                print(f"  GS-CN's final window for {bench} {sid} is not in yet: classical methods skipped", flush=True)
            else:
                Xw, yw = embed(tr, mw)
                Xvw, yvw = embed(va, mw)
                Xtw, ytw = embed(te, mw)
            for name, cands in (classical_candidates(mw).items() if mw is not None else ()):
                if short[name] not in args.classical:
                    continue
                if name in entry and entry[name].get("grid") != CLASSICAL_GRID:  # fitted on the first grid
                    set_aside(entry, name, f"grid {entry[name].get('grid', 'v1')}")
                if name in entry and entry[name].get("validation") != VALIDATION:
                    set_aside(entry, name, "validation subset")
                if name in entry and entry[name].get("m", entry["m"]) != mw:
                    set_aside(entry, name, f"window m={entry[name].get('m', entry['m'])}")
                if name in entry:
                    continue
                t0 = time.time()
                val, model, n_tried = fit_validated_adaptive(cands, mw, Xw, yw, Xvw, yvw,
                                                             log=lambda s: print("   ", s.strip(), flush=True))
                mse = float(np.mean((model.predict(Xtw) - ytw) ** 2))
                per, cum, ad = rollout(lambda H_: model.predict(H_.astype(np.float64)), te, mw)
                entry[name] = dict(model=repr(model), m=mw, grid=CLASSICAL_GRID, validation=VALIDATION, val_points=len(Xvw),
                                   candidates=n_tried, val_mse=val, mse=mse, r2_step=per.tolist(),
                                   r2_cum=cum.tolist(), time=time.time() - t0)
                print(f"  {name}: m={mw} {model!r} test MSE {mse:.3e}  1-cumR2(20) {1 - cum[-1]:.2e} "
                      f"({time.time() - t0:.0f}s)", flush=True)
                save()
        if "classical" in args.methods and args.own_embedding:
            short = {"Farmer-Sidorowich local polynomial": "F-S", "S-map (Sugihara)": "S-map", "RBF network (Casdagli)": "RBF"}
            for name in classical_candidates(1):
                key = name + " (own embedding)"
                if short[name] not in args.classical:
                    continue
                if key in entry and entry[key].get("validation") != VALIDATION:  # validation subset (and,
                    set_aside(entry, key, "validation subset")                    # before it, no refinement)
                if key in entry:
                    continue
                t0 = time.time()
                m_own, proxy_scores = own_embedding(name, tr, va)
                fit_m = lambda m_: (lambda Xo, yo, Xvo, yvo: fit_validated_adaptive(
                    classical_candidates(m_)[name], m_, Xo, yo, Xvo, yvo,
                    log=lambda s: print("   ", s.strip(), flush=True)))(*embed(tr, m_), *embed(va, m_))
                val, model, n_tried = fit_m(m_own)
                # the window refinement of GS-CN's train(): where the proxy's error jumps more than
                # WINDOW_REFINE_JUMP x at the next window, compare full fits there (one-step validation error,
                # closed-loop validation error within the stability tolerance)
                from gscn import _stability_filter
                r_cur = rollout(lambda H_: model.predict(H_.astype(np.float64)), va, m_own)[1][-1]
                while m_own + 1 in proxy_scores and proxy_scores[m_own + 1] > WINDOW_REFINE_JUMP * proxy_scores[m_own]:
                    v2, mod2, n2 = fit_m(m_own + 1)
                    r2_ = rollout(lambda H_: mod2.predict(H_.astype(np.float64)), va, m_own + 1)[1][-1]
                    print(f"    window refinement: m={m_own} val {val:.3e} -> m={m_own + 1} val {v2:.3e}", flush=True)
                    n_tried += n2
                    if not (v2 < val and 1 in _stability_filter([r_cur, r2_])):
                        break
                    val, model, m_own, r_cur = v2, mod2, m_own + 1, r2_
                Xto, yto = embed(te, m_own)
                mse = float(np.mean((model.predict(Xto) - yto) ** 2))
                per, cum, ad = rollout(lambda H_: model.predict(H_.astype(np.float64)), te, m_own)
                entry[key] = dict(model=repr(model), m=m_own, window_rule="refine", validation=VALIDATION,
                                  val_points=len(embed(va, m_own)[0]),
                                  proxy_val_mse={str(k): v for k, v in proxy_scores.items()},
                                  grid=CLASSICAL_GRID, candidates=n_tried, val_mse=val, mse=mse, r2_step=per.tolist(),
                                  r2_cum=cum.tolist(), time=time.time() - t0)
                print(f"  {key}: m={m_own} {model!r} test MSE {mse:.3e}  1-cumR2(20) {1 - cum[-1]:.2e} "
                      f"({time.time() - t0:.0f}s)", flush=True)
                save()
        if "reservoir" in args.methods and bench in ("maps", "series"):
            tr64, va64, te64 = (a.astype(np.float64) for a in (tr, va, te))
            for name in ("NG-RC", "ESN"):  # results from earlier grids are kept aside and redone
                if name in entry and entry[name].get("ridges") != list(RIDGES):
                    entry[name + " (ridge >= 1e-10)"] = entry.pop(name)
                if name in entry and entry[name].get("grid") != RESERVOIR_GRID:
                    entry[name + " (grid v1)"] = entry.pop(name)
                if name in entry and entry[name]["params"].get("solver") != SOLVER:
                    entry[name + " (normal equations)"] = entry.pop(name)
            if "NG-RC" not in entry:
                t0 = time.time()
                ng = NGRC.select(tr64[:, None], va64[:, None], log=lambda s: None)
                Ht = np.stack([te64[i - ng.k + 1:i + 1] for i in range(ng.k - 1, len(te64) - 1)])[:, :, None]
                mse = float(np.mean((ng.predict(Ht)[:, 0] - te64[ng.k:]) ** 2))
                safe = lambda A: np.clip(np.nan_to_num(A.astype(np.float64), nan=1e6, posinf=1e6, neginf=-1e6), -1e6, 1e6)
                # a diverged forecast stays a (very wrong) finite one, as in bench_common.rollout
                per, cum, ad = rollout(lambda H_: ng.predict(safe(H_[:, :ng.k][:, ::-1, None]))[:, 0],
                                       te, max(m, ng.k))
                entry["NG-RC"] = dict(params=ng.params, ridges=list(RIDGES), grid=RESERVOIR_GRID, val_mse=ng.val_mse, mse=mse, r2_step=per.tolist(),
                                      r2_cum=cum.tolist(), time=time.time() - t0)
                print(f"  NG-RC {ng.params}: test MSE {mse:.3e}  1-cumR2(20) {1 - cum[-1]:.2e} "
                      f"({time.time() - t0:.0f}s)", flush=True)
                save()
            if "ESN" not in entry and not args.no_esn:
                t0 = time.time()
                esn = ESN.select(tr64[:, None], va64[:, None], log=lambda s: None)
                mse = esn_one_step(esn, te64)
                cum = esn_rollout(esn, te64)
                entry["ESN"] = dict(params=esn.params, ridges=list(RIDGES), grid=RESERVOIR_GRID, val_mse=esn.val_mse, mse=mse, r2_cum=cum.tolist(),
                                    time=time.time() - t0)
                print(f"  ESN {esn.params}: test MSE {mse:.3e}  1-cumR2(20) {1 - cum[-1]:.2e} "
                      f"({time.time() - t0:.0f}s)", flush=True)
                save()
    print("wrote", args.out, flush=True)


if __name__ == "__main__":
    main()
