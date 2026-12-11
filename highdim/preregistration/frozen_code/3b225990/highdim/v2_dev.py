"""HD-CGS v2 development (not a confirmation): why does v0 sometimes stop in the kink band on the generalised Lozi maps,
and which change fixes it? Fresh DEVELOPMENT initial conditions 10-19 (never used before; ICs 0-5 are the v0
development and confirmation data). Every candidate is computed from the SAME 12-member pool as v0, so the comparison
is paired. Test errors are recorded for the analysis of this development set only; v2 is frozen afterwards and
confirmed on newer initial conditions.

Per unit (kind, d, ic): v0's delays and its 12 members (caps 20 / 30 / 40 points per splat x seeds 0-3), each with
  - the base splat field (no hinges), v0's hinge step, and the hinge step offered AXIS-ALIGNED global kink lines (for
    each delay coordinate, the offset of a single |x_j - c| term fitted globally with a quadratic, by least squares on
    the training pairs), each member's validation and test MSE and hinge count;
and the combinations
  v0            filtered median (validation <= 10 x the best member), v0 hinges   [the frozen rule]
  best          the member with the lowest validation MSE, v0 hinges
  axis_median   filtered median with axis-line hinges
  axis_best     best member by validation with axis-line hinges
  fallback      v0 or LOLIMOT / LOLIMOT-Q, whichever has the lowest validation MSE
  crease_median crease occlusion (crease.py: a splat does not speak for queries across a crease line of a nearby splat,
                unless it models that crease with a two-sided hinge), v0's filter, median; crease_best: best member
  trend_median  splats on the residual of a global trend "quadratic + one |x_j - c_j| per coordinate" (used only when it
                beats the plain quadratic trend on validation), v0's hinge step, filtered median
  guard         v0, with queries outside the training coverage (nearest-training distance above the 0.999 quantile, or
                the maximum, of the training points' leave-one-out nearest distances; or "rel": more than 3 / 5 times the
                leave-one-out distance of the query's nearest training point) answered by LOLIMOT, LOLIMOT-Q
                or a local linear fit (2m + 2 neighbours)
  LOLIMOT and LOLIMOT-Q alone (reference).

    python highdim/v2_dev.py <kind> <d> <ic> [<ic> ...]      -> highdim/results/v2_dev.jsonl
"""
import os, sys, json, time
HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path[:0] = [HERE, REPO, os.path.join(REPO, "prototypes"), os.path.join(REPO, "probes")]
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import numpy as np
import ladder as L, gen_maps, lolimot, crease
import run_learning_curve as RLC

OUT = os.path.join(HERE, "results", "v2_dev.jsonl")
CAPS, SEEDS = (20, 30, 40), (0, 1, 2, 3)


def poly2(X):
    m = X.shape[1]
    return np.concatenate([np.ones((len(X), 1)), X] + [X[:, i:i + 1] * X[:, j:j + 1] for i in range(m) for j in range(i, m)], 1)


def axis_lines(X, y):
    """For each coordinate j: the offset c of one global |x_j - c| term added to a global quadratic, by least squares
    (grid over the 2-98% quantiles, then a local refinement). Returns rows (n, b) with n . x = b, n = e_j."""
    Q, rows = poly2(X), []
    for j in range(X.shape[1]):
        def sse(c):
            A = np.concatenate([Q, np.abs(X[:, j:j + 1] - c)], 1)
            r = y - A @ np.linalg.lstsq(A, y, rcond=None)[0]
            return float(r @ r)
        grid = np.quantile(X[:, j], np.linspace(0.02, 0.98, 97))
        k = int(np.argmin([sse(c) for c in grid]))
        lo, hi = grid[max(k - 1, 0)], grid[min(k + 1, len(grid) - 1)]
        for _ in range(40):  # golden section on the bracketing interval
            a, b = hi - 0.618 * (hi - lo), lo + 0.618 * (hi - lo)
            if sse(a) < sse(b):
                hi = b
            else:
                lo = a
        n = np.zeros(X.shape[1]); n[j] = 1.0
        rows.append(np.r_[n, (lo + hi) / 2])
    return np.array(rows)


class HingeTrend:
    """Global trend: quadratic in the inputs plus one |x_j - c_j| term per coordinate (c_j from axis_lines); fitted by
    least squares on the training pairs. Used by the trend variant only when it lowers the validation MSE of the plain
    quadratic trend."""
    degree = "axis-hinge"

    def __init__(self, lines, X, y):
        self.cols = [(int(np.argmax(np.abs(l[:-1]))), float(l[-1])) for l in lines]
        self.w = np.linalg.lstsq(self.F(X), y, rcond=None)[0]

    def F(self, Z):
        Z = np.atleast_2d(Z)
        return np.concatenate([poly2(Z)] + [np.abs(Z[:, j:j + 1] - c) for j, c in self.cols], 1)

    def predict(self, Z):
        return self.F(Z) @ self.w


def hinge_axis(f, X, y, Xv, yv, gl):
    """v0's hinge step (validation, then training CV; one-sided rule; no fallback) with the axis lines offered."""
    from kinked_splats import kinkify
    km, info = kinkify(f, X, y, Xv, yv, log=lambda s: None, select="val", global_lines=gl)
    if km is f:
        km, info = kinkify(f, X, y, Xv, yv, log=lambda s: None, select="cv", global_lines=gl)
    if km is not f:
        km.clamp_hinges(X)
    km.mark_support(X)
    return km, info["n_on"]


def main(kind, d, ics):
    L.LMAX, L.T0 = max(25, d + 5), max(40, d + 20)
    RLC.HIST = max(RLC.HIST, L.LMAX)
    for ic in ics:
        t_all = time.time()
        tr, va, te = gen_maps.load(kind, d, ic)
        tr, va = tr[:10_000], va[:2500]
        lags = L.select_lags(tr, va)
        t, tv = np.arange(L.LMAX, len(tr) - 1), np.arange(L.LMAX, len(va) - 1)
        X, y, Xv, yv = L.lagged(tr, lags, t), tr[t + 1], L.lagged(va, lags, tv), va[tv + 1]
        gl = axis_lines(X, y)
        tt = np.arange(L.T0, len(te) - 1)
        Ht = np.stack([te[tt - j] for j in range(max(lags) + 1)], 1)
        vmse = lambda g: float(np.mean((np.asarray(g.predict(Xv)).reshape(-1) - yv) ** 2))
        tmse = lambda g: float(np.mean((np.asarray(g.predict(Ht[:, lags])).reshape(-1) - te[tt + 1]) ** 2))
        members, res = [], dict(kind=kind, d=d, ic=ic, n=10_000, lags=lags, axis_lines=gl.tolist())
        for P in CAPS:
            for seed in SEEDS:
                base = L.splat_on(tr, va, lags, seed, P)
                f = base.f
                hv0, n0 = L.hinge_on(tr, va, base)
                ka, na = hinge_axis(f, X, y, Xv, yv, gl)
                oc = crease.Occluded(hv0.f)
                mem_c = dict(val=vmse(oc), test=tmse(oc))
                mem = dict(cap=P, seed=seed, splats=int(len(f.mu)), crease=mem_c,
                           base=dict(val=vmse(f), test=tmse(f)),
                           v0=dict(val=vmse(hv0.f), test=tmse(hv0.f), hinges=int(n0)),
                           axis=dict(val=vmse(ka), test=tmse(ka), hinges=int(na)))
                members.append((mem, hv0.f, ka, oc))
                print(f"  {kind}{d} ic{ic} cap {P} seed {seed}: v0 val {mem['v0']['val']:.1e} test {mem['v0']['test']:.1e} | "
                      f"axis val {mem['axis']['val']:.1e} test {mem['axis']['test']:.1e} ({na} hinges)", flush=True)
        res["members"] = [m for m, *_ in members]
        # trend variant: splats (then v0's hinge step) on the residual of the axis-hinge trend, if that trend beats the
        # plain quadratic on validation; same caps and seeds, filtered median
        import gscn
        from bench_common import GSCN_CONFIG
        import probe_candidate
        probe_candidate.FALLBACK = False
        tm = HingeTrend(gl, X, y)
        q2 = np.linalg.lstsq(poly2(X), y, rcond=None)[0]
        v_tm, v_q2 = vmse(tm), float(np.mean((poly2(Xv) @ q2 - yv) ** 2))
        res["trend"] = dict(hinge_trend_val=v_tm, quadratic_val=v_q2, hinge_trend_test=tmse(tm), used=bool(v_tm < v_q2))
        tmembers = []
        if v_tm < v_q2:
            for P in CAPS:
                for seed in SEEDS:
                    gscn.SEED = seed
                    f = gscn.fit_splat_field(X, y, Xv, yv, GSCN_CONFIG["rounds"], max(16, len(t) // P), lambda s: None,
                                             solver="auto", trend_model=tm)
                    f.mark_support(X)
                    km, _ = probe_candidate._hinges(f, X, y, Xv, yv)
                    km.mark_support(X)
                    tmembers.append((vmse(km), km))
            vals = np.array([v for v, _ in tmembers]); kept = [k for v, k in tmembers if v <= 10 * vals.min()]

            class gT:
                predict = staticmethod(lambda Z: np.median(np.stack([np.asarray(k.predict(Z)).reshape(-1) for k in kept], 1), 1))
            res["trend_median"] = dict(val=vmse(gT), test=tmse(gT))
        else:
            res["trend_median"] = None  # filled with v0's below

        def combo(which, rule):
            vals = np.array([m[which]["val"] for m, *_ in members])
            models = [{"v0": g0, "axis": ga, "crease": gc}[which] for _, g0, ga, gc in members]
            if rule == "best":
                g = models[int(np.argmin(vals))]
            else:
                kept = [g_ for g_, v in zip(models, vals) if v <= 10 * vals.min()]  # v0's filter, then the median

                class g:
                    predict = staticmethod(lambda Z: np.median(np.stack([np.asarray(k.predict(Z)).reshape(-1) for k in kept], 1), 1))
            return dict(val=vmse(g), test=tmse(g)), g
        res["v0"], g_v0 = combo("v0", "median")
        res["best"], _ = combo("v0", "best")
        if res["trend_median"] is None:
            res["trend_median"] = dict(res["v0"], same_as_v0=True)
        res["axis_median"], _ = combo("axis", "median")
        res["axis_best"], _ = combo("axis", "best")
        res["crease_median"], _ = combo("crease", "median")
        res["crease_best"], _ = combo("crease", "best")
        # coverage guard: queries farther from the training inputs than training points are from each other (leave-one-out
        # nearest-neighbour distance, quantile q, or its maximum) are answered by a fallback model; training data only
        from scipy.spatial import cKDTree
        T = cKDTree(X)
        loo = T.query(X, 2)[0][:, 1]
        dq = T.query(Ht[:, lags])[0]
        lol = {k: lolimot.Lolimot(degree=deg).fit(X, y, Xv, yv) for k, deg in (("lolimot", 1), ("lolimot_q", 2))}
        for k, m in lol.items():
            res[k] = dict(val=vmse(m), test=tmse(m), models=m.n_models)

        class LocLin:  # local linear regression on the k nearest training pairs
            def __init__(self, k):
                self.k = k
            def predict(self, Z):
                Z = np.atleast_2d(Z); _, nb = T.query(Z, self.k); out = np.empty(len(Z))
                for i in range(len(Z)):
                    A = np.c_[np.ones(self.k), X[nb[i]] - Z[i]]
                    out[i] = np.linalg.lstsq(A, y[nb[i]], rcond=None)[0][0]
                return out
        fb = dict(lol, loclin=LocLin(2 * X.shape[1] + 2))
        base_pred = np.asarray(g_v0.predict(Ht[:, lags])).reshape(-1)
        yt = te[tt + 1]
        res["guard"] = {}
        dq_full, iq = T.query(Ht[:, lags])
        rel = dq_full / np.maximum(loo[iq], 1e-300)  # how far, relative to the local spacing of the training data
        for qn, flag in (("q999", dq > np.quantile(loo, 0.999)), ("max", dq > loo.max()),
                         ("rel3", rel > 3), ("rel5", rel > 5)):
            for fn, fm in fb.items():
                p = base_pred.copy()
                if flag.any():
                    p[flag] = np.asarray(fm.predict(Ht[flag][:, lags])).reshape(-1)
                res["guard"][f"{qn}_{fn}"] = dict(test=float(np.mean((p - yt) ** 2)), flagged=int(flag.sum()))
        res["v0_top10_share"] = float(np.sort((base_pred - yt) ** 2)[-10:].sum() / max(np.sum((base_pred - yt) ** 2), 1e-300))
        cands = {"v0": res["v0"], "lolimot": res["lolimot"], "lolimot_q": res["lolimot_q"]}
        pick = min(cands, key=lambda c: cands[c]["val"])
        res["fallback"] = dict(cands[pick], picked=pick)
        res["seconds"] = time.time() - t_all
        print(f"V2DEV {kind}{d} ic{ic} lags {lags}: " + "  ".join(
            f"{c} {res[c]['test']:.1e}" for c in ("v0", "best", "crease_median", "crease_best", "axis_median", "axis_best", "trend_median", "fallback", "lolimot", "lolimot_q"))
            + "  | guard " + " ".join(f"{k} {v['test']:.1e}({v['flagged']})" for k, v in res["guard"].items()),
            flush=True)
        with open(OUT, "a") as fh:
            fh.write(json.dumps(res) + "\n")


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]), list(map(int, sys.argv[3:])))
