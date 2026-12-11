"""What the patches know (development initial conditions 10-19 only; no method choice is made here).

  #6 creases -> partition  the active crease lines of v0's hinged fields against the true crease of the generalised
                           Lozi map (|u| = 0 on the first selected delay): angle between normals, offset of the line,
                           for two-sided hinges; and the share of training points near the true crease whose covering
                           splat carries an accurate crease (angle < 5 degrees, offset < 0.02)
  #7 Lyapunov exponent     the largest Lyapunov exponent of the learned map (delay-coordinate Jacobian from central
                           differences of the model, tangent vector renormalised along 20,000 test states) against the
                           true map's along the same states, and LOLIMOT's
  #7b dimension            the full Lyapunov spectrum (QR) and Kaplan-Yorke dimension of the learned map on the
                           d-dimensional delay state, against the true map's and the data-based correlation dimension
  #8 uncertainty           the spread (standard deviation) of the four members' predictions at each test point against
                           the error of their median: Spearman rank correlation, and the share of the total squared
                           error carried by the 1% of points with the largest spread

    python highdim/patch_science.py <kind> <d> <ic> [<ic> ...]     -> highdim/results/patch_science.jsonl
"""
import os, sys, json, time
HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path[:0] = [HERE, REPO, os.path.join(REPO, "prototypes"), os.path.join(REPO, "probes")]
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import numpy as np
from scipy.stats import spearmanr
import ladder as L, gen_maps, lolimot, crease
import run_learning_curve as RLC

OUT = os.path.join(HERE, "results", "patch_science.jsonl")
P, SEEDS, T_LYAP, H = 30, (0, 1, 2, 3), 20_000, 1e-6


def true_F(kind, d):
    a, b = (float(v) for v in gen_maps.PARAMS[kind])
    if kind == "henon":
        return lambda Z: a - Z[:, 0] ** 2 - b * Z[:, 1], lambda Z: np.c_[-2 * Z[:, 0], -b * np.ones(len(Z))]
    return lambda Z: 1 - a * np.abs(Z[:, 0]) + b * Z[:, 1], lambda Z: np.c_[-a * np.sign(Z[:, 0]), b * np.ones(len(Z))]


def lyap(grad, Xs, lags):
    """Largest Lyapunov exponent of the delay map s_{t+1} = F(s_{t-lags}) along states Xs, given the gradients of F
    (one row per state, one column per lag)."""
    Lw = max(lags) + 1
    v = np.ones(Lw) / np.sqrt(Lw)
    acc = 0.0
    for i in range(len(Xs)):
        new = np.empty(Lw)
        new[0] = grad[i] @ v[lags]
        new[1:] = v[:-1]
        n = np.linalg.norm(new)
        acc += np.log(n)
        v = new / n
    return acc / len(Xs)


def spectrum(grad, Xs, lags, Lw):
    """Full Lyapunov spectrum of the delay map (state of the last Lw values) by QR along the states Xs."""
    Q, acc = np.eye(Lw), np.zeros(Lw)
    for i in range(len(Xs)):
        J = np.zeros((Lw, Lw)); J[0, lags] = grad[i]; J[1:, :-1] = np.eye(Lw - 1)
        Q, R = np.linalg.qr(J @ Q)
        acc += np.log(np.abs(np.diag(R)))
    return np.sort(acc / len(Xs))[::-1]


def kaplan_yorke(l):
    c = np.cumsum(l)
    if c[0] < 0:
        return 0.0
    j = int(np.max(np.flatnonzero(c >= 0)))
    return float(len(l)) if j == len(l) - 1 else j + 1 + c[j] / abs(l[j + 1])


def correlation_dimension(Z, n=4000):
    """Grassberger-Procaccia slope of log C(r) over the 0.1-3% quantiles of pairwise distances (n points)."""
    from scipy.spatial.distance import pdist
    Z = Z[np.random.default_rng(0).choice(len(Z), min(n, len(Z)), replace=False)]
    D = pdist(Z); r = np.quantile(D, [0.001, 0.003, 0.01, 0.03])
    return float(np.polyfit(np.log(r), np.log([np.mean(D < x) for x in r]), 1)[0])


def fd_grad(model, Z):
    G = np.empty_like(Z)
    for k in range(Z.shape[1]):
        E = np.zeros(Z.shape[1]); E[k] = H
        G[:, k] = (np.asarray(model.predict(Z + E)).reshape(-1) - np.asarray(model.predict(Z - E)).reshape(-1)) / (2 * H)
    return G


def main(kind, d, ics):
    L.LMAX, L.T0 = max(25, d + 5), max(40, d + 20)
    RLC.HIST = max(RLC.HIST, L.LMAX)
    F, gradF = true_F(kind, d)
    for ic in ics:
        t0 = time.time()
        tr, va, te = gen_maps.load(kind, d, ic)
        tr, va = tr[:10_000], va[:2500]
        lags = L.select_lags(tr, va)
        t, tv = np.arange(L.LMAX, len(tr) - 1), np.arange(L.LMAX, len(va) - 1)
        X, y, Xv, yv = L.lagged(tr, lags, t), tr[t + 1], L.lagged(va, lags, tv), va[tv + 1]
        tt = np.arange(L.T0, len(te) - 1)
        Xt, yt = L.lagged(te, lags, tt), te[tt + 1]
        true_lags = [d - 2, d - 1]
        res = dict(kind=kind, d=d, ic=ic, lags=lags, lags_correct=bool(lags == true_lags))
        members = []
        for seed in SEEDS:
            km = L.hinge_on(tr, va, L.splat_on(tr, va, lags, seed, P))[0].f
            members.append(km)
        # 6: creases
        if kind == "lozi" and lags == true_lags:
            ang, off, two = [], [], []
            for km in members:
                for j, h in zip(*np.nonzero(km.kon > 0)):
                    g = km.kn[j, h] / km.sig[j]; b = km.kc[j, h] + km.kn[j, h] @ km.mu[j] / km.sig[j]
                    gn = np.linalg.norm(g)
                    ang.append(np.degrees(np.arccos(min(1.0, abs(g[0]) / gn))))
                    off.append(abs(b / gn))
                    two.append(bool(km.klo[j, h] < 0 < km.khi[j, h]) if getattr(km, "klo", None) is not None else True)
            ang, off, two = np.array(ang), np.array(off), np.array(two)
            good = (ang < 5) & (off < 0.02)
            near = np.abs(X[:, 0]) < 0.05  # training points near the true crease
            cover = []
            for km in members:
                idx = km._neighbours(X[near])[:, 0]
                ok = np.zeros(len(km.mu), bool)
                for j, h in zip(*np.nonzero(km.kon > 0)):
                    g = km.kn[j, h] / km.sig[j]; b = km.kc[j, h] + km.kn[j, h] @ km.mu[j] / km.sig[j]
                    gn = np.linalg.norm(g)
                    ok[j] |= np.degrees(np.arccos(min(1.0, abs(g[0]) / gn))) < 5 and abs(b / gn) < 0.02
                cover.append(float(ok[idx].mean()) if len(idx) else float("nan"))
            res["creases"] = dict(active=int(len(ang)), two_sided=int(two.sum()),
                                  accurate_share=float(good.mean()) if len(ang) else None,
                                  accurate_share_two_sided=float(good[two].mean()) if two.any() else None,
                                  median_angle_deg=float(np.median(ang)) if len(ang) else None,
                                  median_offset=float(np.median(off)) if len(off) else None,
                                  near_crease_points_covered=cover)
        # 7: largest Lyapunov exponent
        Xs = Xt[:T_LYAP]
        gtrue = gradF(Xs) if lags == true_lags else None
        res["lyap"] = dict(true=lyap(gtrue, Xs, lags) if gtrue is not None else None,
                           members=[lyap(fd_grad(km, Xs), Xs, lags) for km in members],
                           members_occluded=[lyap(fd_grad(crease.Occluded(km), Xs), Xs, lags) for km in members[:2]])
        lm = lolimot.Lolimot(1).fit(X, y, Xv, yv)
        res["lyap"]["lolimot"] = lyap(fd_grad(lm, Xs), Xs, lags)
        # full spectrum and Kaplan-Yorke dimension on the d-dimensional delay state (5,000 states), against the data-based
        # correlation dimension of the training series embedded in d delays
        Xk, Lw = Xs[:5000], max(d, max(lags) + 1)
        sp = {"cgs_occluded": spectrum(fd_grad(crease.Occluded(members[0]), Xk), Xk, lags, Lw),
              "cgs_v0": spectrum(fd_grad(members[0], Xk), Xk, lags, Lw),
              "lolimot": spectrum(fd_grad(lm, Xk), Xk, lags, Lw)}
        if gtrue is not None:
            sp["true"] = spectrum(gradF(Xk), Xk, lags, Lw)
        emb = np.stack([tr[np.arange(Lw, len(tr)) - j] for j in range(Lw)], 1)
        res["dimension"] = dict({k: dict(kaplan_yorke=kaplan_yorke(v), positive=int((v > 0).sum()), spectrum=v.tolist())
                                 for k, v in sp.items()}, correlation_dimension_data=correlation_dimension(emb))
        # 8: uncertainty from the members' spread
        Pm = np.stack([np.asarray(km.predict(Xt)).reshape(-1) for km in members], 1)
        err = (np.median(Pm, 1) - yt) ** 2
        spread = Pm.std(1)
        top = np.argsort(-spread)[:max(1, len(spread) // 100)]
        res["uncertainty"] = dict(spearman=float(spearmanr(spread, err).correlation), median_mse=float(err.mean()),
                                  top1pct_spread_error_share=float(err[top].sum() / max(err.sum(), 1e-300)))
        res["seconds"] = time.time() - t0
        print(f"SCIENCE {kind}{d} ic{ic} lags {lags}: creases {res.get('creases', {}).get('accurate_share')} "
              f"lyap true {res['lyap']['true']} model {np.round(res['lyap']['members'], 4).tolist()} "
              f"lolimot {res['lyap']['lolimot']:.4f} | D_KY " + " ".join(f"{k} {v['kaplan_yorke']:.3f}" for k, v in res["dimension"].items() if isinstance(v, dict)) + f" corr-dim {res['dimension']['correlation_dimension_data']:.2f} | spread-error spearman {res['uncertainty']['spearman']:.2f} "
              f"top1% share {res['uncertainty']['top1pct_spread_error_share']:.2f}", flush=True)
        with open(OUT, "a") as fh:
            fh.write(json.dumps(res) + "\n")


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]), list(map(int, sys.argv[3:])))
