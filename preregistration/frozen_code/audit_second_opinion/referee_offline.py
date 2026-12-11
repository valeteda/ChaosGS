"""Offline test (audit; development data): referee-value selection at kinks.

Near a kink detected from the training data (v4_candidates.network_kinks), a pooled local hinge model fitted on the
hundreds of training windows around the kink predicts the target only coarsely, but well enough to tell the branches
apart (right models are off by ~1e-7, wrong-branch models by 1e-5 to 1e-3). Rule: within that neighbourhood, output the
member (of the six per-seed models: v3 x3, channels x3) closest to the referee's prediction; elsewhere a base rule.

    python3 audit_second_opinion/referee_offline.py [--n=10000]
"""
import json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); REPO = os.path.dirname(HERE)
sys.path[:0] = [HERE, REPO, os.path.join(REPO, "probes"), os.path.join(REPO, "prototypes")]
import budget_data, v4_candidates as V
from combine_offline import load, reference
N = int(next((a.split("=", 1)[1] for a in sys.argv if a.startswith("--n=")), 10_000))
R = os.path.join(HERE, "v3_recheck", "results")
UNITS = [(s, ic) for s in ("series4", "series5", "series6", "quadtent", "curvedtent", "bentlogistic", "lozi", "bcnf") for ic in (0, 1)]
WIN = {"lozi": 2, "bcnf": 2}  # window for the kink locator (2-D maps need two delays)


def kinks_with_fits(tr, m):
    """network_kinks plus, per kink, the pooled local hinge model (coefficients, neighbourhood radius)."""
    from scipy.spatial import cKDTree
    tr = np.asarray(tr, float)
    t = np.arange(m - 1, len(tr) - 1)
    X = np.stack([tr[t - j] for j in range(m)], 1); y = tr[t + 1]
    tree = cKDTree(X)
    out = []
    for q in V.network_kinks(tr, m):
        _, li = tree.query(q["c0"], int(os.environ.get("REF_NLOCAL", "1000")))
        Xl, yl = X[li], y[li]
        s = (Xl - q["c0"]) @ q["n"]
        D = np.column_stack([np.ones(len(Xl)), Xl - q["c0"], s ** 2, np.abs(s - q["k"])])
        beta = np.linalg.lstsq(D, yl, rcond=None)[0]
        sig_r = float(np.sqrt(np.mean((D @ beta - yl) ** 2)))  # the referee's own training residual (training only)
        q = dict(q, beta=beta, sig_r=sig_r, radius=float(np.max(np.linalg.norm(Xl - q["c0"], axis=1))))
        out.append(q)
    return out


def referee(kinks, Q):
    r = np.full(len(Q), np.nan); sr = np.full(len(Q), np.nan)
    best = np.full(len(Q), np.inf)
    for q in kinks:
        d = np.linalg.norm(Q - q["c0"], axis=1)
        inside = (d <= q["radius"]) & (d < best)
        if inside.any():
            s = (Q[inside] - q["c0"]) @ q["n"]
            D = np.column_stack([np.ones(inside.sum()), Q[inside] - q["c0"], s ** 2, np.abs(s - q["k"])])
            r[inside] = D @ q["beta"]
            sr[inside] = q["sig_r"]
            best[inside] = d[inside]
    return r, sr


def main():
    keys = ["seed 0 alone", "seed 1 alone", "seed 2 alone"]
    rows = []
    for s, ic in UNITS:
        u = f"{s}_{N}_ic{ic}"
        ra, pa = load(f"v3_{u}_seedsA"); rb, pb = load(f"v3_{u}_seedsB")
        v2, base = reference(u)
        if pa is None or pb is None or base is None or "seed 0 alone" not in pa.files or "seed 0 alone" not in pb.files:
            continue
        tr, va, te = (a.astype(float) for a in budget_data.load(s, ic)); tr = tr[:N]
        n = min(min(len(pa[k]) for k in keys + ["ChaosSplat v3"]), min(len(pb[k]) for k in keys + ["ChaosSplat v3"]))
        t = np.arange(len(te) - 1 - n, len(te) - 1); y = te[t + 1]
        A = np.vstack([pa[k][-n:] for k in keys]); B = np.vstack([pb[k][-n:] for k in keys]); six = np.vstack([A, B])
        a_med, b_med = pa["ChaosSplat v3"][-n:], pb["ChaosSplat v3"][-n:]
        m = WIN.get(s, 1)
        K = kinks_with_fits(tr, m)
        Q = np.stack([te[t - j] for j in range(m)], 1)
        r, sr = referee(K, Q)
        near0 = np.isfinite(r)
        dist = np.abs(six - np.where(near0, r, 0)[None])
        pick = six[np.argmin(dist, 0), np.arange(n)]
        # decisive only: one member within 3 sigma_r of the referee and another beyond 30 sigma_r (a branch split it
        # can resolve); otherwise the base rule stands
        near = near0 & (dist.min(0) <= 3 * np.where(near0, sr, 0)) & (dist.max(0) > 30 * np.where(near0, sr, 0))
        med6 = np.median(six, 0)
        medoid = six[np.argmin(np.abs(six - med6), 0), np.arange(n)]
        res = {"v3": a_med, "final": b_med, "medoid": medoid,
               "referee, else final": np.where(near, pick, b_med), "referee, else medoid": np.where(near, pick, medoid)}
        mse = {k: float(np.mean((p - y) ** 2)) for k, p in res.items()}
        rows.append((u, base, mse, int(near.sum()), len(K), float(np.nanmean(np.abs(r - y)[near0])) if near0.any() else float("nan")))
    names = list(rows[0][2])
    print(f"{'unit':22s} {'base':>9s} " + " ".join(f"{k[:20]:>20s}" for k in names) + "  decisive pts  kinks  referee |err|")
    for u, base, mse, nn, nk, re_ in rows:
        print(f"{u:22s} {base:9.2e} " + " ".join(f"{mse[k]:19.2e}{'*' if mse[k] >= base else ' '}" for k in names) + f"  {nn:13d}  {nk:5d}  {re_:.1e}")
    for k in names:
        w = sum(1 for _, b, m_, *_ in rows if m_[k] < b)
        r3 = [m_[k] / m_["v3"] for _, _, m_, *_ in rows]
        print(f"  {k:24s} wins {w}/{len(rows)}  median MSE/v3 {np.median(r3):.3g}  worst MSE/v3 {max(r3):.3g}")


if __name__ == "__main__":
    main()
