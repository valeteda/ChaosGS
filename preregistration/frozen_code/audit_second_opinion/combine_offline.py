"""Offline evaluation of combination rules (audit; development data only).

Inputs, per kinked development unit (n = 10^4, ICs 0-1): the saved test predictions of v3 without channels (tag seedsA) and
with channels (tag seedsB), each seed alone and the three-seed median. A rule combines the six per-seed predictions
point by point; it is scored on the test segment against the best baseline (v2 reference runs) and against v2 / v3 /
the channel model, with the keep-the-wins rule. No refitting: rules can be compared in seconds.

    python3 audit_second_opinion/combine_offline.py
"""
import json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
R = os.path.join(HERE, "v3_recheck", "results")
REPO = os.path.dirname(HERE)
sys.path[:0] = [REPO, os.path.join(REPO, "probes"), os.path.join(REPO, "prototypes")]
N = int(next((a.split("=", 1)[1] for a in sys.argv if a.startswith("--n=")), 10_000))
UNITS = [(s, ic) for s in ("series4", "series5", "series6", "quadtent", "curvedtent", "bentlogistic", "lozi", "bcnf") for ic in (0, 1)]


def load(stem):
    f = os.path.join(R, stem + ".json")
    if not (os.path.exists(f) and os.path.exists(os.path.join(R, stem + "_pred.npz"))):
        return None, None
    return json.load(open(f)), np.load(os.path.join(R, stem + "_pred.npz"))


def reference(u):
    f = os.path.join(R, f"v3_{u}_seedsA.json")  # n = 10^5 runs carry their own baselines (--baselines)
    if os.path.exists(f):
        r = json.load(open(f))
        if "S-map" in r:
            return float("nan"), min(r["S-map"]["mse"], r["local polynomial"]["mse"])
    for x in (f"v2_{u}", f"v2_{u}_stray", f"v2_{u}_ttref"):
        f = os.path.join(R, x + ".json")
        if os.path.exists(f):
            r = json.load(open(f))
            if "S-map" in r:
                return r["ChaosSplat v2"]["mse"], min(r["S-map"]["mse"], r["local polynomial"]["mse"])
    return None, None


def rules(A, B, a_med, b_med):
    """A, B: (3, N) per-seed predictions without / with channels; a_med, b_med: the models' own three-seed medians."""
    six = np.vstack([A, B])
    out = {
        "v3 (no channels)": a_med,
        "final (channels)": b_med,
        "median of 6": np.median(six, 0),
        "median of 3 seed means (A_s+B_s)/2": np.median((A + B) / 2, 0),
        "median(v3, final, mean)": np.median(np.vstack([a_med, b_med, (a_med + b_med) / 2]), 0),
        "median of B seeds + v3": np.median(np.vstack([B, a_med]), 0),
        "median of A seeds + final": np.median(np.vstack([A, b_med]), 0),
    }
    # agreement rules: trust the channel model unless it departs from v3 by more than the v3 seeds' own spread
    spreadA = A.max(0) - A.min(0)
    dev = np.abs(b_med - a_med)
    for k in (3.0, 10.0):
        out[f"final unless |final-v3| > {k:g} x v3 seed spread"] = np.where(dev > k * np.maximum(spreadA, 1e-300), a_med, b_med)
    # rules that always return an actual model's value (never blend two branches at a kink)
    cols = np.arange(six.shape[1])
    med6 = np.median(six, 0)
    out["medoid of 6"] = six[np.argmin(np.abs(six - med6), 0), cols]
    srt = np.sort(six, 0)
    out["lower median of 6"] = srt[2]
    out["upper median of 6"] = srt[3]
    out["median of 7 (6 + final)"] = np.median(np.vstack([six, b_med]), 0)
    out["median of 7 (6 + v3)"] = np.median(np.vstack([six, a_med]), 0)
    # medoid in the sense of least total distance to the other five members (a consensus member)
    tot = np.abs(six[:, None, :] - six[None, :, :]).sum(1)
    out["consensus member (min total distance)"] = six[np.argmin(tot, 0), cols]
    # consensus member restricted to the channel seeds, unless the v3 seeds agree more closely
    out["medoid of 6, ties to channels"] = np.where(np.abs(np.median(B, 0) - med6) <= np.abs(np.median(A, 0) - med6), np.median(B, 0), np.median(A, 0))
    # consensus cluster vote: split the six values at the largest gap; follow the larger group; a 3-3 split goes to
    # the group holding more channel seeds; output the member closest to the chosen group's median
    order = np.argsort(six, 0)
    srt6 = np.take_along_axis(six, order, 0)
    gap = np.diff(srt6, axis=0)                       # (5, N)
    cut = np.argmax(gap, 0) + 1                       # left group = sorted[:cut]
    isB = (order >= 3)                                # members 3..5 are channel seeds
    pos = np.arange(6)[:, None]
    left = pos < cut[None, :]
    nleft = cut
    bleft = (isB & left).sum(0)
    choose_left = np.where(nleft != 3, nleft > 3, bleft >= 2)
    grp = np.where(choose_left[None, :], left, ~left)
    gmed = np.array([np.median(srt6[grp[:, i], i]) for i in range(six.shape[1])])
    dist = np.where(grp, np.abs(srt6 - gmed[None, :]), np.inf)
    out["consensus cluster vote (ties to channels)"] = srt6[np.argmin(dist, 0), np.arange(six.shape[1])]
    # weighted median: each v3 seed one vote, each channel seed two votes (9 votes: always an actual model's value)
    out["weighted median (v3 seeds x1, channel seeds x2)"] = np.median(np.vstack([A, B, B]), 0)
    out["weighted median (v3 seeds x2, channel seeds x1)"] = np.median(np.vstack([A, A, B]), 0)
    out["weighted median (v3 seeds x1, channel seeds x2, + v3 median)"] = np.median(np.vstack([A, B, B, a_med[None]]), 0)
    # coherence-gated: the channel model where its three seeds agree at least as closely as v3's, else the medoid of 6
    spreadB = B.max(0) - B.min(0)
    for k in (1.0, 3.0):
        coh = spreadB <= k * spreadA
        out[f"final where channel seeds coherent (k={k:g}), else medoid"] = np.where(coh, b_med, out["medoid of 6"])
        out[f"final where channel seeds coherent (k={k:g}), else v3"] = np.where(coh, b_med, a_med)
    return out


def main():
    import budget_data
    table = {}
    for s, ic in UNITS:
        u = f"{s}_{N}_ic{ic}"
        ra, pa = load(f"v3_{u}_seedsA"); rb, pb = load(f"v3_{u}_seedsB")
        v2, base = reference(u)
        if pa is None or pb is None or base is None or "seed 0 alone" not in pa.files or "seed 0 alone" not in pb.files:
            continue
        te = budget_data.load(s, ic)[2].astype(float)
        keys = ["seed 0 alone", "seed 1 alone", "seed 2 alone"]
        n = min(min(len(pa[k]) for k in keys + ["ChaosSplat v3"]), min(len(pb[k]) for k in keys + ["ChaosSplat v3"]))
        A = np.vstack([pa[k][-n:] for k in keys]); B = np.vstack([pb[k][-n:] for k in keys])
        t = np.arange(len(te) - 1 - n, len(te) - 1); y = te[t + 1]
        for name, p in rules(A, B, pa["ChaosSplat v3"][-n:], pb["ChaosSplat v3"][-n:]).items():
            table.setdefault(name, {})[u] = (float(np.mean((p - y) ** 2)), base, v2)
    units = sorted({u for d in table.values() for u in d})
    json.dump(table, open(os.path.join(HERE, f"combine_offline_{N}.json"), "w"), indent=1)
    print(f"{len(units)} units with both batches\n")
    print(f"{'rule':50s} {'wins':>6s} {'lost vs v2 wins':>16s} {'median MSE/v3':>14s} {'median MSE/final':>17s} {'worst MSE/v3':>13s}")
    for name, d in table.items():
        wins = sum(1 for u in units if d[u][0] < d[u][1])
        lost = [u for u in units if d[u][2] < d[u][1] and d[u][0] >= d[u][1]]
        r3 = [d[u][0] / table["v3 (no channels)"][u][0] for u in units]
        rf = [d[u][0] / table["final (channels)"][u][0] for u in units]
        print(f"{name:50s} {wins:3d}/{len(units):<2d} {len(lost):>8d} {np.median(r3):14.3g} {np.median(rf):17.3g} {max(r3):13.3g}")
    print("\nper unit (MSE): " + ", ".join(table))
    for u in units:
        print(f"  {u:22s} base {table['v3 (no channels)'][u][1]:.2e} | " + " | ".join(f"{table[n][u][0]:.2e}" for n in table))


if __name__ == "__main__":
    main()
