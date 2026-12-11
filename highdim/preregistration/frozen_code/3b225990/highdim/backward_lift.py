"""Backward elimination on lifted targets after forward selection on wrapped targets (standard map, development).
Drop a delay while the lifted local-linear circular validation error does not rise by more than 10%.
    python highdim/backward_lift.py std2 0 10000"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import plasma_ladder as P, gen_plasma


def backward(tr, va, lags):
    cur = list(lags)
    e = P.loclin_circ(*P.design(tr, va, cur, "unwrap"))
    print(f"  start {cur}: lifted loclin {e:.2e}", flush=True)
    while len(cur) > 1:
        trials = {l: P.loclin_circ(*P.design(tr, va, [x for x in cur if x != l], "unwrap")) for l in cur}
        l = min(trials, key=trials.get)
        print(f"  drop {l}? {trials[l]:.2e}", flush=True)
        if trials[l] > 1.1 * e:
            break
        cur, e = [x for x in cur if x != l], min(e, trials[l])
    return cur


if __name__ == "__main__":
    kind, ic, n = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    tr, va, te = gen_plasma.load(kind, ic)
    tr, va = tr[:n], va[:max(250, n // 4)]
    fwd = P.select_lags(tr, va, "raw")
    print(f"{kind} forward on wrapped: {fwd}", flush=True)
    print(f"{kind} BACKWARD on lifted: {backward(tr, va, fwd)}", flush=True)
