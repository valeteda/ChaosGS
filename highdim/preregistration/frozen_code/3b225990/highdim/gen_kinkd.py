"""Curved, obliquely kinked delay maps with D = 3, 4, 5 active delays (EXTENSION_V5.md).

    x_{t+1} = 1 - a |s_t| - c s_t^2 + b * sum_{j >= 1} x_{t - tau_j} - e x_{t - tau_1}^2,   s_t = x_t + kappa x_{t - tau_1}

with (a, c, kappa, b, e) = (1.2, 0.3, 0.2, 0.05, 0.05) and the active delays
    D = 3: tau = (0, 5, 11);  D = 4: (0, 5, 11, 17);  D = 5: (0, 4, 9, 15, 22)
inside the window of the last 25 values. The kink is the hyperplane s_t = 0, oblique in the delay coordinates; both
pieces are curved (quadratic), so a local linear model is exact on neither. The parameters were chosen so that the
orbits stay bounded and chaotic for D = 3, 4, 5 (largest Lyapunov exponent about 0.40 per step), checked on
development starting points 0-1 without running any forecaster. Iterated in extended precision, cast to float32;
10^6 values after a transient of 10^4, split as gen_maps (9 x 10^5 / 5 x 10^4 / 5 x 10^4).

    python highdim/gen_kinkd.py <D> <ic>
"""
import os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
LDT = np.longdouble
A, C, KAPPA, B, E = (LDT(v) for v in ("1.2", "0.3", "0.2", "0.05", "0.05"))
TAUS = {3: (0, 5, 11), 4: (0, 5, 11, 17), 5: (0, 4, 9, 15, 22)}
N, TRANSIENT, WIN = 1_000_000, 10_000, 25


def f(h, D, lib=np):
    """One step from the history h (h[l] = x_{t-l}); works on scalars and on arrays of histories (last axis l)."""
    t = TAUS[D]
    s = h[..., t[0]] + float(KAPPA) * h[..., t[1]] if lib is np else h[t[0]] + KAPPA * h[t[1]]
    if lib is np:
        return (1 - float(A) * np.abs(s) - float(C) * s * s + float(B) * sum(h[..., tj] for tj in t[1:])
                - float(E) * h[..., t[1]] ** 2)
    return 1 - A * abs(s) - C * s * s + B * sum(h[tj] for tj in t[1:]) - E * h[t[1]] * h[t[1]]


def generate(D, ic):
    for attempt in range(50):
        rng = np.random.default_rng(5000 + 1000 * ic + attempt)
        h = [LDT(v) for v in rng.uniform(-0.1, 0.1, WIN)]
        out = np.empty(N, dtype=np.float32)
        ok = True
        for t in range(TRANSIENT + N):
            x1 = f(h, D, lib=None)
            h = [x1] + h[:-1]
            if not (-10 < x1 < 10):
                ok = False
                break
            if t >= TRANSIENT:
                out[t - TRANSIENT] = np.float32(x1)
        if ok:
            return out
    raise RuntimeError(f"no bounded orbit for D={D}")


def load(D, ic):
    os.makedirs(DATA, exist_ok=True)
    p = os.path.join(DATA, f"kinkd{D}_ic{ic}.npy")
    if not os.path.exists(p):
        np.save(p, generate(D, ic))
    s = np.load(p).astype(np.float64)
    return s[:900_000], s[900_000:950_000], s[950_000:]


if __name__ == "__main__":
    tr, va, te = load(int(sys.argv[1]), int(sys.argv[2]))
    print(sys.argv[1:], float(tr.min()), float(tr.max()), float(tr.std()))
