"""Generalized Henon and Lozi maps of dimension d (highdim playground).

  Henon (Baier & Klein 1990):  x_1' = a - x_{d-1}^2 - b x_d,      x_i' = x_{i-1} (i >= 2)
  Lozi  (kinked analogue):     x_1' = 1 - a |x_{d-1}| + b x_d,    x_i' = x_{i-1}

Observed through x_1 the scalar series obeys x_{t+1} = F(x_{t-d+2}, x_{t-d+1}): it depends on only 2 of its last d
values. Integrated in extended precision, cast to float32; 10^6 values after a transient, split as the budget study
(9 x 10^5 training, 5 x 10^4 validation, 5 x 10^4 test). The initial condition varies with ic; a run that leaves
[-10, 10] is restarted from the next starting point.

    python highdim/gen_maps.py <henon|lozi> <d> <ic>
"""
import os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
LD = np.longdouble
PARAMS = {"henon": (LD("1.76"), LD("0.1")), "lozi": (LD("1.4"), LD("0.3"))}  # lozi: bounded and chaotic for d = 2..20
N, TRANSIENT = 1_000_000, 10_000


def generate(kind, d, ic):
    a, b = PARAMS[kind]
    for attempt in range(50):
        rng = np.random.default_rng(1000 * ic + attempt)
        x = [LD(v) for v in rng.uniform(-0.1, 0.1, d)]
        out = np.empty(N, dtype=np.float32)
        ok = True
        for t in range(TRANSIENT + N):
            if kind == "henon":
                x1 = a - x[d - 2] * x[d - 2] - b * x[d - 1] if d >= 2 else None
            else:
                x1 = LD(1) - a * abs(x[d - 2]) + b * x[d - 1]
            x = [x1] + x[:-1]
            if not (-10 < x1 < 10):
                ok = False
                break
            if t >= TRANSIENT:
                out[t - TRANSIENT] = np.float32(x1)
        if ok:
            return out
    raise RuntimeError(f"no bounded orbit for {kind} d={d}")


def load(kind, d, ic):
    os.makedirs(DATA, exist_ok=True)
    f = os.path.join(DATA, f"{kind}{d}_ic{ic}.npy")
    if not os.path.exists(f):
        np.save(f, generate(kind, d, ic))
    s = np.load(f).astype(np.float64)
    return s[:900_000], s[900_000:950_000], s[950_000:]


if __name__ == "__main__":
    tr, va, te = load(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]))
    print(sys.argv[1:], tr[:5], float(tr.min()), float(tr.max()), float(tr.std()))
