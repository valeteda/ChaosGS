"""A ring of N diffusively coupled Chua circuits: high-dimensional chaos with a kinked (piecewise-linear) vector field.

    x_i' = alpha (y_i - x_i - h(x_i)) + D (x_{i+1} - 2 x_i + x_{i-1})
    y_i' = x_i - y_i + z_i
    z_i' = -beta y_i,          h(x) = m1 x + (m0 - m1) (|x + 1| - |x - 1|) / 2

with the double-scroll parameters alpha = 15.6, beta = 28, m0 = -8/7, m1 = -5/7, N = 16 circuits (48 variables) and
coupling D = 0.1 (at 0.5 and 1.0 the orbits escape; at 0.1 the largest Lyapunov exponent is about
0.63 per time unit and the circuits are not synchronised, checked in float64 from development starting point 0). The vector field is continuous with kinks on the planes x_i = -1 and x_i = 1: no polynomial
library represents it unless the breakpoints are given. Extended-precision RK4 at h = 0.005, sampled every 0.05 time
units, float32 storage; transient 200 time units; 5 x 10^4 training states and 40 test trajectories of 3000 states
from independent starting points (the layout of ks_hd.load); trajectories that leave |state| < 10 are replaced. Development uses seed 0 only.

    python highdim/chua.py <seed>
"""
import os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
LD = np.longdouble
ALPHA, BETA, M0, M1 = LD("15.6"), LD("28"), LD(-8) / LD(7), LD(-5) / LD(7)
N, DC, H, EVERY, TRANS = 16, LD("0.1"), LD("0.005"), 10, 200.0
NTR, NTEST, TTEST = 50_000, 40, 3000


def field(S, lib=np):
    """S (..., N, 3) -> dS/dt; works in long double and in float64."""
    x, y, z = S[..., 0], S[..., 1], S[..., 2]
    h = M1 * x + (M0 - M1) * (np.abs(x + 1) - np.abs(x - 1)) / 2
    lap = np.roll(x, -1, -1) - 2 * x + np.roll(x, 1, -1)
    return np.stack([ALPHA * (y - x - h) + DC * lap, x - y + z, -BETA * y], -1)


def rk4(S, h=H):
    k1 = field(S); k2 = field(S + h / 2 * k1); k3 = field(S + h / 2 * k2); k4 = field(S + h * k3)
    return S + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)


def exact_step(S):
    """One sample (EVERY RK4 steps) from float32/float64 states (..., 3N) flattened as [x_1, y_1, z_1, x_2, ...]."""
    S = np.asarray(S, LD).reshape(np.shape(S)[:-1] + (N, 3))
    for _ in range(EVERY):
        S = rk4(S)
    return S.reshape(S.shape[:-2] + (3 * N,)).astype(np.float64)


def _run(rngs, n_samples):
    """Trajectories from one starting point per generator in rngs, integrated together: (len(rngs), n_samples, 3N)."""
    S = np.stack([np.stack([r.uniform(-1, 1, N), r.uniform(-0.2, 0.2, N), r.uniform(-1, 1, N)], -1) for r in rngs]).astype(LD)
    for _ in range(int(TRANS / float(H))):
        S = rk4(S)
    out = np.empty((len(rngs), n_samples, 3 * N), np.float32)
    for t in range(n_samples):
        out[:, t] = S.reshape(len(rngs), -1).astype(np.float32)
        for _ in range(EVERY):
            S = rk4(S)
    return out


def _bounded(gen, n, n_samples, bound=10.0):
    """n trajectories that stay inside |state| < bound (some starting points reach the chain's unbounded region and
    escape to infinity, as in the uncoupled circuit); an escaping one is replaced by the next starting point."""
    out, k = [], 0
    while len(out) < n:
        need = n - len(out)
        trial = _run([gen(k + j) for j in range(need)], n_samples)
        k += need
        out += [t for t in trial if np.isfinite(t).all() and np.abs(t).max() < bound]
    return np.stack(out[:n])


def load(seed):
    os.makedirs(DATA, exist_ok=True)
    p = os.path.join(DATA, f"chua{N}_s{seed}.npz")
    if not os.path.exists(p):
        tr = _bounded(lambda k: np.random.default_rng(7000 + seed + 100_000 * k), 1, NTR)[0]
        te = _bounded(lambda k: np.random.default_rng(10_000 * (seed + 1) + k), NTEST, TTEST)
        np.savez(p, train=tr, test=te)
    z = np.load(p)
    return z["train"].astype(np.float64), z["test"]


if __name__ == "__main__":
    tr, te = load(int(sys.argv[1]))
    print(tr.shape, te.shape, float(tr.std()), float(np.abs(tr).max()))
