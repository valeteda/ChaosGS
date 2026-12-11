"""Plasma-physics maps (HD-CGS playground).

  standard map (Chirikov; kicked particles in a wave):  p' = p + K sin(theta),  theta' = theta + p'   (both mod 2 pi)
  Observed through the wrapped angle theta in [0, 2 pi):  theta_{t+1} = 2 theta_t - theta_{t-1} + K sin(theta_t)  (mod 2 pi),
  i.e. a 2-lag map whose wrap adds value jumps. Area preserving: no attractor; orbits start near the hyperbolic fixed
  point (0, 0), in the chaotic sea. Float64 integration, float32 readings, 10^6 values after a transient,
  split 9e5 / 5e4 / 5e4 as gen_maps.

    python highdim/gen_plasma.py std<K> <ic>     e.g. std6 0
"""
import os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
N, TRANSIENT, TWO_PI = 1_000_000, 10_000, 2 * np.pi


def generate(kind, ic):
    K = float(kind[3:])
    rng = np.random.default_rng(5000 + ic)
    th, p = rng.uniform(0.05, 0.15, 2)
    out = np.empty(N, dtype=np.float32)
    for t in range(TRANSIENT + N):
        p = (p + K * np.sin(th)) % TWO_PI
        th = (th + p) % TWO_PI
        if t >= TRANSIENT:
            out[t - TRANSIENT] = th
    return out


def load(kind, ic):
    os.makedirs(DATA, exist_ok=True)
    f = os.path.join(DATA, f"{kind}_ic{ic}.npy")
    if not os.path.exists(f):
        np.save(f, generate(kind, ic))
    s = np.load(f).astype(np.float64)
    return s[:900_000], s[900_000:950_000], s[950_000:]


if __name__ == "__main__":
    tr, va, te = load(sys.argv[1], int(sys.argv[2]))
    print(sys.argv[1:], tr[:5], np.histogram(tr, 8, (0, TWO_PI))[0])
