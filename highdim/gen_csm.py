"""Coupled standard maps (Kaneko & Konishi 1989): a ring of d standard maps with nearest-neighbour coupling,
    p_i' = p_i + K sin(theta_i) + beta [sin(theta_{i+1} - theta_i) + sin(theta_{i-1} - theta_i)],
    theta_i' = theta_i + p_i'       (mod 2 pi).
Observed: every angle theta_i (float32). theta_i(t+1) = 2 theta_i - theta_i(t-1) + K sin theta_i + beta[...] (mod 2 pi):
a wrapped sum of one-site terms and of pair terms (theta_i, theta_{i +- 1}). Float64 integration from p, theta near 0
(chaotic sea), 5e4 training steps after a transient, then 40 test trajectories of 1000 steps (as the CML).
    python highdim/gen_csm.py <d> <seed>"""
import os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
K, BETA, TWO_PI = 1.5, 0.5, 2 * np.pi


def step(th, p):
    p = (p + K * np.sin(th) + BETA * (np.sin(np.roll(th, -1, -1) - th) + np.sin(np.roll(th, 1, -1) - th))) % TWO_PI
    return (th + p) % TWO_PI, p


def generate(d, seed, n_train=50_000, n_test=40, test_len=1000, transient=5000):
    rng = np.random.default_rng(7000 + seed)
    th, p = rng.uniform(0, 0.2, d), rng.uniform(0, 0.2, d)
    for _ in range(transient):
        th, p = step(th, p)
    train = np.empty((n_train, d), np.float32)
    for i in range(n_train):
        train[i] = th
        th, p = step(th, p)
    tests = np.empty((n_test, test_len, d), np.float32)
    for k in range(n_test):
        for _ in range(500):
            th, p = step(th, p)
        for j in range(test_len):
            tests[k, j] = th
            th, p = step(th, p)
    return train, tests


def load(d, seed):
    os.makedirs(os.path.join(HERE, "data"), exist_ok=True)
    f = os.path.join(HERE, "data", f"csm{d}_s{seed}.npz")
    if not os.path.exists(f):
        tr, te = generate(d, seed)
        np.savez(f, train=tr, test=te)
    z = np.load(f)
    return z["train"].astype(np.float64), z["test"]


def exact_next(th, th_prev):
    return (2 * th - th_prev + K * np.sin(th) + BETA * (np.sin(np.roll(th, -1, -1) - th) + np.sin(np.roll(th, 1, -1) - th))) % TWO_PI


if __name__ == "__main__":
    tr, te = load(int(sys.argv[1]), int(sys.argv[2]))
    print(tr.shape, te.shape, np.histogram(tr.ravel(), 8, (0, TWO_PI))[0])
