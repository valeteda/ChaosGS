"""Full-state chaotic trajectories for the noisy / low-data benchmark (run_hard_benchmark.py).

float128 RK4 with fine substeps, sampled every `sub` steps and cast to float32. Returns one
long training trajectory (train + validation are cut from it by the benchmark) and a batch
of independent test trajectories started from well-separated attractor points.

    lorenz63 : sigma=10, rho=28, beta=8/3, sampled dt=0.025 (Gauthier et al. 2021, NG-RC)
    lorenz96 : d=10, F=8, sampled dt=0.05 (common reservoir-computing setting)
"""
import os
import numpy as np

LD = np.longdouble
HERE = os.path.dirname(os.path.abspath(__file__))
HERE = os.path.dirname(HERE)


def l63_rhs(x):
    s, r, b = LD(10), LD(28), LD(8) / LD(3)
    X, Y, Z = x[..., 0], x[..., 1], x[..., 2]
    return np.stack([s * (Y - X), X * (r - Z) - Y, X * Y - b * Z], axis=-1)


def l96_rhs(x, F=LD(8)):
    return (np.roll(x, -1, -1) - np.roll(x, 2, -1)) * np.roll(x, 1, -1) - x + F


SYSTEMS = {
    "lorenz63": dict(rhs=l63_rhs, d=3, h=LD("0.0025"), sub=10, lam=0.9056,
                     x0=lambda rng: np.array([1, 1, 1], dtype=LD) + LD("0.01") * rng.standard_normal(3)),
    "lorenz96": dict(rhs=l96_rhs, d=10, h=LD("0.01"), sub=5, lam=None,
                     x0=lambda rng: LD(8) + LD("0.01") * rng.standard_normal(10).astype(LD)),
}


def _rk4(f, x, h):
    k1 = f(x); k2 = f(x + h / 2 * k1); k3 = f(x + h / 2 * k2); k4 = f(x + h * k3)
    return x + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)


def _advance(f, x, h, n):
    for _ in range(n):
        x = _rk4(f, x, h)
    return x


def lyapunov(f, x, h, n=20000, seed=0):
    rng = np.random.default_rng(seed)
    d0 = LD("1e-9")
    p = x + d0 * rng.standard_normal(x.shape).astype(LD) / np.sqrt(LD(x.size))
    s = LD(0)
    for _ in range(n):
        x, p = _rk4(f, x, h), _rk4(f, p, h)
        dist = LD(np.sqrt(float(((p - x) ** 2).sum())))
        s += np.log(dist / d0)
        p = x + (d0 / dist) * (p - x)
    return float(s / (n * h))


def generate(name, n_train=20_000, n_test=40, test_lyap=40.0, seed=0):
    cfg = SYSTEMS[name]
    f, h, sub = cfg["rhs"], cfg["h"], cfg["sub"]
    rng = np.random.default_rng(seed)
    x = _advance(f, cfg["x0"](rng), h, int(100 / float(h)))  # transient
    lam = cfg["lam"] or lyapunov(f, x.copy(), h)
    dt = float(h) * sub
    train = np.empty((n_train, cfg["d"]), dtype=LD)
    for i in range(n_train):
        train[i] = x
        x = _advance(f, x, h, sub)
    # well-separated test starts: 20 Lyapunov times apart along the continued trajectory
    starts = np.empty((n_test, cfg["d"]), dtype=LD)
    gap = int(np.ceil(20 / (lam * float(h))))
    for k in range(n_test):
        x = _advance(f, x, h, gap)
        starts[k] = x
    T = int(np.ceil(test_lyap / (lam * dt))) + 1
    test = np.empty((n_test, T, cfg["d"]), dtype=LD)
    y = starts.copy()  # integrate all test trajectories as one batch
    for t in range(T):
        test[:, t] = y
        y = _advance(f, y, h, sub)
    return train.astype(np.float32), test.astype(np.float32), lam, dt


def exact_step(name):
    """The true sampled map in float64 (same RK4 substeps): the reference ceiling."""
    cfg = SYSTEMS[name]
    h, sub = float(cfg["h"]), cfg["sub"]
    f = lambda x: cfg["rhs"](x.astype(np.float64)) if name == "lorenz96" else cfg["rhs"](x)
    return lambda x: _advance(f, np.asarray(x, np.float64), h, sub)


def load(name, data_dir=os.path.join(HERE, "data")):
    path = os.path.join(data_dir, f"hard_{name}.npz")
    if not os.path.exists(path):
        train, test, lam, dt = generate(name)
        os.makedirs(data_dir, exist_ok=True)
        np.savez(path, train=train, test=test, lam=lam, dt=dt)
    z = np.load(path)
    return z["train"], z["test"], float(z["lam"]), float(z["dt"])


if __name__ == "__main__":
    import sys, time
    for name in sys.argv[1:] or list(SYSTEMS):
        t0 = time.time()
        tr, te, lam, dt = load(name)
        print(f"{name}: train {tr.shape} test {te.shape} lambda={lam:.4f} dt={dt} "
              f"({time.time() - t0:.0f}s)", flush=True)
