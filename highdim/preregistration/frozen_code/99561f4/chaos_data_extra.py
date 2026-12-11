"""Additional benchmark systems (the standard set nonlinear-dynamics reviewers expect), with
the same conventions as chaos_data.py / chaos_data_flows.py: long transient discarded,
integration in extended or double precision, observations cast to float32.

Scalar (partially observed) series -- 90/5/5 split, delay-embedded by GS-CN:
  henon         Henon map (a=1.4, b=0.3), float128, x observed. Exact one-step oracle in delay
                coordinates: x_{n+1} = 1 - a x_n^2 + b x_{n-1}.
  ikeda         Ikeda map (u=0.9), float128, Re z observed.
  mackey_glass  Mackey-Glass delay equation (beta=0.2, gamma=0.1, n=10, tau=17), RK4 at h=0.1
                (float64; delayed half-step values linearly interpolated), sampled every 6
                time units -- lag-1 delay vectors (x(t), x(t-6), x(t-12), x(t-18)) are then the
                classic Lapedes-Farber / Jang (ANFIS) benchmark inputs for predicting x(t+6).
  chua          Chua's double-scroll circuit (alpha=15.6, beta=28, m0=-8/7, m1=-5/7), a
                piecewise-linear vector field, RK4 at h=0.005 (float64), sampled every 0.05, x
                observed.

Lattices (full state, one row per time step) -- for run_lattice_benchmark.py:
  cml           coupled map lattice of the series-6 Gaussian-tent-composite map (kinked,
                non-polynomial), x_i' = (1-eps) f(x_i) + eps/2 (f(x_{i-1}) + f(x_{i+1})),
                float128, periodic, exact oracle.
  ks            Kuramoto-Sivashinsky u_t = -u u_x - u_xx - u_xxxx on a periodic domain of length
                L (22 by default, 64 grid points), ETDRK4 (Kassam & Trefethen 2005) at dt=0.25
                (float64), sampled every step.
"""
import numpy as np
import numba

LD = np.longdouble


# ---------------- scalar series ----------------
def henon(n=10**6, transient=1000, a="1.4", b="0.3"):
    a, b = LD(a), LD(b)
    x, y = LD("0.1"), LD("0.1")
    out = np.empty(n, dtype=LD)
    for i in range(transient + n):
        if i >= transient:
            out[i - transient] = x
        x, y = 1 - a * x * x + y, b * x
    return out


def henon_oracle(a=1.4, b=0.3):
    """Exact one-step map in delay coordinates (X[:, 0] = x_n, X[:, 1] = x_{n-1})."""
    return lambda X: 1 - a * X[:, 0] ** 2 + b * X[:, 1]


def ikeda(n=10**6, transient=1000, u="0.9"):
    u = LD(u)
    x, y = LD("0.1"), LD("0.1")
    out = np.empty(n, dtype=LD)
    for i in range(transient + n):
        if i >= transient:
            out[i - transient] = x
        t = LD("0.4") - LD(6) / (1 + x * x + y * y)
        c, s = np.cos(t), np.sin(t)
        x, y = 1 + u * (x * c - y * s), u * (x * s + y * c)
    return out


@numba.njit(cache=True)
def _mackey_glass(n, transient, h, sample_every, tau, beta, gamma, p, x0):
    lag = int(round(tau / h))
    total = transient + n * sample_every
    buf = np.full(total + lag + 1, x0)  # buf[j] = x at time (j - lag) * h
    out = np.empty(n)
    k = 0
    for j in range(lag, lag + total):
        x = buf[j]
        d0, d1 = buf[j - lag], buf[j - lag + 1]
        dm = 0.5 * (d0 + d1)

        def f(xx, dd):
            return beta * dd / (1.0 + dd ** p) - gamma * xx

        k1 = f(x, d0)
        k2 = f(x + 0.5 * h * k1, dm)
        k3 = f(x + 0.5 * h * k2, dm)
        k4 = f(x + h * k3, d1)
        buf[j + 1] = x + h / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)
        step = j + 1 - lag
        if step > transient and (step - transient) % sample_every == 0 and k < n:
            out[k] = buf[j + 1]
            k += 1
    return out


def mackey_glass(n=10**6, transient_t=1000.0, h=0.1, dt_sample=6.0, tau=17.0):
    return _mackey_glass(n, int(transient_t / h), h, int(round(dt_sample / h)), tau, 0.2, 0.1, 10.0, 1.2)


@numba.njit(cache=True)
def _chua(n, transient, h, sample_every, alpha, beta, m0, m1):
    s = np.array([0.1, 0.0, 0.0])
    out = np.empty(n)

    def rhs(v):
        x, y, z = v[0], v[1], v[2]
        fx = m1 * x + 0.5 * (m0 - m1) * (abs(x + 1.0) - abs(x - 1.0))
        return np.array([alpha * (y - x - fx), x - y + z, -beta * y])

    k = 0
    for j in range(transient + n * sample_every):
        k1 = rhs(s)
        k2 = rhs(s + 0.5 * h * k1)
        k3 = rhs(s + 0.5 * h * k2)
        k4 = rhs(s + h * k3)
        s = s + h / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)
        if j >= transient and (j - transient) % sample_every == 0 and k < n:
            out[k] = s[0]
            k += 1
    return out


def chua(n=10**6, transient_t=200.0, h=0.005, dt_sample=0.05):
    return _chua(n, int(transient_t / h), h, int(round(dt_sample / h)), 15.6, 28.0, -8.0 / 7.0, -5.0 / 7.0)


SCALAR_SYSTEMS = {  # name: (generator, exact oracle in delay coordinates or None, min embedding)
    "henon": (henon, henon_oracle(), 2),
    "ikeda": (ikeda, None, 1),
    "mackey_glass": (mackey_glass, None, 1),
    "chua": (chua, None, 1),
}


def split(series):
    s32 = np.asarray(series).astype(np.float32)
    n = len(s32)
    a, b = int(0.9 * n), int(0.95 * n)
    return s32[:a], s32[a:b], s32[b:]


# ---------------- lattices ----------------
CML_MU, CML_G = LD("3.999"), LD("1.989")  # series 6 of chaos_data.py


def cml_map(x, eps):
    """One step of the coupled map lattice (works in any float precision)."""
    g = np.where(x < 0.5, CML_G * x if x.dtype == LD else 1.989 * x,
                 CML_G * (1 - x) if x.dtype == LD else 1.989 * (1 - x))
    mu = CML_MU if x.dtype == LD else 3.999
    f = mu * g * (1 - g)
    return (1 - eps) * f + 0.5 * eps * (np.roll(f, 1, -1) + np.roll(f, -1, -1))


def cml(d, n_train=50_000, n_test_traj=40, test_len=1000, eps="0.3", transient=5000, seed=0):
    eps = LD(eps)
    rng = np.random.default_rng(seed)
    x = rng.uniform(0.1, 0.9, d).astype(LD)
    for _ in range(transient):
        x = cml_map(x, eps)
    train = np.empty((n_train, d), dtype=LD)
    for i in range(n_train):
        train[i] = x
        x = cml_map(x, eps)
    tests = np.empty((n_test_traj, test_len, d), dtype=LD)
    for k in range(n_test_traj):
        for _ in range(max(500, n_train // n_test_traj)):
            x = cml_map(x, eps)
        for j in range(test_len):
            tests[k, j] = x
            x = cml_map(x, eps)
    return train.astype(np.float32), tests.astype(np.float32)


def lyapunov_lattice(step, x0, n_steps=20000, d0=1e-8, seed=0, transient=1000):
    """Benettin largest-Lyapunov-exponent estimate (per step) for a lattice one-step map."""
    rng = np.random.default_rng(seed)
    x = x0.copy()
    for _ in range(transient):
        x = step(x)
    v = rng.standard_normal(x.shape)
    y = x + d0 * v / np.linalg.norm(v)
    s = 0.0
    for _ in range(n_steps):
        x, y = step(x), step(y)
        dist = float(np.linalg.norm((y - x).astype(np.float64)))
        s += np.log(dist / d0)
        y = x + (d0 / dist) * (y - x)
    return s / n_steps


class KS:
    """Kuramoto-Sivashinsky ETDRK4 integrator (Kassam & Trefethen 2005), float64."""

    def __init__(self, L=22.0, N=64, dt=0.25, M=32):
        self.L, self.N, self.dt = L, N, dt
        k = 2 * np.pi / L * np.fft.fftfreq(N, 1.0 / N)
        k[N // 2] = 0.0  # zero the Nyquist mode's derivative
        self.g = -0.5j * k
        Lop = k ** 2 - k ** 4
        self.E, self.E2 = np.exp(dt * Lop), np.exp(dt * Lop / 2)
        r = np.exp(1j * np.pi * (np.arange(1, M + 1) - 0.5) / M)
        LR = dt * Lop[:, None] + r[None, :]
        self.Q = dt * np.real(np.mean((np.exp(LR / 2) - 1) / LR, axis=1))
        self.f1 = dt * np.real(np.mean((-4 - LR + np.exp(LR) * (4 - 3 * LR + LR ** 2)) / LR ** 3, axis=1))
        self.f2 = dt * np.real(np.mean((2 + LR + np.exp(LR) * (-2 + LR)) / LR ** 3, axis=1))
        self.f3 = dt * np.real(np.mean((-4 - 3 * LR - LR ** 2 + np.exp(LR) * (4 - LR)) / LR ** 3, axis=1))

    def step(self, u):
        """One dt step; u (..., N) real grid values (any leading batch shape)."""
        v = np.fft.fft(u, axis=-1)
        Nv = self.g * np.fft.fft(np.real(np.fft.ifft(v, axis=-1)) ** 2, axis=-1)
        a = self.E2 * v + self.Q * Nv
        Na = self.g * np.fft.fft(np.real(np.fft.ifft(a, axis=-1)) ** 2, axis=-1)
        b = self.E2 * v + self.Q * Na
        Nb = self.g * np.fft.fft(np.real(np.fft.ifft(b, axis=-1)) ** 2, axis=-1)
        c = self.E2 * a + self.Q * (2 * Nb - Nv)
        Nc = self.g * np.fft.fft(np.real(np.fft.ifft(c, axis=-1)) ** 2, axis=-1)
        v = self.E * v + Nv * self.f1 + 2 * (Na + Nb) * self.f2 + Nc * self.f3
        return np.real(np.fft.ifft(v, axis=-1))


def ks(L=22.0, N=64, n_train=100_000, n_test_traj=40, test_len=2000, transient_t=1000.0, seed=0):
    integ = KS(L, N)
    rng = np.random.default_rng(seed)
    x = 0.1 * rng.standard_normal(N)
    for _ in range(int(transient_t / integ.dt)):
        x = integ.step(x)
    train = np.empty((n_train, N))
    for i in range(n_train):
        train[i] = x
        x = integ.step(x)
    tests = np.empty((n_test_traj, test_len, N))
    for k in range(n_test_traj):
        for _ in range(max(1000, n_train // n_test_traj)):
            x = integ.step(x)
        for j in range(test_len):
            tests[k, j] = x
            x = integ.step(x)
    return train.astype(np.float32), tests.astype(np.float32), integ
