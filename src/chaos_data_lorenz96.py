"""Float128 (np.longdouble) RK4 generator for Lorenz-96, parameterized by dimension d.
Full-state observation (all d components each step) -- the state is already Markovian,
so no delay embedding / choose_dim is needed (see gscn.fit_splat_field). Mirrors the
conventions of chaos_data_flows.py: float128 integration, float32-cast output, Benettin
Lyapunov exponent as a sanity check.

    dx_i/dt = (x_{i+1} - x_{i-2}) * x_{i-1} - x_i + F      (cyclic boundary, i=0..d-1)
"""
import os as _os, sys as _sys
_sys.path += [_os.path.normpath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", _d)) for _d in ('src', 'experiments')]
import numpy as np

LD = np.longdouble
F_FORCING = LD("8")
DT = LD("0.01")
# Test trajectories span at least this many Lyapunov times, so valid prediction time is
# never truncated by the end of the window (PolyProp reports VPT up to ~105 on low-d
# systems). A fixed 3000 steps gave d=5 only ~16 Lyapunov times.
TEST_LYAP_TIMES = 120.0


def test_len_for(lam, h=DT, min_len=3000, lyap_times=TEST_LYAP_TIMES):
    return max(min_len, int(np.ceil(lyap_times / (lam * float(h)))) + 1)


def rhs(x, F=F_FORCING):
    return (np.roll(x, -1) - np.roll(x, 2)) * np.roll(x, 1) - x + F


def rk4_step(x, h=DT, F=F_FORCING):
    k1 = rhs(x, F)
    k2 = rhs(x + LD("0.5") * h * k1, F)
    k3 = rhs(x + LD("0.5") * h * k2, F)
    k4 = rhs(x + h * k3, F)
    return x + (h / LD(6)) * (k1 + LD(2) * k2 + LD(2) * k3 + k4)


def lyapunov(d, F=F_FORCING, h=DT, n_steps=20000, seed=0):
    """Benettin two-trajectory estimate of the largest Lyapunov exponent, float128
    throughout (same method as chaos_data_flows._lyap_from_traj, generalised to d-dim)."""
    rng = np.random.default_rng(seed)
    state = (F + LD("0.01") * rng.standard_normal(d)).astype(LD)
    for _ in range(2000):  # settle onto the attractor first
        state = rk4_step(state, h, F)
    d0 = LD("1e-8")
    pert = state + d0 * rng.standard_normal(d).astype(LD) / np.sqrt(LD(d))
    s = LD(0)
    for _ in range(n_steps):
        state = rk4_step(state, h, F)
        pert = rk4_step(pert, h, F)
        diff = pert - state
        dist = np.sqrt((diff.astype(np.float64) ** 2).sum())
        if dist > 0:
            s += np.log(LD(dist) / d0)
            pert = state + (d0 / LD(dist)) * diff
    return float(s / (LD(n_steps) * h))


def generate(d, n_train=50_000, n_test_traj=40, test_len=None, transient_t=100.0,
             F=F_FORCING, h=DT, seed=0):
    """Returns (train32, test_trajs32, lam):
      train32       : float32 array (n_train, d), one continuous trajectory
      test_trajs32  : float32 array (n_test_traj, test_len, d), independent rollouts
                       sampled from well-separated points on the attractor
      lam           : Benettin largest-Lyapunov-exponent estimate (float128 throughout)
    test_len defaults to test_len_for(lam), i.e. TEST_LYAP_TIMES Lyapunov times.
    """
    lam = lyapunov(d, F, h, n_steps=min(20000, n_train), seed=seed)
    if test_len is None:
        test_len = test_len_for(lam, h)
    rng = np.random.default_rng(seed)
    state = (F + LD("0.01") * rng.standard_normal(d)).astype(LD)
    n_transient = int(round(transient_t / float(h)))
    for _ in range(n_transient):
        state = rk4_step(state, h, F)

    train = np.empty((n_train, d), dtype=LD)
    for i in range(n_train):
        train[i] = state
        state = rk4_step(state, h, F)

    # keep integrating past the training window to source well-separated test starts
    gap = max(500, n_train // n_test_traj)
    test_trajs = np.empty((n_test_traj, test_len, d), dtype=LD)
    for k in range(n_test_traj):
        for _ in range(gap):
            state = rk4_step(state, h, F)
        for j in range(test_len):
            test_trajs[k, j] = state
            state = rk4_step(state, h, F)

    return train.astype(np.float32), test_trajs.astype(np.float32), lam


if __name__ == "__main__":
    import sys, time
    from bench_common import DATA_DIR
    from run_lorenz96_benchmark import load_or_generate
    for d in [int(a) for a in sys.argv[1:]] or [5]:
        t0 = time.time()
        train, tests, lam = load_or_generate(d, DATA_DIR)
        print(f"d={d}  train={train.shape}  test={tests.shape}  lambda1={lam:.4f}  "
              f"{time.time()-t0:.0f}s", flush=True)
