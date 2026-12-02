"""Continuous-flow extension of the Valle & Bruno (2025) benchmark methodology to
Lorenz-63 and Rossler, as suggested in the GS-CN paper's "future directions"
(partial observability of a 3D flow, m >= 3 required by Takens' theorem).

Same conventions as chaos_data.py: state trajectory integrated at float128 (np.longdouble)
precision, long transient discarded, only a SINGLE scalar coordinate is retained (partial
observation -- the model never sees y,z), cast to float32, 90/5/5 split.

RK4 is used instead of scipy.integrate because scipy's C steppers silently downcast to
float64; a hand-rolled longdouble RK4 keeps the whole trajectory at extended precision so
that the float32-cast series is limited by observation precision, not by integrator error.
"""
import os as _os, sys as _sys
_sys.path += [_os.path.normpath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", _d)) for _d in ('src', 'experiments')]
import numpy as np

LD = np.longdouble

SYSTEMS = {  # id: (name, params, dt, obs_index, steps_per_sample, transient_time, paper_lambda1)
    "lorenz":  dict(sigma="10", rho="28", beta_num="8", beta_den="3",
                     dt="0.005", steps_per_sample=2, obs=0,
                     transient_t=100.0, x0=("1", "1", "1"), lyap_ref=0.906),
    "rossler": dict(a="0.2", b="0.2", c="5.7",
                     dt="0.02", steps_per_sample=2, obs=0,
                     transient_t=500.0, x0=("1", "1", "1"), lyap_ref=0.0714),
}


def lorenz_rhs(state, p):
    x, y, z = state
    sigma, rho, beta = p["sigma"], p["rho"], p["beta"]
    return np.array([sigma * (y - x), x * (rho - z) - y, x * y - beta * z], dtype=LD)


def rossler_rhs(state, p):
    x, y, z = state
    a, b, c = p["a"], p["b"], p["c"]
    return np.array([-y - z, x + a * y, b + z * (x - c)], dtype=LD)


def rk4_step(f, state, h, p):
    k1 = f(state, p)
    k2 = f(state + LD("0.5") * h * k1, p)
    k3 = f(state + LD("0.5") * h * k2, p)
    k4 = f(state + h * k3, p)
    return state + (h / LD(6)) * (k1 + LD(2) * k2 + LD(2) * k3 + k4)


def _params(sid, cfg):
    if sid == "lorenz":
        return dict(sigma=LD(cfg["sigma"]), rho=LD(cfg["rho"]),
                    beta=LD(cfg["beta_num"]) / LD(cfg["beta_den"])), lorenz_rhs
    return dict(a=LD(cfg["a"]), b=LD(cfg["b"]), c=LD(cfg["c"])), rossler_rhs


def _lyap_from_traj(rhs, p, state0, h, n_steps, seed=0):
    """Benettin two-trajectory estimate of the largest Lyapunov exponent, float128
    throughout, run once over the sampled window (matches chaos_data.py's convention of
    reporting lambda alongside the generated series as a sanity check against the paper)."""
    rng = np.random.default_rng(seed)
    d0 = LD(1e-8)
    state = state0.copy()
    pert = state0 + d0 * rng.standard_normal(3).astype(LD) / np.sqrt(LD(3))
    s = LD(0)
    for _ in range(n_steps):
        state = rk4_step(rhs, state, h, p)
        pert = rk4_step(rhs, pert, h, p)
        diff = pert - state
        dist = np.sqrt((diff.astype(np.float64) ** 2).sum())
        if dist > 0:
            s += np.log(LD(dist) / d0)
            pert = state + (d0 / LD(dist)) * diff
    return float(s / (LD(n_steps) * h))


def generate(sid, n=10**6, seed=0, obs=None, x0=None):
    """Integrate `sid` in float128, discard the configured transient, subsample to a
    fixed observation interval, and return the SCALAR longdouble series (partial
    observation of one coordinate only) plus the estimated largest Lyapunov exponent.
    obs: index of the observed coordinate (default: the system's configured one, x).
    x0: initial state (default: the system's configured one)."""
    cfg = SYSTEMS[sid]
    obs = cfg["obs"] if obs is None else obs
    p, rhs = _params(sid, cfg)
    h = LD(cfg["dt"])
    spp = cfg["steps_per_sample"]
    state = np.array([LD(v) for v in (cfg["x0"] if x0 is None else x0)], dtype=LD)

    n_transient = int(round(cfg["transient_t"] / float(h)))
    for _ in range(n_transient):
        state = rk4_step(rhs, state, h, p)

    lam = _lyap_from_traj(rhs, p, state, h, min(20000, spp * n), seed)

    out = np.empty(n, dtype=LD)
    for i in range(n):
        out[i] = state[obs]
        for _ in range(spp):
            state = rk4_step(rhs, state, h, p)
    return out, lam


def split(series):
    s32 = series.astype(np.float32)
    n = len(s32)
    a, b = int(0.9 * n), int(0.95 * n)
    return s32[:a], s32[a:b], s32[b:]


if __name__ == "__main__":
    import sys, time, os
    from bench_common import data_path
    os.makedirs(os.path.dirname(data_path("x")), exist_ok=True)
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 10**6
    for sid, cfg in SYSTEMS.items():
        t = time.time()
        s, lam = generate(sid, n=n)
        np.save(data_path(f"{sid}.npy"), s)
        print(sid, "lambda1(Benettin)=%.4f  paper/ref=%.4f" % (lam, cfg["lyap_ref"]),
              "n=%d" % n, "%.0fs" % (time.time() - t), flush=True)
