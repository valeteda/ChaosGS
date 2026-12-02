"""Held-out kinked systems: continuous maps whose derivative jumps on a line, none of
them used while ChaosSplat or the benchmark were designed. Generated like the Valle and Bruno
series (chaos_data.py): iterated in extended precision (np.longdouble) from a fixed initial condition after
a transient, 10^6 points, stored as float32, split 90/5/5.

  skewtent  x' = x/a (x < a), (1 - x)/(1 - a) (x >= a), a = 0.7           scalar
  lozi      x' = 1 - A|x| + y, y' = B x, A = 1.7, B = 0.5                  x observed
  bcnf      border-collision normal form: x' = t x + y + mu, y' = -d x, with (t, d) = (tL, dL) for x <= 0 and
            (tR, dR) for x > 0; parameters in BCNF below                    x observed

Second set: scalar kinked maps whose pieces are curved, each with its parameters taken as the
first of a pre-listed set of candidates that passes the chaos check (params2):

  quadtent      x' = 1 - a|x| - b x^2 on [-1, 1]                               kink at the maximum
  curvedtent    x' = (T + b T^2) / (1 + b), T the skew tent with peak at s      kink at the maximum
  bentlogistic  x' = 4 B (1 - B), B piecewise linear through (0,0), (c,bc), (1,1)  kink inside a branch

    python heldout_data.py      # writes data/heldout_<name>.npy and prints each map's Lyapunov exponent
"""
import os as _os, sys as _sys
_sys.path += [_os.path.normpath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", _d)) for _d in ('src', 'experiments')]
import os
import numpy as np
from bench_common import data_path, save_atomic

LD = np.longdouble
SKEW_A = "0.7"
LOZI = dict(A="1.7", B="0.5")
# Border-collision normal form in the robust-chaos region of Banerjee, Yorke and Grebogi (1998): tL > 1 + dL,
# tR < -(1 + dR), 0 < d < 1. The first candidate in this list whose orbit is bounded with a positive Lyapunov
# exponent is used (fixed before any forecasting method is run).
BCNF_CANDIDATES = [dict(tL="1.4", dL="0.2", tR="-1.6", dR="0.3", mu="1"),
                   dict(tL="1.3", dL="0.1", tR="-1.4", dR="0.2", mu="1"),
                   dict(tL="1.5", dL="0.3", tR="-1.5", dR="0.3", mu="1")]
SYSTEMS1 = ("skewtent", "lozi", "bcnf")
# Second set: listed before any forecasting method was run on them; a power-of-tent family (T^p) was considered
# first and dropped because every orbit collapses onto the fixed point 0 (slope 0 there).
CANDIDATES2 = {"quadtent": [dict(a="1.0", b="0.9"), dict(a="1.2", b="0.7"), dict(a="0.8", b="1.1")],
               "curvedtent": [dict(s="0.6", b="0.5"), dict(s="0.6", b="0.3"), dict(s="0.4", b="0.5")],
               "bentlogistic": [dict(c="0.3", bc="0.4"), dict(c="0.7", bc="0.55"), dict(c="0.4", bc="0.3")]}
SYSTEMS2 = tuple(CANDIDATES2)
SYSTEMS = SYSTEMS1 + SYSTEMS2


def _skew(x, a=LD(SKEW_A)):
    return x / a if x < a else (LD(1) - x) / (LD(1) - a)


def _map2(name, p):
    """(f, f') of a map of the second set, in long double."""
    if name == "quadtent":
        a, b = LD(p["a"]), LD(p["b"])
        return (lambda x: LD(1) - a * abs(x) - b * x * x), (lambda x: -a * (1 if x > 0 else -1) - 2 * b * x)
    if name == "curvedtent":
        s, b = LD(p["s"]), LD(p["b"])
        T = lambda x: x / s if x < s else (LD(1) - x) / (LD(1) - s)
        dT = lambda x: LD(1) / s if x < s else -LD(1) / (LD(1) - s)
        return (lambda x: (T(x) + b * T(x) ** 2) / (1 + b)), (lambda x: (1 + 2 * b * T(x)) * dT(x) / (1 + b))
    c, bc = LD(p["c"]), LD(p["bc"])
    B = lambda x: x * bc / c if x < c else bc + (x - c) * (LD(1) - bc) / (LD(1) - c)
    dB = lambda x: bc / c if x < c else (LD(1) - bc) / (LD(1) - c)
    return (lambda x: 4 * B(x) * (1 - B(x))), (lambda x: 4 * (1 - 2 * B(x)) * dB(x))


def _iterate2(name, p, n, transient, x0=None):
    f, df = _map2(name, p)
    x, lyap = LD("0.123456789") if x0 is None else LD(x0), 0.0
    for _ in range(transient):
        x = f(x)
    out = np.empty(n, dtype=LD)
    for i in range(n):
        out[i] = x
        lyap += np.log(max(abs(float(df(x))), 1e-300))
        x = f(x)
    return out, lyap / n


def params2(name):
    """The first candidate of the second set whose orbit stays in the unit interval ([-1, 1] for quadtent), has a
    Lyapunov exponent above 0.05 and does not collapse (over 10^5 distinct float32 values in 2 x 10^5 steps)."""
    for p in CANDIDATES2[name]:
        s, lam = _iterate2(name, p, 200_000, 1000)
        lo = -1 if name == "quadtent" else 0
        if np.isfinite(lam) and lam > 0.05 and s.min() >= lo and s.max() <= 1 and len(np.unique(s.astype(np.float32))) > 100_000:
            return p, lam
    raise RuntimeError(f"no {name} candidate is chaotic")


def iterate(name, n=10**6, transient=1000, params=None, x0=None):
    """(x series as longdouble, Lyapunov exponent per step). x0: initial value (first coordinate for the 2-D maps);
    None is the setting of the paper's series."""
    if name in SYSTEMS2:
        return _iterate2(name, params or params2(name)[0], n, transient, x0)
    out = np.empty(n, dtype=LD)
    if name == "skewtent":
        a = LD(SKEW_A)
        x, lyap = LD("0.123456789") if x0 is None else LD(x0), 0.0
        for _ in range(transient):
            x = _skew(x, a)
        for i in range(n):
            out[i] = x
            lyap += np.log(float(1 / a if x < a else 1 / (1 - a)))
            x = _skew(x, a)
        return out, lyap / n
    if name == "lozi":
        A, B = LD(LOZI["A"]), LD(LOZI["B"])
        step = lambda x, y: (LD(1) - A * abs(x) + y, B * x)
        jac = lambda x, y: np.array([[-float(A) * np.sign(float(x)), 1.0], [float(B), 0.0]])
    else:
        p = params or BCNF_CANDIDATES[0]
        tL, dL, tR, dR, mu = (LD(p[k]) for k in ("tL", "dL", "tR", "dR", "mu"))
        step = lambda x, y: ((tL if x <= 0 else tR) * x + y + mu, -(dL if x <= 0 else dR) * x)
        jac = lambda x, y: np.array([[float(tL if x <= 0 else tR), 1.0], [-float(dL if x <= 0 else dR), 0.0]])
    x, y = LD("0.1") if x0 is None else LD(x0), LD("0.1")
    for _ in range(transient):
        x, y = step(x, y)
    Q, lyap = np.eye(2), 0.0
    for i in range(n):
        out[i] = x
        if i < 100_000:  # largest Lyapunov exponent by QR of the tangent map
            Q, R = np.linalg.qr(jac(x, y) @ Q)
            lyap += np.log(abs(R[0, 0]))
        x, y = step(x, y)
        if not np.isfinite(float(x)) or abs(float(x)) > 1e6:
            return out[:i], float("nan")
    return out, lyap / min(n, 100_000)


def bcnf_params():
    """The first candidate with a bounded orbit and a positive Lyapunov exponent."""
    for p in BCNF_CANDIDATES:
        s, lam = iterate("bcnf", n=200_000, params=p)
        if len(s) == 200_000 and np.isfinite(lam) and lam > 0.05:
            return p, lam
    raise RuntimeError("no BCNF candidate is chaotic")


def oracle(name):
    """The true map on the float32 observations, as a function of the delay vector (x_t, x_{t-1}, ...)."""
    if name == "skewtent":
        a = float(SKEW_A)
        return 1, lambda H: np.where(H[:, 0] < a, H[:, 0] / a, (1 - H[:, 0]) / (1 - a))
    if name in SYSTEMS2:
        p = {k: float(v) for k, v in params2(name)[0].items()}
        if name == "quadtent":
            return 1, lambda H: 1 - p["a"] * np.abs(H[:, 0]) - p["b"] * H[:, 0] ** 2
        if name == "curvedtent":
            def f(H):
                T = np.where(H[:, 0] < p["s"], H[:, 0] / p["s"], (1 - H[:, 0]) / (1 - p["s"]))
                return (T + p["b"] * T ** 2) / (1 + p["b"])
            return 1, f
        def f(H):
            x = H[:, 0]
            B = np.where(x < p["c"], x * p["bc"] / p["c"], p["bc"] + (x - p["c"]) * (1 - p["bc"]) / (1 - p["c"]))
            return 4 * B * (1 - B)
        return 1, f
    if name == "lozi":
        A, B = float(LOZI["A"]), float(LOZI["B"])
        return 2, lambda H: 1 - A * np.abs(H[:, 0]) + B * H[:, 1]
    p = {k: float(v) for k, v in bcnf_params()[0].items()}
    t = lambda x: np.where(x <= 0, p["tL"], p["tR"])
    d = lambda x: np.where(x <= 0, p["dL"], p["dR"])
    return 2, lambda H: t(H[:, 0]) * H[:, 0] - d(H[:, 1]) * H[:, 1] + p["mu"]


def load(name):
    path = data_path(f"heldout_{name}.npy")
    if not os.path.exists(path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        params = bcnf_params()[0] if name == "bcnf" else None
        save_atomic(path, iterate(name, params=params)[0])
    s32 = np.load(path).astype(np.float32)
    return s32[:900_000], s32[900_000:950_000], s32[950_000:]


if __name__ == "__main__":
    for name in SYSTEMS:
        params = bcnf_params()[0] if name == "bcnf" else None
        s, lam = iterate(name, params=params)
        print(f"{name}: Lyapunov exponent {lam:.3f} per step, range [{float(s.min()):.3f}, {float(s.max()):.3f}], "
              f"distinct float32 values {len(np.unique(s.astype(np.float32)))}" + (f", params {params}" if params else ""))
        np.save(data_path(f"heldout_{name}.npy"), s)
