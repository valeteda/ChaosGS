"""Series of the budget study: every system from five independent initial conditions.

Initial condition 0 is the paper's series itself (the loaders of run_benchmark, heldout_data and run_benchmark_flows).
Initial condition i >= 1 runs the same generator, in the same extended precision and with the same transient, from
the paper's initial value plus i x 10^-3 in the first coordinate; after the transient the orbits of a chaotic system
from such starts are unrelated. An orbit that leaves the paper's range by more than a tenth of its span, or has
fewer than 10^5 distinct float32 values in its first 2 x 10^5 points (a collapse onto a periodic orbit), is
replaced by the start i + 5j (j = 1, 2, ...) x 10^-3. Every series has 10^6 points split 90/5/5, cast to float32
from extended precision as in the paper.

    python budget_data.py lozi 3        # generate and cache -> data/budget/lozi_ic3.npy
"""
import os as _os, sys as _sys
_sys.path += [_os.path.normpath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", _d)) for _d in ('src', 'experiments')]
import os, sys
import numpy as np
from bench_common import data_path, save_atomic

SERIES = {"series3": 3, "series4": 4, "series5": 5, "series6": 6}  # Valle and Bruno's maps (chaos_data)
HELDOUT = ("quadtent", "curvedtent", "bentlogistic", "lozi", "bcnf")  # the held-out kinked maps (heldout_data)
FLOWS = ("rossler",)  # x-observed Rossler (chaos_data_flows)
SYSTEMS = tuple(SERIES) + HELDOUT + FLOWS
N_ICS = 5
STEP = "0.001"


def _paper(system):
    if system in SERIES:
        from run_benchmark import load_series
        return load_series(SERIES[system])
    if system in HELDOUT:
        import heldout_data
        return heldout_data.load(system)
    from run_benchmark_flows import load_flow
    return load_flow(system)


def _generate(system, x0):
    LD = np.longdouble
    if system in SERIES:
        from chaos_data import generate
        return generate(SERIES[system], x0=x0)[0]
    if system in HELDOUT:
        import heldout_data
        params = heldout_data.bcnf_params()[0] if system == "bcnf" else None
        return heldout_data.iterate(system, params=params, x0=x0)[0]
    from chaos_data_flows import generate, SYSTEMS as F
    return generate(system, x0=(x0,) + tuple(F[system]["x0"][1:]))[0]


def canonical_x0(system):
    """The paper's initial value of the first coordinate."""
    if system in SERIES:
        return "0.1"
    if system in HELDOUT:
        return "0.1" if system in ("lozi", "bcnf") else "0.123456789"
    from chaos_data_flows import SYSTEMS as F
    return F[system]["x0"][0]


def _valid(s, ref):
    s = np.asarray(s)
    lo, hi = float(ref.min()), float(ref.max())
    pad = 0.1 * (hi - lo)
    f = s.astype(np.float64)
    return (len(s) == 10 ** 6 and np.isfinite(f).all() and f.min() >= lo - pad and f.max() <= hi + pad
            and len(np.unique(s[:200_000].astype(np.float32))) > 100_000)


def load(system, ic):
    """(train 9 x 10^5, validation 5 x 10^4, test 5 x 10^4) float32 values of `system` from initial condition ic."""
    if ic == 0:
        return _paper(system)
    path = data_path(os.path.join("budget", f"{system}_ic{ic}.npy"))
    if not os.path.exists(path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        ref = np.concatenate(_paper(system))
        LD = np.longdouble
        for j in range(100):
            k = ic + 5 * j
            x0 = LD(canonical_x0(system)) + LD(k) * LD(STEP)
            s = _generate(system, x0)
            if _valid(s, ref):
                break
        else:
            raise RuntimeError(f"no valid start for {system} ic {ic}")
        s32 = s.astype(np.float32)  # straight from extended precision, as the paper's split()
        save_atomic(path, s32)
        with open(path + ".x0.txt", "w") as f:
            f.write(f"{system} ic {ic}: x0 = {canonical_x0(system)} + {k} x {STEP}\n")
    s32 = np.load(path)
    return s32[:900_000], s32[900_000:950_000], s32[950_000:]


if __name__ == "__main__":
    tr, va, te = load(sys.argv[1], int(sys.argv[2]))
    print(sys.argv[1], sys.argv[2], tr[:3], len(tr), len(va), len(te))
