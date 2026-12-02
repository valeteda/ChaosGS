"""Mackey-Glass delay equation dx/dt = 0.2 x(t-tau) / (1 + x(t-tau)^10) - 0.1 x (chaos_data_extra._mackey_glass, RK4,
h = 0.1), sampled every time unit, tau in {30, 100} (attractor dimension grows with tau). 2e5 samples after a transient:
train 1e5, validation 5e4, test 5e4; float32 readings.     python highdim/gen_mg.py <tau> <ic>"""
import os as _os, sys as _sys
_sys.path += [_os.path.normpath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", _d)) for _d in ('src',)]
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import numpy as np
import chaos_data_extra as E


def load(tau, ic):
    f = os.path.join(HERE, "data", f"mg{tau}_ic{ic}.npy")
    if not os.path.exists(f):
        x0 = 1.2 + 0.01 * ic
        s = E._mackey_glass(200_000, int((2000 + 500 * ic) / 0.1), 0.1, 10, float(tau), 0.2, 0.1, 10.0, x0)
        np.save(f, s.astype(np.float32))
    s = np.load(f).astype(np.float64)
    return s[:100_000], s[100_000:150_000], s[150_000:]


if __name__ == "__main__":
    tr, va, te = load(int(sys.argv[1]), int(sys.argv[2]))
    print(tr[:4], tr.std())
