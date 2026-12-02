"""C kernels for CGS, opt-in and result-identical (experiments/fast/README.md).

    import cgs_fast; cgs_fast.install()      # after gscn is importable; CGS_THREADS=<n> for OpenMP threads

install() replaces gscn.SplatField._fit_local with the C version (fit_local.c). It reproduces numpy's computation
bit for bit: same OpenBLAS/LAPACK routines, memory layouts and summation orders (tests/). Calls with several
outputs (Y with more than one column) stay in Python.
"""
import os as _os, sys as _sys
_sys.path += [_os.path.normpath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "../..", _d)) for _d in ('src', 'experiments')]
import ctypes, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))          # the repository root (gscn.py)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
import gscn

_lib = ctypes.CDLL(os.path.join(HERE, "libfitlocal.so"))
_P = np.ctypeslib.ndpointer
_lib.fit_local.restype = ctypes.c_int
_lib.fit_local.argtypes = [ctypes.c_int64] * 5 + [
    _P(np.int64, flags="C"), _P(np.float64, flags="C"), _P(np.float64, flags="C"), _P(np.float64, flags="C"),
    _P(np.uint8, flags="C"), ctypes.c_double, ctypes.c_double, ctypes.c_int, _P(np.float64, flags="C")]
THREADS = int(os.environ.get("CGS_THREADS", "1"))
_python = gscn.SplatField._fit_local          # the original, for the cases kept in Python


def fit_local(self, idx, F, a, Y):
    K, (N, k, p) = len(self.mu), F.shape
    if np.isinf(self.local_ridge):
        return np.zeros((K * p, Y.shape[1]))
    if Y.shape[1] != 1:
        return _python(self, idx, F, a, Y)
    act = np.ones((K, p), bool)
    if getattr(self, "inactive", None) is not None and getattr(self, "degree", 2) == 2:
        iu, ju = np.triu_indices(self.m)
        act[:, 1 + self.m:] = ~(self.inactive[:, iu] | self.inactive[:, ju])
    coef = np.zeros((K, p, 1))
    err = _lib.fit_local(K, N, k, p, 1, np.ascontiguousarray(idx, np.int64), np.ascontiguousarray(F, np.float64),
                         np.ascontiguousarray(a, np.float64), np.ascontiguousarray(Y, np.float64),
                         np.ascontiguousarray(act, np.uint8), float(self.local_ridge), float(self.local_rcond),
                         THREADS, coef)
    if err:
        raise np.linalg.LinAlgError(f"dsyevd failed (info {err})")
    return coef.reshape(K * p, -1)


def install():
    gscn.SplatField._fit_local = fit_local


def uninstall():
    gscn.SplatField._fit_local = _python
