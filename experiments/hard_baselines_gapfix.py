"""Gap-safe validation for the paper's NG-RC and ESN selection (hard_baselines.NGRC.select, ESN.select), without changing
the shared file.

hard_baselines builds its validation inputs as if the validation segment continued the training series: NG-RC's first
windows are np.r_[tr[-k:], va], and the ESN runs its reservoir straight from the training series into the validation
segment. That holds when the training series is the whole training segment (the full-size benchmarks), but not when it is
its first n values (learning curves, held-out tests below full size, the fresh units): the validation segment then
follows the full training series, a few windows (NG-RC) or the first several tens of reservoir steps (ESN) straddle a
gap, and their errors dominate the validation MSE of a model near the rounding floor, so the selection is corrupted
(series 3, n = 10^4, IC B: NG-RC 3.3e-8 as selected, 8.8e-16 with the windows inside the segment).

Here the same methods, searches and grids, with validation inside the validation segment:
  NGRC_gapsafe.select   validation windows windows(va, k) (as run_heldout.embed builds every other method's)
  ESN_gapsafe.select    validation rows start `washout` (100) steps into the validation segment, so the reservoir state
                        carries nothing from before the gap; the training rows are unchanged
Both are the shared code with exactly that one line replaced (checked below), so every other detail is identical.
"""
import os as _os, sys as _sys
_sys.path += [_os.path.normpath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", _d)) for _d in ('src', 'experiments')]
import inspect, os, sys, textwrap
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
import hard_baselines as HB

_NG_OLD = "Hv, Yv = windows(np.r_[tr[-k:], va], k)  # validation continues the training series"
_NG_NEW = "Hv, Yv = windows(va, k)  # gap-safe: validation windows inside the validation segment"
_ESN_OLD = "v0 = max(c0, n_tr - 1)"
_ESN_NEW = "v0 = max(c0, n_tr - 1 + washout)  # gap-safe: validation rows after a washout inside the validation segment"


def _patched(method, old, new):
    src = textwrap.dedent(inspect.getsource(method))
    assert src.count(old) == 1, f"expected exactly one occurrence of: {old}"
    src = src.replace(old, new).replace("@classmethod\n", "", 1)
    ns = dict(vars(HB))
    exec(compile(src, f"<gap-safe {method.__qualname__}>", "exec"), ns)
    return classmethod(ns[method.__name__])


class NGRC_gapsafe(HB.NGRC):
    select = _patched(HB.NGRC.select.__func__, _NG_OLD, _NG_NEW)


class ESN_gapsafe(HB.ESN):
    select = _patched(HB.ESN.select.__func__, _ESN_OLD, _ESN_NEW)
