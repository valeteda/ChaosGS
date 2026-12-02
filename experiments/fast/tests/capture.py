"""Record real inputs/outputs of gscn.SplatField._fit_local from a fit (IC 0, n = 2000) for tests/test_cases.py.

    python experiments/fast/tests/capture.py experiments/fast/tests/cases series5
"""
import os as _os, sys as _sys
_sys.path += [_os.path.normpath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "../../..", _d)) for _d in ('src', 'experiments')]
import os, sys, pickle
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ[v] = "1"
HERE = os.path.dirname(os.path.abspath(__file__)); R = os.path.dirname(os.path.dirname(os.path.dirname(HERE))); sys.path[:0] = [R, R + "/probes", R + "/prototypes"]
import numpy as np, gscn, budget_data
OUT = sys.argv[1]; system = sys.argv[2]
orig = gscn.SplatField._fit_local
cnt = [0]
def rec(self, idx, F, a, Y):
    r = orig(self, idx, F, a, Y)
    c = cnt[0]; cnt[0] += 1
    if c < 30 or c % 25 == 0:
        st = dict(K=len(self.mu), local_ridge=self.local_ridge, local_rcond=self.local_rcond, m=getattr(self, "m", None),
                  degree=getattr(self, "degree", 2), inactive=getattr(self, "inactive", None))
        pickle.dump(dict(st=st, idx=idx, F=F, a=a, Y=Y, out=r), open(f"{OUT}/{system}_{c:05d}.pkl", "wb"))
    return r
gscn.SplatField._fit_local = rec
tr, va, te = budget_data.load(system, 0)
tr, va = tr[:2000].astype(float), va[:500].astype(float)
gscn.train(tr, va, log=lambda s: None)
print(system, "calls", cnt[0])
