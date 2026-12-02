import os as _os, sys as _sys
_sys.path += [_os.path.normpath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "../../..", _d)) for _d in ('src', 'experiments')]
import os, sys, glob, pickle, time
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"): os.environ[v] = "1"
HERE = os.path.dirname(os.path.abspath(__file__)); R = os.path.dirname(os.path.dirname(os.path.dirname(HERE))); sys.path[:0] = [os.path.dirname(HERE), R]
import numpy as np, gscn, cgs_fast
os.makedirs(os.path.join(HERE, 'out'), exist_ok=True)
orig = gscn.SplatField._fit_local
class S: pass
same = diff = 0; tp = tc = 0; worst = 0
for f in sorted(glob.glob(sys.argv[1] + "/*.pkl")):
    D = pickle.load(open(f, "rb")); s = S(); s.mu = np.zeros(D["st"]["K"]); s.local_ridge = D["st"]["local_ridge"]
    s.local_rcond = D["st"]["local_rcond"]; s.m = D["st"]["m"]; s.degree = D["st"]["degree"]; s.inactive = D["st"]["inactive"]
    t = time.time(); r0 = orig(s, D["idx"], D["F"], D["a"], D["Y"]); tp += time.time() - t
    t = time.time(); r1 = cgs_fast.fit_local(s, D["idx"], D["F"], D["a"], D["Y"]); tc += time.time() - t
    assert np.array_equal(r0, D["out"])
    if np.array_equal(r0, r1): same += 1
    else:
        diff += 1; worst = max(worst, float(np.max(np.abs(r0 - r1)) / max(np.max(np.abs(r0)), 1e-300)))
print(f"identical {same}  differ {diff}  worst rel {worst:.2e}   python {tp:.2f}s  C {tc:.3f}s  speed-up {tp / tc:.1f}x")
import json
json.dump(dict(calls=same + diff, identical=same, python_s=tp, c_s=tc, threads=cgs_fast.THREADS),
          open(os.path.join(HERE, "out", "kernel_cases.json"), "w"), indent=1)
