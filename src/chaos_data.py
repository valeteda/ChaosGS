"""Reproduce the Valle & Bruno (2025) benchmark: 6 chaotic series, float128 generation,
1000 transient, 1e6 points, 90/5/5 split, cast to float32."""
import os as _os, sys as _sys
_sys.path += [_os.path.normpath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", _d)) for _d in ('src', 'experiments')]
import numpy as np

LD = np.longdouble
SERIES = {  # id: (map, mu, Gamma, paper_lambda)
    1: ("log", "3.854", None, 0.019),
    2: ("log", "3.874", None, 0.456),
    3: ("log", "4.0", None, 0.693),
    4: ("fog", "3.999", "1.323", 0.856),
    5: ("fog", "3.999", "1.686", 1.051),
    6: ("fog", "3.999", "1.989", 1.253),
}

def make_map(kind, mu, G):
    mu = LD(mu); G = LD(G) if G else None
    if kind == "log":
        f = lambda x: mu * x * (1 - x)
        df = lambda x: mu * (1 - 2 * x)
    else:
        def f(x):
            g = G * x if x < 0.5 else G * (1 - x)
            return mu * g * (1 - g)
        def df(x):
            g, dg = (G * x, G) if x < 0.5 else (G * (1 - x), -G)
            return mu * (1 - 2 * g) * dg
    return f, df

def generate(sid, n=10**6, transient=1000, x0="0.1"):
    kind, mu, G, _ = SERIES[sid]
    f, df = make_map(kind, mu, G)
    x = LD(x0)
    for _ in range(transient):
        x = f(x)
    out = np.empty(n, dtype=LD)
    lyap = LD(0)
    for i in range(n):
        out[i] = x
        if i < 1000:
            lyap += np.log(abs(df(x)))
        x = f(x)
    return out, float(lyap / 1000)

def split(series):
    s32 = series.astype(np.float32)
    return s32[:900_000], s32[900_000:950_000], s32[950_000:]

if __name__ == "__main__":
    import sys, time, os
    from bench_common import data_path
    os.makedirs(os.path.dirname(data_path("x")), exist_ok=True)
    for sid in SERIES:
        t = time.time()
        s, lam = generate(sid)
        np.save(data_path(f"series{sid}.npy"), s)
        print(sid, "lambda(k=1000)=%.3f paper=%.3f" % (lam, SERIES[sid][3]), "%.0fs" % (time.time() - t), flush=True)
