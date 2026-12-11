"""The rounding floor of the float32 protocol: a forecast equal to the exact, unrounded next value still
misses each float32-stored target by that target's own rounding error. It bounds unrounded forecasts in
practice; a forecast rounded to float32 can go below it by landing exactly on the stored value.
Computed on each series' test segment from the extended-precision trajectory, for the six map series
and the Henon map (the exact map's error on rounded inputs is higher, because the map stretches the
rounding of its input as well).

    python rounding_floor.py        # -> results/results_rounding_floor.json
"""
import json, os
import numpy as np
from bench_common import data_path, results_path


def floor(series):
    """mean squared float32 rounding error of the test targets (last 5% of the series)"""
    te = series[int(0.95 * len(series)):]
    y = te[1:]
    return float(np.mean((y.astype(np.float32).astype(np.longdouble) - y) ** 2))


def main():
    out = {}
    for sid in range(1, 7):
        out[str(sid)] = floor(np.load(data_path(f"series{sid}.npy")))
    out["henon"] = floor(np.load(data_path("henon.npy")))
    for k, v in out.items():
        print(f"{k}: {v:.3e}")
    path = results_path("results_rounding_floor.json")
    json.dump(out, open(path, "w"), indent=1)
    print("wrote", path)


if __name__ == "__main__":
    main()
