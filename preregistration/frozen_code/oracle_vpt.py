"""Valid prediction time of the exact Lorenz-96 RK4 map under the benchmark protocol:
the ceiling any learned model can reach with float32 data and float32 rollouts.

    python oracle_vpt.py --d 5 10 20 40
"""
import argparse
import numpy as np
from chaos_data_lorenz96 import DT, F_FORCING
from run_lorenz96_benchmark import load_or_generate
from bench_common import DATA_DIR
from vpt_eval import vpt


def rk4(x, h=float(DT), F=float(F_FORCING)):
    f = lambda z: (np.roll(z, -1, -1) - np.roll(z, 2, -1)) * np.roll(z, 1, -1) - z + F
    k1 = f(x); k2 = f(x + 0.5 * h * k1); k3 = f(x + 0.5 * h * k2); k4 = f(x + h * k3)
    return x + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--d", type=int, nargs="+", default=[5, 10, 20, 40])
    args = ap.parse_args()
    import json, os
    from bench_common import results_path
    out = results_path("results_lorenz96_oracle.json")
    res = json.load(open(out)) if os.path.exists(out) else {}
    for d in args.d:
        _, tests, lam = load_or_generate(d, DATA_DIR)
        v32 = vpt(lambda s: rk4(s.astype(np.float64)).astype(np.float32), tests, lam, float(DT))
        print(f"d={d}: exact map, float32 rollout VPT={v32['mean']:.2f}+-{v32['std']:.2f} "
              f"(max {max(v32['per_traj']):.2f}, window {tests.shape[1] * float(DT) * lam:.1f})",
              flush=True)
        res[str(d)] = dict(vpt=v32, lam=lam, window_lyap=tests.shape[1] * float(DT) * lam)
        json.dump(res, open(out, "w"), indent=1)
