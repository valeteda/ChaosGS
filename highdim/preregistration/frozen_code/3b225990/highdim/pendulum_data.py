"""Experimental chaotic data for HD-CGS v2: the free-swing runs of the multi-arm pendulum of Kaheman, Fasel, Bramburger,
Strom, Kutz & Brunton (2022), "The Experimental Multi-Arm Pendulum on a Cart: A Benchmark System for Chaos, Learning,
and Control" (Zenodo record 6633719, MultiArm-Pendulum.zip, CC-BY-4.0; arXiv:2205.06231). Encoder measurements of each
arm's angle and angular velocity, cart fixed.

The series used (fixed in EXTENSION_V2.md before any model saw runs 2-4): the angular velocity of the outer arm,
every 10th sample of the double pendulum (dt 1 ms -> 10 ms) and every 100th of the triple pendulum (dt 0.1 ms -> 10 ms),
no filtering. Written to highdim/data/pendulum_<double|triple>.npz as run1, run2, ... (float64, rad/s), with the source
file names and checksums.

    python highdim/pendulum_data.py [path/to/MultiArm-Pendulum.zip]     # downloads the archive if no path is given
"""
import hashlib, io, os, sys, urllib.request, zipfile
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
URL = "https://zenodo.org/records/6633719/files/MultiArm-Pendulum.zip?download=1"
SYSTEMS = {"double": ("Datas/DoublePendulum/DoubleDataFreeSwing_{}_Dt_0_001.mat", (1, 2, 3, 4), 10, "dTheta2"),
           "triple": ("Datas/TriplePendulum/TripleDataFreeSwing_{}_Dt_0_0001.mat", (1, 2, 3), 100, "dTheta3")}


def main(path=None):
    import scipy.io
    raw = open(path, "rb").read() if path else urllib.request.urlopen(URL, timeout=600).read()
    zsha = hashlib.sha256(raw).hexdigest()
    z = zipfile.ZipFile(io.BytesIO(raw))
    for name, (pattern, runs, every, var) in SYSTEMS.items():
        out, meta = {}, {}
        for r in runs:
            f = pattern.format(r)
            b = z.read(f)
            m = scipy.io.loadmat(io.BytesIO(b))
            out[f"run{r}"] = np.asarray(m[var][:, 0], np.float64)[::every]
            meta[f"run{r}_source"] = f
            meta[f"run{r}_sha256"] = hashlib.sha256(b).hexdigest()
        p = os.path.join(HERE, "data", f"pendulum_{name}.npz")
        os.makedirs(os.path.dirname(p), exist_ok=True)
        np.savez(p, **out, variable=var, every=every, dt_s=0.01, archive_sha256=zsha, **meta)
        print(f"{p}: {', '.join(f'{k} {len(v)}' for k, v in out.items())} samples (every {every} of {var})")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else None)
