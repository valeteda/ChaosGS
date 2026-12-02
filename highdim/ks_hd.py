"""Lattice flows: Kuramoto-Sivashinsky (L = 100, N = 256 grid points, dt = 0.25, ETDRK4) or Lorenz-96 (d = 40, F = 8,
RK4 at dt = 0.01, one step per sample); float32 storage. HD-CGS vs local NG-RC
(validated polynomial on the stencil) and local polynomial / S-map on the selected inputs. All models fit the increment
u_i(t+1) - u_i(t) from a stencil of the grid at time t, shared by all sites.
  HD-CGS: forward selection of stencil offsets (local-linear validation, 10% rule, up to 8 of offsets -8..8), ANOVA splat
  model on them (1-D main effects, pairs added by the residual screen, backfitting, joint solve).
Scores: one-step test MSE over 40 test trajectories, VPT (eps = 0.5) in Lyapunov times.
    python highdim/ks_hd.py <seed> [ks|l96]"""
import os as _os, sys as _sys
_sys.path += [_os.path.normpath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", _d)) for _d in ('src',)]
import json, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path[:0] = [REPO, HERE]
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import numpy as np
import chaos_data_extra as E
import anova as A
from gscn import fit_trend
from hd_select import fit_validated_adaptive
from baselines_local import classical_candidates
from vpt_eval import vpt

L_, N_, RMAX = 100.0, 256, 8
RADII_NGRC = {"l96": (2, 3, 4, 5, 6, 8),  # Lorenz-96 gains from wide stencils (r=8: 4.3e-11 vs r<=5: 4.7e-10)
              "ks": (2, 3, 4, 5)}          # KS: radius 6+ polynomials exceed this machine's memory; validation plateaus by r=3
MAX_TRAIN, MAX_VAL = 200_000, 50_000
OUT = os.path.join(HERE, "results", "ks.jsonl")  # l96 rows carry system="l96"
OFFS = list(range(-RMAX, RMAX + 1))


SYSTEM = "ks"


def load(seed):
    if SYSTEM == "l96":
        import chaos_data_lorenz96 as L96
        f = os.path.join(HERE, "data", f"l96_40_s{seed}.npz")
        if not os.path.exists(f):
            tr, te, _ = L96.generate(40, n_train=50_000, n_test_traj=40, test_len=3000, seed=seed)
            np.savez(f, train=tr.astype(np.float32), test=te.astype(np.float32))
    else:
        f = os.path.join(HERE, "data", f"ks{int(L_)}_{N_}_s{seed}.npz")
        if not os.path.exists(f):
            tr, te, _ = E.ks(L_, N_, n_train=50_000, n_test_traj=40, test_len=2000, seed=seed)
            np.savez(f, train=tr.astype(np.float32), test=te.astype(np.float32))
    z = np.load(f)
    return z["train"].astype(np.float64), z["test"]


def exact_step():
    if SYSTEM == "l96":  # batched RK4 (chaos_data_lorenz96.rhs rolls the flattened array, so it is for single states)
        def rhs(x):
            return (np.roll(x, -1, -1) - np.roll(x, 2, -1)) * np.roll(x, 1, -1) - x + 8.0

        def step(x, h=0.01):
            x = np.asarray(x, np.float64)
            k1 = rhs(x); k2 = rhs(x + 0.5 * h * k1); k3 = rhs(x + 0.5 * h * k2); k4 = rhs(x + h * k3)
            return x + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        return step
    return E.KS(L_, N_).step


def stencil(S):
    return np.stack([np.roll(S, -o, -1) for o in OFFS], -1)  # (..., N, 17); column j -> u_{i + OFFS[j]}


def rows(S, n, seed):
    X = stencil(S[:-1]).reshape(-1, len(OFFS))
    y = (S[1:] - S[:-1]).reshape(-1)
    if n is not None and len(X) > n:
        sel = np.sort(np.random.default_rng(seed).choice(len(X), n, replace=False))
        X, y = X[sel], y[sel]
    return X, y


def select(X, y, Xv, yv, log, max_inputs=8):
    Xs, ys, Xvs, yvs = X[:30_000], y[:30_000], Xv[:3000], yv[:3000]
    chosen, best = [], np.inf
    while len(chosen) < max_inputs:
        tr = {j: A.loclin(Xs[:, chosen + [j]], ys, Xvs[:, chosen + [j]], yvs) for j in range(len(OFFS)) if j not in chosen}
        j = min(tr, key=tr.get)
        if tr[j] > 0.9 * best:
            break
        chosen, best = chosen + [j], tr[j]
        log(f"  + offset {OFFS[j]}: loclin val {tr[j]:.2e}")
    return sorted(chosen)


def main(seed):
    log = lambda s: print(s, flush=True)
    tr, tests = load(seed)
    ntr = int(0.9 * len(tr))
    X, y = rows(tr[:ntr], MAX_TRAIN, 0)
    Xv, yv = rows(tr[ntr:], MAX_VAL, 1)
    stp = exact_step()
    lam = E.lyapunov_lattice(stp, tr[-1], n_steps=4000)
    R = dict(system=SYSTEM, seed=seed, rows=len(X), lambda_per_step=lam)
    te = tests.astype(np.float64)
    Xt = stencil(te[:, :-1]).reshape(-1, len(OFFS)); Yt = te[:, 1:].reshape(-1); Ct = te[:, :-1].reshape(-1)

    def evaluate(name, inc, cols, extra):
        p = Ct + np.asarray(inc(Xt[:, cols])).reshape(-1)
        def step(s):
            Z = stencil(s.astype(np.float64))
            return s + np.asarray(inc(Z.reshape(-1, len(OFFS))[:, cols])).reshape(s.shape)
        R[name] = dict(test_mse=float(np.mean((p - Yt) ** 2)), vpt=vpt(step, tests, lam, 1.0), **extra)
        log(f"{SYSTEM.upper()} seed={seed} {name:12s} one-step {R[name]['test_mse']:.2e}  VPT {R[name]['vpt']['mean']:.2f} +- {R[name]['vpt']['std']:.2f}  {extra.get('seconds', 0):.0f} s")

    R["exact"] = dict(test_mse=float(np.mean((stp(te[:, :-1]).reshape(-1) - Yt) ** 2)),
                      vpt=vpt(lambda s: stp(s.astype(np.float64)), tests, lam, 1.0))
    log(f"{SYSTEM.upper()} seed={seed} lambda {lam:.4f}/step: exact {R['exact']['test_mse']:.2e} VPT {R['exact']['vpt']['mean']:.2f}")

    # local NG-RC: validated polynomial of the stencil (radius chosen on validation)
    best = None
    for r in RADII_NGRC[SYSTEM]:
        cols = [OFFS.index(o) for o in range(-r, r + 1)]
        t0 = time.time()
        v, dg, pr = fit_trend(X[:, cols], y, Xv[:, cols], yv, log=lambda s: None)
        if best is None or v < best[0]:
            best = (v, r, dg, pr, cols, time.time() - t0)
    v, r, dg, pr, cols, ft = best
    evaluate("ngrc_local", pr.predict, cols, dict(radius=r, degree=dg, val=v, seconds=ft))

    t0 = time.time()
    inp = select(X, y, Xv, yv, log)
    R["inputs"] = [OFFS[j] for j in inp]
    m, v = A.fit_anova(X[:, inp], y, Xv[:, inp], yv, list(range(len(inp))), max_pairs=6, log=log)
    evaluate("hdcgs_anova", m.predict, inp, dict(components=[[R["inputs"][j] for j in c] for c in m.cols], val=v, seconds=time.time() - t0))
    # the dilated rule: the splat components nested on the validated stencil polynomial (local NG-RC) as a trend, as LD-CGS nests
    # its splats on a polynomial trend; inputs for the residual selected again; final model chosen on validation
    t1 = time.time()
    pcols = best[4]
    r_tr, r_va = y - pr.predict(X[:, pcols]).reshape(-1), yv - pr.predict(Xv[:, pcols]).reshape(-1)
    inp2 = select(X, r_tr, Xv, r_va, log)
    m2, v2 = A.fit_anova(X[:, inp2], r_tr, Xv[:, inp2], r_va, list(range(len(inp2))), max_pairs=6, log=log)
    allc = sorted(set(pcols) | set(inp2))
    ip, i2 = [allc.index(c) for c in pcols], [allc.index(c) for c in inp2]
    nested = lambda Z: pr.predict(Z[:, ip]).reshape(-1) + m2.predict(Z[:, i2])
    evaluate("hdcgs_nested", nested, allc, dict(inputs=[OFFS[j] for j in inp2], val=v2, seconds=time.time() - t1))
    cand = {"hdcgs_anova": v, "hdcgs_nested": v2, "ngrc_local": best[0]}
    R["hdcgs"] = dict(R[min(cand, key=cand.get)], chosen=min(cand, key=cand.get), val_candidates=cand)
    log(f"{SYSTEM.upper()} seed={seed} hdcgs (v1, chosen on validation: {R['hdcgs']['chosen']}) one-step {R['hdcgs']['test_mse']:.2e} VPT {R['hdcgs']['vpt']['mean']:.2f}")
    for meth, nm in (("lp_sel", "Farmer-Sidorowich local polynomial"), ("smap_sel", "S-map (Sugihara)")):
        t0 = time.time()
        cands = [c for c in classical_candidates(len(inp))[nm] if getattr(c, "k", 0) < len(X) - 1]
        _, g, _ = fit_validated_adaptive(cands, len(inp), X[:, inp], y, Xv[:, inp], yv, log=lambda s: None)
        evaluate(meth, g.predict, inp, dict(seconds=time.time() - t0))
    with open(OUT, "a") as fh:
        fh.write(json.dumps(R) + "\n")


if __name__ == "__main__":
    if len(sys.argv) > 2:
        SYSTEM = sys.argv[2]
    main(int(sys.argv[1]))
