"""PolyProp (Schotz & Boers 2026, github.com/chroetz/PolyProp, commit 0da5e2b) on the 38 units of the fresh
units of run_models.py, scored exactly as run_models.py scores every method.

The authors' 512-bit fit and prediction step run unchanged (pp_unit.R, polyprop_wrap.cpp: their
propagate_polynomial_512bit.cpp included as is, MPLAPACK 2.0.1 MPFR, 512 bits, their getMonomialExponents). What is
ours, because their code is written for a fully observed state and fixes no selection rule: the state is the window
of the last m values; m and the degree are chosen by the one-step validation MSE (pp_unit.R); forecasts fed back in
closed loop are rounded to float32, as for every model here.

Per unit: the same data, training (first n points) and validation (next max(250, n/4)) as run_models.py
(budget_data.load); one-step MSE on the test points t >= max(32, m-1) and on the common test set t >= 80; 1 - R^2_cum
over 5 and 20 steps from run_learning_curve.evaluate's 3,000 windows; the moving-block bootstrap interval of
ChaosSplat's MSE over PolyProp's (run_models.ratio_ci, the same blocks and seed); and the closed loop until the
cumulative R^2 <= 0 on long_rollouts_v4's windows (cap 400 steps on the maps, ROSSLER_CAP on Rossler).

    python experiments/polyprop/run_polyprop.py task <system> <n> <ic>
    python experiments/polyprop/run_polyprop.py bitcheck            # wrapper == authors' function, bit for bit
    python experiments/polyprop/run_polyprop.py run <workers> [n1e4|n1e5a|n1e5b|all]
    python experiments/polyprop/run_polyprop.py report
"""
import os as _os, sys as _sys
_sys.path += [_os.path.normpath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "../..", _d)) for _d in ('src', 'experiments')]
import json, os, subprocess, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
AUD = os.path.dirname(HERE)
sys.path[:0] = [os.path.join(AUD, "run")]
import numpy as np
import run_models as F

OUT = os.path.join(HERE, "results")
WORK = os.environ.get("POLYPROP_WORK", os.path.join(HERE, "work"))
SRC = os.environ.get("POLYPROP_SRC", "")          # the authors' workspace/src (clone of github.com/chroetz/PolyProp)
PMAX = {10_000: 500, 100_000: 220}                 # most monomials fitted (512-bit cost grows as p^2 n)
MMAX, CAP_MAPS, ROSSLER_CAP = 16, 400, 2000
H, N_WINDOWS, HIST = 20, 3000, 50                  # run_learning_curve.evaluate
WIN, NW = 100, 3000                                # long_rollouts_v4.rollout_sums


def task(system, n, ic):
    import budget_data
    assert SRC and os.path.exists(os.path.join(SRC, "propagate_polynomial_512bit.cpp")), "set POLYPROP_SRC"
    tr_all, va_all, te = budget_data.load(system, ic)
    tr, va, te = tr_all[:n].astype(np.float64), va_all[:max(250, n // 4)].astype(np.float64), te.astype(np.float64)
    unit = F.name(system, n, ic)
    d = os.path.join(WORK, unit)
    os.makedirs(d, exist_ok=True)
    cap = ROSSLER_CAP if system == "rossler" else CAP_MAPS
    starts_eval = np.linspace(HIST, len(te) - H - 1, N_WINDOWS).astype(int)
    starts_long = np.linspace(WIN, len(te) - cap - 2, NW).astype(int)
    for a, f in ((tr, "tr"), (va, "va"), (te, "te")):
        a.astype(np.float64).tofile(os.path.join(d, f + ".bin"))
    starts_eval.astype(np.int32).tofile(os.path.join(d, "starts_eval.bin"))
    starts_long.astype(np.int32).tofile(os.path.join(d, "starts_long.bin"))
    env = dict(os.environ, POLYPROP_SRC=SRC, POLYPROP_WRAP=os.path.join(HERE, "polyprop_wrap.cpp"),
               LD_LIBRARY_PATH=os.path.expanduser("~/MPLAPACK/lib") + ":" + os.environ.get("LD_LIBRARY_PATH", ""),
               OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    t0 = time.time()
    p = subprocess.run(["Rscript", os.path.join(HERE, "pp_unit.R"), d, str(PMAX[n]), str(MMAX), str(cap)],
                       env=env, capture_output=True, text=True)
    log = p.stdout + p.stderr
    open(os.path.join(d, "r.log"), "w").write(log)
    assert p.returncode == 0, f"{unit}: pp_unit.R failed\n{log[-2000:]}"
    info = json.load(open(os.path.join(d, "out_info.json")))
    rd = lambda f: np.fromfile(os.path.join(d, f), dtype=np.float64)
    # one-step errors on run_models.job's test points
    t0i = int(info["first_test_index"])
    tt = np.arange(t0i, len(te) - 1)
    pred = rd("out_onestep.bin")
    e = (pred - te[tt + 1]) ** 2
    # run_learning_curve.evaluate's cumulative R^2 from the closed-loop forecasts
    P = rd("out_eval.bin").reshape(N_WINDOWS, H)
    truth = np.stack([te[s + 1:s + 1 + H] for s in starts_eval])
    cum = [1 - np.sum((truth[:, :h + 1] - P[:, :h + 1]) ** 2) / np.sum((truth[:, :h + 1] - truth[:, :h + 1].mean()) ** 2)
           for h in range(H)]
    L = {k: rd(f"out_long_{k}.bin") for k in ("sse", "sab", "sy", "sy2")}
    nl = len(starts_long)
    with np.errstate(all="ignore"):
        cl = 1 - np.cumsum(L["sse"]) / (np.cumsum(L["sy2"]) - np.cumsum(L["sy"]) ** 2 / (nl * np.arange(1, len(L["sse"]) + 1)))
    res = dict(system=system, n=n, ic=ic, model="PolyProp (authors' 512-bit code, github.com/chroetz/PolyProp 0da5e2b)",
               validation=VALIDATION,
               environment=F.environment(), m=info["m"], degree=info["q"], monomials=info["p"], val_mse=info["val_mse"],
               mse=float(e.mean()), mse_from80=float(e[tt >= F.COMMON].mean()), median=float(np.median(e)),
               first_test_index=t0i, unexpl5=float(1 - cum[4]), unexpl20=float(1 - cum[19]),
               long=dict(steps=int(len(cl)), cap=cap, windows=nl,
                         zero_step=int(np.argmax(cl <= 0) + 1) if (cl <= 0).any() else None,
                         cum_r2_end=float(cl[-1])),
               seconds=dict(total=time.time() - t0, selection=info["fit_seconds"], predict=info["predict_seconds"],
                            rollout20=info["rollout_seconds"], long=info["long_seconds"]),
               predict_us_per_query=1e6 * info["predict_seconds"] / info["predict_queries"], precision_bits=info["precision_bits"])
    # against the model on the common test set
    ea = F.common_errors(system, n, ic, "method", "ChaosSplat (changed)")
    if ea is not None:
        q, lo, hi = F.ratio_ci(ea, e[tt >= F.COMMON])
        res["chaossplat_over_polyprop"] = dict(ratio=q, lo=lo, hi=hi)
        mj = json.load(open(os.path.join(F.OUT, f"{unit}__method.json")))["ChaosSplat (changed)"]
        res["chaossplat"] = dict(mse_from80=mj["mse_from80"], unexpl5=mj["unexpl5"], unexpl20=mj["unexpl20"])
    os.makedirs(OUT, exist_ok=True)
    np.savez_compressed(os.path.join(OUT, f"{unit}__polyprop_errors.npz"), polyprop=e.astype(np.float32))
    np.savez_compressed(os.path.join(OUT, f"{unit}__polyprop_long.npz"), n=nl, starts=starts_long, **L)
    json.dump(res, open(os.path.join(OUT, f"{unit}__polyprop.json"), "w"), indent=1,
              default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
    r = res.get("chaossplat_over_polyprop", {})
    print(f"{unit}: m={res['m']} q={res['degree']} p={res['monomials']} MSE {res['mse_from80']:.2e}  ChaosSplat/PolyProp "
          f"{r.get('ratio', float('nan')):.3g} [{r.get('lo', float('nan')):.3g}, {r.get('hi', float('nan')):.3g}]  "
          f"zero at {res['long']['zero_step']}  ({res['seconds']['total']:.0f}s)", flush=True)


SHARDS = {   # Sessions: the 20 units at n = 10^4, and the 18 at n = 10^5 in two halves
    "n1e4": lambda i, u: u[1] == 10_000,
    "n1e5a": lambda i, u: u[1] == 100_000 and i % 2 == 0,
    "n1e5b": lambda i, u: u[1] == 100_000 and i % 2 == 1,
    "all": lambda i, u: True,
}


def units(shard="all"):
    big = [u for u in F.UNITS if u[1] == 100_000]
    return [u for u in F.UNITS if SHARDS[shard](big.index(u) if u in big else 0, u)]


def bitcheck():
    """The wrapper against the authors' unchanged function, to the last bit (bitcheck.R)."""
    import budget_data
    tr, _, te = budget_data.load("series4", 9)
    d = os.path.join(WORK, "bitcheck")
    os.makedirs(d, exist_ok=True)
    tr[:3000].astype(np.float64).tofile(os.path.join(d, "bt_tr.bin"))
    te[:5000].astype(np.float64).tofile(os.path.join(d, "bt_te.bin"))
    env = dict(os.environ, POLYPROP_SRC=SRC, POLYPROP_WRAP=os.path.join(HERE, "polyprop_wrap.cpp"),
               LD_LIBRARY_PATH=os.path.expanduser("~/MPLAPACK/lib") + ":" + os.environ.get("LD_LIBRARY_PATH", ""))
    p = subprocess.run(["Rscript", os.path.join(HERE, "bitcheck.R"), d], env=env, capture_output=True, text=True)
    print(p.stdout[-2000:], p.stderr[-2000:] if p.returncode else "")
    assert p.returncode == 0, "the wrapper does not reproduce the authors' function bit for bit: do not run"


VALIDATION = "windows inside the validation segment"   # marks results of the fixed runner (results_v1_valgap: void)


def done(u):
    """A unit is finished only with a result of the fixed runner; a result without the marker (from a session still
    running the first runner) is redone."""
    f = os.path.join(OUT, f"{F.name(*u)}__polyprop.json")
    if not os.path.exists(f):
        return False
    try:
        return json.load(open(f)).get("validation") == VALIDATION
    except Exception:
        return False


def run(workers, shard="all"):
    os.makedirs(os.path.join(OUT, "logs"), exist_ok=True)
    todo = [u for u in units(shard) if not done(u)]
    todo.sort(key=lambda u: -u[1])
    running = []
    while todo or running:
        while todo and len(running) < workers:
            s, n, ic = todo.pop(0)
            fh = open(os.path.join(OUT, "logs", f"{F.name(s, n, ic)}.log"), "w")
            running.append((subprocess.Popen([sys.executable, __file__, "task", s, str(n), str(ic)], stdout=fh,
                                             stderr=subprocess.STDOUT), fh, (s, n, ic)))
        time.sleep(10)
        for p, fh, u in list(running):
            if p.poll() is not None:
                fh.close(); running.remove((p, fh, u))
                print(time.strftime("%H:%M"), F.name(*u), "exit", p.returncode, flush=True)


def report():
    rows, wins, res_w = [], 0, 0
    for u in F.UNITS:
        f = os.path.join(OUT, f"{F.name(*u)}__polyprop.json")
        if not done(u):          # missing, or from the first runner (void)
            continue
        r = json.load(open(f))
        c = r.get("chaossplat_over_polyprop")
        if c:
            wins += c["ratio"] < 1; res_w += c["hi"] < 1
        rows.append(f"{F.name(*u):24s} m={r['m']:2d} q={r['degree']:3d}  PolyProp {r['mse_from80']:.2e}  ChaosSplat "
                    f"{r.get('chaossplat', {}).get('mse_from80', float('nan')):.2e}  ratio {c['ratio']:.3g} "
                    f"[{c['lo']:.3g}, {c['hi']:.3g}]  20-step 1-R2 {r['unexpl20']:.2e} vs "
                    f"{r.get('chaossplat', {}).get('unexpl20', float('nan')):.2e}  zero {r['long']['zero_step']}")
    print("\n".join(rows))
    print(f"{len(rows)} units; ChaosSplat more accurate on {wins} ({res_w} resolved)")


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "task":
        task(a[1], int(a[2]), int(a[3]))
    elif a[0] == "run":
        run(int(a[1]), a[2] if len(a) > 2 else "all")
    elif a[0] == "bitcheck":
        bitcheck()
    elif a[0] == "report":
        report()
