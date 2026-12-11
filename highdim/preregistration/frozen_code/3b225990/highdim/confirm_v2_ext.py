"""References and baselines added to the HD-CGS v2 confirmation after its freeze (EXTENSION_V2.md). Post hoc: reported
beside v2's results, not as claims. confirm_v2.py, the frozen rule, is imported and not changed; its new map units
(d = 10, 100, 200 and Mackey-Glass tau = 30) run through confirm_v2.py itself.

    python highdim/confirm_v2_ext.py flowexact <l96|ks> <seed>   exact solver on the flow seeds of the confirmation:
                                                                one-step MSE and VPT, scored as confirm_v2.run_flow
    python highdim/confirm_v2_ext.py noisebase <d> <ic>         LP_sel, S-map_sel, LOLIMOT, LOLIMOT-Q on the noise units
                                                                of confirm_v2.run_noise (same noisy series, delays,
                                                                test points and clean targets)
    python highdim/confirm_v2_ext.py pendulum <double|triple> [dev]   v2 on experimental data (the multi-arm
                                                                pendulum), as confirm_v2.run_laser; dev: run 1 only
    -> highdim/results/confirm_v2.jsonl (or $CONFIRM_OUT), parts "flow_exact", "noise_base" and "pendulum"
"""
import os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np
import confirm_v2 as C


def v2_lambda(system, seed):
    """The Lyapunov exponent recorded in v2's own row for this flow unit (confirm_v2.run_flow), or None. The estimate
    (4,000 Benettin steps from the last training state) moves by a few per cent when the training series is
    regenerated on another machine, so the reference uses v2's value and VPTs share one time unit."""
    import glob, json
    res = os.path.join(HERE, "results")
    for f in [os.path.join(res, "confirm_v2.jsonl")] + sorted(glob.glob(os.path.join(res, "server", "*", "confirm_v2.jsonl"))):
        if os.path.exists(f):
            for line in open(f):
                if line.strip():
                    r = json.loads(line)
                    if (r.get("part"), r.get("system"), r.get("seed")) == ("flow", system, seed):
                        return r["lambda_per_step"]
    return None


def run_flow_exact(system, seed):
    """The exact solver from the stored float32 states, with confirm_v2.run_flow's test rows (every tenth one-step
    pair) and VPT call, in the Lyapunov time of v2's row for the same unit (v2_lambda), so that its numbers sit beside
    v2's directly. Its own estimate of the exponent (run_flow's call) is recorded beside it."""
    import ks_hd as K, chaos_data_extra as E
    from vpt_eval import vpt
    K.SYSTEM = system
    tr, tests = K.load(seed)
    t0 = time.time()
    stp = K.exact_step()
    lam_here = E.lyapunov_lattice(stp, tr[-1], n_steps=4000)
    lam_v2 = v2_lambda(system, seed)
    lam = lam_v2 if lam_v2 is not None else lam_here
    te = tests.astype(np.float64)
    Ng = te.shape[-1]
    Xt, Yt = te[:, :-1].reshape(-1, Ng), te[:, 1:].reshape(-1, Ng)
    res = dict(part="flow_exact", system=system, seed=seed, lambda_per_step=lam, lambda_computed_here=lam_here,
               lambda_source="v2 row" if lam_v2 is not None else "computed here",
               exact=dict(test_mse=float(np.mean((stp(Xt[::10]) - Yt[::10]) ** 2)),
                          vpt=vpt(lambda s: stp(s.astype(np.float64)), tests, lam, 1.0)),
               seconds=time.time() - t0)
    print(f"V2 flow exact {system} seed {seed}: one-step {res['exact']['test_mse']:.2e} VPT {res['exact']['vpt']['mean']:.2f}",
          flush=True)
    C.write(res)


def run_noise_base(d, ic, sigmas=(0.01, 0.001)):
    """confirm_v2.run_noise's data, noise draw, delay selection and scoring, with the four baselines of the map units
    fitted on the noisy training and validation series (no cleaning) and scored from noisy test inputs against the
    clean next values."""
    import gen_maps
    L = C.setup_map("lozi", d)
    tr0, va0, te0 = gen_maps.load("lozi", d, ic)
    tr0, va0, te0 = tr0[:10_000], va0[:2500], te0[:20_000]
    s = np.std(tr0)
    W = L.LMAX
    for sig in sigmas:
        t0 = time.time()
        rng = np.random.default_rng(int(1e6 * sig) + d + 7 * ic)          # the draw of confirm_v2.run_noise
        tr, va, te = (x + sig * s * rng.standard_normal(len(x)) for x in (tr0, va0, te0))
        t = np.arange(L.T0, len(te) - 1)
        H = np.stack([te[t - j] for j in range(W)], 1)
        clean = te0[t + 1]
        lags = L.select_lags(tr, va)
        res = dict(part="noise_base", kind="lozi", d=d, ic=ic, sigma=sig, lags=lags)
        res.update(C.baselines(L, tr, va, lags, lambda m: dict(mse=float(np.mean((m.predict(H) - clean) ** 2)))))
        res["seconds"] = time.time() - t0
        print(f"V2 noise baselines lozi{d} ic{ic} sigma {sig:g} lags {lags}: " +
              "  ".join(f"{k} {res[k]['mse']:.2e}" for k in ("lp_sel", "smap_sel", "lolimot_sel", "lolimotq_sel")), flush=True)
        C.write(res)


PENDULUM_RUNS = {"double": (1, 2, (3, 4)), "triple": (1, 2, (3,))}   # training run, validation run, test runs


def run_pendulum(system, dev=False):
    """v2 on experimental data (EXTENSION_V2.md): the outer arm's angular velocity of the multi-arm pendulum
    (pendulum_data.py), exactly as confirm_v2.run_laser applies v2 to the Santa Fe laser (map rule; state cleaning kept
    only if it lowers the validation MSE; causal cleaning of the forecast inputs), with the split by run: training run 1,
    validation run 2, test runs 3 (and 4); each run's first T0 values are history only. Scores per test run: one-step MSE
    and NMSE (over the test run's variance) for every model; the five-step 1 - R^2_cum (ladder.score) for the models
    that forecast from raw inputs. dev=True: development check on run 1 alone (chronological 60 / 20 / 20 split)."""
    from noise_dev import project
    L = C.setup_map("lozi", 20)                      # window LMAX = 25, T0 = 40, as the laser and the d = 20 maps
    z = np.load(os.path.join(HERE, "data", f"pendulum_{system}.npz"))
    r_tr, r_va, r_tests = PENDULUM_RUNS[system]
    if dev:
        x = z["run1"]; n = len(x); a, b = int(0.6 * n), int(0.8 * n)
        mu, sd = x[:a].mean(), x[:a].std()
        x = (x - mu) / sd
        tr, va, tests = x[:a], x[a - L.T0:b], {"run1 last 20%": x[b - L.T0:]}
    else:
        mu, sd = z[f"run{r_tr}"].mean(), z[f"run{r_tr}"].std()
        tr, va = (z[f"run{r_tr}"] - mu) / sd, (z[f"run{r_va}"] - mu) / sd
        tests = {f"run{r}": (z[f"run{r}"] - mu) / sd for r in r_tests}
    t0 = time.time()
    lags = L.select_lags(tr, va)
    (m0, k0), (m2, k2) = C.pool_v2(L, tr, va, lags)
    trc, vac = tr.copy(), va.copy()
    for _ in range(3):
        trc, vac = project(trc, lags), project(vac, lags, ref=trc)
    m2c = C.pool_v2(L, trc, vac, lags)[1][0]
    W = L.LMAX
    tv = np.arange(L.T0, len(va) - 1)
    Hv = lambda S: np.stack([S[tv - j] for j in range(W)], 1)
    v_raw = float(np.mean((m2.predict(Hv(va)) - va[tv + 1]) ** 2))
    v_cln = float(np.mean((m2c.predict(Hv(C.causal_clean(va, lags, trc))) - va[tv + 1]) ** 2))
    use = v_cln < v_raw
    fit_s = time.time() - t0
    for name, te in tests.items():
        t = np.arange(L.T0, len(te) - 1)
        H = lambda S: np.stack([S[t - j] for j in range(W)], 1)
        y = te[t + 1]
        var = float(np.var(y))
        mse = lambda m, S: float(np.mean((m.predict(H(S)) - y) ** 2))
        sc = lambda m: dict(mse=mse(m, te), nmse=mse(m, te) / var, unexpl5=L.score(m, te)["unexpl5"])
        tec = C.causal_clean(te, lags, trc)
        res = dict(part="pendulum", system=system, test=name, dev=bool(dev), n_train=len(tr), n_val=len(va) - L.T0,
                   n_test=len(t), lags=lags, cleaning_chosen=bool(use), val_raw=v_raw, val_cleaned=v_cln,
                   series_var_test=var, scale=dict(mean=float(mu), std=float(sd)),
                   hdcgs_v0=dict(sc(m0), kept=k0), hdcgs_v2_raw=dict(sc(m2), kept=k2),
                   hdcgs_v2_cleaned=dict(mse=mse(m2c, tec), nmse=mse(m2c, tec) / var),
                   persistence=dict(mse=float(np.mean((te[t] - y) ** 2)), nmse=float(np.mean((te[t] - y) ** 2)) / var))
        res["hdcgs_v2"] = res["hdcgs_v2_cleaned"] if use else res["hdcgs_v2_raw"]
        res.update(C.baselines(L, tr, va, lags, sc))
        res["seconds"] = fit_s + time.time() - t0
        best = min(res[k]["nmse"] for k in ("lp_sel", "smap_sel", "lolimot_sel", "lolimotq_sel"))
        print(f"V2 pendulum {system} test {name} lags {lags}: v2 NMSE {res['hdcgs_v2']['nmse']:.3e} (cleaning "
              f"{'on' if use else 'off'})  v0 {res['hdcgs_v0']['nmse']:.3e}  best baseline {best:.3e}  persistence "
              f"{res['persistence']['nmse']:.3e}", flush=True)
        C.write(res)


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "flowexact":
        run_flow_exact(a[1], int(a[2]))
    elif a[0] == "noisebase":
        run_noise_base(int(a[1]), int(a[2]))
    elif a[0] == "pendulum":
        run_pendulum(a[1], dev=len(a) > 2 and a[2] == "dev")
    else:
        sys.exit(__doc__)
