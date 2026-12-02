"""One window's boosted-tree grid with its fits in parallel processes, for the long Rossler units.

run_extra.m_gbt (as gbt_local.m_gbt_resumable) fits, per window, 18 LightGBM configurations (num_leaves 31/255/1023 x
learning rate 0.01/0.05/0.2 x min_child_samples 1/20; the grid is extended by 4x leaves while the largest wins) and 2
random forests, one after another. Every fit is single-threaded, seeded and deterministic, so the fits are independent:
here each runs in its own process (gbt_local's own fit code: the same chunked, resumable LightGBM training, checked bit
for bit against the plain fit), writes its validation MSE (and early-stopped number of trees) to its own file, and the
results are merged into the per-window fit checkpoint that gbt_local.m_gbt_resumable reads
(results/checkpoints/<unit>__gbt_fits_m<m>.json, the file gbt_windows.py uses). m_gbt_resumable then replays the whole
grid from that file, takes the same choices in the same order, and refits only the winner. Nothing in the search
changes; only the order in which independent fits are computed.

    python experiments/extra_baselines/gbt_par.py grid <system> <n> <ic> <m> [workers]
    then gbt_windows.py window ... (window's record) or gbt_windows.py finish ... (the chosen window's refit)
"""
import json, os, subprocess, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import run_extra as RE
import gbt_local as GL

LRS, MCS = (0.01, 0.05, 0.2), (1, 20)
if os.environ.get("GBTW_OUT"):                     # tests: write somewhere else
    RE.OUT = os.environ["GBTW_OUT"]


def uname(system, n, ic):
    import run_models as F
    return F.name(system, n, ic)


def fits_ck(u, m):
    return os.path.join(RE.OUT, "checkpoints", f"{u}__gbt_fits_m{m}.json")


def one(system, n, ic, m, kind, a, b=None, c=None):
    """One fit of the grid: fit_gb / fit_rf below are gbt_local.m_gbt_resumable's inner functions copied verbatim
    (same parameters, same chunked training, same early-stopping rule), so the recorded values are the ones the
    sequential search would record."""
    u = uname(system, n, ic)
    tr, va, te = RE.data(system, n, ic)
    X, y = RE.embed(tr, m); Xv, yv = RE.embed(va, m)
    out = fits_ck(u, m)[:-5] + f".part_{kind}_{a}_{b}_{c}.json"
    if os.path.exists(out):
        return
    if kind == "gb":
        leaves, lr, mcs = int(a), float(b), int(c)
        key = f"{m}|gb|{leaves}|{lr!r}|{mcs}"
        v, trees = fit_gb(X, y, Xv, yv, m, leaves, lr, mcs, fits_ck(u, m))
        val = dict(v=v, trees=trees)
    else:
        mf = float(a)
        key = f"{m}|rf|{mf!r}"
        val = fit_rf(X, y, Xv, yv, mf)
    json.dump({key: val}, open(out + ".tmp", "w")); os.replace(out + ".tmp", out)
    print(f"{u} m={m} {key}: {val}", flush=True)


def fit_gb(X, y, Xv, yv, m, leaves, lr, mcs, ck, keep=True):
    import lightgbm as lgb
    P = dict(objective="regression", metric="l2", learning_rate=lr, num_leaves=leaves, min_child_samples=mcs,
             max_bin=10000, min_data_in_bin=1, reg_lambda=0.0, bagging_fraction=1.0, feature_fraction=1.0,
             deterministic=True, force_row_wise=True, num_threads=1, seed=0, verbose=-1)
    part = f"{ck[:-5]}__partial_{m}_{leaves}_{lr!r}_{mcs}.json"   # the same partial file as gbt_local (resumes it)
    st = json.load(open(part)) if os.path.exists(part) else dict(model=None, hist=[])

    def stop_point(h):
        best = 0
        for i in range(1, len(h)):
            if h[i] < h[best]:
                best = i
            if i - best >= 300:
                return i, best
        return None, best

    while True:
        s_, best = stop_point(st["hist"])
        if s_ is not None or len(st["hist"]) >= 20000:
            break
        ds = lgb.Dataset(X, y, params=dict(max_bin=10000, min_data_in_bin=1), free_raw_data=False)
        dv = lgb.Dataset(Xv, yv, reference=ds)
        ev = {}
        b = lgb.train(P, ds, num_boost_round=min(GL.CHUNK, 20000 - len(st["hist"])), valid_sets=[dv], valid_names=["v"],
                      init_model=lgb.Booster(model_str=st["model"]) if st["model"] else None,
                      callbacks=[lgb.record_evaluation(ev)], keep_training_booster=True)
        st = dict(model=b.model_to_string(num_iteration=-1), hist=st["hist"] + list(ev["v"]["l2"]))
        json.dump(st, open(part + ".tmp", "w")); os.replace(part + ".tmp", part)
    bk = lgb.Booster(model_str=st["model"])
    trees = best + 1
    v = float(np.mean((bk.predict(Xv, num_iteration=trees) - yv) ** 2))
    # keep the finished model: gbt_local.fit_gb, refitting the winner, resumes from this file, finds the stopping
    # point already reached and loads the model instead of training it again (the same model, so the same predictions)
    if not keep and os.path.exists(part):
        os.remove(part)
    return v, trees


def prefit(system, n, ic, m, leaves, lr, mcs):
    """Fit one configuration and keep its model file, so that a later refit of it (finish / window) is a reload."""
    u = uname(system, n, ic)
    tr, va, te = RE.data(system, n, ic)
    X, y = RE.embed(tr, m); Xv, yv = RE.embed(va, m)
    v, trees = fit_gb(X, y, Xv, yv, m, int(leaves), float(lr), int(mcs), fits_ck(u, m))
    print(f"{u} m={m} prefit {leaves} {lr} {mcs}: val {v!r}, {trees} trees (model kept)", flush=True)


def fit_rf(X, y, Xv, yv, mf):
    from sklearn.ensemble import RandomForestRegressor
    rf = RandomForestRegressor(n_estimators=300, max_features=mf, min_samples_leaf=1, random_state=0, n_jobs=1).fit(X, y)
    return float(np.mean((rf.predict(Xv) - yv) ** 2))


def merge(u, m):
    ck = fits_ck(u, m)
    os.makedirs(os.path.dirname(ck), exist_ok=True)
    rec = json.load(open(ck)) if os.path.exists(ck) else {}
    pre = os.path.basename(ck)[:-5] + ".part_"
    d = os.path.dirname(ck)
    for f in sorted(os.listdir(d)):
        if f.startswith(pre) and f.endswith(".json") and not f.endswith(".work.json"):
            for k, v in json.load(open(os.path.join(d, f))).items():
                rec.setdefault(k, v)                   # a value recorded before (sequential run) is kept
    json.dump(rec, open(ck + ".tmp", "w")); os.replace(ck + ".tmp", ck)
    return rec


def grid(system, n, ic, m, workers):
    u = uname(system, n, ic)
    os.makedirs(os.path.join(RE.OUT, "logs"), exist_ok=True)
    leaves_grid = [31, 255, 1023]
    done_leaves = 0
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", PYTHONWARNINGS="ignore")
    while True:
        rec = merge(u, m)
        jobs = [("gb", lv, lr, mc) for lv in leaves_grid[done_leaves:] for lr in LRS for mc in MCS
                if f"{m}|gb|{lv}|{lr!r}|{mc}" not in rec]
        if done_leaves == 0:
            jobs += [("rf", mf, None, None) for mf in (1.0, 1 / 3) if f"{m}|rf|{mf!r}" not in rec]
        running = []
        while jobs or running:
            while jobs and len(running) < workers:
                j = jobs.pop(0)
                fh = open(os.path.join(RE.OUT, "logs", f"{u}__gbt_par_m{m}_{'_'.join(map(str, j))}.log"), "a")
                running.append((subprocess.Popen([sys.executable, __file__, "one", system, str(n), str(ic), str(m),
                                                  *map(str, j)], stdout=fh, stderr=subprocess.STDOUT, env=env), fh, j))
            time.sleep(10)
            for p, fh, j in list(running):
                if p.poll() is not None:
                    fh.close(); running.remove((p, fh, j))
                    print(time.strftime("%H:%M"), "fit", j, "exit", p.returncode, flush=True)
                    if p.returncode:
                        sys.exit(f"fit {j} failed: see its log")
        rec = merge(u, m)
        done_leaves = len(leaves_grid)
        # run_extra's grid extension: the largest tree size won -> 4x leaves (up to 8191)
        best = min(((rec[f"{m}|gb|{lv}|{lr!r}|{mc}"]["v"], lv) for lv in leaves_grid for lr in LRS for mc in MCS),
                   key=lambda t: t[0])
        if best[1] == leaves_grid[-1] and leaves_grid[-1] < 8191:
            leaves_grid.append(leaves_grid[-1] * 4)
            continue
        break
    print(f"{u} m={m}: grid complete in {fits_ck(u, m)}", flush=True)


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "prefit":
        prefit(a[1], int(a[2]), int(a[3]), int(a[4]), a[5], a[6], a[7])
    elif a[0] == "one":
        one(a[1], int(a[2]), int(a[3]), int(a[4]), a[5], a[6], *(a[7:9] if len(a) > 7 else ()))
    else:
        grid(a[1], int(a[2]), int(a[3]), int(a[4]), int(a[5]) if len(a) > 5 else 20)
