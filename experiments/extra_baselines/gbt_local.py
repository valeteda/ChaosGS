"""Local boosted-tree runs that survive this machine's hourly restarts. Each unit is run_extra.unit("gbt", ...) unchanged
except that every single fit's validation result is checkpointed (results/checkpoints/<unit>__gbt_fits.json): each
LightGBM fit's validation MSE and early-stopped number of trees, and each random forest's validation MSE. One window's
grid can take longer than an hour, so run_extra's per-window checkpoint alone never advanced. A restarted unit replays
its recorded fits and refits only the winner of the window (every fit is seeded and LightGBM runs deterministic=True,
so the refit is identical; checked). The search itself (grid, grid extension, early stopping, forest, windows,
patience) is run_extra.m_gbt's, reproduced here line for line. Units are taken in run_extra.units() order reversed.

    python experiments/extra_baselines/gbt_local.py run <workers>
    python experiments/extra_baselines/gbt_local.py task <system> <n> <ic>
"""
import json, os, subprocess, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import run_extra as RE

CUR = {}
CHUNK = 200                                       # boosting rounds between saves


def m_gbt_resumable(X, y, Xv, yv):
    import lightgbm as lgb
    from sklearn.ensemble import RandomForestRegressor
    m = X.shape[1]
    ck = CUR["ck"]
    rec = json.load(open(ck)) if os.path.exists(ck) else {}

    def save(key, val):
        rec[key] = val
        os.makedirs(os.path.dirname(ck), exist_ok=True)
        json.dump(rec, open(ck + ".tmp", "w")); os.replace(ck + ".tmp", ck)

    def fit_gb(leaves, lr, mcs):
        """run_extra's LGBMRegressor(...).fit(..., early_stopping(300)), trained in chunks of CHUNK rounds through
        lgb.train(init_model=...) so a fit can resume after a restart: the model and the validation l2 of every round
        are saved after each chunk. Early stopping is applied as LightGBM applies it: training stops at the first round
        300 rounds after the best so far (strict improvement), and the best round is the minimum up to there. Checked
        bit for bit against the uninterrupted fit (predictions and number of trees)."""
        P = dict(objective="regression", metric="l2", learning_rate=lr, num_leaves=leaves, min_child_samples=mcs,
                 max_bin=10000, min_data_in_bin=1, reg_lambda=0.0, bagging_fraction=1.0, feature_fraction=1.0,
                 deterministic=True, force_row_wise=True, num_threads=1, seed=0, verbose=-1)
        part = f"{ck[:-5]}__partial_{m}_{leaves}_{lr!r}_{mcs}.json"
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
            b = lgb.train(P, ds, num_boost_round=min(CHUNK, 20000 - len(st["hist"])), valid_sets=[dv], valid_names=["v"],
                          init_model=lgb.Booster(model_str=st["model"]) if st["model"] else None,
                          callbacks=[lgb.record_evaluation(ev)], keep_training_booster=True)
            st = dict(model=b.model_to_string(num_iteration=-1), hist=st["hist"] + list(ev["v"]["l2"]))
            json.dump(st, open(part + ".tmp", "w")); os.replace(part + ".tmp", part)
        bk = lgb.Booster(model_str=st["model"])
        trees = best + 1
        v = float(np.mean((bk.predict(Xv, num_iteration=trees) - yv) ** 2))

        class Fit:                                       # what the caller uses of an LGBMRegressor
            best_iteration_ = trees
            def predict(self, Q, num_iteration=None):
                return bk.predict(Q, num_iteration=num_iteration or trees)
        if os.path.exists(part):
            os.remove(part)
        return Fit(), v, trees

    def fit_rf(mf):
        rf = RandomForestRegressor(n_estimators=300, max_features=mf, min_samples_leaf=1, random_state=0, n_jobs=1).fit(X, y)
        return rf, float(np.mean((rf.predict(Xv) - yv) ** 2))

    best = None
    leaves_grid = [31, 255, 1023]
    i = 0
    while i < len(leaves_grid):
        leaves = leaves_grid[i]; i += 1
        for lr in (0.01, 0.05, 0.2):
            for mcs in (1, 20):
                key = f"{m}|gb|{leaves}|{lr!r}|{mcs}"
                if key in rec:
                    f, v, trees = None, rec[key]["v"], rec[key]["trees"]
                else:
                    f, v, trees = fit_gb(leaves, lr, mcs)
                    save(key, dict(v=v, trees=trees))
                if best is None or v < best[0]:
                    best = (v, f, dict(model="LightGBM", learning_rate=lr, num_leaves=leaves, min_child_samples=mcs,
                                       trees=trees))
        if i == len(leaves_grid) and best[2]["num_leaves"] == leaves_grid[-1] and leaves_grid[-1] < 8191:
            leaves_grid.append(leaves_grid[-1] * 4)      # the largest tree size won: extend the grid
    v, gb, s = best
    rf_best = None
    for mf in (1.0, 1 / 3):
        key = f"{m}|rf|{mf!r}"
        if key in rec:
            rf, vr = None, rec[key]
        else:
            rf, vr = fit_rf(mf)
            save(key, vr)
        if rf_best is None or vr < rf_best[0]:
            rf_best = (vr, mf, rf)
    if rf_best[0] < v:
        rf = rf_best[2]
        if rf is None:                                   # fitted before a restart: refit it
            rf, vr = fit_rf(rf_best[1])
            assert abs(vr / rf_best[0] - 1) < 1e-9, f"forest refit differs ({vr} vs {rf_best[0]})"
        return rf.predict, rf_best[0], dict(model="random forest", max_features=rf_best[1], trees=300,
                                            lightgbm_val_mse=v)
    if gb is None:                                       # the winning LightGBM was fitted before a restart: refit it
        gb, v2, t2 = fit_gb(s["num_leaves"], s["learning_rate"], s["min_child_samples"])
        assert abs(v2 / v - 1) < 1e-9 and t2 == s["trees"], f"LightGBM refit differs ({v2}, {t2} vs {v}, {s['trees']})"
    it = gb.best_iteration_
    return (lambda Q: gb.predict(np.atleast_2d(Q), num_iteration=it)), v, dict(s, forest_val_mse=rf_best[0])


def task(system, n, ic):
    import run_models as F
    CUR["ck"] = os.path.join(RE.OUT, "checkpoints", f"{F.name(system, n, ic)}__gbt_fits.json")
    RE.METHODS["gbt"] = m_gbt_resumable
    RE.unit("gbt", system, n, ic)


def done(u):
    import run_models as F
    return os.path.exists(os.path.join(RE.OUT, f"{F.name(*u)}__gbt.json"))


def running_elsewhere(u):
    return subprocess.run(["pgrep", "-f", f"gbt_local.py task {u[0]} {u[1]} {u[2]}$"], capture_output=True).returncode == 0


def run(workers):
    import run_models as F
    os.makedirs(os.path.join(RE.OUT, "logs"), exist_ok=True)
    running = []
    while True:
        while len(running) < workers:
            subprocess.run(f'cd {os.path.dirname(os.path.dirname(HERE))} && (flock 9; git pull -q --rebase --autostash '
                           f'origin dev-branch) 9>{os.environ.get("GIT_LOCK", "/dev/null")}',
                           shell=True, capture_output=True)
            busy = {u for _, _, u in running}
            todo = [u for u in reversed(RE.units()) if not done(u) and u not in busy and not running_elsewhere(u)]
            if not todo:
                break
            u = todo[0]
            fh = open(os.path.join(RE.OUT, "logs", f"{F.name(*u)}__gbt_local.log"), "a")
            running.append((subprocess.Popen([sys.executable, __file__, "task", u[0], str(u[1]), str(u[2])],
                                             stdout=fh, stderr=subprocess.STDOUT,
                                             env=dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
                                                      PYTHONWARNINGS="ignore")), fh, u))
            print(time.strftime("%H:%M"), "start", F.name(*u), flush=True)
        if not running and all(done(u) for u in RE.units()):
            break
        if not running:
            time.sleep(300)
        time.sleep(30)
        for p, fh, u in list(running):
            if p.poll() is not None:
                fh.close(); running.remove((p, fh, u))
                print(time.strftime("%H:%M"), "end", F.name(*u), "exit", p.returncode, flush=True)


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "task":
        task(a[1], int(a[2]), int(a[3]))
    elif a[0] == "run":
        run(int(a[1]))
