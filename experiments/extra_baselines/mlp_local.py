"""Local MLP runs over run_extra.units() in reverse order, so that two machines can share the units. Each unit is
run_extra.unit("mlp", ...) unchanged except that every single network fit's validation MSE is checkpointed
(results/checkpoints/<unit>__mlp_fits.json), because this machine restarts about hourly and one window's grid can take
longer than that. A restarted unit replays its recorded fits and refits only the network that won the window (every
fit is seeded, so the refit is identical; checked). The search itself (grid, widening rule, windows, patience) is
run_extra.m_mlp's, reproduced here line for line.

    python experiments/extra_baselines/mlp_local.py run <workers>
    python experiments/extra_baselines/mlp_local.py task <system> <n> <ic>
"""
import json, os, subprocess, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import run_extra as RE

CUR = {}


def m_mlp_resumable(X, y, Xv, yv):
    from sklearn.neural_network import MLPRegressor
    m = X.shape[1]
    ck = CUR["ck"]
    rec = json.load(open(ck)) if os.path.exists(ck) else {}
    S = RE.Std(X); ym, ys = y.mean(), y.std()
    best = None
    hids = [(64, 64), (128, 128, 128)]
    k = 0

    def fit(hid, alpha):
        f = MLPRegressor(hidden_layer_sizes=hid, activation="relu", solver="lbfgs", alpha=alpha, max_iter=5000,
                         max_fun=50000, tol=0.0, random_state=0)
        f.fit(S(X), (y - ym) / ys)
        return f, float(np.mean((f.predict(S(Xv)) * ys + ym - yv) ** 2))

    while k < len(hids):
        hid = hids[k]; k += 1
        for alpha in (0.0, 1e-6, 1e-4):
            key = f"{m}|{list(hid)}|{alpha!r}"
            if key in rec:
                f, v = None, rec[key]
            else:
                f, v = fit(hid, alpha)
                rec[key] = v
                os.makedirs(os.path.dirname(ck), exist_ok=True)
                json.dump(rec, open(ck + ".tmp", "w")); os.replace(ck + ".tmp", ck)
            if best is None or v < best[0]:
                best = (v, hid, alpha, f)
        if k == len(hids) and best[1] == hids[-1] and len(hids) < 4:
            hids.append(tuple([2 * hids[-1][0]] * 3))       # the largest network won: try a wider one
    v, hid, alpha, f = best
    if f is None:                                        # the winner was fitted before a restart: refit it
        f, v2 = fit(hid, alpha)
        assert abs(v2 / v - 1) < 1e-9, f"refit differs from the recorded validation MSE ({v2} vs {v})"
    return (lambda Q: f.predict(S(np.atleast_2d(Q))) * ys + ym), v, dict(hidden=list(hid), alpha=alpha, solver="lbfgs",
                                                                       iterations=int(f.n_iter_))


def task(system, n, ic):
    import run_models as F
    CUR["ck"] = os.path.join(RE.OUT, "checkpoints", f"{F.name(system, n, ic)}__mlp_fits.json")
    RE.METHODS["mlp"] = m_mlp_resumable
    RE.unit("mlp", system, n, ic)


def done(u):
    import run_models as F
    return os.path.exists(os.path.join(RE.OUT, f"{F.name(*u)}__mlp.json"))


def running_elsewhere(u):
    return subprocess.run(["pgrep", "-f", f"mlp_local.py task {u[0]} {u[1]} {u[2]}$"], capture_output=True).returncode == 0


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
            fh = open(os.path.join(RE.OUT, "logs", f"{F.name(*u)}__mlp_local.log"), "a")
            running.append((subprocess.Popen([sys.executable, __file__, "task", u[0], str(u[1]), str(u[2])],
                                             stdout=fh, stderr=subprocess.STDOUT,
                                             env=dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")), fh, u))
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
