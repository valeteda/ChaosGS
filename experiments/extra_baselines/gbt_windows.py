"""The boosted-tree unit of run_extra.py with its windows fitted in parallel, for the long Rossler units: every window
m = 1..MMAX is searched in its own process (run_extra.m_gbt's search, as gbt_local.m_gbt_resumable: chunked, resumable
LightGBM fits, checked bit for bit against the plain fit), each writing results/checkpoints/<unit>__gbt_w<m>.json.
"finish" then merges them into run_extra's per-window checkpoint (results/checkpoints/<unit>__gbt.json) and runs
run_extra.unit unchanged: it replays the windows in order, applies the same stopping rule (two windows without a lower
validation MSE), refits the chosen window on this machine (identical to its recorded fit) and scores it. Windows past
the stopping point are fitted but never used, so the result is the sequential run's.

    python experiments/extra_baselines/gbt_windows.py all <system> <n> <ic> [workers]
    python experiments/extra_baselines/gbt_windows.py window <system> <n> <ic> <m>
    python experiments/extra_baselines/gbt_windows.py finish <system> <n> <ic>

Windows already fitted on another machine (its run_extra checkpoint, copied to results/imported/) are
merged before the stopping rule; only valid when both machines give bit-identical fits (same LightGBM and NumPy
versions; check one window's validation MSE to all digits first).
"""
import json, os, subprocess, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import run_extra as RE
import gbt_local as GL

if os.environ.get("GBTW_OUT"):                     # tests: write somewhere else
    RE.OUT = os.environ["GBTW_OUT"]
MMAX = int(os.environ.get("GBTW_MMAX", RE.MMAX))
dump = lambda o, f: json.dump(o, f, default=lambda x: x.tolist() if hasattr(x, "tolist") else str(x))


def uname(system, n, ic):
    import run_models as F
    return F.name(system, n, ic)


def path(u, tag):
    return os.path.join(RE.OUT, "checkpoints", f"{u}__{tag}.json")


def window(system, n, ic, m):
    u = uname(system, n, ic)
    out = path(u, f"gbt_w{m}")
    if os.path.exists(out):
        return
    tr, va, te = RE.data(system, n, ic)
    X, y = RE.embed(tr, m); Xv, yv = RE.embed(va, m)
    GL.CUR["ck"] = path(u, f"gbt_fits_m{m}")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    _, v, s = GL.m_gbt_resumable(X, y, Xv, yv)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out + ".tmp", "w") as fh:
        dump(dict(val_mse=v, settings=s), fh)
    os.replace(out + ".tmp", out)
    print(f"gbt {system} {n} {ic}: window {m} val {v:.3e} {s}", flush=True)


def finish(system, n, ic):
    u = uname(system, n, ic)
    rec = {}
    # windows recorded elsewhere (another machine's run_extra checkpoint, same LightGBM and NumPy versions, checked
    # identical on window 1): results/imported/<unit>__gbt.json; windows fitted here take precedence
    imp = os.path.join(RE.OUT, "imported", f"{u}__gbt.json")
    if os.path.exists(imp):
        rec.update(json.load(open(imp)))
    for m in range(1, MMAX + 1):
        f = path(u, f"gbt_w{m}")
        if os.path.exists(f):
            rec[str(m)] = json.load(open(f))
    best, fails, stop = None, 0, None                # the stopping rule must end inside the recorded windows
    for m in range(1, RE.MMAX + 1):
        if str(m) not in rec:
            break
        v = rec[str(m)]["val_mse"]
        if best is None or v < best:
            best, fails = v, 0
        else:
            fails += 1
            if fails >= RE.PATIENCE:
                stop = m; break
    if stop is None and len(rec) < RE.MMAX:
        sys.exit(f"windows 1..{len(rec)} recorded; the search has not stopped yet: fit more windows first")
    with open(path(u, "gbt"), "w") as fh:
        dump(rec, fh)

    def method(X, y, Xv, yv):                        # the refit of the chosen window replays its own fits
        GL.CUR["ck"] = path(u, f"gbt_fits_m{X.shape[1]}")
        return GL.m_gbt_resumable(X, y, Xv, yv)
    RE.METHODS["gbt"] = method
    RE.unit("gbt", system, n, ic)


def all_windows(system, n, ic, workers):
    u = uname(system, n, ic)
    os.makedirs(os.path.join(RE.OUT, "logs"), exist_ok=True)
    todo = [m for m in range(1, MMAX + 1) if not os.path.exists(path(u, f"gbt_w{m}"))]
    running = []
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", PYTHONWARNINGS="ignore")
    while todo or running:
        while todo and len(running) < workers:
            m = todo.pop(0)
            fh = open(os.path.join(RE.OUT, "logs", f"{u}__gbt_w{m}.log"), "a")
            running.append((subprocess.Popen([sys.executable, __file__, "window", system, str(n), str(ic), str(m)],
                                             stdout=fh, stderr=subprocess.STDOUT, env=env), fh, m))
            print(time.strftime("%H:%M"), "start window", m, flush=True)
        time.sleep(10)
        for p, fh, m in list(running):
            if p.poll() is not None:
                fh.close(); running.remove((p, fh, m))
                print(time.strftime("%H:%M"), "window", m, "exit", p.returncode, flush=True)
    finish(system, n, ic)


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "window":
        window(a[1], int(a[2]), int(a[3]), int(a[4]))
    elif a[0] == "finish":
        finish(a[1], int(a[2]), int(a[3]))
    else:
        all_windows(a[1], int(a[2]), int(a[3]), int(a[4]) if len(a) > 4 else MMAX)
