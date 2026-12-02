"""Neural patches at the kinks, no splats there. The patch is the
part of state space whose nearest splat (of the composite's base-window model) has a hinge switched on -- where the
kink detector fired. Inside it a small ReLU network (float64; Adam then L-BFGS) predicts from the delay window, either
the target directly ("direct") or the composite's residual ("residual"); outside it the composite is unchanged. A ReLU
network represents piecewise-linear kinks exactly (|x| = relu(x) + relu(-x)). Each variant is kept only if it lowers
the validation MSE over the validation points inside the patch; the checkpoint with the lowest such MSE is used.

    python src/probe_nn_patch.py <composite pickle> <system> <n> <ic>
"""
import os as _os, sys as _sys
_sys.path += [_os.path.normpath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", _d)) for _d in ('src', 'experiments')]
import json, os, pickle, sys, time
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO); sys.path.insert(0, os.path.join(REPO, "probes")); sys.path.insert(0, os.path.join(REPO, "prototypes"))
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import __main__
import numpy as np
import torch
import budget_data
from probe_composite import WindowMix
from run_learning_curve import evaluate
__main__.WindowMix = WindowMix
torch.set_num_threads(1)
torch.set_default_dtype(torch.float64)
WIDTHS = (8, 32)
RESTARTS = 3
BAND = float(os.environ.get("PATCH_BAND", "inf"))  # half-width of the kink band in splat widths (inf: the hinged splats' whole regions)


def windows(s, t, m):
    return np.stack([s[t - j] for j in range(m)], 1)


class Patched:
    def __init__(self, mix, base, net, xm, xs, ys, mode):
        self.mix, self.base, self.net, self.xm, self.xs, self.ys, self.mode, self.m = mix, base, net, xm, xs, ys, mode, mix.m

    def inside(self, H):
        """Near a kink: the nearest splat has a hinge on and the query lies within BAND (in the splat's normalised
        coordinates) of one of its active hinge lines."""
        b = self.base
        idx, U, _ = b._coords(H[:, :b.m])
        j, u = idx[:, 0], U[:, 0]
        on = b.kon[j] > 0
        s = np.where(on, np.abs(np.einsum("nm,nhm->nh", u, b.kn[j]) - b.kc[j]), np.inf)
        return s.min(1) < BAND

    def predict(self, H):
        H = np.atleast_2d(np.asarray(H, float))
        out = self.mix.predict(H)
        s = self.inside(H)
        if s.any() and self.net is not None:
            with torch.no_grad():
                g = self.net(torch.from_numpy((H[s] - self.xm) / self.xs))[:, 0].numpy() * self.ys
            out[s] = g if self.mode == "direct" else out[s] + g
        return out


def train_patch(mix, base, X, y, Xv, yv, mode, width, log, restart=0):
    P = Patched(mix, base, None, 0, 1, 1, mode)
    s, sv = P.inside(X), P.inside(Xv)
    if s.sum() < 50 or sv.sum() < 10:
        return None, dict(points=int(s.sum()), val_points=int(sv.sum()))
    pb, pbv = mix.predict(X[s]), mix.predict(Xv[sv])
    tgt = y[s] if mode == "direct" else y[s] - pb
    xm, xs = X[s].mean(0), X[s].std(0) + 1e-12
    ym = 0.0
    ys = float(np.sqrt(np.mean(tgt ** 2))) or 1.0
    T = lambda a: torch.from_numpy(np.ascontiguousarray(a))
    Z, Zv, R = T((X[s] - xm) / xs), T((Xv[sv] - xm) / xs), T(tgt / ys)
    torch.manual_seed(restart)
    m = X.shape[1]
    net = torch.nn.Sequential(torch.nn.Linear(m, width), torch.nn.ReLU(), torch.nn.Linear(width, width), torch.nn.ReLU(),
                              torch.nn.Linear(width, 1))
    g = lambda q: net(q)[:, 0]
    plain = float(np.mean((pbv - yv[sv]) ** 2))
    best = dict(val=plain, state=None)

    def check():
        with torch.no_grad():
            pv = g(Zv).numpy() * ys
        v = float(np.mean(((pv if mode == "direct" else pbv + pv) - yv[sv]) ** 2))
        if v < best["val"]:
            best.update(val=v, state={k: q.clone() for k, q in net.state_dict().items()})

    opt = torch.optim.Adam(net.parameters(), lr=3e-3)
    for ep in range(300):
        perm = torch.randperm(len(Z))
        for b0 in range(0, len(Z), 256):
            b = perm[b0:b0 + 256]
            opt.zero_grad(); torch.mean((g(Z[b]) - R[b]) ** 2).backward(); opt.step()
        if ep % 50 == 49:
            check()
    lb = torch.optim.LBFGS(net.parameters(), lr=1, max_iter=200, history_size=50, line_search_fn="strong_wolfe",
                           tolerance_grad=0, tolerance_change=0)

    def closure():
        lb.zero_grad(); loss = torch.mean((g(Z) - R) ** 2); loss.backward(); return loss
    for _ in range(15):
        lb.step(closure); check()
    info = dict(points=int(s.sum()), val_points=int(sv.sum()), patch_val_plain=plain, patch_val=best["val"])
    if best["state"] is None:
        return None, info
    net.load_state_dict(best["state"])
    return Patched(mix, base, net, xm, xs, ys, mode), info


def score(f, te, va):
    t = np.arange(32, len(te) - 1)
    tv = np.arange(f.m, len(va) - 1)
    ev = evaluate(lambda H: f.predict(H[:, ::-1][:, :f.m]), te)
    return dict(val=float(np.mean((f.predict(windows(va, tv, f.m)) - va[tv + 1]) ** 2)),
                test=float(np.mean((f.predict(windows(te, t, f.m)) - te[t + 1]) ** 2)),
                test5=1 - ev["cum_r2"][4], test20=1 - ev["cum_r2"][19])


if __name__ == "__main__":
    path, system, n, ic = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
    mix, info = pickle.load(open(path, "rb"))
    tr, va, te = (a.astype(float) for a in budget_data.load(system, ic))
    tr, va = tr[:n], va[:max(250, n // 4)]
    base = mix.models[info["m_base"]]
    if not hasattr(base, "kon"):
        print(f"{system} n={n} ic{ic}: base model has no hinges -- no patch", flush=True)
        sys.exit()
    M = mix.m
    X, y = windows(tr, np.arange(M - 1, len(tr) - 1), M), tr[M:]
    Xv, yv = windows(va, np.arange(M - 1, len(va) - 1), M), va[M:]
    res = dict(system=system, n=n, ic=ic, composite=score(mix, te, va))
    print(f"{system} n={n} ic{ic} composite: " + "  ".join(f"{k} {v:.2e}" for k, v in res["composite"].items()), flush=True)
    for mode in ("direct", "residual"):
        for w in WIDTHS:
            t0 = time.time()
            pf, pinfo = None, {}
            for rs in range(RESTARTS):  # the restart with the lowest patch validation MSE
                q, qi = train_patch(mix, base, X, y, Xv, yv, mode, w, print, rs)
                if not pinfo or qi.get("patch_val", np.inf) < pinfo.get("patch_val", np.inf):
                    pf, pinfo = q, qi
            key = f"{mode} w{w}"
            res[key] = dict(pinfo, used=pf is not None, time=time.time() - t0, **(score(pf, te, va) if pf else {}))
            sc = "  ".join(f"{k} {res[key][k]:.2e}" for k in ("val", "test", "test5", "test20") if k in res[key])
            print(f"{system} n={n} ic{ic} patch {key}: used {pf is not None}, {pinfo.get('points')} train / "
                  f"{pinfo.get('val_points')} val points in patch, patch val {pinfo.get('patch_val_plain', float('nan')):.2e} -> "
                  f"{pinfo.get('patch_val', float('nan')):.2e}  {sc}", flush=True)
    open(os.path.join(REPO, "results", "improve", "nn_patch.jsonl"), "a").write(json.dumps(res, default=float) + "\n")
