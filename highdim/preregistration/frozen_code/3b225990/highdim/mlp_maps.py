"""Neural-network baseline on the selected delays (generalised maps, n = 10^4): a fully connected network (3 hidden
layers), activation ReLU or tanh and width 64 or 256 chosen on validation; float64, full-batch Adam (4000 steps,
cosine-decayed learning rate from 1e-3), then L-BFGS (500 iterations); the checkpoint with the lowest validation MSE.
Inputs standardised. Same delays as HD-CGS (delay selection, ladder.select_lags).
    python highdim/mlp_maps.py <kind> <d> <ic> [<ic> ...]"""
import os, sys, json, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np
import torch
import ladder as L, gen_maps

torch.set_num_threads(1)
torch.set_default_dtype(torch.float64)
OUT = os.path.join(HERE, "results", "mlp.jsonl")


def make(n_in, width, act):
    A = torch.nn.ReLU if act == "relu" else torch.nn.Tanh
    return torch.nn.Sequential(torch.nn.Linear(n_in, width), A(), torch.nn.Linear(width, width), A(),
                               torch.nn.Linear(width, width), A(), torch.nn.Linear(width, 1))


def train(X, y, Xv, yv, width, act, seed=0):
    torch.manual_seed(seed)
    net = make(X.shape[1], width, act)
    X, y, Xv, yv = (torch.tensor(a) for a in (X, y.reshape(-1, 1), Xv, yv.reshape(-1, 1)))
    best = (np.inf, None)

    def check():
        nonlocal best
        with torch.no_grad():
            v = float(torch.mean((net(Xv) - yv) ** 2))
        if v < best[0]:
            best = (v, {k: t.clone() for k, t in net.state_dict().items()})
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 4000)
    for it in range(4000):
        opt.zero_grad(); loss = torch.mean((net(X) - y) ** 2); loss.backward(); opt.step(); sch.step()
        if it % 100 == 99:
            check()
    lb = torch.optim.LBFGS(net.parameters(), max_iter=500, line_search_fn="strong_wolfe", tolerance_grad=1e-14, tolerance_change=1e-16)

    def closure():
        lb.zero_grad(); l_ = torch.mean((net(X) - y) ** 2); l_.backward(); return l_
    try:
        lb.step(closure)
    except Exception:
        pass
    check()
    net.load_state_dict(best[1])
    return best[0], net


class MLPOnLags:
    def __init__(self, net, lags, mu, sd):
        self.net, self.lags, self.mu, self.sd, self.m = net, lags, mu, sd, max(lags) + 1

    def predict(self, H):
        Z = (np.atleast_2d(H)[:, self.lags] - self.mu) / self.sd
        with torch.no_grad():
            return self.net(torch.tensor(Z)).numpy().reshape(-1)


if __name__ == "__main__":
    kind, d = sys.argv[1], int(sys.argv[2])
    if d + 5 > L.LMAX:
        L.LMAX, L.T0 = d + 5, d + 20
        import run_learning_curve as RLC
        RLC.HIST = max(RLC.HIST, L.LMAX)
    for ic in map(int, sys.argv[3:]):
        tr, va, te = gen_maps.load(kind, d, ic)
        tr, va = tr[:10_000], va[:2500]
        lags = L.select_lags(tr, va)
        t, tv = np.arange(L.LMAX, len(tr) - 1), np.arange(L.LMAX, len(va) - 1)
        X, Xv = L.lagged(tr, lags, t), L.lagged(va, lags, tv)
        mu, sd = X.mean(0), X.std(0)
        t0 = time.time()
        best = None
        for act in ("relu", "tanh"):
            for width in (64, 256):
                v, net = train((X - mu) / sd, tr[t + 1], (Xv - mu) / sd, va[tv + 1], width, act)
                print(f"    {act} {width}: val {v:.3e}", flush=True)
                if best is None or v < best[0]:
                    best = (v, net, act, width)
        res = dict(kind=kind, d=d, ic=ic, n=10_000, lags=lags, act=best[2], width=best[3], val=best[0], seconds=time.time() - t0,
                   **L.score(MLPOnLags(best[1], lags, mu, sd), te))
        print(f"MLP {kind} d={d} ic={ic} lags {lags} {best[2]} {best[3]}: test {res['mse']:.2e} 5-step {res['unexpl5']:.2e}", flush=True)
        with open(OUT, "a") as fh:
            fh.write(json.dumps(res) + "\n")
