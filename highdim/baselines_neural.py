"""Two current high-dimensional forecasters on HD-CGS's units, on a GPU.

  fno <ks|l96|cml32|cml64> <seed>    a Fourier neural operator (Li et al. 2021), 1-D and periodic, trained on the unit's
                                    training series; width, modes and loss (one step or five unrolled steps) chosen on
                                    the mean valid time of closed-loop validation forecasts
  panda <unit>                      Panda (Lai, Bao & Gilpin, ICLR 2026; GilpinLab/panda-72M) zero-shot, every state
                                    coordinate a channel: flows ks5 ks6 l96_5 l96_6 sabra5 sabra6, lattices cml32 cml64,
                                    maps lozi10 lozi20 lozi100 henon10 henon20 henon100 mg100 (the noise-gated pool's noise-free map units)

    python highdim/baselines_neural.py fno ks 5        -> highdim/results/baselines_neural.jsonl (or $EXT6_OUT)
"""
import os as _os, sys as _sys
_sys.path += [_os.path.normpath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", _d)) for _d in ('src',)]
import json, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path[:0] = [HERE, REPO, os.path.join(REPO, "prototypes"), os.path.join(REPO, "probes")]
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import numpy as np

OUT = os.environ.get("EXT6_OUT") or os.path.join(HERE, "results", "baselines_neural.jsonl")
QUICK = os.environ.get("EXT6_QUICK") == "1"          # a smoke test with tiny budgets; never used for results
N_VAL_FC, VAL_LT = (4, 3.0) if QUICK else (20, 20.0)


def write(res):
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "a") as fh:
        fh.write(json.dumps(res) + "\n")


def lattice_data(name, seed):
    """(training series (T, d), tests (40, T, d) float32, lambda per step) of a flow or a lattice unit."""
    if name in ("ks", "l96", "sabra"):
        import baselines_hd_flows
        tr, tests, lam, _, _ = baselines_hd_flows.flow_data(name, seed)
        return tr, tests, lam
    import lattice_confirm as LC
    d = int(name[3:])
    tr, tests = LC.load(d, seed)
    for l in open(os.path.join(HERE, "results", "lattice_confirm.jsonl")):
        r = json.loads(l)
        if (r["d"], r["seed"]) == (d, seed):
            return tr, tests, r["lambda_per_step"]
    raise SystemExit(f"no lattice_confirm row for d={d} seed={seed}")


# ====================================================================== Fourier neural operator
GRID_FNO = {"ks": dict(width=(32, 64), modes=(16, 32, 64)), "l96": dict(width=(32, 64), modes=(8, 16)),
            "cml32": dict(width=(32, 64), modes=(8, 16)), "cml64": dict(width=(32, 64), modes=(16, 32))}
LOSSES = ("one-step", "unrolled-5")
EPOCHS, PATIENCE, BATCH, LR = (3, 2, 64, 1e-3) if QUICK else (200, 20, 64, 1e-3)


def make_fno(width, modes, layers=4):
    import torch, torch.nn as nn

    class Spectral(nn.Module):
        def __init__(self, c, m):
            super().__init__()
            self.m = m
            self.w = nn.Parameter(torch.randn(c, c, m, dtype=torch.cfloat) / (c * c))

        def forward(self, x):                                  # (B, c, N)
            X = torch.fft.rfft(x)
            m = min(self.m, X.shape[-1])
            Y = torch.zeros_like(X)
            Y[..., :m] = torch.einsum("bim,iom->bom", X[..., :m], self.w[..., :m])
            return torch.fft.irfft(Y, n=x.shape[-1])

    class FNO(nn.Module):
        def __init__(self):
            super().__init__()
            self.lift = nn.Conv1d(1, width, 1)
            self.spec = nn.ModuleList([Spectral(width, modes) for _ in range(layers)])
            self.loc = nn.ModuleList([nn.Conv1d(width, width, 1) for _ in range(layers)])
            self.proj = nn.Sequential(nn.Conv1d(width, 2 * width, 1), nn.GELU(), nn.Conv1d(2 * width, 1, 1))

        def forward(self, u):                                  # (B, N) -> increment (B, N)
            x = self.lift(u[:, None])
            for i, (s, l) in enumerate(zip(self.spec, self.loc)):
                x = s(x) + l(x)
                if i < len(self.spec) - 1:
                    x = nn.functional.gelu(x)
            return self.proj(x)[:, 0]
    return FNO()


def run_fno(name, seed):
    import torch
    from vpt_eval import vpt
    import baselines_hd_flows
    t0 = time.time()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(0)
    tr, tests, lam = lattice_data(name, seed)
    n_tr = int(0.9 * len(tr))
    mu, sd = float(tr[:n_tr].mean()), float(tr[:n_tr].std())
    Z = torch.tensor((tr - mu) / sd, dtype=torch.float32, device=dev)
    dsd = float(((tr[1:n_tr] - tr[:n_tr - 1]) / sd).std())    # increments are learned in units of their spread
    spl = 1.0 / lam
    n_steps = int(np.ceil(VAL_LT * spl))
    vst = np.linspace(n_tr, len(tr) - n_steps - 2, N_VAL_FC).astype(int)

    def stepper(model):
        def step(x):                                           # numpy (B, N) -> (B, N)
            with torch.no_grad():
                u = torch.tensor((np.asarray(x, np.float64) - mu) / sd, dtype=torch.float32, device=dev)
                u = u + dsd * model(u)
                return u.double().cpu().numpy() * sd + mu
        return step

    def val_vt(model):
        st = stepper(model)
        x = tr[vst].copy(); pred = np.empty((len(vst), n_steps, tr.shape[1]))
        with np.errstate(all="ignore"):
            for s in range(n_steps):
                x = st(x).astype(np.float32).astype(np.float64); x = np.where(np.isfinite(x), np.clip(x, -1e6, 1e6), 0.0)
                pred[:, s] = x
        true = np.stack([tr[v + 1:v + 1 + n_steps] for v in vst])
        return float(baselines_hd_flows.valid_time(pred, true, float(tr[:n_tr].std()), spl).mean())

    grid, fits = [], []
    g = GRID_FNO[name]
    for width in g["width"]:
        for modes in g["modes"]:
            for loss in LOSSES:
                K = 5 if loss == "unrolled-5" else 1
                model = make_fno(width, modes).to(dev)
                opt = torch.optim.Adam(model.parameters(), lr=LR)
                sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, EPOCHS)
                idx_tr = np.arange(0, n_tr - K - 1)
                idx_va = np.arange(n_tr, len(tr) - K - 1)
                rng = np.random.default_rng(0)
                iva = rng.choice(idx_va, min(4000, len(idx_va)), replace=False)
                best, bad, best_state = float("inf"), 0, None
                for ep in range(EPOCHS):
                    model.train()
                    per = rng.permutation(idx_tr)[: (2000 if QUICK else len(idx_tr))]
                    for i in range(0, len(per), BATCH):
                        b = torch.tensor(per[i:i + BATCH], device=dev)
                        u, l_ = Z[b], 0.0
                        for k in range(K):
                            u = u + dsd * model(u)
                            l_ = l_ + torch.mean((u - Z[b + k + 1]) ** 2)
                        opt.zero_grad(); (l_ / K).backward(); opt.step()
                    sch.step()
                    model.eval()
                    with torch.no_grad():
                        b = torch.tensor(iva, device=dev)
                        v = float(torch.mean((Z[b] + dsd * model(Z[b]) - Z[b + 1]) ** 2))
                    if v < best:
                        best, bad = v, 0
                        best_state = {k_: t.detach().clone() for k_, t in model.state_dict().items()}
                    else:
                        bad += 1
                        if bad >= PATIENCE:
                            break
                model.load_state_dict(best_state); model.eval()
                vt = val_vt(model)
                grid.append(dict(width=width, modes=modes, loss=loss, val_one_step=best, val_vt=vt, epochs=ep + 1))
                print(f"  fno {name} {seed} width {width} modes {modes} {loss}: validation one-step {best:.3e}, valid time {vt:.2f}", flush=True)
                fits.append((vt, model, grid[-1]))
    vt, model, cfg = max(fits, key=lambda f: f[0])
    st = stepper(model)
    te = tests.astype(np.float64); Xt, Yt = te[:, :-1].reshape(-1, te.shape[-1]), te[:, 1:].reshape(-1, te.shape[-1])
    with np.errstate(all="ignore"):
        one = float(np.mean((st(Xt[::10]) - Yt[::10]) ** 2))
        vv = vpt(lambda s: st(s.astype(np.float64)), tests, lam, 1.0)
    print(f"EXT6 fno {name} seed {seed}: {cfg}; one-step {one:.2e}, VPT {vv['mean']:.2f}", flush=True)
    write(dict(part="fno", unit=name, seed=seed, chosen=cfg, grid=grid, fno=dict(test_mse=one, vpt=vv), lambda_per_step=lam,
               device=str(dev), seconds=time.time() - t0))


# ====================================================================== Panda zero-shot
PANDA_COMMIT = "c229e7c8c49cbe294458c44160248bb17856a715"
FLOWS = {"ks5": ("ks", 5), "ks6": ("ks", 6), "l96_5": ("l96", 5), "l96_6": ("l96", 6), "sabra5": ("sabra", 5),
         "sabra6": ("sabra", 6), "cml32": ("cml32", 1), "cml64": ("cml64", 1)}
MAPS = {"lozi10": ("lozi", 10), "lozi20": ("lozi", 20), "lozi100": ("lozi", 100), "henon10": ("henon", 10),
        "henon20": ("henon", 20), "henon100": ("henon", 100), "mg100": ("mg", 100)}


def run_panda(unit):
    import torch
    from panda.patchtst.pipeline import PatchTSTPipeline
    import baselines_hd_flows
    t0 = time.time()
    pipe = PatchTSTPipeline.from_pretrained(mode="predict", pretrain_path="GilpinLab/panda-72M",
                                            device_map="cuda" if torch.cuda.is_available() else "cpu")
    L = int(pipe.model.config.context_length)

    def forecast(ctx, P):                                      # ctx (B, L, C) -> (B, P, C), the median over samples
        out = []
        for k in range(0, len(ctx), 32 if ctx.shape[-1] > 64 else 128):
            c = torch.tensor(ctx[k:k + (32 if ctx.shape[-1] > 64 else 128)], dtype=torch.float32)
            p = pipe.predict(c.to(pipe.device), P, limit_prediction_length=False, sliding_context=True, verbose=False)
            out.append(p[:, :, :P, :].median(dim=1).values.float().cpu().numpy())
        return np.concatenate(out).astype(np.float64)
    res = dict(part="panda", unit=unit, context_length=L, panda_commit=PANDA_COMMIT)
    if unit in FLOWS:
        name, seed = FLOWS[unit]
        tr, tests, lam = lattice_data(name, seed)
        te = tests.astype(np.float64)
        nt, T, d = te.shape
        n = min(T - 1 - L, int(np.ceil(60.0 / lam)))           # at most 60 Lyapunov times after the context
        pos = np.arange(L, T - 1, max(1, (T - 1 - L) // 50))   # one step: about 50 positions per trajectory
        ctx = np.stack([te[j, p - L + 1:p + 1] for j in range(nt) for p in pos])
        p1 = forecast(ctx, 1)[:, 0]
        true1 = np.stack([te[j, p + 1] for j in range(nt) for p in pos])
        pred = forecast(te[:, :L], n)                          # closed loop from the context te[:, :L]
        vt = baselines_hd_flows.valid_time(pred, te[:, L:L + n], float(te[:, L:].reshape(-1, d).std()), 1.0 / lam)
        res.update(kind="flow", seed=seed, lambda_per_step=lam, vpt_start=L, test_mse=float(np.mean((p1 - true1) ** 2)),
                   vpt=dict(mean=float(vt.mean()), std=float(vt.std()), median=float(np.median(vt)), n_traj=nt, eps=0.5,
                            per_traj=vt.tolist(), horizon_steps=n))
        print(f"EXT6 panda {unit}: one-step {res['test_mse']:.2e}, VPT {res['vpt']['mean']:.2f}", flush=True)
    else:
        import hd_base as C
        kind, d = MAPS[unit]
        Lm = C.setup_map(kind, d)
        _, _, te = C.load_map(kind, d, 30)
        t = np.arange(max(L, Lm.T0), len(te) - 1)[::5]         # every fifth target with a full context
        p1 = forecast(np.stack([te[k - L + 1:k + 1] for k in t])[:, :, None], 1)[:, 0, 0]
        res.update(kind="map", map=kind, d=d, ic=30, test_mse=float(np.mean((p1 - te[t + 1]) ** 2)), targets=int(len(t)))
        print(f"EXT6 panda {unit}: one-step {res['test_mse']:.2e}", flush=True)
    res["seconds"] = time.time() - t0
    write(res)


if __name__ == "__main__":
    a = sys.argv[1:]
    if QUICK:
        OUT = os.path.join(os.environ.get("TMPDIR", "/tmp"), "ext6_quick.jsonl")
    if a[0] == "fno":
        run_fno(a[1], int(a[2]))
    elif a[0] == "panda":
        run_panda(a[1])
