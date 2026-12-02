"""Real comparison models for the Lorenz/Rossler benchmark (chaos_data_flows.py), trained
and evaluated with the exact same rollout methodology as GS-CN (run_benchmark_flows.py):

  - ESN: classic reservoir computing (Jaeger 2004, Pathak et al. 2017 for Lorenz-63) --
    fixed random reservoir, ridge-regression readout, teacher-forced training / closed-loop
    (own-output-feedback) rollout.
  - LSTM: standard recurrent forecaster, fixed window T -> next value.
  - LSTNet: CNN (local features) + GRU (long-range) + linear AR component, as cited in
    gscn_paper_arxiv.tex and used by Valle & Bruno as the strongest baseline on the
    discrete-map benchmark.

All three consume a fixed-length window of raw (float32) values and predict the next
value, matching GS-CN's F: R^m -> R map-learning setup so results are directly comparable
via run_benchmark_flows.py's r2()/rollout() functions.
"""
import numpy as np
import torch
import torch.nn as nn

torch.manual_seed(0)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")  # a GPU when there is one


def make_windows(s, T):
    """s ascending-time float32 array -> (X, y): X[i] = s[i:i+T] (oldest..newest), y[i] = s[i+T]."""
    from numpy.lib.stride_tricks import sliding_window_view
    W = sliding_window_view(s, T)
    X = W[:-1]
    y = s[T:]
    return X, y


# ---------------------------------------------------------------- ESN ----
class ESN:
    def __init__(self, n_res=400, spectral_radius=0.95, input_scale=1.0, leak=1.0,
                 density=0.05, ridge_alpha=1e-6, seed=0):
        rng = np.random.default_rng(seed)
        self.n_res, self.leak, self.ridge_alpha = n_res, leak, ridge_alpha
        self.w_in = (rng.uniform(-1, 1, n_res) * input_scale).astype(np.float64)
        W = rng.uniform(-1, 1, (n_res, n_res))
        W[rng.uniform(size=(n_res, n_res)) > density] = 0.0
        rho = np.max(np.abs(np.linalg.eigvals(W)))
        self.W = (W * (spectral_radius / rho)).astype(np.float64)

    def _normalize(self, s):
        return ((s - self.mu) / self.sd).astype(np.float64)

    def fit(self, train_s, washout=1000, ridge_alpha=None):
        self.mu, self.sd = float(train_s.mean()), float(train_s.std())
        u = self._normalize(train_s)
        r = np.zeros(self.n_res)
        states = np.empty((len(u) - 1 - washout, self.n_res))
        for t in range(len(u) - 1):
            r = (1 - self.leak) * r + self.leak * np.tanh(self.w_in * u[t] + self.W @ r)
            if t >= washout:
                states[t - washout] = r
        target = u[washout + 1:]
        Rb = np.c_[np.ones(len(states)), states]
        alpha = self.ridge_alpha if ridge_alpha is None else ridge_alpha
        A = Rb.T @ Rb + alpha * np.eye(Rb.shape[1])
        self.w_out = np.linalg.solve(A, Rb.T @ target)
        self.r_final = r
        return self

    def _batch_washout(self, hist_raw):
        """hist_raw: (N, m) raw values, column 0 = newest ... column m-1 = oldest.
        Runs a fresh (vectorised across N) reservoir from the oldest value forward
        (teacher-forced on the supplied window) and returns the final state + last input."""
        seq = hist_raw[:, ::-1]  # ascending time, (N, m)
        u = (seq - self.mu) / self.sd
        r = np.zeros((seq.shape[0], self.n_res))
        for t in range(seq.shape[1]):
            r = (1 - self.leak) * r + self.leak * np.tanh(u[:, t, None] * self.w_in[None, :] + r @ self.W.T)
        return r

    def step(self, hist_raw):
        r = self._batch_washout(hist_raw)
        Rb = np.c_[np.ones(len(r)), r]
        y_norm = Rb @ self.w_out
        return (y_norm * self.sd + self.mu).astype(np.float32)

    def predict_onestep(self, X_raw):  # X_raw: (N, m) same convention as gscn.embed's X (col0=newest)
        return self.step(X_raw)


# ---------------------------------------------------------- LSTM / LSTNet ----
class LSTMForecaster(nn.Module):
    def __init__(self, hidden=64, layers=1):
        super().__init__()
        self.lstm = nn.LSTM(1, hidden, layers, batch_first=True)
        self.head = nn.Linear(hidden, 1)

    def forward(self, x):  # x: (B, T) ascending time
        out, _ = self.lstm(x.unsqueeze(-1))
        return self.head(out[:, -1]).squeeze(-1)


class LSTNetForecaster(nn.Module):
    """CNN + GRU + linear-AR, per Lai et al. 2018 / gscn_paper_arxiv.tex:175."""
    def __init__(self, T, conv_channels=32, kernel=6, gru_hidden=64, ar_window=24):
        super().__init__()
        self.ar_window = min(ar_window, T)
        self.conv = nn.Conv1d(1, conv_channels, kernel)
        self.gru = nn.GRU(conv_channels, gru_hidden, batch_first=True)
        self.nl_head = nn.Linear(gru_hidden, 1)
        self.ar = nn.Linear(self.ar_window, 1)

    def forward(self, x):  # x: (B, T) ascending time
        c = torch.relu(self.conv(x.unsqueeze(1)))  # (B, C, T')
        out, _ = self.gru(c.transpose(1, 2))
        y_nl = self.nl_head(out[:, -1]).squeeze(-1)
        y_ar = self.ar(x[:, -self.ar_window:]).squeeze(-1)
        return y_nl + y_ar


def train_torch(model, Xtr, ytr, Xva, yva, mu, sd, epochs=4, batch=512, lr=1e-3, log=print):
    """Xtr/Xva raw float32 windows (ascending time); trains in normalised space, tracks
    best-val state_dict (mirrors gscn.train's best-checkpoint selection)."""
    model.to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    Xva_n = torch.as_tensor((Xva - mu) / sd, dtype=torch.float32, device=DEVICE)
    yva_n = torch.as_tensor((yva - mu) / sd, dtype=torch.float32, device=DEVICE)
    n = len(Xtr)
    best = (np.inf, None)
    step = 0
    for ep in range(epochs):
        perm = np.random.permutation(n)
        for i in range(0, n, batch):
            idx = perm[i:i + batch]
            xb = torch.as_tensor((Xtr[idx] - mu) / sd, dtype=torch.float32, device=DEVICE)
            yb = torch.as_tensor((ytr[idx] - mu) / sd, dtype=torch.float32, device=DEVICE)
            opt.zero_grad()
            loss = nn.functional.mse_loss(model(xb), yb)
            loss.backward()
            opt.step()
            step += 1
            if step % 500 == 0:
                model.eval()
                with torch.no_grad():
                    vmse = nn.functional.mse_loss(model(Xva_n), yva_n).item()
                model.train()
                log(f"    step {step:6d}  train MSE(norm)={loss.item():.3e}  val MSE(norm)={vmse:.3e}")
                if vmse < best[0]:
                    best = (vmse, {k: v.clone() for k, v in model.state_dict().items()})
    if best[1] is not None:
        model.load_state_dict(best[1])
    model.eval()
    return model


def torch_step_fn(model, mu, sd):
    def step(hist_raw):  # hist_raw (N, m): col0=newest..col m-1=oldest
        seq = hist_raw[:, ::-1].copy()  # ascending time
        x = torch.as_tensor((seq - mu) / sd, dtype=torch.float32, device=DEVICE)
        with torch.no_grad():
            y = model(x).cpu().numpy()
        return (y * sd + mu).astype(np.float32)
    return step
