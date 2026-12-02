"""Valid Prediction Time (VPT), matching PolyProp's definition (arXiv:2507.09652) so
numbers are directly comparable: e(t) = ||pred(t) - true(t)|| / sigma (sigma = std of the
true signal, pooled across all components), VPT_eps = first t where e(t) exceeds eps
(default eps=0.5), reported in Lyapunov-time units (dt / (1/lambda1) per step).
"""
import numpy as np


def vpt(step, test_trajs, lam, dt, eps=0.5):
    """step(state (N,d)) -> next_state (N,d), applied in closed loop (own-output feedback,
    matching run_benchmark_flows.py's rollout() convention).
    test_trajs: (n_traj, T, d) float32 ground-truth rollouts.
    Returns dict with the VPT distribution across trajectories, in Lyapunov times."""
    n_traj, T, d = test_trajs.shape
    sigma = test_trajs.reshape(-1, d).std()
    lyap_time = 1.0 / lam
    steps_per_lyap = lyap_time / dt

    state = test_trajs[:, 0, :].astype(np.float32)
    still_valid = np.ones(n_traj, dtype=bool)
    vpt_steps = np.full(n_traj, T - 1, dtype=np.int64)
    for t in range(1, T):
        with np.errstate(over="ignore", invalid="ignore"):
            state = step(state).astype(np.float32)
        finite = np.isfinite(state).all(axis=1)
        err = np.full(n_traj, np.inf)
        err[finite] = np.linalg.norm(
            (state[finite] - test_trajs[finite, t, :]).astype(np.float64), axis=1) / sigma
        # a diverged/non-finite rollout counts as a failure at this step, same as
        # exceeding the error threshold -- both mean the forecast is no longer valid.
        newly_invalid = still_valid & (err > eps)
        vpt_steps[newly_invalid] = t - 1
        still_valid &= ~newly_invalid
        state = np.where(finite[:, None], state, 0.0)  # keep array finite so step() doesn't choke
        if not still_valid.any():
            break
    vpt_lyap = vpt_steps / steps_per_lyap
    return dict(mean=float(vpt_lyap.mean()), std=float(vpt_lyap.std()),
                median=float(np.median(vpt_lyap)), n_traj=n_traj, eps=eps,
                per_traj=vpt_lyap.tolist())
