"""Sabra shell model of turbulence (L'vov et al. 1998): Navier-Stokes reduced to complex shell velocities u_n at
wavenumbers k_n = k0 2^n, each coupled to its two nearest neighbours in scale on either side:
  du_n/dt = i (a k_{n+1} u_{n+2} u*_{n+1} + b k_n u_{n+1} u*_{n-1} - c k_{n-1} u_{n-1} u_{n-2}) - nu k_n^2 u_n + f_n
with a = 1, b = c = -1/2 (energy and helicity conserved by the nonlinearity), forcing on shell 1.
Integrated with an integrating-factor RK4 (the viscous term exactly), numba-compiled; float64.

    python highdim/shell.py check          # a short run: energy spectrum and time scales
"""
import os, sys, time
import numpy as np
from numba import njit

N, K0, NU, DT = 16, 1.0, 1e-6, 1e-3
A, B, C = 1.0, -0.5, -0.5
F1 = 5e-3 * (1 + 1j)
KN = K0 * 2.0 ** np.arange(N)


@njit(cache=True)
def nonlin(u, k):
    n = len(u)
    out = np.zeros(n, np.complex128)
    for j in range(n):
        s = 0j
        if j + 2 < n:
            s += A * k[j + 1] * u[j + 2] * np.conj(u[j + 1])
        if 1 <= j and j + 1 < n:
            s += B * k[j] * u[j + 1] * np.conj(u[j - 1])
        if j >= 2:
            s -= C * k[j - 1] * u[j - 1] * u[j - 2]
        out[j] = 1j * s
    return out


@njit(cache=True)
def run(u0, steps, every, k, nu, dt, f1):
    """Integrating-factor RK4; returns states every `every` steps."""
    n = len(u0)
    E = np.exp(-nu * k * k * dt); E2 = np.exp(-nu * k * k * dt / 2)
    f = np.zeros(n, np.complex128); f[1] = f1
    out = np.empty((steps // every, n), np.complex128)
    u = u0.copy()
    for s in range(steps):
        k1 = nonlin(u, k) + f
        a = E2 * (u + 0.5 * dt * k1)
        k2 = nonlin(a, k) + f
        b = E2 * u + 0.5 * dt * k2
        k3 = nonlin(b, k) + f
        c = E * u + dt * E2 * k3
        k4 = nonlin(c, k) + f
        u = E * u + dt / 6 * (E * k1 + 2 * E2 * (k2 + k3) + k4)
        if (s + 1) % every == 0:
            out[(s + 1) // every - 1] = u
    return out


def generate(seed, T_transient=2_000.0, T=2_000.0, every=10):
    rng = np.random.default_rng(seed)
    u0 = 1e-3 * (rng.standard_normal(N) + 1j * rng.standard_normal(N)) * KN ** (-1 / 3)
    warm = run(u0, int(T_transient / DT), int(T_transient / DT), KN, NU, DT, F1)[-1]
    return run(warm, int(T / DT), every, KN, NU, DT, F1)


if __name__ == "__main__":
    t0 = time.time()
    U = generate(0, T_transient=500.0, T=500.0)
    E = (np.abs(U) ** 2).mean(0)
    print(f"{len(U)} samples (dt_sample = {10 * DT}) in {time.time() - t0:.0f} s; finite: {np.isfinite(U).all()}")
    print("shell k_n   <|u_n|^2>   local slope of log<|u|^2> vs log k (K41: -2/3)   eddy time 1/(k|u|)")
    for n in range(N):
        sl = np.log(E[min(n + 1, N - 1)] / E[max(n - 1, 0)]) / np.log(KN[min(n + 1, N - 1)] / KN[max(n - 1, 0)])
        print(f"{n:2d} {KN[n]:8.0f}  {E[n]:.3e}  {sl:6.2f}   {1 / (KN[n] * np.sqrt(E[n])):.3e}")
