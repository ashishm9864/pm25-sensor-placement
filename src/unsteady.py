"""
Unsteady (time-dependent) transport driven by real hourly ERA5 winds (version-1 add-on).

    dc/dt + v(t) . grad c - kappa lap c + lam c = s(x),   c(t0) = 0,

on the 10 km city embedded in a 40 km periodic box. The wind is piecewise constant, one ERA5 value
per hour; each hour is split into substeps of 10 minutes (more if a plume could otherwise travel
more than PAD_KM / 3 within one substep). A substep advances the advection-diffusion-decay
part exactly in Fourier space (constant coefficients, constant source):

    c_hat <- exp(-A dt) c_hat + (1 - exp(-A dt)) / A * s_hat,   A = i k.v + kappa |k|^2 + lam,

and between substeps a sponge layer outside the city multiplies c by exp(-lam_s(x) dt), so plumes
that leave the city are absorbed instead of wrapping round the periodic box. With a constant wind
the solution converges to the steady open-boundary solution (pde_solver.GreenSolver); the test
suite checks this. A map is the concentration at the end of the last hour of a wind history long
enough for the initial condition to be forgotten: 6 h at lam = 1/h (e^-6 = 0.25% left), 18 h at
lam = 0.25/h (e^-4.5 = 1.1% left).
"""
from __future__ import annotations

import numpy as np
from scipy import fft as sfft

from pde_solver import Grid

HOURS = 6
PAD_KM = 15.0
SPONGE_START_KM, SPONGE_FULL_KM, SPONGE_RATE = 1.5, 6.0, 30.0     # km outside the city, km, 1/h


class UnsteadySolver:
    def __init__(self, kappa: float, lam: float, grid: Grid = Grid(), pad_km: float = PAD_KM):
        self.grid, self.kappa, self.lam = grid, kappa, lam
        h, n = grid.h, grid.n
        self.pad = int(round(pad_km / h))
        self.N = n + 2 * self.pad
        k = 2 * np.pi * sfft.fftfreq(self.N, d=h)
        kr = 2 * np.pi * sfft.rfftfreq(self.N, d=h)
        self.KX, self.KY = np.meshgrid(k, kr, indexing="ij")             # axis 0 = x, axis 1 = y
        self.diff = kappa * (self.KX**2 + self.KY**2) + lam
        # sponge: distance (km) of every padded cell from the city square
        c = (np.arange(self.N) - self.pad + 0.5) * h                     # cell centres, city = [0, L]
        dx = np.maximum(np.maximum(-c, c - grid.L), 0.0)
        d = np.hypot(dx[:, None], dx[None, :])
        ramp = np.clip((d - SPONGE_START_KM) / (SPONGE_FULL_KM - SPONGE_START_KM), 0, 1)
        self.sponge_rate = SPONGE_RATE * ramp**2
        self.city = (slice(self.pad, self.pad + n), slice(self.pad, self.pad + n))

    def _n_sub(self, speed):
        return max(6, int(np.ceil(speed * 1.0 / (self.pad * self.grid.h / 3.0))))

    def run(self, s: np.ndarray, winds: np.ndarray) -> np.ndarray:
        """s: (n, n) source in the city; winds: (H, 2) hourly (vx, vy) in km/h, oldest first.
        Returns the (n, n) concentration at the end of the last hour."""
        S = np.zeros((self.N, self.N))
        S[self.city] = s
        s_hat = sfft.rfft2(S)
        c = np.zeros((self.N, self.N))
        for vx, vy in winds:
            ns = self._n_sub(np.hypot(vx, vy))
            dt = 1.0 / ns
            A = 1j * (self.KX * vx + self.KY * vy) + self.diff
            E = np.exp(-A * dt)
            F = (1 - E) / A * s_hat
            damp = np.exp(-self.sponge_rate * dt)
            for _ in range(ns):
                c = sfft.irfft2(E * sfft.rfft2(c) + F, s=(self.N, self.N))
                c *= damp
        return c[self.city]


def hourly_wind_vectors(df):
    """(T, 2) hourly (vx, vy) in km/h toward which the air moves, from ERA5 'from' direction and speed."""
    th = np.radians(df.dir_from_deg.to_numpy())
    U = df.speed_kmh.to_numpy()
    return np.stack([-U * np.sin(th), -U * np.cos(th)], 1)


def rotate(w, deg):
    """Rotate wind vectors (..., 2) by deg degrees clockwise (a wind from 300 deg becomes one from 300 + deg)."""
    a = np.radians(deg)
    vx, vy = w[..., 0], w[..., 1]
    return np.stack([vx * np.cos(a) + vy * np.sin(a), -vx * np.sin(a) + vy * np.cos(a)], -1)
