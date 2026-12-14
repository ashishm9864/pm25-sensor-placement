"""
The synthetic city: emission inventory, wind regimes and map generation (one source of truth for
every experiment).

A map is the steady open-boundary ADR solution (pde_solver.GreenSolver) for
  * two fixed hotspots (industrial area at (3, 4) km, highway junction at (7, 6) km),
  * three hotspots at random positions,
  * a weak uniform area source (residential / diffuse emissions),
  * one wind drawn from a seasonal wind rose (data_real.WindRose),
and one city-wide relative humidity drawn from the same season (for the sensor model).

Units: km, h, concentration in arbitrary units (a.u.). Defaults: kappa = 0.2 km^2/h (about 56 m^2/s,
a typical urban horizontal eddy diffusivity), lam = 1 /h (lumped removal plus ventilation).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from pde_solver import Grid, GreenSolver

FIXED_HOTSPOTS = ((3.0, 4.0), (7.0, 6.0))
SOURCE_WIDTH = 0.3


@dataclass
class Emissions:
    """Emission inventory. ``drop_fixed`` removes fixed hotspots (used for misspecified surrogates)."""
    n_random: int = 3
    strength: tuple = (0.5, 2.0)
    area: tuple = (0.02, 0.06)          # uniform area source strength range
    drop_fixed: tuple = ()
    hotspots: tuple = FIXED_HOTSPOTS    # positions (km) of the fixed hotspots (moved for the transfer test)

    def draw(self, grid: Grid, rng: np.random.Generator) -> np.ndarray:
        X, Y = grid.mesh()

        def blob(x0, y0):
            return np.exp(-((X - x0) ** 2 + (Y - y0) ** 2) / (2 * SOURCE_WIDTH**2))

        s = np.zeros((grid.n, grid.n))
        for k, (x0, y0) in enumerate(self.hotspots):
            a = rng.uniform(*self.strength)          # always drawn, so random streams stay aligned
            if k not in self.drop_fixed:
                s += a * blob(x0, y0)
        for _ in range(self.n_random):
            a = rng.uniform(*self.strength)
            s += a * blob(*rng.uniform(0.5, grid.L - 0.5, 2))
        s += rng.uniform(*self.area)
        return s


@dataclass
class Regime:
    """A weather regime: a wind rose and a humidity sample (fractions), plus the physics used."""
    name: str
    rose: object                         # data_real.WindRose
    rh: np.ndarray
    kappa: float = 0.2
    lam: float = 1.0
    emissions: Emissions = field(default_factory=Emissions)


class City:
    def __init__(self, grid: Grid = Grid()):
        self.grid = grid
        self._solvers: dict = {}

    def solver(self, kappa, lam) -> GreenSolver:
        key = (kappa, lam)
        if key not in self._solvers:
            self._solvers[key] = GreenSolver(self.grid, kappa, lam)
        return self._solvers[key]

    def maps(self, regime: Regime, n_maps: int, rng: np.random.Generator):
        """Returns X (N, n_maps) concentrations, winds (n_maps, 2) km/h, rh (n_maps,)."""
        vx, vy = regime.rose.sample(n_maps, rng)
        rh = rng.choice(regime.rh, size=n_maps)
        solver = self.solver(regime.kappa, regime.lam)
        X = np.empty((self.grid.n * self.grid.n, n_maps))
        S = np.empty_like(X)
        for j in range(n_maps):
            s = regime.emissions.draw(self.grid, rng)
            S[:, j] = s.ravel()
            X[:, j] = solver.solve(s, vx[j], vy[j]).ravel()
        return X, np.stack([vx, vy], 1), rh, S
