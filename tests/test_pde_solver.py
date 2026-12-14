"""Tests for src/pde_solver.py: open boundaries, conservation, and convergence of two independent solvers."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from pde_solver import (Grid, GreenSolver, fv_boundary_outflux, green_kernel,  # noqa: E402
                        solve_fv_upwind, solve_periodic)

KAPPA, LAM = 0.2, 1.0          # km^2/h, 1/h


def gaussian(grid, x0, y0, w):
    X, Y = grid.mesh()
    return np.exp(-((X - x0) ** 2 + (Y - y0) ** 2) / (2 * w * w))


def block_mean(a, f):
    n = a.shape[0] // f
    return a.reshape(n, f, n, f).mean(axis=(1, 3))


@pytest.mark.parametrize("vx,vy", [(0.0, 0.0), (10.0, 0.0), (-6.0, 8.0)])
def test_green_kernel_integrates_to_one_over_lambda(vx, vy):
    """Integrating the PDE over all space: integral of G = 1 / lam.

    The window must hold the plume: downwind, G decays like exp(-lam r / |v|), so a 60 km window
    keeps all but exp(-6) = 0.25 % of the mass at |v| = 10 km/h.
    """
    g = Grid(n=384, L=60.0)
    K = green_kernel(g, vx, vy, KAPPA, LAM)
    assert abs(K.sum() * g.h**2 * LAM - 1.0) < 0.005


def test_no_wraparound_open_boundary_vs_periodic_bug():
    """A plume leaving the east edge must not re-enter at the west edge (it did in the periodic solver)."""
    g = Grid(n=64, L=10.0)
    s = gaussian(g, 9.0, 5.0, 0.3)
    c_open = GreenSolver(g, KAPPA, LAM).solve(s, 10.0, 0.0)
    c_per = solve_periodic(s, g, 10.0, 0.0, KAPPA, LAM)
    west = g.centres < 2.0
    assert c_open[west].max() / c_open.max() < 1e-8
    assert c_per[west].max() / c_per.max() > 1e-2       # documents the v1/v2 bug


def test_fv_conserves_mass_exactly():
    """FV scheme: emissions = removal + boundary outflux, to round-off, for an oblique wind."""
    g = Grid(n=48, L=10.0)
    rng = np.random.default_rng(0)
    s = sum(rng.uniform(0.5, 2) * gaussian(g, *rng.uniform(1, 9, 2), 0.4) for _ in range(5))
    u, v = 7.0, -3.0
    c = solve_fv_upwind(s, g.h, u, v, KAPPA, LAM)
    emitted = s.sum() * g.h**2
    removed = LAM * c.sum() * g.h**2 + fv_boundary_outflux(c, g.h, u, v, KAPPA)
    assert abs(removed / emitted - 1.0) < 1e-10
    assert c.min() >= 0.0                                # upwind FV is monotone


def test_fv_converges_to_green_solution():
    """Independent check: first-order upwind FV on a padded domain converges to the exact solution."""
    u, v, w = 4.0, 2.0, 0.5
    ref_grid = Grid(n=128, L=10.0)
    ref = GreenSolver(ref_grid, KAPPA, LAM).solve(gaussian(ref_grid, 4.0, 5.0, w), u, v)
    ref32 = block_mean(ref, 4)
    errs = []
    for n_city in (32, 64, 128):                         # FV domain = city padded to 20 km
        pad = n_city // 2
        big = Grid(n=2 * n_city, L=20.0)
        s = gaussian(big, 4.0 + 5.0, 5.0 + 5.0, w)
        c = solve_fv_upwind(s, big.h, u, v, KAPPA, LAM)[pad:pad + n_city, pad:pad + n_city]
        errs.append(np.linalg.norm(block_mean(c, n_city // 32) - ref32) / np.linalg.norm(ref32))
    errs = np.array(errs)
    order = np.log2(errs[:-1] / errs[1:])
    assert np.all(np.diff(errs) < 0), errs
    assert order.min() > 0.7, (errs, order)               # first-order scheme
    assert errs[-1] < 0.1, errs


def test_green_solver_resolution_independent():
    """Production solver: halving the cell size changes the block-averaged field by < 2 %."""
    out = []
    for n in (64, 128):
        g = Grid(n=n, L=10.0)
        s = gaussian(g, 3.0, 4.0, 0.3) + 0.7 * gaussian(g, 7.0, 6.0, 0.3)
        c = GreenSolver(g, KAPPA, LAM).solve(s, 8.0, 5.0)
        out.append(c if n == 64 else block_mean(c, 2))
    assert np.linalg.norm(out[0] - out[1]) / np.linalg.norm(out[1]) < 0.02
