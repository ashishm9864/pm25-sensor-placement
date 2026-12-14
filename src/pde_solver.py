"""
Open-boundary solvers for the steady 2-D advection-diffusion-reaction (ADR) equation

        v . grad c  -  kappa * laplacian c  +  lam * c  =  s(x)        (units: km, h)

over a square city of side L discretised into n x n cells of size h = L / n.

Two independent solvers are provided:

1. ``GreenSolver`` (production).  For a constant wind v the free-space Green's function is known in
   closed form.  Substituting c = exp(v.x / 2 kappa) phi turns the operator into the modified
   Helmholtz operator, whose free-space solution is K0:

        G(x) = exp(v.x / (2 kappa)) K0(k |x|) / (2 pi kappa),
        k^2  = |v|^2 / (4 kappa^2) + lam / kappa.

   The concentration is the *linear* (zero-padded, never circular) convolution c = G * s, so the
   domain has no boundary at all: plumes leave the city and never come back, and there is no
   numerical diffusion.  The kernel is evaluated in log form with the exponentially scaled Bessel
   function k0e so that nothing overflows at high Peclet number, and it is averaged over sub-cells
   near the origin, where K0 has its (integrable) logarithmic singularity.

2. ``solve_fv_upwind`` (verification).  A conservative first-order upwind finite-volume scheme on an
   arbitrary rectangular grid with open boundaries: zero concentration on inflow faces and zero
   diffusive flux (zero gradient) on outflow faces.  It is used only in the tests, where it is shown
   to conserve mass exactly and to converge to the Green's-function solution as the grid is refined.

``solve_periodic`` reproduces the periodic FFT solver of preprint v1/v2 so that the tests can
document the wrap-around bug it had.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy.special import k0e


@dataclass(frozen=True)
class Grid:
    """Square city grid: n x n cells of side h = L / n (km). Cell centres at (i + 1/2) h."""
    n: int = 64
    L: float = 10.0

    @property
    def h(self) -> float:
        return self.L / self.n

    @property
    def centres(self) -> np.ndarray:
        return (np.arange(self.n) + 0.5) * self.h

    def mesh(self):
        """X, Y arrays of cell-centre coordinates, indexing 'ij' (axis 0 = x, axis 1 = y)."""
        return np.meshgrid(self.centres, self.centres, indexing="ij")


# ----------------------------------------------------------------------------------------------
# 1. Exact free-space solver (production)
# ----------------------------------------------------------------------------------------------
def log_green(dx, dy, vx, vy, kappa, lam):
    """log G at offsets (dx, dy) (km); dx, dy must not both be zero."""
    r = np.hypot(dx, dy)
    k = np.sqrt((vx * vx + vy * vy) / (4.0 * kappa * kappa) + lam / kappa)
    z = k * r
    # log K0(z) = log k0e(z) - z ; the drift term (v.x)/(2 kappa) never exceeds z in size.
    return (vx * dx + vy * dy) / (2.0 * kappa) + np.log(k0e(z)) - z - np.log(2.0 * np.pi * kappa)


def green_kernel(grid: Grid, vx: float, vy: float, kappa: float, lam: float,
                 sub: int = 4, near: int = 3, sub_near: int = 16):
    """
    Cell-averaged Green's function on all offsets needed for a linear convolution of an n x n
    source with an n x n output, laid out in FFT order on a (2n) x (2n) array.

    Every offset is averaged over sub x sub sub-cell midpoints (at high Peclet number the plume
    just downwind of a source is narrower than a cell, so point sampling would lose mass);
    offsets with |di|, |dj| <= ``near`` use a finer sub_near x sub_near average, since the
    origin cell holds K0's logarithmic singularity.
    """
    n, h = grid.n, grid.h
    off = np.arange(-(n - 1), n)                         # offsets -(n-1) .. (n-1)
    DI, DJ = np.meshgrid(off, off, indexing="ij")

    def cell_average(di, dj, m):
        t = (np.arange(m) + 0.5) / m - 0.5               # sub-cell midpoints in units of h (never 0)
        acc = np.zeros(np.shape(di))
        for tx in t:
            for ty in t:
                acc += np.exp(log_green((di + tx) * h, (dj + ty) * h, vx, vy, kappa, lam))
        return acc / (m * m)

    G = cell_average(DI, DJ, sub)
    c0 = n - 1
    sl = slice(c0 - near, c0 + near + 1)
    G[sl, sl] = cell_average(DI[sl, sl], DJ[sl, sl], sub_near)
    K = np.zeros((2 * n, 2 * n))
    K[np.mod(DI, 2 * n), np.mod(DJ, 2 * n)] = G          # offset index -> FFT position
    return K


class GreenSolver:
    """
    Exact open-boundary ADR solver by linear convolution with the free-space Green's function.

    Kernels are cached by (vx, vy) rounded to ``wind_round`` km/h, so a wind rose discretised into
    bins costs one kernel per bin.
    """

    def __init__(self, grid: Grid, kappa: float, lam: float, wind_round: float = 1e-6):
        self.grid, self.kappa, self.lam, self.wind_round = grid, kappa, lam, wind_round
        self._cache: dict = {}

    def kernel_hat(self, vx, vy):
        key = (round(vx / self.wind_round), round(vy / self.wind_round))
        if key not in self._cache:
            self._cache[key] = np.fft.rfft2(green_kernel(self.grid, vx, vy, self.kappa, self.lam))
        return self._cache[key]

    def solve(self, s: np.ndarray, vx: float, vy: float) -> np.ndarray:
        """Concentration on the n x n city for an n x n source array s (sources outside the city are zero)."""
        n, h = self.grid.n, self.grid.h
        S = np.zeros((2 * n, 2 * n))
        S[:n, :n] = s
        c = np.fft.irfft2(np.fft.rfft2(S) * self.kernel_hat(vx, vy), s=(2 * n, 2 * n))[:n, :n]
        return h * h * c


# ----------------------------------------------------------------------------------------------
# 2. Finite-volume upwind solver with open boundaries (verification)
# ----------------------------------------------------------------------------------------------
def fv_matrix(nx: int, ny: int, h: float, u: float, v: float, kappa: float, lam: float):
    """
    Sparse matrix A of the conservative first-order upwind FV discretisation, A c = s, with
    open boundaries: on an inflow face the outside concentration is 0 (advective flux 0, diffusive
    flux kappa c_P / h); on an outflow face the advective flux is (normal velocity) c_P and the
    diffusive flux is 0 (zero gradient). Cells are numbered k = i * ny + j (i along x).
    """
    N = nx * ny
    idx = np.arange(N).reshape(nx, ny)
    D = kappa / h**2
    diag = np.full(N, lam, dtype=float)
    rows, cols, vals = [], [], []

    def face(P, Q, vel):
        """Interior face between P (low side) and Q (high side), velocity vel in the +direction."""
        up, um = max(vel, 0.0) / h, min(vel, 0.0) / h
        np.add.at(diag, P, up + D)                        # P loses up*c_P, diffusion
        np.add.at(diag, Q, -um + D)                       # Q loses -um*c_Q
        rows.extend([P, Q, P, Q])
        cols.extend([Q, P, Q, P])
        vals.extend([np.full(P.size, um), np.full(P.size, -up), np.full(P.size, -D), np.full(P.size, -D)])

    face(idx[:-1, :].ravel(), idx[1:, :].ravel(), u)      # x-faces
    face(idx[:, :-1].ravel(), idx[:, 1:].ravel(), v)      # y-faces

    def boundary(cells, vn):
        """Boundary face of `cells` whose outward normal velocity is vn."""
        if vn > 0:   # outflow: advective flux out, zero diffusive flux
            np.add.at(diag, cells, vn / h)
        else:        # inflow: zero advective flux, Dirichlet 0 at one cell distance
            np.add.at(diag, cells, D)

    boundary(idx[-1, :], u)
    boundary(idx[0, :], -u)
    boundary(idx[:, -1], v)
    boundary(idx[:, 0], -v)
    A = sp.coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(N, N)).tocsr()
    return (A + sp.diags(diag)).tocsc()


def solve_fv_upwind(s: np.ndarray, h: float, u: float, v: float, kappa: float, lam: float) -> np.ndarray:
    nx, ny = s.shape
    return spla.spsolve(fv_matrix(nx, ny, h, u, v, kappa, lam), s.ravel()).reshape(nx, ny)


def fv_boundary_outflux(c: np.ndarray, h: float, u: float, v: float, kappa: float) -> float:
    """Total mass leaving through the boundary per unit time (consistent with fv_matrix)."""
    D_face = kappa / h                                    # diffusive flux per unit length per unit c

    def side(cells, vn):
        return h * np.sum(cells * (vn if vn > 0 else D_face))

    return side(c[-1, :], u) + side(c[0, :], -u) + side(c[:, -1], v) + side(c[:, 0], -v)


# ----------------------------------------------------------------------------------------------
# 3. The old periodic FFT solver (kept only to document the wrap-around bug)
# ----------------------------------------------------------------------------------------------
def solve_periodic(s: np.ndarray, grid: Grid, vx: float, vy: float, kappa: float, lam: float) -> np.ndarray:
    k = 2 * np.pi * np.fft.fftfreq(grid.n, d=grid.h)
    KX, KY = np.meshgrid(k, k, indexing="ij")
    return np.real(np.fft.ifft2(np.fft.fft2(s) / (1j * (vx * KX + vy * KY) + kappa * (KX**2 + KY**2) + lam)))
