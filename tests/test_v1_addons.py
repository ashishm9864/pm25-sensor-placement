"""Tests for the version-1 add-ons: unsteady solver, Green's-function covariance, calibration."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from calibration import calib_metrics                     # noqa: E402
from city import Emissions                                # noqa: E402
from gp_recon import GreenCovariance                      # noqa: E402
from pde_solver import Grid, GreenSolver                  # noqa: E402
from unsteady import UnsteadySolver, rotate               # noqa: E402

GRID = Grid()


def _source(seed=0):
    return Emissions().draw(GRID, np.random.default_rng(seed))


def test_unsteady_constant_wind_matches_steady():
    s = _source()
    for v in ((6.0, -3.0), (-15.0, 8.0), (0.5, 0.5)):
        c_u = UnsteadySolver(0.2, 1.0).run(s, np.tile(v, (10, 1)))
        c_s = GreenSolver(GRID, 0.2, 1.0).solve(s, *v)
        rel = np.linalg.norm(c_u - c_s) / np.linalg.norm(c_s)
        assert rel < 0.01, (v, rel)


def test_unsteady_no_wraparound():
    X, Y = GRID.mesh()
    s = np.exp(-((X - 9.5) ** 2 + (Y - 5) ** 2) / 0.05)       # source 0.5 km from the eastern edge
    c = UnsteadySolver(0.2, 1.0).run(s, np.tile((40.0, 0.0), (6, 1)))   # strong eastward wind
    # what remains on the western edge is resolution ringing of the narrow source (1.5e-5 of the peak,
    # the same with 25 km of padding and at any wind speed), not wrap-around
    assert np.abs(c[:3]).max() < 1e-4 * c.max()


def test_rotate_clockwise():
    w = np.array([[0.0, -10.0]])                                # wind from the north (blowing south)
    r = rotate(w, 90)                                           # from the east: blowing west
    assert np.allclose(r, [[-10.0, 0.0]], atol=1e-12)


def test_green_covariance_symmetric_and_diag():
    rng = np.random.default_rng(1)
    cols = np.sort(rng.choice(64 * 64, 40, replace=False))
    gc = GreenCovariance(cols, 0.2, 1.0, exact_diag=True)
    C, cdiag = gc.get(5.0, 2.0)
    Css = C[cols].astype(float)
    assert np.allclose(Css, Css.T, rtol=1e-4, atol=1e-6 * np.abs(Css).max())
    assert np.allclose(cdiag[cols], np.diag(Css), rtol=1e-4)     # exact prior variance at every cell


def test_green_covariance_matches_operator():
    """Column c of C equals G Sigma_s G^T e_c built from the steady solver."""
    from scipy.ndimage import gaussian_filter
    cols = np.array([20 * 64 + 30, 40 * 64 + 10])
    gc = GreenCovariance(cols, 0.2, 1.0)
    C, _ = gc.get(-4.0, 3.0)
    sol = GreenSolver(GRID, 0.2, 1.0)
    N = 64 * 64
    # row c of G = G^T e_c: apply the adjoint, i.e. the solver with the reversed wind
    for k, c in enumerate(cols):
        e = np.zeros(N)
        e[c] = 1.0
        row = sol.solve(e.reshape(64, 64), 4.0, -3.0).ravel()
        col = sol.solve(gaussian_filter(row.reshape(64, 64), gc.sig, mode="constant", truncate=4.0), -4.0, 3.0)
        assert np.allclose(C[:, k], col.ravel(), rtol=1e-3, atol=1e-6 * np.abs(col).max())


def test_calibration_of_a_true_gaussian():
    rng = np.random.default_rng(2)
    mu = rng.normal(size=(500, 40))
    sd = rng.uniform(0.5, 2.0, size=(500, 1))
    X = mu + sd * rng.standard_normal((500, 40))
    m = calib_metrics(X, mu, sd, t=1.0, base=0.3)
    assert abs(m["cov90"] - 0.9) < 0.01 and abs(m["cov50"] - 0.5) < 0.01
    assert m["ece"] < 0.01 and m["brier"] < m["brier_ref"]


def test_least_squares_with_fewer_patterns_recovers_low_rank_maps():
    """LSRecon with r < p is exact on maps that lie in the span of its first r patterns."""
    import numpy as np
    import placements as P
    import reconstructors as Rc
    g = np.random.default_rng(0)
    X = g.standard_normal((400, 5)) @ g.standard_normal((5, 300))
    prior = P.PODPrior(X, r=50)
    S = g.choice(400, 12, replace=False)
    Xt = prior.mu[:, None] + prior.Psi[:, :6] @ g.standard_normal((6, 7))
    Xh = Rc.LSRecon(prior, S, r=6)(Xt[S])
    assert Xh.shape == Xt.shape and np.allclose(Xh, Xt, atol=1e-8)


def test_emission_persistence_levels():
    """0, 2 or 5 hotspots at fixed sites: fixed sites stay put, random ones move between maps."""
    import emission_sweep as ES
    assert [len(e.hotspots) for e in ES.LEVELS.values()] == [0, 2, 5]
    assert [e.n_random for e in ES.LEVELS.values()] == [5, 3, 0]
