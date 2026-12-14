"""Tests for data_real (offline parts), placements and reconstructors.

Fixture maps use a synthetic test-only wind rose; they test code, not results."""
import sys
import urllib.error
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import data_real as dr          # noqa: E402
import placements as P          # noqa: E402
import reconstructors as R      # noqa: E402
from city import City, Regime   # noqa: E402


@pytest.fixture(scope="module")
def maps():
    g = np.random.default_rng(0)
    rose = dr.WindRose.from_obs(np.rad2deg(g.vonmises(np.deg2rad(300), 3, 3000)) % 360,
                                np.clip(g.lognormal(np.log(7), 0.4, 3000), 1, 20), name="test fixture")
    rose2 = rose.rotated(90)
    rh = np.full(100, 0.6)
    c = City()
    Xtr, Wtr, _, Str = c.maps(Regime("a", rose, rh), 500, np.random.default_rng(1))
    Xte, Wte, _, _ = c.maps(Regime("b", rose2, rh), 150, np.random.default_rng(2))
    prior = P.PODPrior(Xtr, r=128)
    s2 = (0.15 * Xtr.mean()) ** 2
    return dict(Xtr=Xtr, Wtr=Wtr, Str=Str, Xte=Xte, Wte=Wte, prior=prior, s2=s2)


# ---------------------------------------------------------------- data_real
def test_hygroscopic_factor():
    assert dr.hygroscopic_factor(0.0, 0.4) == pytest.approx(1.0)
    assert dr.hygroscopic_factor(0.9, 0.4) == pytest.approx(1 + 0.4 / 1.65 * 9)
    assert dr.hygroscopic_factor(0.99, 0.4) == dr.hygroscopic_factor(0.95, 0.4)    # capped


def test_sensor_error_grows_with_humidity():
    sm = dr.SensorModel()
    g = np.random.default_rng(0)
    y = sm.measure(np.ones((4000, 2)), np.array([0.3, 0.9]), sm.draw_units(4000, g), g)
    assert y[:, 1].std() > 1.3 * y[:, 0].std()
    assert abs(y[:, 0].mean() - 1) < 0.05


def test_wind_rose_convention_and_rotation():
    rose = dr.WindRose.from_obs(np.full(50, 270.0), np.full(50, 10.0))     # wind from the west
    vx, vy = rose.sample(3, np.random.default_rng(0))
    assert np.allclose(vx, 10) and np.allclose(vy, 0, atol=1e-9)           # air moves east
    d = rose.rotated(90).mean_direction_from()
    assert min(d, 360 - d) == pytest.approx(0, abs=1e-6)                     # from the north
    c = dr.WindRose.from_obs(np.r_[np.full(50, 10.0), np.full(50, 350.0)], np.full(100, 5.0)).coarsened(8)
    assert c.prob.sum() == pytest.approx(1) and np.count_nonzero(c.prob) == 1


def test_download_failure_raises_and_caches_nothing(tmp_path, monkeypatch):
    def boom(*a, **k):
        raise urllib.error.URLError("blocked")
    monkeypatch.setattr(dr.urllib.request, "urlopen", boom)
    monkeypatch.setattr(dr.time, "sleep", lambda s: None)
    cache = tmp_path / "x.json"
    with pytest.raises(RuntimeError):
        dr._get("https://example.invalid/api", {"a": 1}, cache, "test")
    assert not cache.exists() and not cache.with_suffix(".provenance.json").exists()


# ---------------------------------------------------------------- placements
def test_risk_formula_matches_monte_carlo(maps):
    pr, s2, Xte = maps["prior"], maps["s2"], maps["Xte"]
    S = P.grid_placement(36)
    U, _ = P.regime_moments(Xte, pr.mu)
    fit, noise = P.risk_terms(pr, S, s2, U)
    br = R.BayesRecon(pr, S, alpha=1.0, s2=s2)
    g = np.random.default_rng(3)
    mc = np.mean([((br(Xte[S] + np.sqrt(s2) * g.standard_normal((36, Xte.shape[1]))) - Xte) ** 2).sum()
                  / Xte.shape[1] for _ in range(20)])
    assert (fit + noise) == pytest.approx(mc, rel=0.01)


def test_minimax_incremental_equals_exact(maps):
    pr, s2 = maps["prior"], maps["s2"]
    regs = [P.regime_moments(maps["Xtr"][:, :150], pr.mu), P.regime_moments(maps["Xte"], pr.mu)]
    S, trace = P.minimax_greedy(pr, 16, s2, regs)
    exact = max(sum(P.risk_terms(pr, S, s2, U)) / v for U, v in regs)
    assert trace[-1] == pytest.approx(exact, rel=1e-8)
    assert np.all(np.diff(trace) <= 1e-12)          # worst-case risk never increases
    assert len(set(S)) == 16


def test_placements_valid(maps):
    pr, s2 = maps["prior"], maps["s2"]
    for S in (P.qr_placement(pr, 16), P.aopt_greedy(pr, 16, s2), P.tpgr_placement(pr, 16, np.sqrt(s2)),
              P.grid_placement(16), P.random_placement(16, np.random.default_rng(0)),
              P.gumbel_placement(maps["Xtr"], 16, 0.15, seed=0, iters=200)):
        assert len(S) == 16 and len(set(S)) == 16 and np.isin(S, P.CAND).all()


@pytest.mark.parametrize("p,frac", [(16, 0.25), (16, 0.5), (36, 0.75), (64, 0.5)])
def test_hybrid_exact_anchor_fraction(maps, p, frac):
    S = P.hybrid_placement(maps["prior"], p, frac, maps["s2"])
    k = int(round(frac * p))
    assert len(S) == p and len(set(S)) == p
    assert np.array_equal(S[:k], P.cvt_anchors(k))


# ---------------------------------------------------------------- reconstructors
def test_ls_exact_in_span(maps):
    pr = maps["prior"]
    S = P.qr_placement(pr, 16)
    x = pr.mu + pr.Psi[:, :16] @ np.random.default_rng(0).standard_normal(16)
    assert np.allclose(R.LSRecon(pr, S)(x[S][:, None])[:, 0], x, atol=1e-8)


def test_empirical_bayes_noise_estimate(maps):
    pr, s2, X = maps["prior"], maps["s2"], maps["Xtr"]
    S = P.grid_placement(36)
    Y = X[S] + np.sqrt(s2) * np.random.default_rng(1).standard_normal((36, X.shape[1]))
    eb = R.BayesRecon(pr, S, Y=Y)
    assert 0.3 < eb.s2 / s2 < 2.0 and 0.5 < eb.alpha < 2.0


def test_kriging_shapes_and_smoothing(maps):
    X = maps["Xte"]
    S = P.grid_placement(36)
    kr = R.KrigingRecon(S, X[S])
    Xh = kr(X[S])
    assert Xh.shape == X.shape and np.isfinite(Xh).all()
    assert np.abs(Xh[S] - X[S]).mean() < np.abs(X[S] - X[S].mean(0)).mean()   # near the data at sites


def test_voronoi_index_identity():
    S = P.grid_placement(16)
    v = R.voronoi_index(S)
    assert np.array_equal(v[S], np.arange(16))


def test_adr_residual_small_on_exact_maps(maps):
    import torch
    X, Sr, W = maps["Xtr"][:, :32], maps["Str"][:, :32], maps["Wtr"][:32]
    sc = X.std()
    c = torch.tensor((X / sc).T.reshape(-1, 1, 64, 64))
    s = torch.tensor((Sr / sc).T.reshape(-1, 1, 64, 64))
    w = torch.tensor(W)
    r = R.adr_residual(c, s, w[:, 0], w[:, 1], 0.2, 1.0, 10 / 64)
    assert float(((r**2).mean() / (s[:, :, 1:-1, 1:-1] ** 2).mean()).sqrt()) < 0.1


def test_cams_study_runs_on_fixture():
    """Code test only: smooth random fields on fake dates, not CAMS data."""
    import pandas as pd
    import cams_study as cs
    days = pd.date_range("2022-08-01", "2025-11-30", freq="D")
    g = np.random.default_rng(0)
    i, j = np.meshgrid(np.arange(16), np.arange(16), indexing="ij")
    base = np.exp(-((i - 8) ** 2 + (j - 6) ** 2) / 30.0)
    arr = 50 + 100 * base[None] * g.lognormal(0, 0.3, (len(days), 1, 1)) + 5 * g.standard_normal((len(days), 16, 16))
    rh = {s: np.full(50, 0.6) for s in ("winter", "monsoon", "postmonsoon")}
    df = cs.run(arr, days, rh, reps=[0])
    assert len(df) == 3 * 3 * 8 * 3 and np.isfinite(df.sse).all()   # 8 placements incl. shrunk minimax
    nr = np.sqrt(df.groupby(["placement", "recon"]).sse.sum() / df.groupby(["placement", "recon"]).denom.sum())
    # on this near rank-one fixture the regularised estimators must work; LS on noise modes may not
    assert (nr.xs("bayes_eb", level="recon") < 1).all() and (nr.xs("kriging", level="recon") < 1.5).all()
