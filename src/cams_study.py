"""
Real-data crossover test on CAMS PM2.5 (Open-Meteo Air Quality API, CAMS global, about 0.4 deg).

Daily-mean PM2.5 on a 16 x 16 grid over the Indo-Gangetic Plain (24-30 N, 74-80 E). CAMS fields are
model analyses/forecasts, not station observations; they serve here as a realistic, spatially
complete stand-in for the true field, which is what a reconstruction benchmark needs.

Temporal split (no day is used for both design and testing):
  design years   Aug 2022 - Jul 2024: POD training on winter days (Dec-Jan), plus monsoon (Jul-Aug)
                 and post-monsoon (Oct-Nov) days as the minimax design regimes;
  test years     Aug 2024 - Nov 2026: held-out winters (Dec 2024 - Jan 2025, Dec 2025 - Jan 2026),
                 monsoons (Aug 2024, Jul-Aug 2025 and 2026) and post-monsoons (Oct-Nov 2024-2026).

Minimax with shrinkage (version 1): the design regimes' second moments are estimated from about
120 days each for 256 cells. `minimax_lw` and `minimax_oas` replace each regime's sample covariance
by its Ledoit-Wolf or oracle-approximating-shrinkage estimate (shrunk towards a scaled identity)
before Algorithm 1; the regime's mean offset and its variance (the normaliser) are kept.

Replicates (N = 10): bootstrap resample of the training days, fresh sensor units and noise.
Budgets p in {9, 16, 25}; placements qr, aopt, grid, random, hybrid50, minimax; reconstructors
LS, empirical-Bayes POD and kriging (too few training days for the CNNs). Sensor errors from
data_real.SensorModel with humidity from ERA5 Delhi of the same season (a city-wide proxy).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import placements as P                     # noqa: E402
import reconstructors as Rc                # noqa: E402
from data_real import SensorModel, hygroscopic_factor   # noqa: E402

NG = 16
CAND16 = np.arange(NG * NG)
H_KM = 42.0                                 # approximate cell size (0.4 deg) in km
BUDGETS = (9, 16, 25)
SEASON_MONTHS = {"winter": (12, 1), "monsoon": (7, 8), "postmonsoon": (10, 11)}


def season_of(days: pd.DatetimeIndex):
    m = days.month
    out = np.full(len(days), "", dtype=object)
    for s, ms in SEASON_MONTHS.items():
        out[np.isin(m, ms)] = s
    return out


def split(days: pd.DatetimeIndex):
    season = season_of(days)
    design = days < pd.Timestamp("2024-08-01")
    test = days >= pd.Timestamp("2024-08-01")
    return {"train_winter": design & (season == "winter"),
            "design_monsoon": design & (season == "monsoon"),
            "design_postmonsoon": design & (season == "postmonsoon"),
            "test_winter": test & (season == "winter"),
            "test_monsoon": test & (season == "monsoon"),
            "test_postmonsoon": test & (season == "postmonsoon")}


def shrunk_moments(Xk: np.ndarray, mu0: np.ndarray, method: str):
    """(U, var) as placements.regime_moments, with the covariance part shrunk (Ledoit-Wolf or OAS)."""
    from sklearn.covariance import ledoit_wolf, oas
    cov, delta = (ledoit_wolf if method == "lw" else oas)(Xk.T)
    d = Xk.mean(1) - mu0
    w, V = np.linalg.eigh(cov + np.outer(d, d))
    U = V * np.sqrt(np.clip(w, 0, None))[None]
    return (U, P.regime_moments(Xk, mu0)[1]), float(delta)


def minimax_variants(prior, p, s2, Xs: list, mu0, cand):
    """Algorithm 1 with raw, Ledoit-Wolf and OAS second moments of the design regimes Xs."""
    out, deltas = {}, {}
    out["minimax"], _ = P.minimax_greedy(prior, p, s2, [P.regime_moments(X, mu0) for X in Xs], cand=cand)
    for m in ("lw", "oas"):
        mom = [shrunk_moments(X, mu0, m) for X in Xs]
        out[f"minimax_{m}"], _ = P.minimax_greedy(prior, p, s2, [a for a, _ in mom], cand=cand)
        deltas[m] = [d for _, d in mom]
    return out, deltas


def run(arr: np.ndarray, days: pd.DatetimeIndex, rh: dict, reps=range(10), rel_spec=0.15):
    """arr (D, 16, 16) PM2.5 in ug/m3; rh: season -> humidity sample (fraction)."""
    X = arr.reshape(len(days), -1).T
    ok = np.isfinite(X).all(0)
    X, days = X[:, ok], days[ok]
    masks = split(days)
    rows = []
    for rep in reps:
        g = np.random.default_rng(20_000 + rep)
        tr = np.where(masks["train_winter"])[0]
        Xtr = X[:, g.choice(tr, size=len(tr), replace=True)]
        prior = P.PODPrior(Xtr, r=min(128, Xtr.shape[1] - 1))
        floor = 2.0                                                   # ug/m3, typical optical-sensor floor
        sm = SensorModel(floor_sd=floor)
        s2 = rel_spec**2 * float((Xtr**2).mean()) + floor**2
        design_X = [X[:, masks[k]] for k in ("train_winter", "design_monsoon", "design_postmonsoon")]
        pls = {}
        for p in BUDGETS:
            pls[("qr", p)] = P.qr_placement(prior, p, cand=CAND16)
            pls[("aopt", p)] = P.aopt_greedy(prior, p, s2, cand=CAND16)
            pls[("grid", p)] = P.grid_placement(p, cand=CAND16, n_grid=NG)
            pls[("random", p)] = P.random_placement(p, g, cand=CAND16)
            pls[("hybrid50", p)] = P.hybrid_placement(prior, p, 0.5, s2, cand=CAND16, n_grid=NG)
            mm, _ = minimax_variants(prior, p, s2, design_X, prior.mu, CAND16)
            for k, S in mm.items():
                pls[(k, p)] = S
        units_all = sm.draw_units(max(BUDGETS), g)
        for reg in ("test_winter", "test_monsoon", "test_postmonsoon"):
            Xte = X[:, masks[reg]]
            m = Xte.shape[1]
            denom = float(((Xte - Xte.mean(1, keepdims=True)) ** 2).sum())
            rh_t = g.choice(rh[reg.split("_")[1]], size=m)
            e1, e2 = g.standard_normal((2, max(BUDGETS), m))
            for (pname, p), S in pls.items():
                gain, kap = units_all[0][:p], units_all[1][:p]
                raw = gain[:, None] * hygroscopic_factor(rh_t[None], kap[:, None]) * Xte[S] \
                    * (1 + sm.prop_sd * e1[:p]) + floor * e2[:p]
                Y = raw / hygroscopic_factor(rh_t[None], np.array([[sm.kappa_nom]]))
                recs = {"ls": Rc.LSRecon(prior, S)(Y), "bayes_eb": Rc.BayesRecon(prior, S, Y=Y)(Y),
                        "kriging": Rc.KrigingRecon(S, Y, h=H_KM, n_grid=NG, mu=prior.mu)(Y)}
                for rec, Xh in recs.items():
                    rows.append(dict(rep=rep, p=p, placement=pname, regime=reg, recon=rec,
                                     sse=float(((Xh - Xte) ** 2).sum()), denom=denom, n_days=m))
    return pd.DataFrame(rows)


def minimax_diagnostic(arr: np.ndarray, days: pd.DatetimeIndex, reps=range(10), rel_spec=0.15):
    """Predicted (risk formula, nominal Bayes, spec noise) normalised RMSE of each placement on the
    design-year seasons and on the held-out seasons: does Algorithm 1's worst-case gain on the data it
    was designed on carry over to new years?"""
    X = arr.reshape(len(days), -1).T
    ok = np.isfinite(X).all(0)
    X, days = X[:, ok], days[ok]
    masks = split(days)
    rows = []
    for rep in reps:
        g = np.random.default_rng(20_000 + rep)
        tr = np.where(masks["train_winter"])[0]
        Xtr = X[:, g.choice(tr, size=len(tr), replace=True)]
        prior = P.PODPrior(Xtr, r=min(128, Xtr.shape[1] - 1))
        s2 = rel_spec**2 * float((Xtr**2).mean()) + 2.0**2
        des = {k: P.regime_moments(X[:, masks[k]], prior.mu)
               for k in ("train_winter", "design_monsoon", "design_postmonsoon")}
        tst = {k: P.regime_moments(X[:, masks[k]], prior.mu)
               for k in ("test_winter", "test_monsoon", "test_postmonsoon")}
        for p in BUDGETS:
            pls = {"qr": P.qr_placement(prior, p, cand=CAND16), "aopt": P.aopt_greedy(prior, p, s2, cand=CAND16),
                   "grid": P.grid_placement(p, cand=CAND16, n_grid=NG),
                   "hybrid50": P.hybrid_placement(prior, p, 0.5, s2, cand=CAND16, n_grid=NG)}
            mm, deltas = minimax_variants(prior, p, s2, [X[:, masks[k]] for k in des], prior.mu, CAND16)
            pls.update(mm)
            for pname, S in pls.items():
                for k, (U, v) in {**des, **tst}.items():
                    rows.append(dict(rep=rep, p=p, placement=pname, regime=k,
                                     pred_nrmse=float(np.sqrt(sum(P.risk_terms(prior, S, s2, U)) / v)),
                                     shrink_lw=float(np.mean(deltas["lw"])), shrink_oas=float(np.mean(deltas["oas"]))))
    return pd.DataFrame(rows)



def moment_shift(arr: np.ndarray, days: pd.DatetimeIndex, n_boot: int = 200) -> pd.DataFrame:
    """How far each season's second-moment matrix (about the winter training mean) moves between the
    design and test years, against the sampling noise of the design days (bootstrap over days) and the
    change between the two design years. Relative Frobenius norms. Output: results/cams_moment_shift.csv"""
    X = arr.reshape(len(days), -1).T
    ok = np.isfinite(X).all(0)
    X, days = X[:, ok], days[ok]
    m = split(days)
    mu0 = X[:, m["train_winter"]].mean(1)

    def M(Xk):
        R = Xk - mu0[:, None]
        return R @ R.T / Xk.shape[1]

    rows = []
    g = np.random.default_rng(0)
    for s, (dk, tk) in {"winter": ("train_winter", "test_winter"), "monsoon": ("design_monsoon", "test_monsoon"),
                        "postmonsoon": ("design_postmonsoon", "test_postmonsoon")}.items():
        Xd, Xt = X[:, m[dk]], X[:, m[tk]]
        Md, Mt = M(Xd), M(Xt)
        between = np.linalg.norm(Md - Mt) / np.linalg.norm(Md)
        boot = [np.linalg.norm(M(Xd[:, g.integers(0, Xd.shape[1], Xd.shape[1])]) - Md) / np.linalg.norm(Md)
                for _ in range(n_boot)]
        yr_id = np.where(days[m[dk]] < pd.Timestamp("2023-07-01"), 0, 1)
        within_years = np.linalg.norm(M(Xd[:, yr_id == 0]) - M(Xd[:, yr_id == 1])) / np.linalg.norm(Md)
        rows.append(dict(season=s, n_design=Xd.shape[1], n_test=Xt.shape[1], design_vs_test=between,
                         bootstrap_mean=np.mean(boot), bootstrap_95=np.percentile(boot, 95),
                         design_year1_vs_year2=within_years))
    return pd.DataFrame(rows)

if __name__ == "__main__":
    import data_real as dr
    arr, days = dr.fetch_cams_grid()
    rh = dr.seasonal_rh(dr.fetch_era5("delhi"))
    out = Path(__file__).resolve().parents[1] / "results"
    out.mkdir(exist_ok=True)
    run(arr, days, rh).to_csv(out / "cams_crossover.csv", index=False)
    minimax_diagnostic(arr, days).to_csv(out / "cams_minimax_diagnostic.csv", index=False)
    moment_shift(arr, days).to_csv(out / "cams_moment_shift.csv", index=False)
