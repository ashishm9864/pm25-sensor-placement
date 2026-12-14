"""
Sensor selection among real Delhi monitors (version-1 add-on).

Data: hourly PM2.5 from the reference monitors of Delhi NCR (CPCB, DPCC, IMD, IITM and the state
boards of Uttar Pradesh and Haryana) in the OpenAQ archive (stations_openaq.py). The archive holds
this network from February 2025 only, so the design year is 2025 (1 Feb - 31 Dec) and the test
year 2026 (1 Jan - 10 Dec). Quality control (my choices): values <= 0 or >= 1,000 ug/m3 and
flat runs of 8 or more identical hourly values are removed; a day counts when at least 18 hours
are valid, and the daily mean of those hours is used. Stations with at least 70% valid hours over
the whole period are kept; of two monitors reported at the same coordinates, the one with more
valid hours is kept.

Design: everything is chosen from 2025 days only, and tested on 2026 days.
  * station POD prior: mean and covariance of the 2025 daily vectors (missing days filled by
    iterative PCA imputation, used for the prior only);
  * placements: p = 8, 12, 16 stations by QR pivoting and greedy A-optimal design on that prior,
    "spread-out" (the grid analogue: k-means on station coordinates, the station nearest each
    centre), and random stations (100 draws, averaged);
  * reconstruction of the held-out stations each 2026 day from the selected stations' readings:
    empirical-Bayes POD and ordinary kriging (Matern-3/2 on coordinates, REML, anomalies about
    the 2025 station means); a day is used when all selected stations have a value, and only
    held-out stations with a value enter the error;
  * metric: ratio-of-means NRMSE over held-out station-days, normalised by each held-out
    station's own mean in that season; 95% CIs by bootstrap over days (1,000 resamples);
  * calibration: coverage of 90% intervals and the reliability of P(PM2.5 > 60 ug/m3), India's
    24-hour standard, for both reconstructors.
Seasons of 2026: winter (Jan and 1-10 Dec), post-monsoon (Oct-Nov), monsoon (Jul-Aug), and the whole year.
Output: results/stations.csv, results/stations_calib.csv, results/stations_meta.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import placements as P                       # noqa: E402
import reconstructors as Rc                  # noqa: E402
from calibration import calib_metrics        # noqa: E402
from gp_recon import bayes_sd, kriging_sd    # noqa: E402

BUDGETS = (8, 12, 16)
SEASONS = {"winter": (12, 1), "postmonsoon": (10, 11), "monsoon": (7, 8), "year": tuple(range(1, 13))}
LIMIT = 60.0                                  # ug/m3, India's 24-hour PM2.5 standard


def qc_daily(s: pd.Series) -> pd.Series:
    s = s.where((s > 0) & (s < 1000))
    run = s.ne(s.shift()).cumsum()
    flat = s.groupby(run).transform("size") >= 8
    s = s.where(~flat)
    d = s.resample("D")
    return d.mean().where(d.count() >= 18)


def km_coords(lat, lon):
    lat0 = np.mean(lat)
    return np.stack([(np.asarray(lon) - np.mean(lon)) * 111.32 * np.cos(np.radians(lat0)),
                     (np.asarray(lat) - lat0) * 110.57], 1)


def impute_pca(X, r=5, iters=50):
    """Fill NaNs of X (stations x days) by iterative rank-r PCA (for the prior only)."""
    M = np.isnan(X)
    Z = np.where(M, np.nanmean(X, 1, keepdims=True), X)
    for _ in range(iters):
        mu = Z.mean(1, keepdims=True)
        U, s, Vt = np.linalg.svd(Z - mu, full_matrices=False)
        Zr = mu + (U[:, :r] * s[:r]) @ Vt[:r]
        Z = np.where(M, Zr, X)
    return Z


def kmeans_sites(xy, p, seeds=20):
    """Stations nearest the centres of the best of `seeds` k-means runs on the coordinates."""
    best, best_in = None, np.inf
    for s in range(seeds):
        g = np.random.default_rng(s)
        C = xy[g.choice(len(xy), p, replace=False)]
        for _ in range(100):
            lab = np.argmin(((xy[:, None] - C[None]) ** 2).sum(-1), 1)
            C = np.stack([xy[lab == k].mean(0) if (lab == k).any() else C[k] for k in range(p)])
        inertia = ((xy - C[lab]) ** 2).sum()
        if inertia < best_in:
            best, best_in = C, inertia
    taken, out = set(), []
    for c in best:
        for j in np.argsort(((xy - c) ** 2).sum(1)):
            if j not in taken:
                taken.add(int(j)); out.append(int(j)); break
    return np.array(out)


class StationKriging(Rc.KrigingRecon):
    """Ordinary kriging (reconstructors.KrigingRecon) on scattered station coordinates (km):
    length scale searched between 0.6 and 120 km."""

    def __init__(self, xy, S, Y, mu, h=2.0, n_grid=20):
        self.S, self.h, self.n_grid, self.mu = np.asarray(S), h, n_grid, np.asarray(mu)
        self.Xs = xy[self.S]
        self.D = np.linalg.norm(self.Xs[:, None] - self.Xs[None], axis=-1)
        self.tau2, self.ell, self.eta2 = self.fit(Y - self.mu[self.S, None])
        Kss = self.tau2 * Rc.matern32(self.D, self.ell) + self.eta2 * np.eye(len(self.S))
        self.Kinv = np.linalg.inv(Kss)
        one = np.ones(len(self.S))
        self.w1 = self.Kinv @ one / (one @ self.Kinv @ one)
        self.Kgs = self.tau2 * Rc.matern32(np.linalg.norm(xy[:, None] - self.Xs[None], axis=-1), self.ell)


def evaluate(prior, xy, S, Xte, days_mask, rng_boot, n_boot=1000):
    """NRMSE of EB-POD and kriging on held-out stations for the days in days_mask; bootstrap over days."""
    N = Xte.shape[0]
    H = np.setdiff1d(np.arange(N), S)
    X = Xte[:, days_mask]
    use = ~np.isnan(X[S]).any(0)
    X = X[:, use]
    Y = X[S]
    mean_h = np.nanmean(X[H], 1, keepdims=True)                  # each held-out station's own mean
    out, cal = {}, {}
    eb = Rc.BayesRecon(prior, S, Y=Y)
    xh_eb = eb(Y)
    sd_eb = bayes_sd(eb)
    kr = StationKriging(xy, S, Y, prior.mu)
    xh_kr = kr(Y)
    sd_kr = kriging_sd(kr)
    for name, Xh, sd in (("bayes_eb", xh_eb, sd_eb), ("kriging", xh_kr, sd_kr)):
        E = (Xh[H] - X[H])
        D = (X[H] - mean_h)
        ok = ~np.isnan(X[H])
        se = np.where(ok, E**2, 0).sum(0)
        de = np.where(ok, D**2, 0).sum(0)
        nr = np.sqrt(se.sum() / de.sum())
        b = rng_boot.integers(0, X.shape[1], (n_boot, X.shape[1]))
        boots = np.sqrt(se[b].sum(1) / de[b].sum(1))
        out[name] = dict(nrmse=nr, se=se, de=de, boots=boots, n_days=int(X.shape[1]))
        xo, xho = X[H][ok], Xh[H][ok]
        sdo = np.broadcast_to(sd[H][:, None], X[H].shape)[ok]
        cal[name] = calib_metrics(xo, xho, sdo, LIMIT, float((xo > LIMIT).mean()))
    return out, cal


def run(n_random=100, log=print):
    meta = json.loads((Path(__file__).resolve().parents[1] / "data" / "raw" / "openaq" / "delhi_stations.json").read_text())
    import stations_openaq as SO
    daily, info = {}, []
    for st in meta["stations"]:
        s = SO.download_station(st["id"])
        s = s.where((s > 0) & (s < 1000)).resample("h").mean()      # archive values are 15-minute
        hours = pd.date_range("2025-02-01", "2026-12-10 23:00", freq="h")
        frac = float(s.reindex(hours).where((s > 0) & (s < 1000)).notna().mean()) if len(s) else 0.0
        info.append(dict(**st, valid_hour_frac=frac))
        if frac >= 0.70:
            daily[st["id"]] = qc_daily(s)
    # of monitors reported at the same coordinates keep the one with more valid hours
    best = {}
    for r in info:
        if r["id"] in daily:
            k = (round(r["lat"], 4), round(r["lon"], 4))
            if k not in best or r["valid_hour_frac"] > best[k]["valid_hour_frac"]:
                best[k] = r
    ids = sorted(r["id"] for r in best.values())
    days = pd.date_range("2025-02-01", "2026-12-10", freq="D")
    X = np.stack([daily[i].reindex(days).to_numpy() for i in ids])       # stations x days
    st = {r["id"]: r for r in info}
    xy = km_coords([st[i]["lat"] for i in ids], [st[i]["lon"] for i in ids])
    tr = days.year == 2025
    Xtr = impute_pca(X[:, tr])
    prior = P.PODPrior(Xtr, r=len(ids) - 1)
    cand = np.arange(len(ids))
    s2 = float(np.nanvar(X[:, tr])) * 0.05                              # design noise: 5% of the variance
    log(f"{len(ids)} stations kept of {len(info)}; 2025 days {tr.sum()}, 2026 days {(~tr).sum()}")
    rows, cal_rows, sites = [], [], {}
    rng_b = np.random.default_rng(123)
    Xte = X[:, ~tr]
    dte = days[~tr]
    for p in BUDGETS:
        pls = {"qr": P.qr_placement(prior, p, cand=cand), "aopt": P.aopt_greedy(prior, p, s2, cand=cand),
               "spread": kmeans_sites(xy, p)}
        g = np.random.default_rng(p)
        for k in range(n_random):
            pls[f"random{k:03d}"] = g.choice(cand, p, replace=False)
        for pname, S in pls.items():
            if not pname.startswith("random"):
                sites[f"{pname}|{p}"] = [int(ids[j]) for j in S]
            for sname, months in SEASONS.items():
                res, cal = evaluate(prior, xy, np.asarray(S), Xte, np.isin(dte.month, months), rng_b,
                                    n_boot=0 if pname.startswith("random") else 1000)
                for rec, r in res.items():
                    rows.append(dict(p=p, placement=pname, season=sname, recon=rec, nrmse=r["nrmse"], n_days=r["n_days"],
                                     ci_lo=float(np.percentile(r["boots"], 2.5)) if len(r["boots"]) else np.nan,
                                     ci_hi=float(np.percentile(r["boots"], 97.5)) if len(r["boots"]) else np.nan))
                    if not pname.startswith("random"):
                        cal_rows.append(dict(p=p, placement=pname, season=sname, recon=rec, **cal[rec]))
        log(f"p = {p} done")
    out = Path(__file__).resolve().parents[1] / "results"
    pd.DataFrame(rows).to_csv(out / "stations.csv", index=False)
    pd.DataFrame(cal_rows).to_csv(out / "stations_calib.csv", index=False)
    (out / "stations_meta.json").write_text(json.dumps({"stations": info, "kept": [int(i) for i in ids], "sites": sites,
                                                        "design_noise_s2": s2}, indent=1))
    return pd.DataFrame(rows)




def monsoon_check():
    """Per-station monsoon (Jul-Aug) daily-mean statistics in 2025 and 2026, for the stations kept:
    used to explain the A-optimal failure in the 2026 monsoon. Output: results/stations_monsoon_check.csv"""
    import stations_openaq as SO
    root = Path(__file__).resolve().parents[1]
    m = json.loads((root / "results" / "stations_meta.json").read_text())
    names = {r["id"]: r["name"] for r in m["stations"]}
    rows = []
    for i in m["kept"]:
        s = SO.download_station(i)
        d = qc_daily(s.where((s > 0) & (s < 1000)).resample("h").mean())
        a = d[(d.index.year == 2025) & d.index.month.isin([7, 8])]
        b = d[(d.index.year == 2026) & d.index.month.isin([7, 8])]
        rows.append(dict(id=i, name=names[i], mean_2025=a.mean(), mean_2026=b.mean(), sd_2026=b.std(), max_2026=b.max(),
                         in_aopt16=i in m["sites"]["aopt|16"], in_qr16=i in m["sites"]["qr|16"],
                         in_spread16=i in m["sites"]["spread|16"]))
    df = pd.DataFrame(rows)
    df["ratio_2026_2025"] = df.mean_2026 / df.mean_2025
    df.to_csv(root / "results" / "stations_monsoon_check.csv", index=False)
    return df


def variability():
    """Day-to-day variance of daily-mean PM2.5 at each kept monitor, averaged over monitors, by season and
    year (same seasons as the study): to tell whether 2026 was more variable than the design year.
    Output: results/stations_variability.csv"""
    import stations_openaq as SO
    root = Path(__file__).resolve().parents[1]
    m = json.loads((root / "results" / "stations_meta.json").read_text())
    days = pd.date_range("2025-02-01", "2026-12-10", freq="D")
    X = []
    for i in m["kept"]:
        s = SO.download_station(i)
        X.append(qc_daily(s.where((s > 0) & (s < 1000)).resample("h").mean()).reindex(days).to_numpy())
    X = np.stack(X)
    # anomalies: each station's daily mean minus that station's mean for the same calendar month and year,
    # so that the shared seasonal cycle does not inflate the correlation
    mkey = days.year * 100 + days.month
    A = X.copy()
    for k in np.unique(mkey):
        sel = mkey == k
        A[:, sel] = X[:, sel] - np.nanmean(X[:, sel], axis=1, keepdims=True)
    rows = []
    for sname, months in SEASONS.items():
        for y in (2025, 2026):
            mk = (days.year == y) & np.isin(days.month, months)
            rows.append(dict(season=sname, year=y, n_days=int(mk.sum()),
                             mean_var=float(np.nanmean(np.nanvar(X[:, mk], axis=1)))))
    df = pd.DataFrame(rows)
    df.to_csv(root / "results" / "stations_variability.csv", index=False)
    return df


def imputation_check():
    """How much of the 2025 design data was missing and filled by iterative PCA, and how much the filled
    values vary compared with observed ones (the filling has no station-specific noise, so it narrows the
    prior). Output: results/stations_imputation.csv"""
    import stations_openaq as SO
    root = Path(__file__).resolve().parents[1]
    m = json.loads((root / "results" / "stations_meta.json").read_text())
    days = pd.date_range("2025-02-01", "2026-12-10", freq="D")
    X = []
    for i in m["kept"]:
        s = SO.download_station(i)
        X.append(qc_daily(s.where((s > 0) & (s < 1000)).resample("h").mean()).reindex(days).to_numpy())
    X = np.stack(X)
    tr = days.year == 2025
    miss = np.isnan(X[:, tr])
    Xi = impute_pca(X[:, tr])
    mu = np.nanmean(X[:, tr], 1)
    obs_var = float(np.nanmean([np.nanvar(X[k, tr]) for k in range(len(X))]))
    imp_msd = float(np.mean([np.mean((Xi[k, miss[k]] - mu[k]) ** 2) for k in range(len(X)) if miss[k].any()]))
    df = pd.DataFrame([dict(missing_pct=100 * float(miss.mean()), complete_days=int((~miss).all(0).sum()),
                            n_days=int(tr.sum()), observed_var=obs_var, imputed_msd=imp_msd)])
    df.to_csv(root / "results" / "stations_imputation.csv", index=False)
    return df


def correlation_check():
    """Mean pairwise correlation between monitors' daily means, by season and year. If it is high, any
    subset of monitors carries nearly the same information and the placement test has little power.
    Output: results/stations_correlation.csv"""
    import stations_openaq as SO
    root = Path(__file__).resolve().parents[1]
    m = json.loads((root / "results" / "stations_meta.json").read_text())
    days = pd.date_range("2025-02-01", "2026-12-10", freq="D")
    X = []
    for i in m["kept"]:
        s = SO.download_station(i)
        X.append(qc_daily(s.where((s > 0) & (s < 1000)).resample("h").mean()).reindex(days).to_numpy())
    X = np.stack(X)
    # anomalies: each station's daily mean minus that station's mean for the same calendar month and year,
    # so that the shared seasonal cycle does not inflate the correlation
    mkey = days.year * 100 + days.month
    A = X.copy()
    for k in np.unique(mkey):
        sel = mkey == k
        A[:, sel] = X[:, sel] - np.nanmean(X[:, sel], axis=1, keepdims=True)
    rows = []
    for sname, months in SEASONS.items():
        for y in (2025, 2026):
            mk = (days.year == y) & np.isin(days.month, months)
            C = pd.DataFrame(X[:, mk].T).corr(min_periods=20).to_numpy()
            iu = np.triu_indices_from(C, 1)
            c = C[iu][np.isfinite(C[iu])]
            Ca = pd.DataFrame(A[:, mk].T).corr(min_periods=20).to_numpy()
            ca = Ca[iu][np.isfinite(Ca[iu])]
            rows.append(dict(season=sname, year=y, mean_corr=float(c.mean()), median_corr=float(np.median(c)),
                             p10_corr=float(np.percentile(c, 10)), n_pairs=int(len(c)),
                             mean_corr_anom=float(ca.mean()), n_pairs_anom=int(len(ca))))
    df = pd.DataFrame(rows)
    df.to_csv(root / "results" / "stations_correlation.csv", index=False)
    return df


if __name__ == "__main__":
    run()
    monsoon_check()
    variability()
    imputation_check()
    correlation_check()
