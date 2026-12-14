"""
Unified benchmark (one replicate per call) and aggregation.

For replicate `rep`:
  1. training: 2,000 maps under the Delhi winter wind rose (ERA5), humidity from Delhi winter;
  2. placements for p in {16, 36, 64} (placements.py), all from training maps or surrogates;
  3. test regimes, 300 maps each: Delhi winter / monsoon / post-monsoon, Mumbai (all months),
     Delhi winter rose rotated by 30, 60, 90 and 180 degrees;
  4. readings from the low-cost sensor model (data_real.SensorModel), common random numbers across
     placements (same units and noise draws for every placement);
  5. reconstructors: LS, nominal Bayes (spec noise), empirical-Bayes POD, kriging, VCNN, PI-VCNN;
  6. pre-deployment risk predicted from surrogates (exact, kappa x0.5, kappa x3, missing hotspot,
     8-sector rose, wind statistics only), to be compared with the measured error.

Metric everywhere: ratio-of-means normalised RMSE over the maps of a regime,
    e = sqrt( sum_j ||x_hat_j - x_j||^2 / sum_j ||x_j - mean_k||^2 ),
with replicate-level values summarised by mean and a t-based 95% CI over N = 10 replicates.

`--dev` runs with clearly labelled development-only wind roses and writes to results_dev/; those
numbers are for debugging the pipeline only and never enter the paper.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import placements as P                                     # noqa: E402
import reconstructors as Rc                                # noqa: E402
from city import City, Emissions, Regime                   # noqa: E402
from data_real import SensorModel, WindRose                # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
BUDGETS = (16, 36, 64)
N_TRAIN, N_TEST, N_SURR = 2000, 300, 200
KAPPA, LAM = 0.2, 1.0
REL_SPEC = 0.15                 # nominal relative error of a corrected low-cost sensor (design value)
ROTATIONS = (30, 60, 90, 180)


# ------------------------------------------------------------------------------------------------
# regimes
# ------------------------------------------------------------------------------------------------
def load_regimes(dev: bool):
    """Wind roses and humidity samples. Real: ERA5 via data_real (cached). Dev: synthetic
    development-only roses, labelled as such."""
    if dev:
        def vm(center, kap, speed, seed):
            g = np.random.default_rng(seed)
            d = np.rad2deg(g.vonmises(np.deg2rad(center), kap, 6000)) % 360
            s = np.clip(g.lognormal(np.log(speed), 0.45, 6000), 0.5, 30)
            return WindRose.from_obs(d, s, name=f"DEV-ONLY {center}")

        def rh(mu, seed):
            return np.clip(np.random.default_rng(seed).normal(mu, 0.15, 3000), 0.15, 0.98)

        roses = {"delhi_winter": vm(300, 2.5, 6, 1), "delhi_monsoon": vm(110, 1.5, 9, 2),
                 "delhi_postmonsoon": vm(310, 2.0, 5, 3), "mumbai_all": vm(270, 1.0, 11, 4)}
        rhs = {"delhi_winter": rh(0.65, 5), "delhi_monsoon": rh(0.8, 6), "delhi_postmonsoon": rh(0.6, 7),
               "mumbai_all": rh(0.75, 8)}
        return roses, rhs, {"source": "DEVELOPMENT-ONLY synthetic roses (not data)"}
    import data_real as dr
    d_df, m_df = dr.fetch_era5("delhi"), dr.fetch_era5("mumbai")
    dro, drh = dr.seasonal_roses(d_df, "delhi"), dr.seasonal_rh(d_df)
    roses = {"delhi_winter": dro["winter"], "delhi_monsoon": dro["monsoon"], "delhi_postmonsoon": dro["postmonsoon"],
             "mumbai_all": dr.WindRose.from_obs(m_df.dir_from_deg, m_df.speed_kmh, name="mumbai all")}
    rhs = {"delhi_winter": drh["winter"], "delhi_monsoon": drh["monsoon"], "delhi_postmonsoon": drh["postmonsoon"],
           "mumbai_all": np.clip(m_df.rh_pct.to_numpy() / 100, 0.05, 0.99)}
    meta = {k: {**v.meta, "mean_dir_from": v.mean_direction_from()} for k, v in roses.items()}
    return roses, rhs, {"source": "ERA5 via Open-Meteo", "roses": meta}


def test_regimes(roses, rhs):
    reg = {k: Regime(k, roses[k], rhs[k], KAPPA, LAM) for k in roses}
    for a in ROTATIONS:
        reg[f"winter_rot{a}"] = Regime(f"winter_rot{a}", roses["delhi_winter"].rotated(a), rhs["delhi_winter"], KAPPA, LAM)
    return reg


def surrogate(reg: Regime, variant: str) -> Regime:
    """Misspecified design-time models of a regime."""
    if variant == "exact":
        return reg
    if variant == "kappa_x0.5":
        return Regime(reg.name, reg.rose, reg.rh, KAPPA * 0.5, LAM)
    if variant == "kappa_x3":
        return Regime(reg.name, reg.rose, reg.rh, KAPPA * 3.0, LAM)
    if variant == "missing_hotspot":
        return Regime(reg.name, reg.rose, reg.rh, KAPPA, LAM, Emissions(drop_fixed=(1,)))
    if variant == "coarse_rose":
        return Regime(reg.name, reg.rose.coarsened(8), reg.rh, KAPPA, LAM)
    if variant == "wind_stats_only":       # rose known, emission inventory unknown: generic random hotspots
        return Regime(reg.name, reg.rose, reg.rh, KAPPA, LAM, Emissions(n_random=5, drop_fixed=(0, 1)))
    raise ValueError(variant)


SURROGATES = ("exact", "kappa_x0.5", "kappa_x3", "missing_hotspot", "coarse_rose", "wind_stats_only")
DESIGN_SEASONS = ("delhi_winter", "delhi_monsoon", "delhi_postmonsoon")


# ------------------------------------------------------------------------------------------------
# one replicate
# ------------------------------------------------------------------------------------------------
def run_replicate(rep: int, dev: bool, out: Path, epochs: int = 30, log=print):
    t0 = time.time()
    out.mkdir(parents=True, exist_ok=True)
    ss = np.random.SeedSequence(10_000 + rep)
    seeds = iter(ss.spawn(256))
    nxt = lambda: np.random.default_rng(next(seeds))                       # noqa: E731
    roses, rhs, meta = load_regimes(dev)
    regs = test_regimes(roses, rhs)
    cty = City()

    # 1. training
    Xtr, Wtr, RHtr, Str = cty.maps(regs["delhi_winter"], N_TRAIN, nxt())
    prior = P.PODPrior(Xtr, r=256)
    floor = 0.05 * float(Xtr.mean())
    sm = SensorModel(floor_sd=floor)
    s2 = REL_SPEC**2 * float((Xtr**2).mean()) + floor**2                   # design (spec) noise variance
    log(f"[rep {rep}] training maps {time.time() - t0:.0f}s")

    # 2. placements
    design = {}
    for k in DESIGN_SEASONS:
        Xs, *_ = cty.maps(regs[k], N_SURR, nxt())
        design[k] = P.regime_moments(Xs, prior.mu)
    design_ws = {}
    for k in DESIGN_SEASONS:
        Xs, *_ = cty.maps(surrogate(regs[k], "wind_stats_only"), N_SURR, nxt())
        design_ws[k] = P.regime_moments(Xs, prior.mu)
    rng_pl = nxt()
    pls = {}
    for p in BUDGETS:
        pls[("qr", p)] = P.qr_placement(prior, p)
        pls[("tpgr", p)] = P.tpgr_placement(prior, p, np.sqrt(s2))
        pls[("aopt", p)] = P.aopt_greedy(prior, p, s2)
        pls[("grid", p)] = P.grid_placement(p)
        pls[("random", p)] = P.random_placement(p, rng_pl)
        for f in (0.25, 0.5, 0.75):
            pls[(f"hybrid{int(f * 100)}", p)] = P.hybrid_placement(prior, p, f, s2)
        pls[("gumbel", p)] = P.gumbel_placement(Xtr, p, REL_SPEC, seed=1000 * rep + p)
        pls[("minimax", p)], _ = P.minimax_greedy(prior, p, s2, list(design.values()))
        pls[("minimax_ws", p)], _ = P.minimax_greedy(prior, p, s2, list(design_ws.values()))
    log(f"[rep {rep}] placements {time.time() - t0:.0f}s")

    # 3. neural reconstructors (trained once per replicate on all deployments of this replicate)
    nets = {}
    for name, phys in (("vcnn", False), ("pivcnn", True)):
        net = Rc.VoronoiCNN(physics=phys, seed=rep, kappa=KAPPA, lam=LAM)
        hist = net.fit(Xtr, Wtr, Str, rhs["delhi_winter"], list(pls.values()), sm, epochs=epochs)
        nets[name] = net
        log(f"[rep {rep}] {name} trained ({net.n_params:,} params, final loss {hist[-1]:.4f}) {time.time() - t0:.0f}s")

    # 4-5. tests
    rows, risk_rows = [], []
    units_all = sm.draw_units(max(BUDGETS), nxt())                          # one batch of physical units
    for rname, reg in regs.items():
        Xte, Wte, RHte, _ = cty.maps(reg, N_TEST, nxt())
        denom = float(((Xte - Xte.mean(1, keepdims=True)) ** 2).sum())
        eps_rng = nxt()
        eps1 = eps_rng.standard_normal((max(BUDGETS), N_TEST))
        eps2 = eps_rng.standard_normal((max(BUDGETS), N_TEST))
        for (pname, p), S in pls.items():
            units = (units_all[0][:p], units_all[1][:p])
            Ytrue = Xte[S]
            f_true = Rc_hyg(RHte, units[1])
            raw = units[0][:, None] * f_true * Ytrue * (1 + sm.prop_sd * eps1[:p]) + sm.floor_sd * eps2[:p]
            Y = raw / Rc_hyg(RHte, np.array([sm.kappa_nom]))
            Pp = prior.Psi[:, :p]
            recs = {"ls": Rc.LSRecon(prior, S)(Y),
                    "bayes_nominal": Rc.BayesRecon(prior, S, alpha=1.0, s2=s2)(Y)}
            eb = Rc.BayesRecon(prior, S, Y=Y)
            recs["bayes_eb"] = eb(Y)
            kr = Rc.KrigingRecon(S, Y, mu=prior.mu)
            recs["kriging"] = kr(Y)
            recs["vcnn"] = nets["vcnn"](S, Y)
            recs["pivcnn"] = nets["pivcnn"](S, Y, Wte)
            tail_truth = Xte - prior.mu[:, None]
            tail_truth = float(((tail_truth - Pp @ (Pp.T @ tail_truth)) ** 2).sum())
            for rec, Xh in recs.items():
                E = Xh - Xte
                PE = Pp.T @ E
                rows.append(dict(rep=rep, p=p, placement=pname, regime=rname, recon=rec,
                                 sse=float((E**2).sum()), denom=denom, head=float((PE**2).sum()),
                                 tail=float((E**2).sum() - (PE**2).sum()), tail_truth=tail_truth,
                                 eb_alpha=eb.alpha if rec == "bayes_eb" else np.nan,
                                 eb_s2_over_spec=eb.s2 / s2 if rec == "bayes_eb" else np.nan,
                                 kr_ell=kr.ell if rec == "kriging" else np.nan))
        # 6. surrogate-predicted risk of the nominal Bayes estimator for every deployment
        for var in SURROGATES:
            Xs, *_ = cty.maps(surrogate(reg, var), N_SURR, nxt())
            U, v = P.regime_moments(Xs, prior.mu)
            for (pname, p), S in pls.items():
                fit, noise = P.risk_terms(prior, S, s2, U)
                risk_rows.append(dict(rep=rep, p=p, placement=pname, regime=rname, surrogate=var,
                                      pred_nrmse=float(np.sqrt((fit + noise) / v))))
        log(f"[rep {rep}] regime {rname} done {time.time() - t0:.0f}s")

    pd.DataFrame(rows).to_csv(out / f"bench_rep{rep:02d}.csv", index=False)
    pd.DataFrame(risk_rows).to_csv(out / f"risk_rep{rep:02d}.csv", index=False)
    sites = {f"{k[0]}|{k[1]}": v.tolist() for k, v in pls.items()}
    (out / f"placements_rep{rep:02d}.json").write_text(json.dumps(
        {"sites": sites, "s2_design": s2, "floor": floor, "n_params": {k: n.n_params for k, n in nets.items()},
         "meta": meta, "seconds": time.time() - t0}, default=float))
    log(f"[rep {rep}] finished in {time.time() - t0:.0f}s")


def Rc_hyg(rh, kappa):
    from data_real import hygroscopic_factor
    return hygroscopic_factor(np.asarray(rh)[None, :], np.asarray(kappa)[:, None])


# ------------------------------------------------------------------------------------------------
# aggregation
# ------------------------------------------------------------------------------------------------
def tci(x):
    """mean and half-width of the t-based 95% CI over replicates."""
    from scipy import stats
    x = np.asarray(x, float)
    n = len(x)
    if n < 2:
        return float(x.mean()), np.nan
    return float(x.mean()), float(stats.t.ppf(0.975, n - 1) * x.std(ddof=1) / np.sqrt(n))


def load(out: Path, kind="bench"):
    return pd.concat([pd.read_csv(f) for f in sorted(out.glob(f"{kind}_rep*.csv"))], ignore_index=True)


def summarise(df: pd.DataFrame):
    """Replicate-level ratio-of-means nRMSE, then mean and 95% CI over replicates."""
    g = df.groupby(["p", "placement", "regime", "recon", "rep"])[["sse", "denom"]].sum()
    g["nrmse"] = np.sqrt(g.sse / g.denom)
    out = g.groupby(["p", "placement", "regime", "recon"])["nrmse"].agg(
        n="count", mean="mean", ci=lambda s: tci(s)[1]).reset_index()
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, nargs="+", default=list(range(10)))
    ap.add_argument("--dev", action="store_true")
    ap.add_argument("--epochs", type=int, default=30)
    a = ap.parse_args()
    out = ROOT / ("results_dev" if a.dev else "results")
    for r in a.reps:
        run_replicate(r, a.dev, out, epochs=a.epochs)
