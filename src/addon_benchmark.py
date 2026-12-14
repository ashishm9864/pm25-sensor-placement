"""
Version-1 add-on experiments, paired with the saved benchmark replicates.

For replicate `rep` this regenerates, from the same seed stream as analysis.run_replicate, the
training maps and every test map with its sensor units and noise, and reloads the saved placements,
so every number here is paired with the original benchmark (same maps, same readings). It adds:

  A. CNN ablation: the same U-Net trained four ways - neither wind channels nor physics loss
     (= VCNN), wind channels only, physics loss only, both (= PI-VCNN).
  B. relocated city: a ninth test regime that no model is designed or trained on - Delhi winter
     winds and humidity, but both fixed hotspots moved and the diffusivity 1.5 times larger.
  C. reconstructors that get the wind as the PI-VCNN does: wind-matched Bayesian POD (all budgets);
     wind-aligned anisotropic kriging and the Green's-function GP (p = 36).
  D. calibration (p = 36) of the Gaussian posteriors: Bayesian POD (empirical Bayes), kriging,
     anisotropic kriging, Green's-function GP, wind-matched POD.

Seed stream of analysis.run_replicate (SeedSequence(10000 + rep).spawn(256)): 0 training maps,
1-3 design maps, 4-6 wind-statistics design maps, 7 random placements, 8 sensor units, then for the
k-th test regime 9 + 8k test maps, 10 + 8k sensor noise, 11 + 8k .. 16 + 8k surrogate maps. The
relocated city uses seeds 73 (maps) and 74 (noise), which the original run never drew.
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
from analysis import (BUDGETS, KAPPA, LAM, N_TEST, N_TRAIN, REL_SPEC, Rc_hyg,  # noqa: E402
                      load_regimes, test_regimes)
from calibration import calib_metrics                      # noqa: E402
from city import City, Emissions, Regime                   # noqa: E402
from data_real import SensorModel                          # noqa: E402
from gp_recon import (AnisoKriging, GreenCovariance, GreenGP, WindPOD,  # noqa: E402
                      bayes_sd, kriging_sd)

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
GP_BUDGET = 36
RELOCATED_HOTSPOTS = ((6.5, 2.0), (2.5, 7.5))     # original (3, 4) and (7, 6) km
KAPPA_RELOCATED = 1.5 * KAPPA
NETS = {"cnn_none": dict(physics=False, wind=False), "cnn_wind": dict(physics=False, wind=True),
        "cnn_phys": dict(physics=True, wind=False), "cnn_both": dict(physics=True, wind=True)}


def _limit_threads():
    try:
        import torch
        torch.set_num_threads(1)
    except ImportError:
        pass
    try:
        from threadpoolctl import threadpool_limits
        threadpool_limits(1)
    except ImportError:
        pass


def run_addon(rep: int, out: Path = RES, epochs: int = 30, log=print, regimes=None, nets=True):
    t0 = time.time()
    out.mkdir(parents=True, exist_ok=True)
    seeds = np.random.SeedSequence(10_000 + rep).spawn(256)
    rng_at = lambda k: np.random.default_rng(seeds[k])                      # noqa: E731
    roses, rhs, meta = load_regimes(False)
    regs = test_regimes(roses, rhs)
    seed_idx = {k: (9 + 8 * i, 10 + 8 * i) for i, k in enumerate(regs)}
    regs["relocated_city"] = Regime("relocated_city", roses["delhi_winter"], rhs["delhi_winter"],
                                    KAPPA_RELOCATED, LAM, Emissions(hotspots=RELOCATED_HOTSPOTS))
    seed_idx["relocated_city"] = (73, 74)
    if regimes is not None:
        regs = {k: regs[k] for k in regimes}
    cty = City()

    Xtr, Wtr, _, Str = cty.maps(regs.get("delhi_winter", Regime("delhi_winter", roses["delhi_winter"],
                                                                 rhs["delhi_winter"], KAPPA, LAM)),
                                N_TRAIN, rng_at(0))
    prior = P.PODPrior(Xtr, r=256)
    floor = 0.05 * float(Xtr.mean())
    sm = SensorModel(floor_sd=floor)
    s2 = REL_SPEC**2 * float((Xtr**2).mean()) + floor**2
    saved = json.loads((RES / f"placements_rep{rep:02d}.json").read_text())
    assert abs(saved["s2_design"] - s2) <= 1e-9 * s2, "seed stream does not match the saved replicate"
    pls = {(k.split("|")[0], int(k.split("|")[1])): np.asarray(v) for k, v in saved["sites"].items()}
    units_all = sm.draw_units(max(BUDGETS), rng_at(8))
    log(f"[rep {rep}] training maps and placements reloaded {time.time() - t0:.0f}s")

    nn = {}
    if nets:
        for name, kw in NETS.items():
            net = Rc.VoronoiCNN(seed=rep, kappa=KAPPA, lam=LAM, **kw)
            hist = net.fit(Xtr, Wtr, Str, rhs["delhi_winter"], list(pls.values()), sm, epochs=epochs)
            nn[name] = net
            log(f"[rep {rep}] {name} trained ({net.n_params:,} params, final loss {hist[-1]:.4f}) "
                f"{time.time() - t0:.0f}s")

    thr = float(np.quantile(Xtr, 0.9))          # exceedance threshold: 90th percentile of training values
    wpod = WindPOD(Xtr, Wtr, k=300, r=200)
    cols = np.unique(np.concatenate([S for (_, p), S in pls.items() if p == GP_BUDGET]))
    gcov = GreenCovariance(cols, KAPPA, LAM)     # the modeller's nominal physics, in every regime
    bench = pd.read_csv(RES / f"bench_rep{rep:02d}.csv")
    rows, cal_rows, checks = [], [], []

    for rname, reg in regs.items():
        im, ie = seed_idx[rname]
        Xte, Wte, RHte, _ = cty.maps(reg, N_TEST, rng_at(im))
        denom = float(((Xte - Xte.mean(1, keepdims=True)) ** 2).sum())
        eps_rng = rng_at(ie)
        eps1 = eps_rng.standard_normal((max(BUDGETS), N_TEST))
        eps2 = eps_rng.standard_normal((max(BUDGETS), N_TEST))
        tail_truth_by_p = {}
        gcov.clear()
        wpod.clear()
        for (pname, p), S in pls.items():
            units = (units_all[0][:p], units_all[1][:p])
            f_true = Rc_hyg(RHte, units[1])
            raw = units[0][:, None] * f_true * Xte[S] * (1 + sm.prop_sd * eps1[:p]) + sm.floor_sd * eps2[:p]
            Y = raw / Rc_hyg(RHte, np.array([sm.kappa_nom]))
            Pp = prior.Psi[:, :p]
            if p not in tail_truth_by_p:
                T = Xte - prior.mu[:, None]
                tail_truth_by_p[p] = float(((T - Pp @ (Pp.T @ T)) ** 2).sum())
            recs, sds, extra = {}, {}, {}
            eb = Rc.BayesRecon(prior, S, Y=Y)
            recs["bayes_eb"] = eb(Y)
            recs["pod_wind"], sd_w = wpod.predict(S, Y, Wte, eb.s2, with_sd=(p == GP_BUDGET))
            for name, net in nn.items():
                recs[name] = net(S, Y, Wte if net.wind else None)
            relocated = rname == "relocated_city"
            if relocated:
                recs["ls"] = Rc.LSRecon(prior, S)(Y)
                recs["bayes_nominal"] = Rc.BayesRecon(prior, S, alpha=1.0, s2=s2)(Y)
            if relocated or p == GP_BUDGET:
                kr = Rc.KrigingRecon(S, Y, mu=prior.mu)
                recs["kriging"] = kr(Y)
                extra["kriging"] = dict(kr_ell=kr.ell)
            if p == GP_BUDGET:
                ak = AnisoKriging(S, Y, Wte, prior.mu)
                recs["kriging_aniso"], sds["kriging_aniso"] = ak.predict(Y)
                extra["kriging_aniso"] = dict(kr_tau2=ak.params[0], kr_lpar=ak.params[1],
                                              kr_lperp=ak.params[2], kr_eta2=ak.params[3])
                gg = GreenGP(S, Y, Wte, prior.mu, gcov)
                recs["gp_green"], sds["gp_green"] = gg.predict(Y)
                extra["gp_green"] = dict(kr_tau2=gg.params[0], kr_eta2=gg.params[1])
                sds["bayes_eb"] = bayes_sd(eb)[:, None]
                sds["kriging"] = kriging_sd(kr)[:, None]
                sds["pod_wind"] = sd_w
            for rec, Xh in recs.items():
                E = Xh - Xte
                PE = Pp.T @ E
                rows.append(dict(rep=rep, p=p, placement=pname, regime=rname, recon=rec,
                                 sse=float((E**2).sum()), denom=denom, head=float((PE**2).sum()),
                                 tail=float((E**2).sum() - (PE**2).sum()), tail_truth=tail_truth_by_p[p],
                                 eb_s2_over_spec=eb.s2 / s2 if rec == "bayes_eb" else np.nan,
                                 **extra.get(rec, {})))
            for rec, sd in sds.items():
                cal_rows.append(dict(rep=rep, p=p, placement=pname, regime=rname, recon=rec,
                                     **calib_metrics(Xte, recs[rec], sd, thr, 0.1)))
            if not relocated:                                     # pairing check against the saved run
                ref = bench[(bench.p == p) & (bench.placement == pname) & (bench.regime == rname)
                            & (bench.recon == "bayes_eb")].sse.iloc[0]
                checks.append(abs(rows[-len(recs)]["sse"] - ref) / ref)
        log(f"[rep {rep}] regime {rname} done {time.time() - t0:.0f}s "
            f"(max pairing difference so far {max(checks) if checks else 0:.1e})")

    suffix = "" if regimes is None else "_partial"
    pd.DataFrame(rows).to_csv(out / f"addon_rep{rep:02d}{suffix}.csv", index=False)
    pd.DataFrame(cal_rows).to_csv(out / f"calib_rep{rep:02d}{suffix}.csv", index=False)
    (out / f"addon_meta_rep{rep:02d}{suffix}.json").write_text(json.dumps(
        {"threshold": thr, "pairing_max_rel_diff": max(checks) if checks else None,
         "relocated_hotspots": RELOCATED_HOTSPOTS, "kappa_relocated": KAPPA_RELOCATED,
         "n_params": {k: n.n_params for k, n in nn.items()}, "seconds": time.time() - t0}))
    log(f"[rep {rep}] finished in {time.time() - t0:.0f}s")


def green_calibration_exact(rep: int, out: Path = RES, log=print):
    """Calibration of the Green's-function GP with the exact prior variance diag(G Sigma_s G^T)
    (run_addon used a cheaper approximation of that variance, up to ~8% high near the upwind edge;
    the posterior mean is unaffected). Same maps, readings and fits as run_addon; p = 36 only.
    Output: calib_green_exact_rep<rep>.csv, plus the sse of the mean as a pairing check."""
    t0 = time.time()
    seeds = np.random.SeedSequence(10_000 + rep).spawn(256)
    rng_at = lambda k: np.random.default_rng(seeds[k])                      # noqa: E731
    roses, rhs, _ = load_regimes(False)
    regs = test_regimes(roses, rhs)
    seed_idx = {k: (9 + 8 * i, 10 + 8 * i) for i, k in enumerate(regs)}
    regs["relocated_city"] = Regime("relocated_city", roses["delhi_winter"], rhs["delhi_winter"],
                                    KAPPA_RELOCATED, LAM, Emissions(hotspots=RELOCATED_HOTSPOTS))
    seed_idx["relocated_city"] = (73, 74)
    cty = City()
    Xtr, _, _, _ = cty.maps(regs["delhi_winter"], N_TRAIN, rng_at(0))
    prior = P.PODPrior(Xtr, r=256)
    floor = 0.05 * float(Xtr.mean())
    sm = SensorModel(floor_sd=floor)
    saved = json.loads((RES / f"placements_rep{rep:02d}.json").read_text())
    pls = {(k.split("|")[0], int(k.split("|")[1])): np.asarray(v) for k, v in saved["sites"].items()}
    units_all = sm.draw_units(max(BUDGETS), rng_at(8))
    thr = float(np.quantile(Xtr, 0.9))
    cols = np.unique(np.concatenate([S for (_, p), S in pls.items() if p == GP_BUDGET]))
    gcov = GreenCovariance(cols, KAPPA, LAM, exact_diag=True)
    rows = []
    for rname, reg in regs.items():
        im, ie = seed_idx[rname]
        Xte, Wte, RHte, _ = cty.maps(reg, N_TEST, rng_at(im))
        eps_rng = rng_at(ie)
        eps1 = eps_rng.standard_normal((max(BUDGETS), N_TEST))
        eps2 = eps_rng.standard_normal((max(BUDGETS), N_TEST))
        gcov.clear()
        for (pname, p), S in pls.items():
            if p != GP_BUDGET:
                continue
            units = (units_all[0][:p], units_all[1][:p])
            raw = units[0][:, None] * Rc_hyg(RHte, units[1]) * Xte[S] * (1 + sm.prop_sd * eps1[:p]) + sm.floor_sd * eps2[:p]
            Y = raw / Rc_hyg(RHte, np.array([sm.kappa_nom]))
            gg = GreenGP(S, Y, Wte, prior.mu, gcov)
            Xh, sd = gg.predict(Y)
            rows.append(dict(rep=rep, p=p, placement=pname, regime=rname, recon="gp_green",
                             sse_check=float(((Xh - Xte) ** 2).sum()), **calib_metrics(Xte, Xh, sd, thr, 0.1)))
        log(f"[rep {rep}] exact Green calibration {rname} {time.time() - t0:.0f}s")
    pd.DataFrame(rows).to_csv(out / f"calib_green_exact_rep{rep:02d}.csv", index=False)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, nargs="+", default=list(range(10)))
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--green-exact", action="store_true",
                    help="only the exact-variance calibration of the Green's-function GP (after run_addon)")
    a = ap.parse_args()
    _limit_threads()
    for r in a.reps:
        if a.green_exact:
            green_calibration_exact(r)
        else:
            run_addon(r, epochs=a.epochs)
