"""
Robustness of the main result to the transport parameters, and to imperfect grid siting
(version-1 add-on). No networks: every error is the exact risk (placements.risk_terms) of the
Bayesian POD reconstructor with the nominal prior and specification noise, normalised by the
regime's variance (the ratio-of-means NRMSE that a large test set would give).

For each diffusivity kappa and decay rate lam, and each replicate:
  * 2,000 training maps under the real ERA5 Delhi winter rose, with that kappa and lam;
  * five structured placements (QR, TPGR, A-optimal, grid, hybrid 50%) and random sites,
    p = 16, 36, 64;
  * test moments from 300 maps in four regimes: Delhi winter (in season), winter rotated by 90
    and 180 degrees, Delhi monsoon;
  * jittered grids: every grid site moved by a distance drawn uniformly from 200-500 m in a random
    direction (to the nearest cell), 20 draws.
Output: results/param_sweep.csv (one row per kappa, lam, replicate, regime, p, placement).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import data_real as dr                        # noqa: E402
import placements as P                        # noqa: E402
from city import City, Regime                 # noqa: E402

KAPPAS = (0.05, 0.1, 0.2, 0.5, 1.0)           # km^2/h
LAMS = (0.25, 0.5, 1.0, 2.0)                  # 1/h
BUDGETS = (16, 36, 64)
REL_SPEC = 0.15
N_JITTER = 20


def jitter(S, rng, n_grid=64, h=10.0 / 64, dmin=0.2, dmax=0.5):
    i, j = np.divmod(np.asarray(S), n_grid)
    d = rng.uniform(dmin, dmax, len(S)) / h
    a = rng.uniform(0, 2 * np.pi, len(S))
    ii = np.clip(np.rint(i + d * np.cos(a)), 0, n_grid - 1).astype(int)
    jj = np.clip(np.rint(j + d * np.sin(a)), 0, n_grid - 1).astype(int)
    return ii * n_grid + jj


def run(reps=range(3), kappas=KAPPAS, lams=LAMS, n_train=2000, n_test=300, log=print):
    df = dr.fetch_era5("delhi")
    roses, rhs = dr.seasonal_roses(df, "delhi"), dr.seasonal_rh(df)
    win = roses["winter"]
    regimes = {"delhi_winter": win, "winter_rot90": win.rotated(90), "winter_rot180": win.rotated(180),
               "delhi_monsoon": roses["monsoon"]}
    rows = []
    for kappa in kappas:
        for lam in lams:
            for rep in reps:
                g = np.random.default_rng([50_000, rep, int(kappa * 1000), int(lam * 1000)])
                cty = City()
                Xtr, *_ = cty.maps(Regime("train", win, rhs["winter"], kappa, lam), n_train, g)
                prior = P.PODPrior(Xtr, r=256)
                floor = 0.05 * float(Xtr.mean())
                s2 = REL_SPEC**2 * float((Xtr**2).mean()) + floor**2
                pls = {}
                for p in BUDGETS:
                    pls[("qr", p)] = P.qr_placement(prior, p)
                    pls[("tpgr", p)] = P.tpgr_placement(prior, p, np.sqrt(s2))
                    pls[("aopt", p)] = P.aopt_greedy(prior, p, s2)
                    pls[("grid", p)] = P.grid_placement(p)
                    pls[("hybrid50", p)] = P.hybrid_placement(prior, p, 0.5, s2)
                    pls[("random", p)] = P.random_placement(p, g)
                    for k in range(N_JITTER):
                        pls[(f"jitter{k:02d}", p)] = jitter(pls[("grid", p)], g)
                for rname, rose in regimes.items():
                    rh = rhs["monsoon" if rname == "delhi_monsoon" else "winter"]
                    Xte, *_ = cty.maps(Regime(rname, rose, rh, kappa, lam), n_test, g)
                    U, v = P.regime_moments(Xte, prior.mu)
                    for (pl, p), S in pls.items():
                        rows.append(dict(kappa=kappa, lam=lam, rep=rep, regime=rname, p=p, placement=pl,
                                         nrmse=float(np.sqrt(sum(P.risk_terms(prior, S, s2, U)) / v)),
                                         energy_first_p=float(prior.lam[:p].sum() / prior.total_var)))
                log(f"kappa {kappa} lam {lam} rep {rep} done")
    return pd.DataFrame(rows)


if __name__ == "__main__":
    out = Path(__file__).resolve().parents[1] / "results"
    run().to_csv(out / "param_sweep.csv", index=False)
