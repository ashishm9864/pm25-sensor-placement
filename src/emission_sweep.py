"""
Does placement matter more when the sources are persistent? (version-1 revision)
The main city has five hotspots: two at fixed sites and three at random positions on every map, on a
weak uniform background. Here the number of hotspots at fixed sites is 0, 2 (the main city) or 5
(every hotspot fixed; only strengths and the background vary between maps). Everything else is the
main setting: ERA5 Delhi winter rose, kappa = 0.2 km^2/h, lam = 1 /h. Errors are the exact risk
(placements.risk_terms) of Bayesian POD with the specification noise, as in param_sweep.py.
Output: results/emission_sweep.csv
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import data_real as dr                        # noqa: E402
import placements as P                        # noqa: E402
from city import FIXED_HOTSPOTS, City, Emissions, Regime   # noqa: E402

EXTRA_FIXED = ((2.0, 7.5), (8.0, 2.5), (5.0, 1.5))   # three more fixed sites, chosen once, spread out
LEVELS = {0: Emissions(n_random=5, hotspots=()),
          2: Emissions(),                                                  # the main city
          5: Emissions(n_random=0, hotspots=FIXED_HOTSPOTS + EXTRA_FIXED)}
BUDGETS = (16, 36, 64)
REL_SPEC = 0.15


def run(reps=range(10), n_train=2000, n_test=300, log=print):
    df = dr.fetch_era5("delhi")
    roses, rhs = dr.seasonal_roses(df, "delhi"), dr.seasonal_rh(df)
    win = roses["winter"]
    regimes = {"delhi_winter": win, "winter_rot90": win.rotated(90), "winter_rot180": win.rotated(180),
               "delhi_monsoon": roses["monsoon"]}
    rows = []
    for n_fixed, em in LEVELS.items():
        for rep in reps:
            g = np.random.default_rng([60_000, rep, n_fixed])
            cty = City()
            Xtr, *_ = cty.maps(Regime("train", win, rhs["winter"], emissions=em), n_train, g)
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
            for rname, rose in regimes.items():
                rh = rhs["monsoon" if rname == "delhi_monsoon" else "winter"]
                Xte, *_ = cty.maps(Regime(rname, rose, rh, emissions=em), n_test, g)
                U, v = P.regime_moments(Xte, prior.mu)
                for (pl, p), S in pls.items():
                    rows.append(dict(n_fixed=n_fixed, rep=rep, regime=rname, p=p, placement=pl,
                                     nrmse=float(np.sqrt(sum(P.risk_terms(prior, S, s2, U)) / v)),
                                     energy_first_p=float(prior.lam[:p].sum() / prior.total_var)))
            log(f"fixed {n_fixed} rep {rep} done")
    return pd.DataFrame(rows)


if __name__ == "__main__":
    out = Path(__file__).resolve().parents[1] / "results"
    run().to_csv(out / "emission_sweep.csv", index=False)
