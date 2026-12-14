"""
Mechanism check: does the breadth of the real wind rose decide how much QR gains over a grid?

Compare the real ERA5 Delhi winter rose with a narrowed rose that keeps the same hourly speeds but
puts every direction within a Gaussian of 20 degrees around the rose's mean direction (the spread
used in the previous version). For each: share of variance in the first p POD modes, and the
grid/QR error ratio of the Bayesian reconstructor (risk formula, 1% noise, so noise plays no part)
in the training season and after rotating the rose by 90 and 180 degrees. Output:
results/spread_mechanism.csv
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import data_real as dr                     # noqa: E402
import placements as P                     # noqa: E402
from analysis import BUDGETS, KAPPA, LAM   # noqa: E402
from city import City, Regime              # noqa: E402


def roses():
    df = dr.fetch_era5("delhi")
    m = dr.season_mask(df.time, "winter")
    real = dr.WindRose.from_obs(df.dir_from_deg[m], df.speed_kmh[m], name="Delhi winter (ERA5)")
    g = np.random.default_rng(7)
    spd = df.speed_kmh[m].to_numpy()
    narrow = dr.WindRose.from_obs(real.mean_direction_from() + 20 * g.standard_normal(spd.size), spd,
                                  name="narrowed (±20°)")
    rh = dr.seasonal_rh(df)["winter"]
    return {"real": real, "narrow": narrow}, rh


def run(reps=range(10), n_train=2000, n_test=300, noise=0.01):
    rs, rh = roses()
    rows = []
    for rep in reps:
        g = np.random.default_rng(40_000 + rep)
        for name, rose in rs.items():
            cty = City()
            Xtr, *_ = cty.maps(Regime(name, rose, rh, KAPPA, LAM), n_train, g)
            prior = P.PODPrior(Xtr, r=256)
            s2 = noise**2 * float((Xtr**2).mean())
            for rot in (0, 90, 180):
                Xte, *_ = cty.maps(Regime(name, rose.rotated(rot), rh, KAPPA, LAM), n_test, g)
                U, v = P.regime_moments(Xte, prior.mu)
                for p in BUDGETS:
                    e = {pl: float(np.sqrt(sum(P.risk_terms(prior, S, s2, U)) / v))
                         for pl, S in (("qr", P.qr_placement(prior, p)), ("grid", P.grid_placement(p)))}
                    rows.append(dict(rep=rep, rose=name, rotation=rot, p=p, qr=e["qr"], grid=e["grid"],
                                     energy_first_p=float(prior.lam[:p].sum() / prior.total_var)))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    out = Path(__file__).resolve().parents[1] / "results"
    run().to_csv(out / "spread_mechanism.csv", index=False)
