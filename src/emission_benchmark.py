"""
Source persistence through the full benchmark pipeline (version-1 revision).
Same as the main benchmark (analysis.py: seed streams, 2,000 training maps, the humidity-dependent sensor
model of data_real.SensorModel, empirical-Bayes POD), but with 0, 2 or 5 of the five hotspots at fixed
sites (emission_sweep.LEVELS). With 2 fixed it is the main benchmark itself, and the empirical-Bayes
errors on QR and grid sites are checked against bench_rep*.csv. p = 36; four regimes.
Output: results/emission_benchmark.csv
"""
from __future__ import annotations

import dataclasses
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import placements as P                                     # noqa: E402
import reconstructors as Rc                                # noqa: E402
from analysis import N_TEST, N_TRAIN, REL_SPEC, Rc_hyg, load_regimes, test_regimes  # noqa: E402
from city import City                                      # noqa: E402
from data_real import SensorModel                          # noqa: E402
from emission_sweep import LEVELS                          # noqa: E402

RES = Path(__file__).resolve().parents[1] / "results"
P_BUDGET = 36
REGIMES = ("delhi_winter", "winter_rot90", "winter_rot180", "delhi_monsoon")


def run_rep(rep: int, n_fixed: int, log=print) -> pd.DataFrame:
    em = LEVELS[n_fixed]
    seeds = np.random.SeedSequence(10_000 + rep).spawn(256)
    rng_at = lambda k: np.random.default_rng(seeds[k])                      # noqa: E731
    roses, rhs, _ = load_regimes(False)
    regs = test_regimes(roses, rhs)
    seed_idx = {k: (9 + 8 * i, 10 + 8 * i) for i, k in enumerate(regs)}
    regs = {k: dataclasses.replace(v, emissions=em) for k, v in regs.items()}
    cty = City()
    Xtr, *_ = cty.maps(regs["delhi_winter"], N_TRAIN, rng_at(0))
    prior = P.PODPrior(Xtr, r=256)
    floor = 0.05 * float(Xtr.mean())
    sm = SensorModel(floor_sd=floor)
    s2 = REL_SPEC**2 * float((Xtr**2).mean()) + floor**2
    p = P_BUDGET
    pls = {"qr": P.qr_placement(prior, p), "tpgr": P.tpgr_placement(prior, p, np.sqrt(s2)),
           "aopt": P.aopt_greedy(prior, p, s2), "grid": P.grid_placement(p),
           "hybrid50": P.hybrid_placement(prior, p, 0.5, s2), "random": P.random_placement(p, rng_at(7))}
    units_all = sm.draw_units(64, rng_at(8))
    bench = pd.read_csv(RES / f"bench_rep{rep:02d}.csv") if n_fixed == 2 else None
    rows, worst = [], 0.0
    for rname in REGIMES:
        im, ie = seed_idx[rname]
        Xte, _, RHte, _ = cty.maps(regs[rname], N_TEST, rng_at(im))
        denom = float(((Xte - Xte.mean(1, keepdims=True)) ** 2).sum())
        eps_rng = rng_at(ie)
        eps1 = eps_rng.standard_normal((64, N_TEST))
        eps2 = eps_rng.standard_normal((64, N_TEST))
        for pname, S in pls.items():
            units = (units_all[0][:p], units_all[1][:p])
            raw = (units[0][:, None] * Rc_hyg(RHte, units[1]) * Xte[S] * (1 + sm.prop_sd * eps1[:p])
                   + sm.floor_sd * eps2[:p])
            Y = raw / Rc_hyg(RHte, np.array([sm.kappa_nom]))
            sse = float(((Rc.BayesRecon(prior, S, Y=Y)(Y) - Xte) ** 2).sum())
            rows.append(dict(n_fixed=n_fixed, rep=rep, p=p, placement=pname, regime=rname,
                             recon="bayes_eb", sse=sse, denom=denom))
            if bench is not None and pname in ("qr", "grid"):
                ref = bench[(bench.p == p) & (bench.placement == pname) & (bench.regime == rname)
                            & (bench.recon == "bayes_eb")].sse.iloc[0]
                worst = max(worst, abs(sse - ref) / ref)
    log(f"fixed {n_fixed} rep {rep} done" + (f" (max pairing difference {worst:.1e})" if bench is not None else ""))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    pd.concat([run_rep(r, nf) for nf in (2, 5, 0) for r in range(10)]).to_csv(RES / "emission_benchmark.csv", index=False)
