"""
A fairer least-squares baseline (version-1 revision). Least squares with as many POD patterns as
sensors (r = p) solves a square, badly conditioned system; here it uses r = p/2 patterns instead.
Same replicates, placements, test maps, sensor units and noise as the main benchmark (regenerated
from the seeds; the empirical-Bayes errors are checked against bench_rep*.csv).
Output: results/ls_truncated.csv (one row per replicate, p, placement, regime, reconstructor).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import placements as P                                     # noqa: E402
import reconstructors as Rc                                # noqa: E402
from analysis import (BUDGETS, KAPPA, LAM, N_TEST, N_TRAIN, REL_SPEC, Rc_hyg,  # noqa: E402
                      load_regimes, test_regimes)
from city import City, Regime                              # noqa: E402
from data_real import SensorModel                          # noqa: E402

RES = Path(__file__).resolve().parents[1] / "results"


def run_rep(rep: int, log=print) -> pd.DataFrame:
    seeds = np.random.SeedSequence(10_000 + rep).spawn(256)
    rng_at = lambda k: np.random.default_rng(seeds[k])                      # noqa: E731
    roses, rhs, _ = load_regimes(False)
    regs = test_regimes(roses, rhs)
    seed_idx = {k: (9 + 8 * i, 10 + 8 * i) for i, k in enumerate(regs)}
    cty = City()
    Xtr, *_ = cty.maps(regs["delhi_winter"], N_TRAIN, rng_at(0))
    prior = P.PODPrior(Xtr, r=256)
    floor = 0.05 * float(Xtr.mean())
    sm = SensorModel(floor_sd=floor)
    s2 = REL_SPEC**2 * float((Xtr**2).mean()) + floor**2
    saved = json.loads((RES / f"placements_rep{rep:02d}.json").read_text())
    assert abs(saved["s2_design"] - s2) <= 1e-9 * s2, "seed stream does not match the saved replicate"
    pls = {(k.split("|")[0], int(k.split("|")[1])): np.asarray(v) for k, v in saved["sites"].items()}
    units_all = sm.draw_units(max(BUDGETS), rng_at(8))
    bench = pd.read_csv(RES / f"bench_rep{rep:02d}.csv")
    rows, worst = [], 0.0
    for rname, reg in regs.items():
        im, ie = seed_idx[rname]
        Xte, _, RHte, _ = cty.maps(reg, N_TEST, rng_at(im))
        denom = float(((Xte - Xte.mean(1, keepdims=True)) ** 2).sum())
        eps_rng = rng_at(ie)
        eps1 = eps_rng.standard_normal((max(BUDGETS), N_TEST))
        eps2 = eps_rng.standard_normal((max(BUDGETS), N_TEST))
        for (pname, p), S in pls.items():
            units = (units_all[0][:p], units_all[1][:p])
            raw = (units[0][:, None] * Rc_hyg(RHte, units[1]) * Xte[S] * (1 + sm.prop_sd * eps1[:p])
                   + sm.floor_sd * eps2[:p])
            Y = raw / Rc_hyg(RHte, np.array([sm.kappa_nom]))
            recs = {"bayes_eb": Rc.BayesRecon(prior, S, Y=Y)(Y),
                    "ls_half": Rc.LSRecon(prior, S, r=p // 2)(Y)}
            for rec, Xh in recs.items():
                rows.append(dict(rep=rep, p=p, placement=pname, regime=rname, recon=rec,
                                 sse=float(((Xh - Xte) ** 2).sum()), denom=denom))
            ref = bench[(bench.p == p) & (bench.placement == pname) & (bench.regime == rname)
                        & (bench.recon == "bayes_eb")].sse.iloc[0]
            worst = max(worst, abs(rows[-2]["sse"] - ref) / ref)
        log(f"[rep {rep}] {rname} done (max pairing difference {worst:.1e})")
    return pd.DataFrame(rows)


if __name__ == "__main__":
    pd.concat([run_rep(r) for r in range(10)]).to_csv(RES / "ls_truncated.csv", index=False)
