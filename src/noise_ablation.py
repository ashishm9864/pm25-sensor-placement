"""
Ablation: does sensor quality decide whether placement matters?

For each replicate, rebuild the training maps exactly as analysis.run_replicate does (same seed,
same order), then compute with the exact risk formula (eq. risk) the expected normalised error of
the Bayesian reconstructor on QR, grid and A-optimal sites for additive noise of 1%, 5% and 15% of
the RMS concentration, under every test regime (moments from 300 fresh maps per regime). A-optimal
sites are redesigned for each noise level. No sensor-model gains or humidity: this isolates noise.
Output: results/noise_ablation.csv
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import placements as P                                           # noqa: E402
from analysis import BUDGETS, N_TRAIN, load_regimes, test_regimes   # noqa: E402
from city import City                                            # noqa: E402

LEVELS = (0.01, 0.05, 0.15)


def run(reps=range(10), n_test=300):
    roses, rhs, _ = load_regimes(dev=False)
    regs = test_regimes(roses, rhs)
    rows = []
    for rep in reps:
        seeds = iter(np.random.SeedSequence(10_000 + rep).spawn(256))
        cty = City()
        Xtr, *_ = cty.maps(regs["delhi_winter"], N_TRAIN, np.random.default_rng(next(seeds)))
        prior = P.PODPrior(Xtr, r=256)
        rms2 = float((Xtr**2).mean())
        g = np.random.default_rng(30_000 + rep)
        mom = {k: P.regime_moments(cty.maps(reg, n_test, g)[0], prior.mu) for k, reg in regs.items()}
        for lev in LEVELS:
            s2 = lev**2 * rms2
            for p in BUDGETS:
                pls = {"qr": P.qr_placement(prior, p), "grid": P.grid_placement(p), "aopt": P.aopt_greedy(prior, p, s2)}
                for pname, S in pls.items():
                    for k, (U, v) in mom.items():
                        rows.append(dict(rep=rep, noise=lev, p=p, placement=pname, regime=k,
                                         nrmse=float(np.sqrt(sum(P.risk_terms(prior, S, s2, U)) / v))))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    out = Path(__file__).resolve().parents[1] / "results"
    run().to_csv(out / "noise_ablation.csv", index=False)
