"""
Does wind history change the placement picture? (version-1 add-on)

Each map is paired: the same sources and the same final-hour wind give
  * an unsteady map: the concentration after `hours` hours of the real hourly ERA5 wind sequence
    that ends at a randomly drawn hour (unsteady.UnsteadySolver), and
  * a steady map: the open-boundary steady solution for the final hour's wind alone (GreenSolver).
Both pipelines are run in full and compared: POD training on 2,000 Delhi-winter maps; placements
QR, TPGR, A-optimal, grid, hybrid 50% and random for p = 16, 36, 64; test regimes of 300 maps -
Delhi winter (new hours), monsoon, post-monsoon, Mumbai, and Delhi winter with every hourly wind
rotated by 90 and 180 degrees; readings from the low-cost sensor model with the same units and
noise for both pipelines; empirical-Bayes POD reconstruction.
Two decay rates: lam = 1/h with 6 h of history (5 replicates), and lam = 0.25/h with 18 h of
history (3 replicates), where a map remembers the wind for four hours instead of one.
Output: results/unsteady.csv
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import data_real as dr                                    # noqa: E402
import placements as P                                    # noqa: E402
import reconstructors as Rc                               # noqa: E402
from analysis import KAPPA, LAM, REL_SPEC, Rc_hyg         # noqa: E402
from city import Emissions                                # noqa: E402
from data_real import SensorModel                         # noqa: E402
from pde_solver import Grid, GreenSolver                  # noqa: E402
from unsteady import UnsteadySolver, hourly_wind_vectors, rotate   # noqa: E402

BUDGETS = (16, 36, 64)
N_TRAIN, N_TEST = 2000, 300
GRID = Grid()


def hourly_records(hours):
    d, m = dr.fetch_era5("delhi"), dr.fetch_era5("mumbai")
    out = {}
    for name, df in (("delhi", d), ("mumbai", m)):
        df = df.sort_values("time").reset_index(drop=True)
        gap = df.time.diff().dt.total_seconds().fillna(3600).to_numpy()
        # an end hour is usable when the HOURS hours up to it are consecutive
        ok = np.ones(len(df), bool)
        for k in range(hours - 1):
            ok &= np.roll(gap, k) == 3600
        ok[:hours] = False
        out[name] = dict(W=hourly_wind_vectors(df), rh=np.clip(df.rh_pct.to_numpy() / 100, 0.05, 0.99),
                         month=df.time.dt.month.to_numpy(), ok=ok)
    return out


def draw_maps(rec, months, n, rng, steady: GreenSolver, unsteady: UnsteadySolver, rot=0.0, hours=6):
    pool = np.where(rec["ok"] & np.isin(rec["month"], months))[0] if months else np.where(rec["ok"])[0]
    ends = rng.choice(pool, size=n)
    Xu, Xs = np.empty((GRID.n**2, n)), np.empty((GRID.n**2, n))
    emis = Emissions()
    for j, t in enumerate(ends):
        s = emis.draw(GRID, rng)
        seq = rotate(rec["W"][t - hours + 1:t + 1], rot)
        Xu[:, j] = unsteady.run(s, seq).ravel()
        Xs[:, j] = steady.solve(s, *seq[-1]).ravel()
    return {"unsteady": Xu, "steady": Xs}, rec["rh"][ends]


def run(reps=range(5), lam=LAM, hours=6, log=print):
    recs = hourly_records(hours)
    regimes = {"delhi_winter": ("delhi", (12, 1), 0), "delhi_monsoon": ("delhi", (7, 8), 0),
               "delhi_postmonsoon": ("delhi", (10, 11), 0), "mumbai_all": ("mumbai", None, 0),
               "winter_rot90": ("delhi", (12, 1), 90), "winter_rot180": ("delhi", (12, 1), 180)}
    usolver = UnsteadySolver(KAPPA, lam)
    rows = []
    for rep in reps:
        t0 = time.time()
        g = np.random.default_rng([60_000, rep, int(lam * 100)])
        steady = GreenSolver(GRID, KAPPA, lam, wind_round=0.05)
        Xtr, _ = draw_maps(recs["delhi"], (12, 1), N_TRAIN, g, steady, usolver, hours=hours)
        sm_units = None
        pipes = {}
        for tr, X in Xtr.items():
            prior = P.PODPrior(X, r=256)
            floor = 0.05 * float(X.mean())
            s2 = REL_SPEC**2 * float((X**2).mean()) + floor**2
            pls = {}
            for p in BUDGETS:
                pls[("qr", p)] = P.qr_placement(prior, p)
                pls[("tpgr", p)] = P.tpgr_placement(prior, p, np.sqrt(s2))
                pls[("aopt", p)] = P.aopt_greedy(prior, p, s2)
                pls[("grid", p)] = P.grid_placement(p)
                pls[("hybrid50", p)] = P.hybrid_placement(prior, p, 0.5, s2)
                pls[("random", p)] = P.random_placement(p, np.random.default_rng([60_000, rep, p]))
            pipes[tr] = (prior, floor, pls)
        sm_units = SensorModel().draw_units(max(BUDGETS), g)
        log(f"[rep {rep}] training and placements {time.time() - t0:.0f}s")
        for rname, (city, months, rot) in regimes.items():
            steady = GreenSolver(GRID, KAPPA, lam, wind_round=0.05)          # fresh kernel cache per regime
            Xte, rh = draw_maps(recs[city], months, N_TEST, g, steady, usolver, rot, hours)
            e1, e2 = g.standard_normal((2, max(BUDGETS), N_TEST))
            for tr, X in Xte.items():
                prior, floor, pls = pipes[tr]
                denom = float(((X - X.mean(1, keepdims=True)) ** 2).sum())
                for (pname, p), S in pls.items():
                    gain, kap = sm_units[0][:p], sm_units[1][:p]
                    raw = gain[:, None] * Rc_hyg(rh, kap) * X[S] * (1 + 0.10 * e1[:p]) + floor * e2[:p]
                    Y = raw / Rc_hyg(rh, np.array([0.40]))
                    Xh = Rc.BayesRecon(prior, S, Y=Y)(Y)
                    rows.append(dict(lam=lam, hours=hours, rep=rep, transport=tr, regime=rname, p=p,
                                     placement=pname, recon="bayes_eb",
                                     sse=float(((Xh - X) ** 2).sum()), denom=denom,
                                     energy_first_p=float(prior.lam[:p].sum() / prior.total_var)))
            log(f"[rep {rep}] {rname} {time.time() - t0:.0f}s")
    return pd.DataFrame(rows)


if __name__ == "__main__":
    out = Path(__file__).resolve().parents[1] / "results"
    pd.concat([run(range(5), 1.0, 6), run(range(3), 0.25, 18)]).to_csv(out / "unsteady.csv", index=False)
