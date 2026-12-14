"""
Numbers of the version-1 revision experiments, as LaTeX macros (paper/numbers_rev.tex):
  * emission_sweep.csv: how persistent sources change the grid/QR ratio and the spread of placements;
  * emission_benchmark.csv: the same through the full pipeline (sensor model, empirical-Bayes POD);
  * ls_truncated.csv: least squares on r = p/2 patterns, a fairer baseline than r = p.
Every value is a mean over replicates with a 95% t-interval, as in summarise.py.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).parent))
from summarise import _fmt, tci          # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
STRUCT = ("qr", "tpgr", "aopt", "grid", "hybrid50")


def main():
    lines = []

    def put(key, m, h, digits=3):
        v, vc = _fmt(m, h, digits)
        lines.append(f"\\expandafter\\def\\csname v@{key}\\endcsname{{{v}}}")
        lines.append(f"\\expandafter\\def\\csname vc@{key}\\endcsname{{{vc}}}")

    f = RES / "emission_sweep.csv"
    if f.exists():
        d = pd.read_csv(f)
        piv = d.pivot_table(index=["n_fixed", "regime", "p", "rep"], columns="placement", values="nrmse").reset_index()
        piv["ratio"] = piv.grid / piv.qr
        piv["spread"] = piv[list(STRUCT)].max(axis=1) / piv[list(STRUCT)].min(axis=1) - 1
        piv["random_excess"] = piv.random / piv[list(STRUCT)].min(axis=1) - 1
        piv["qr_gain_over_grid"] = 1 - piv.qr / piv.grid
        rows = []
        for (nf, rg, p), g in piv.groupby(["n_fixed", "regime", "p"]):
            for col, scale, dig in (("ratio", 1, 3), ("spread", 100, 1), ("random_excess", 100, 1)):
                m, h = tci(g[col].to_numpy() * scale)
                put(f"em|{col}|{nf}|{rg}|{p}", m, h, dig)
                rows.append(dict(n_fixed=nf, regime=rg, p=p, what=col, mean=m, ci95=h))
            x = np.log(g.ratio.to_numpy()); n = len(x)
            hh = stats.t.ppf(0.95, n - 1) * x.std(ddof=1) / np.sqrt(n)
            put(f"em|tost_lo|{nf}|{rg}|{p}", float(np.exp(x.mean() - hh)), float("nan"))
            put(f"em|tost_hi|{nf}|{rg}|{p}", float(np.exp(x.mean() + hh)), float("nan"))
        e = d[d.placement == "qr"].groupby(["n_fixed", "p", "rep"]).energy_first_p.first().reset_index()
        for (nf, p), g in e.groupby(["n_fixed", "p"]):
            put(f"em|energy|{nf}|{p}", *tci(g.energy_first_p.to_numpy()))
        lines.append(f"\\expandafter\\def\\csname v@em|reps\\endcsname{{{d.rep.nunique()}}}")
        pd.DataFrame(rows).to_csv(RES / "summary" / "emission_sweep_summary.csv", index=False)

    f = RES / "emission_benchmark.csv"
    if f.exists():
        # the same persistence levels through the full benchmark: sensor model + empirical-Bayes POD
        d = pd.read_csv(f)
        d["nrmse"] = np.sqrt(d.sse / d.denom)
        piv = d.pivot_table(index=["n_fixed", "regime", "p", "rep"], columns="placement", values="nrmse").reset_index()
        piv["ratio"] = piv.grid / piv.qr
        piv["spread"] = piv[list(STRUCT)].max(axis=1) / piv[list(STRUCT)].min(axis=1) - 1
        piv["random_excess"] = piv.random / piv[list(STRUCT)].min(axis=1) - 1
        rows = []
        for (nf, rg, p), g in piv.groupby(["n_fixed", "regime", "p"]):
            for col, scale, dig in (("ratio", 1, 3), ("spread", 100, 1), ("random_excess", 100, 1)):
                m, h = tci(g[col].to_numpy() * scale)
                put(f"emb|{col}|{nf}|{rg}|{p}", m, h, dig)
                rows.append(dict(n_fixed=nf, regime=rg, p=p, what=col, mean=m, ci95=h))
            put(f"emb|nrmse_qr|{nf}|{rg}|{p}", *tci(g.qr.to_numpy()))
        lines.append(f"\\expandafter\\def\\csname v@emb|reps\\endcsname{{{d.rep.nunique()}}}")
        pd.DataFrame(rows).to_csv(RES / "summary" / "emission_benchmark_summary.csv", index=False)

    f = RES / "ls_truncated.csv"
    if f.exists():
        d = pd.read_csv(f)
        d["nrmse"] = np.sqrt(d.sse / d.denom)
        piv = d.pivot_table(index=["p", "placement", "regime", "rep"], columns="recon", values="nrmse").reset_index()
        piv["ratio"] = piv.ls_half / piv.bayes_eb
        for (p, pl, rg), g in piv.groupby(["p", "placement", "regime"]):
            put(f"lsh|nrmse|{p}|{pl}|{rg}", *tci(g.ls_half.to_numpy()))
            put(f"lsh|ratio|{p}|{pl}|{rg}", *tci(g.ratio.to_numpy()))
        st = piv[piv.placement != "random"]
        r36 = st[st.p == 36].groupby(["placement", "regime"]).ratio.mean()
        put("lsh|ratio_min|36", r36.min(), float("nan"), 2)
        put("lsh|ratio_max|36", r36.max(), float("nan"), 2)
        lines.append(f"\\expandafter\\def\\csname v@lsh|reps\\endcsname{{{d.rep.nunique()}}}")
        # grid against QR for least squares with r = p/2
        g2 = piv.pivot_table(index=["p", "regime", "rep"], columns="placement", values="ls_half").reset_index()
        g2["ratio"] = g2.grid / g2.qr
        for (p, rg), g in g2.groupby(["p", "regime"]):
            put(f"lsh|grid_over_qr|{p}|{rg}", *tci(g.ratio.to_numpy()))

    (ROOT / "paper" / "numbers_rev.tex").write_text("\n".join(lines) + "\n")
    print(len(lines), "macro lines")


if __name__ == "__main__":
    main()
