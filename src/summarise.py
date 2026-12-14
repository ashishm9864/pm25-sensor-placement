"""
Every number quoted in the paper, computed from results/ and written to results/summary/.
Replicate-level values first (ratio-of-means nRMSE over the maps of a regime), then mean and
t-based 95% CI over replicates. Usage: python src/summarise.py [results_dir]
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).parent))
from analysis import tci, load            # noqa: E402

ROT = [("delhi_winter", 0), ("winter_rot30", 30), ("winter_rot60", 60), ("winter_rot90", 90), ("winter_rot180", 180)]


def rep_nrmse(df, keys):
    g = df.groupby(keys + ["rep"])[["sse", "denom"]].sum()
    return np.sqrt(g.sse / g.denom).rename("nrmse").reset_index()


def ci_table(d, keys, col):
    rows = []
    for k, g in d.groupby(keys):
        m, h = tci(g[col])
        rows.append(dict(zip(keys, k if isinstance(k, tuple) else (k,)), mean=m, ci95=h, n=len(g)))
    return pd.DataFrame(rows)


def crossover(ratios):
    """First angle where the grid/QR ratio crosses 1 (linear interpolation), else NaN."""
    a = np.array([x for _, x in ROT], float)
    r = np.asarray(ratios, float)
    for i in range(len(a) - 1):
        if r[i] >= 1 > r[i + 1] or r[i] > 1 >= r[i + 1]:
            return a[i] + (r[i] - 1) / (r[i] - r[i + 1]) * (a[i + 1] - a[i])
    return np.nan


def main(res: Path):
    out = res / "summary"
    out.mkdir(exist_ok=True)
    b, r = load(res), load(res, "risk")
    S = {}
    # 1. full error table
    d = rep_nrmse(b, ["p", "placement", "regime", "recon"])
    ci_table(d, ["p", "placement", "regime", "recon"], "nrmse").to_csv(out / "nrmse_table.csv", index=False)
    # 2. grid/QR ratio and crossover angle (empirical-Bayes reconstructor)
    e = d[(d.recon == "bayes_eb") & d.placement.isin(["grid", "qr"])]
    piv = e.pivot_table(index=["p", "regime", "rep"], columns="placement", values="nrmse").reset_index()
    piv["ratio"] = piv.grid / piv.qr
    ci_table(piv, ["p", "regime"], "ratio").to_csv(out / "grid_over_qr.csv", index=False)
    # 2b. equivalence of grid and QR: paired TOST on the log ratio with a +-5% margin (90% CI inside it)
    S["tost"] = {}
    margin = np.log(1.05)
    for (p, rg), g in piv.groupby(["p", "regime"]):
        x = np.log(g.ratio.to_numpy())
        n = len(x); m = x.mean(); se = x.std(ddof=1) / np.sqrt(n)
        h = stats.t.ppf(0.95, n - 1) * se
        S["tost"][f"{int(p)}|{rg}"] = dict(lo=float(np.exp(m - h)), hi=float(np.exp(m + h)),
                                         equivalent=bool((m - h > -margin) and (m + h < margin)),
                                         equivalent3=bool((m - h > -np.log(1.03)) and (m + h < np.log(1.03))), n=n)
    S["tost_count"] = {str(p): dict(equivalent=sum(v["equivalent"] for k, v in S["tost"].items() if k.split("|")[0] == str(p)),
                                    equivalent3=sum(v["equivalent3"] for k, v in S["tost"].items() if k.split("|")[0] == str(p)),
                                    total=sum(1 for k in S["tost"] if k.split("|")[0] == str(p))) for p in (16, 36, 64)}
    S["crossover_deg"] = {}
    for p, g in piv.groupby("p"):
        xs = [crossover([g[(g.rep == rp) & (g.regime == rg)].ratio.item() for rg, _ in ROT]) for rp in sorted(g.rep.unique())]
        xs = np.array(xs)
        m, h = tci(xs[np.isfinite(xs)]) if np.isfinite(xs).sum() > 1 else (np.nan, np.nan)
        S["crossover_deg"][int(p)] = dict(mean=m, ci95=h, n_crossing=int(np.isfinite(xs).sum()), n=len(xs))
    # 3. stress test
    meas = rep_nrmse(b[b.recon == "bayes_nominal"], ["p", "placement", "regime"])
    j = r.merge(meas, on=["rep", "p", "placement", "regime"])
    j["err"] = j.pred_nrmse - j.nrmse
    S["stress"] = {}
    for sv, g in j.groupby("surrogate"):
        rho = g.groupby(["rep", "p", "regime"]).apply(lambda q: stats.spearmanr(q.pred_nrmse, q.nrmse).statistic,
                                                       include_groups=False).groupby("rep").mean()
        gq = g[g.placement.isin(["grid", "qr"])].pivot_table(index=["rep", "p", "regime"], columns="placement",
                                                             values=["pred_nrmse", "nrmse"])
        ok = ((gq[("pred_nrmse", "grid")] < gq[("pred_nrmse", "qr")]) ==
              (gq[("nrmse", "grid")] < gq[("nrmse", "qr")])).groupby("rep").mean()
        mae = g.groupby("rep").err.apply(lambda x: x.abs().mean())
        bias = g.groupby("rep").err.mean()                     # predicted minus measured (err = pred - meas)
        rel = g.assign(rel=(g.err / g.nrmse).abs()).groupby("rep").rel.quantile(0.95)
        S["stress"][sv] = {k: dict(zip(("mean", "ci95"), tci(v))) for k, v in
                           dict(spearman=rho, decision_acc=ok, mae=mae, bias=bias, excess=-bias, rel_err_p95=rel).items()}
    # 4. Pareto / Algorithm 1 (empirical-Bayes)
    e = d[d.recon == "bayes_eb"]
    S["pareto"] = {}
    for p, g in e.groupby("p"):
        ind = g[g.regime == "delhi_winter"].set_index(["placement", "rep"]).nrmse
        worst = g.groupby(["placement", "rep"]).nrmse.max()
        pts = pd.DataFrame({"indist": ind.groupby("placement").mean(), "worst": worst.groupby("placement").mean()})
        front = [pl for pl in pts.index if not any((pts.indist <= pts.indist[pl]) & (pts.worst <= pts.worst[pl]) &
                                                   ((pts.indist < pts.indist[pl]) | (pts.worst < pts.worst[pl])))]
        dom = {}
        for pl in pts.index:
            if pl == "minimax":
                continue
            both = ((worst.loc["minimax"] <= worst.loc[pl]) & (ind.loc["minimax"] <= ind.loc[pl])).mean()
            dw = (worst.loc[pl] - worst.loc["minimax"])
            dom[pl] = dict(share_reps_dominated=float(both), worst_gain=dict(zip(("mean", "ci95"), tci(dw))))
        S["pareto"][int(p)] = dict(front=front, points=pts.round(4).to_dict("index"), minimax_vs=dom)
    # 5. head/tail
    t = b.groupby(["p", "placement", "regime", "recon", "rep"])[["tail", "tail_truth", "denom"]].sum().reset_index()
    t["tail_recovery"] = 1 - t["tail"] / t["tail_truth"]
    ci_table(t, ["p", "placement", "regime", "recon"], "tail_recovery").to_csv(out / "tail_recovery.csv", index=False)
    tt = b[(b.recon == "ls")].groupby(["p", "placement", "regime", "rep"])[["tail_truth", "denom"]].sum().reset_index()
    tt["tail_share"] = tt.tail_truth / tt.denom
    ci_table(tt[tt.placement == "grid"], ["p", "regime"], "tail_share").to_csv(out / "tail_share.csv", index=False)
    # 6. empirical Bayes noise estimates
    eb = b[b.recon == "bayes_eb"].groupby(["p", "regime"])[["eb_s2_over_spec", "eb_alpha"]].median().reset_index()
    eb.to_csv(out / "empirical_bayes.csv", index=False)
    # 7. CAMS
    if (res / "cams_crossover.csv").exists():
        c = pd.read_csv(res / "cams_crossover.csv")
        dc = rep_nrmse(c, ["p", "placement", "regime", "recon"])
        ci_table(dc, ["p", "placement", "regime", "recon"], "nrmse").to_csv(out / "cams_nrmse.csv", index=False)
        pc = dc[(dc.recon == "bayes_eb") & dc.placement.isin(["grid", "qr"])].pivot_table(
            index=["p", "regime", "rep"], columns="placement", values="nrmse").reset_index()
        pc["ratio"] = pc.grid / pc.qr
        ci_table(pc, ["p", "regime"], "ratio").to_csv(out / "cams_grid_over_qr.csv", index=False)
        S["cams_tost"] = {}
        for (p, rg), g in pc.groupby(["p", "regime"]):
            x = np.log(g.ratio.to_numpy()); n = len(x)
            h = stats.t.ppf(0.95, n - 1) * x.std(ddof=1) / np.sqrt(n)
            S["cams_tost"][f"{int(p)}|{rg}"] = dict(lo=float(np.exp(x.mean() - h)), hi=float(np.exp(x.mean() + h)),
                                                  equivalent=bool(abs(x.mean()) + h < np.log(1.05)), n=n)
        if (res / "cams_minimax_diagnostic.csv").exists():
            dg = pd.read_csv(res / "cams_minimax_diagnostic.csv")
            dg["set"] = np.where(dg.regime.str.startswith("test"), "heldout", "design")
            w = dg.groupby(["rep", "p", "placement", "set"]).pred_nrmse.max().reset_index()
            ci_table(w, ["p", "placement", "set"], "pred_nrmse").to_csv(out / "cams_minimax_diagnostic.csv", index=False)
    # 8. noise ablation and rose-breadth mechanism
    if (res / "noise_ablation.csv").exists():
        a = pd.read_csv(res / "noise_ablation.csv")
        q = a.pivot_table(index=["rep", "noise", "p", "regime"], columns="placement", values="nrmse").reset_index()
        q["grid_over_qr"] = q.grid / q.qr
        ci_table(q, ["noise", "p", "regime"], "grid_over_qr").to_csv(out / "noise_ablation_ratio.csv", index=False)
    if (res / "spread_mechanism.csv").exists():
        m = pd.read_csv(res / "spread_mechanism.csv")
        m["grid_over_qr"] = m.grid / m.qr
        ci_table(m, ["rose", "rotation", "p"], "grid_over_qr").to_csv(out / "spread_ratio.csv", index=False)
        ci_table(m[m.rotation == 0], ["rose", "p"], "energy_first_p").to_csv(out / "spread_energy.csv", index=False)
    # 9. derived comparisons for the text
    STRUCT = ["qr", "tpgr", "aopt", "gumbel", "hybrid25", "hybrid50", "hybrid75", "grid", "minimax", "minimax_ws"]
    w = d.pivot_table(index=["rep", "p", "placement", "regime"], columns="recon", values="nrmse").reset_index()
    rows = []
    for rc in ("pivcnn", "vcnn", "kriging", "bayes_nominal"):
        w["gain"] = 1 - w[rc] / w["bayes_eb"]
        a = w[w.placement.isin(STRUCT)].groupby(["rep", "p", "regime"]).gain.mean().reset_index()
        for (p, rg), g in a.groupby(["p", "regime"]):
            m, h = tci(g.gain)
            rows.append(dict(recon=rc, p=p, regime=rg, mean=m, ci95=h, n=len(g)))
        allr = a.groupby("rep").gain.mean()
        m, h = tci(allr)
        rows.append(dict(recon=rc, p="all", regime="all", mean=m, ci95=h, n=len(allr)))
    pd.DataFrame(rows).to_csv(out / "recon_gain.csv", index=False)
    e = d[(d.recon == "bayes_eb")]
    rows = []
    for (rep, p, rg), g in e.groupby(["rep", "p", "regime"]):
        st = g[g.placement.isin(STRUCT)].set_index("placement").nrmse
        rows.append(dict(rep=rep, p=p, regime=rg, spread=st.max() / st.min() - 1,
                         random_excess=g[g.placement == "random"].nrmse.item() / st.min() - 1))
    sp = pd.DataFrame(rows)
    pd.concat([ci_table(sp, ["p", "regime"], "spread").assign(what="spread"),
               ci_table(sp, ["p", "regime"], "random_excess").assign(what="random_excess")]).to_csv(
        out / "placement_spread.csv", index=False)
    piv2 = e.pivot_table(index=["rep", "p", "placement"], columns="regime", values="nrmse").reset_index()
    rows = []
    for rg in [c for c in piv2.columns if c not in ("rep", "p", "placement", "delhi_winter")]:
        piv2["inc"] = piv2[rg] / piv2["delhi_winter"] - 1
        for (p, pl), g in piv2.groupby(["p", "placement"]):
            m, h = tci(g.inc)
            rows.append(dict(p=p, placement=pl, regime=rg, mean=m, ci95=h, n=len(g)))
    pd.DataFrame(rows).to_csv(out / "shift_increase.csv", index=False)
    (out / "summary.json").write_text(json.dumps(S, indent=1, default=float))
    write_macros(out, S)
    return S


def _fmt(m, h, digits=3):
    if not np.isfinite(m):
        return "n/a", "n/a"
    v = f"{m:.{digits}f}"
    if v.startswith("-"):
        v = "\\ensuremath{-}" + v[1:]           # a true minus sign, in text or maths
    return v, (f"{v}\\,$\\pm$\\,{h:.{digits}f}" if np.isfinite(h) else v)


def write_macros(out: Path, S: dict):
    r"""paper/numbers.tex: \V{key} gives the mean, \VC{key} the mean with its 95% CI half-width.
    Keys are table|column values, e.g. \V{grid_over_qr|36|delhi_winter}."""
    lines = []
    def put(key, m, h, digits=3):
        v, vc = _fmt(m, h, digits)
        lines.append(f"\\expandafter\\def\\csname v@{key}\\endcsname{{{v}}}")
        lines.append(f"\\expandafter\\def\\csname vc@{key}\\endcsname{{{vc}}}")
    tables = {"nrmse_table": ["p", "placement", "regime", "recon"], "grid_over_qr": ["p", "regime"],
              "tail_recovery": ["p", "placement", "regime", "recon"], "tail_share": ["p", "regime"],
              "cams_nrmse": ["p", "placement", "regime", "recon"], "cams_grid_over_qr": ["p", "regime"],
              "cams_minimax_diagnostic": ["p", "placement", "set"], "noise_ablation_ratio": ["noise", "p", "regime"],
              "spread_ratio": ["rose", "rotation", "p"], "spread_energy": ["rose", "p"],
              "recon_gain": ["recon", "p", "regime"], "shift_increase": ["p", "placement", "regime"]}
    for t, keys in tables.items():
        f = out / f"{t}.csv"
        if not f.exists():
            continue
        df = pd.read_csv(f)
        pct = t in ("recon_gain", "shift_increase")
        for _, r in df.iterrows():
            k = t + "|" + "|".join(str(r[c]) for c in keys)
            if pct:
                put(k, 100 * r["mean"], 100 * r["ci95"], 1)
                if t == "recon_gain":
                    put("recon_loss|" + "|".join(str(r[c]) for c in keys), -100 * r["mean"], 100 * r["ci95"], 1)
            else:
                put(k, r["mean"], r["ci95"])
    ps = out / "placement_spread.csv"
    if ps.exists():
        for _, r in pd.read_csv(ps).iterrows():
            put(f"{r['what']}|{r['p']}|{r['regime']}", 100 * r["mean"], 100 * r["ci95"], 1)
    for name in ("tost", "cams_tost"):
        for k, v in S.get(name, {}).items():
            put(f"{name}|{k}|lo", v["lo"], float("nan"))
            put(f"{name}|{k}|hi", v["hi"], float("nan"))
            lines.append(f"\\expandafter\\def\\csname v@{name}|{k}|verdict\\endcsname{{{'equivalent' if v['equivalent'] else 'undetermined'}}}")
    for p, v in S.get("tost_count", {}).items():
        lines.append(f"\\expandafter\\def\\csname v@tost_count|{p}\\endcsname{{{v['equivalent']}}}")
        lines.append(f"\\expandafter\\def\\csname v@tost_total|{p}\\endcsname{{{v['total']}}}")
        lines.append(f"\\expandafter\\def\\csname v@tost_count3|{p}\\endcsname{{{v.get('equivalent3', 0)}}}")
    for p, v in S.get("crossover_deg", {}).items():
        put(f"crossover|{p}", v["mean"], v["ci95"], 0)
        lines.append(f"\\expandafter\\def\\csname v@crossover_n|{p}\\endcsname{{{v['n_crossing']}}}")
    for sv, mets in S.get("stress", {}).items():
        for k, v in mets.items():
            pct = k in ("decision_acc", "rel_err_p95")
            put(f"stress|{sv}|{k}", (100 if pct else 1) * v["mean"], (100 if pct else 1) * v["ci95"], 1 if pct else 3)
    for p, v in S.get("pareto", {}).items():
        NAMES = {"qr": "QR", "tpgr": "TPGR", "aopt": "A-optimal", "gumbel": "Gumbel-softmax", "hybrid25": "hybrid 25\\%",
                 "hybrid50": "hybrid 50\\%", "hybrid75": "hybrid 75\\%", "grid": "grid", "random": "random",
                 "minimax": "minimax", "minimax_ws": "minimax (wind statistics only)"}
        lines.append(f"\\expandafter\\def\\csname v@front|{p}\\endcsname{{{', '.join(NAMES[x] for x in v['front'])}}}")
        for pl, q in v["minimax_vs"].items():
            put(f"mmgain|{p}|{pl}", q["worst_gain"]["mean"], q["worst_gain"]["ci95"])
            lines.append(f"\\expandafter\\def\\csname v@mmdom|{p}|{pl}\\endcsname{{{100 * q['share_reps_dominated']:.0f}}}")
        for pl, q in v["points"].items():
            put(f"pareto|{p}|{pl}|indist", q["indist"], float("nan"))
            put(f"pareto|{p}|{pl}|worst", q["worst"], float("nan"))
            mark = "\\checkmark" if pl in v["front"] else ""
            lines.append(f"\\expandafter\\def\\csname v@pareto|{p}|{pl}|nd\\endcsname{{{mark}}}")
    nt = out / "nrmse_table.csv"
    if nt.exists():                     # least squares on grid sites, p = 36: left out of Figure 3a, quoted in the text
        d = pd.read_csv(nt)
        d = d[(d.p == 36) & (d.placement == "grid") & (d.recon == "ls")]
        put("ls_range|36|grid|min", d["mean"].min(), float("nan"), 0)
        put("ls_range|36|grid|max", d["mean"].max(), float("nan"), 0)
    eb = out / "empirical_bayes.csv"
    if eb.exists():
        for _, r in pd.read_csv(eb).iterrows():
            put(f"eb_s2|{r['p']}|{r['regime']}", r["eb_s2_over_spec"], float("nan"), 2)
    head = ["% generated by src/summarise.py from results/; do not edit",
            "\\makeatletter",
            "\\newcommand{\\V}[1]{\\ifcsname v@#1\\endcsname\\csname v@#1\\endcsname\\else\\textbf{??}\\PackageWarning{numbers}{missing #1}\\fi}",
            "\\newcommand{\\VC}[1]{\\ifcsname vc@#1\\endcsname\\csname vc@#1\\endcsname\\else\\textbf{??}\\PackageWarning{numbers}{missing #1}\\fi}"]
    paper = out.parents[1] / "paper" if out.name == "summary" else out.parent / "paper"
    paper.mkdir(exist_ok=True)
    (paper / "numbers.tex").write_text("\n".join(head + lines + ["\\makeatother"]) + "\n")


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    print(json.dumps(main(Path(sys.argv[1]) if len(sys.argv) > 1 else root / "results"), indent=1, default=float)[:4000])
