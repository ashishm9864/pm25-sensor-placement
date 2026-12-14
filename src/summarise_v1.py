"""
Every number of the version-1 add-on experiments, from results/ to results/summary/ and to the
macros of paper/numbers_v1.tex (\\V{key}, \\VC{key}, defined in numbers.tex). Replicate-level values
first, then mean and t-based 95% CI over replicates (bootstrap over days for the stations).
Usage: python src/summarise_v1.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from analysis import tci                                   # noqa: E402
from summarise import _fmt, ci_table, rep_nrmse            # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
OUT = RES / "summary"
STRUCT = ["qr", "tpgr", "aopt", "gumbel", "hybrid25", "hybrid50", "hybrid75", "grid", "minimax", "minimax_ws"]
STRUCT5 = ["qr", "tpgr", "aopt", "grid", "hybrid50"]


def gains(d, recons, base="bayes_eb", placements=STRUCT):
    """1 - nrmse(rec)/nrmse(base), mean over placements, per (rep, p, regime)."""
    w = d.pivot_table(index=["rep", "p", "placement", "regime"], columns="recon", values="nrmse").reset_index()
    w = w[w.placement.isin(placements)]
    out = []
    for rc in recons:
        if rc not in w:
            continue
        g = (1 - w[rc] / w[base]).rename("gain")
        a = w[["rep", "p", "regime"]].assign(gain=g).dropna().groupby(["rep", "p", "regime"]).gain.mean().reset_index()
        out.append(a.assign(recon=rc))
    return pd.concat(out)


def addon(S):
    files = sorted(RES.glob("addon_rep??.csv"))
    if not files:
        return
    a = pd.concat(pd.read_csv(f) for f in files)
    S["addon_reps"] = len(files)
    d = rep_nrmse(a, ["p", "placement", "regime", "recon"])
    ci_table(d, ["p", "placement", "regime", "recon"], "nrmse").to_csv(OUT / "v1_nrmse.csv", index=False)
    recs = ["cnn_none", "cnn_wind", "cnn_phys", "cnn_both", "pod_wind", "kriging", "kriging_aniso", "gp_green",
            "ls", "bayes_nominal"]
    g = gains(d, recs)
    ci_table(g, ["recon", "p", "regime"], "gain").to_csv(OUT / "v1_gain.csv", index=False)
    # gains pooled over the eight original regimes
    gp = g[g.regime != "relocated_city"].groupby(["rep", "p", "recon"]).gain.mean().reset_index()
    ci_table(gp, ["recon", "p"], "gain").to_csv(OUT / "v1_gain_pooled.csv", index=False)
    # ablation contrasts (paired by replicate, pooled over the eight original regimes and the three budgets)
    w = g[g.regime != "relocated_city"].groupby(["rep", "recon"]).gain.mean().unstack()
    con = {"wind_effect": w.cnn_wind - w.cnn_none, "physics_effect": w.cnn_phys - w.cnn_none,
           "physics_given_wind": w.cnn_both - w.cnn_wind, "both_vs_none": w.cnn_both - w.cnn_none,
           "both_vs_podwind": w.cnn_both - w.pod_wind}
    S["ablation"] = {k: dict(zip(("mean", "ci95"), tci(v))) for k, v in con.items()}
    for k in ("cnn_none", "cnn_wind", "cnn_phys", "cnn_both", "pod_wind"):
        S["ablation"][f"gain_{k}"] = dict(zip(("mean", "ci95"), tci(w[k])))
    # relocated city: placement spread, random excess and grid/QR with empirical-Bayes POD
    e = d[d.recon == "bayes_eb"]
    rows = []
    for (rep, p, rg), q in e.groupby(["rep", "p", "regime"]):
        st = q[q.placement.isin(STRUCT)].set_index("placement").nrmse
        rows.append(dict(rep=rep, p=p, regime=rg, spread=st.max() / st.min() - 1,
                         random_excess=q[q.placement == "random"].nrmse.item() / st.min() - 1,
                         grid_over_qr=st["grid"] / st["qr"]))
    sp = pd.DataFrame(rows)
    pd.concat([ci_table(sp, ["p", "regime"], c).assign(what=c) for c in ("spread", "random_excess", "grid_over_qr")]
              ).to_csv(OUT / "v1_placement.csv", index=False)
    # agreement of the retrained networks with the original run (same seeds)
    b = pd.concat(pd.read_csv(f) for f in sorted(RES.glob("bench_rep??.csv")))
    bo = rep_nrmse(b[b.recon.isin(["vcnn", "pivcnn"])], ["p", "placement", "regime", "recon"])
    bo["recon"] = bo.recon.map({"vcnn": "cnn_none", "pivcnn": "cnn_both"})
    j = bo.merge(d, on=["rep", "p", "placement", "regime", "recon"], suffixes=("_orig", "_new"))
    S["retrain_agreement"] = dict(median_rel_diff=float((j.nrmse_new / j.nrmse_orig - 1).abs().median()),
                                  p95_rel_diff=float((j.nrmse_new / j.nrmse_orig - 1).abs().quantile(0.95)),
                                  n=len(j))
    meta = [json.loads(f.read_text()) for f in sorted(RES.glob("addon_meta_rep??.json"))]
    S["pairing_max_rel_diff"] = max(m["pairing_max_rel_diff"] for m in meta)
    # anisotropic kriging lengths
    k = a[a.recon == "kriging_aniso"]
    S["aniso_lengths_km"] = dict(lpar=float(k.kr_lpar.median()), lperp=float(k.kr_lperp.median()))


def calibration(S):
    files = sorted(RES.glob("calib_rep??.csv"))
    if not files:
        return
    c = pd.concat(pd.read_csv(f) for f in files)
    fix = sorted(RES.glob("calib_green_exact_rep??.csv"))
    if fix:                                       # Green's GP with the exact prior variance
        c = pd.concat([c[c.recon != "gp_green"], pd.concat(pd.read_csv(f) for f in fix)])
    c["bss"] = 1 - c.brier / c.brier_ref
    c["shift"] = np.where(c.regime == "delhi_winter", "in_season", "shifted")
    r = c.groupby(["rep", "recon", "shift"])[["cov90", "cov50", "bss", "ece"]].mean().reset_index()
    rows = []
    for col in ("cov90", "cov50", "bss", "ece"):
        rows.append(ci_table(r, ["recon", "shift"], col).assign(metric=col))
    pd.concat(rows).to_csv(OUT / "v1_calibration.csv", index=False)
    r2 = c.groupby(["rep", "recon", "regime"])[["cov90", "bss", "ece"]].mean().reset_index()
    pd.concat([ci_table(r2, ["recon", "regime"], col).assign(metric=col) for col in ("cov90", "bss", "ece")]).to_csv(
        OUT / "v1_calibration_by_regime.csv", index=False)
    # pooled reliability bins
    bins = c.groupby(["recon", "shift"])[[f"{x}{k}" for x in "npo" for k in range(10)]].sum()
    bins.to_csv(OUT / "v1_reliability_bins.csv")


def sweep(S):
    f = RES / "param_sweep.csv"
    if not f.exists():
        return
    s = pd.read_csv(f)
    rows = []
    for (ka, la, rep, rg, p), q in s.groupby(["kappa", "lam", "rep", "regime", "p"]):
        e = q.set_index("placement").nrmse
        st = e[STRUCT5]
        jit = e[[x for x in e.index if x.startswith("jitter")]]
        rows.append(dict(kappa=ka, lam=la, rep=rep, regime=rg, p=p, spread=st.max() / st.min() - 1,
                         grid_over_qr=e["grid"] / e["qr"], random_excess=e["random"] / st.min() - 1,
                         jitter_excess=(jit / e["grid"]).mean() - 1, jitter_excess_max=(jit / e["grid"]).max() - 1,
                         energy=q.energy_first_p.iloc[0]))
    r = pd.DataFrame(rows)
    pd.concat([ci_table(r, ["kappa", "lam", "regime", "p"], c).assign(what=c)
               for c in ("spread", "grid_over_qr", "random_excess", "jitter_excess", "jitter_excess_max", "energy")]
              ).to_csv(OUT / "v1_sweep.csv", index=False)
    rg = r.groupby(["kappa", "lam", "p"])
    S["sweep_range"] = {}
    for p, q in r.groupby("p"):
        m = q.groupby(["kappa", "lam", "regime"])[["spread", "grid_over_qr", "random_excess", "jitter_excess"]].mean()
        S["sweep_range"][int(p)] = {c: dict(min=float(m[c].min()), max=float(m[c].max())) for c in m.columns}
        ins = m.xs("delhi_winter", level="regime")
        S["sweep_range"][int(p)]["in_season_grid_over_qr"] = dict(min=float(ins.grid_over_qr.min()),
                                                                  max=float(ins.grid_over_qr.max()))


def unsteady(S):
    f = RES / "unsteady.csv"
    if not f.exists():
        return
    u = pd.read_csv(f)
    u["nrmse"] = np.sqrt(u.sse / u.denom)
    rows = []
    for (lam, rep, tr, rg, p), q in u.groupby(["lam", "rep", "transport", "regime", "p"]):
        e = q.set_index("placement").nrmse
        st = e[STRUCT5]
        rows.append(dict(lam=lam, rep=rep, transport=tr, regime=rg, p=p, spread=st.max() / st.min() - 1,
                         grid_over_qr=e["grid"] / e["qr"], random_excess=e["random"] / st.min() - 1,
                         best=st.min()))
    r = pd.DataFrame(rows)
    pd.concat([ci_table(r, ["lam", "transport", "regime", "p"], c).assign(what=c)
               for c in ("spread", "grid_over_qr", "random_excess", "best")]).to_csv(OUT / "v1_unsteady.csv", index=False)
    m = r[r.p == 36].groupby(["lam", "transport", "regime"]).grid_over_qr.mean()
    S["unst_range"] = {float(l): dict(min=float(m.loc[l].min()), max=float(m.loc[l].max())) for l in m.index.levels[0]}


def stations(S):
    f = RES / "stations.csv"
    if not f.exists():
        return
    s = pd.read_csv(f)
    fixed = s[~s.placement.str.startswith("random")]
    rnd = s[s.placement.str.startswith("random")].groupby(["p", "season", "recon"]).nrmse.agg(
        mean="mean", q05=lambda x: x.quantile(0.05), q95=lambda x: x.quantile(0.95)).reset_index()
    fixed.to_csv(OUT / "v1_stations.csv", index=False)
    rnd.to_csv(OUT / "v1_stations_random.csv", index=False)
    c = RES / "stations_calib.csv"
    if c.exists():
        cc = pd.read_csv(c)
        cc["bss"] = np.where(cc.brier_ref > 0, 1 - cc.brier / cc.brier_ref.where(cc.brier_ref > 0), np.nan)
        cc.groupby(["season", "recon"])[["cov90", "cov50", "bss", "ece", "exceed_rate"]].mean().reset_index().to_csv(
            OUT / "v1_stations_calib.csv", index=False)
    m = json.loads((RES / "stations_meta.json").read_text())
    S["stations"] = dict(n_probed=len(m["stations"]), n_kept=len(m["kept"]), n_kept_minus12=len(m["kept"]) - 12)
    j = fixed[fixed.season == "year"].merge(rnd[rnd.season == "year"], on=["p", "season", "recon"])
    inside = ((j.nrmse >= j.q05) & (j.nrmse <= j.q95))
    S["stations"]["year_inside_random_range"] = f"{int(inside.sum())} of {len(inside)}"


def impact(S):
    """Hierarchy of impact at p = 36: how much each factor moves the normalised RMSE (per replicate,
    then mean and 95% CI)."""
    I = {}
    files = sorted(RES.glob("addon_rep??.csv"))
    if files:
        a = pd.concat(pd.read_csv(f) for f in files)
        d = rep_nrmse(a[(a.p == 36) & a.placement.isin(STRUCT)], ["p", "placement", "regime", "recon"])
        m = d[d.regime == "delhi_winter"].groupby(["rep", "recon"]).nrmse.mean().unstack()
        # the paper's nine reconstructors without least squares: Bayes (spec, EB), kriging, Voronoi-CNN (cnn_none),
        # PI-VCNN (cnn_both), wind-matched POD, wind-aligned kriging, Green's GP
        cols = [c for c in ("bayes_nominal", "bayes_eb", "kriging", "kriging_aniso", "gp_green", "pod_wind", "cnn_none", "cnn_both") if c in m]
        I["reconstructor"] = m[cols].max(1) / m[cols].min(1) - 1
    f = RES / "noise_ablation.csv"
    if f.exists():
        n = pd.read_csv(f)
        n = n[(n.p == 36) & (n.placement == "qr") & (n.regime == "delhi_winter")].pivot_table(index="rep", columns="noise", values="nrmse")
        I["sensor_noise"] = n[0.15] / n[0.01] - 1
    f = RES / "unsteady.csv"
    if f.exists():
        u = pd.read_csv(f)
        u = u[(u.lam == 1.0) & (u.p == 36) & (u.regime == "delhi_winter") & u.placement.isin(STRUCT5)]
        u["nrmse"] = np.sqrt(u.sse / u.denom)
        b = u.pivot_table(index=["rep", "placement"], columns="transport", values="nrmse")
        I["wind_history"] = (b.unsteady / b.steady - 1).abs().groupby("rep").mean()
    S["impact"] = {k: dict(zip(("mean", "ci95"), tci(v))) for k, v in I.items()}


def write_macros(S):
    lines = []

    def put(key, m, h, digits=3):
        v, vc = _fmt(m, h, digits)
        lines.append(f"\\expandafter\\def\\csname v@{key}\\endcsname{{{v}}}")
        lines.append(f"\\expandafter\\def\\csname vc@{key}\\endcsname{{{vc}}}")

    def table(name, keys, pct=False, digits=3, col_m="mean", col_h="ci95", prefix=None):
        f = OUT / f"{name}.csv"
        if not f.exists():
            return
        for _, r in pd.read_csv(f).iterrows():
            k = (prefix or name) + "|" + "|".join(str(r[c]) for c in keys)
            put(k, (100 if pct else 1) * r[col_m], (100 if pct else 1) * r[col_h], 1 if pct else digits)

    table("v1_nrmse", ["p", "placement", "regime", "recon"])
    table("v1_gain", ["recon", "p", "regime"], pct=True)
    f = OUT / "v1_gain.csv"
    if f.exists():                                   # error increase over Bayesian POD (= minus the gain)
        for _, r in pd.read_csv(f).iterrows():
            put(f"v1_loss|{r['recon']}|{r['p']}|{r['regime']}", -100 * r["mean"], 100 * r["ci95"], 1)
    table("v1_gain_pooled", ["recon", "p"], pct=True)
    f = OUT / "v1_placement.csv"
    if f.exists():
        for _, r in pd.read_csv(f).iterrows():
            pct = r["what"] != "grid_over_qr"
            put(f"v1_{r['what']}|{r['p']}|{r['regime']}", (100 if pct else 1) * r["mean"],
                (100 if pct else 1) * r["ci95"], 1 if pct else 3)
    f = OUT / "v1_calibration.csv"
    if f.exists():
        for _, r in pd.read_csv(f).iterrows():
            pct = r["metric"] in ("cov90", "cov50", "bss")
            put(f"v1_cal|{r['metric']}|{r['recon']}|{r['shift']}", (100 if pct else 1) * r["mean"],
                (100 if pct else 1) * r["ci95"], 1 if pct else 3)
    f = OUT / "v1_sweep.csv"
    if f.exists():
        for _, r in pd.read_csv(f).iterrows():
            pct = r["what"] not in ("grid_over_qr", "energy")
            put(f"v1_sweep|{r['what']}|{r['kappa']}|{r['lam']}|{r['regime']}|{r['p']}",
                (100 if pct else 1) * r["mean"], (100 if pct else 1) * r["ci95"], 1 if pct else 3)
    f = OUT / "v1_unsteady.csv"
    if f.exists():
        for _, r in pd.read_csv(f).iterrows():
            pct = r["what"] in ("spread", "random_excess")
            put(f"v1_unst|{r['what']}|{r['lam']}|{r['transport']}|{r['regime']}|{r['p']}",
                (100 if pct else 1) * r["mean"], (100 if pct else 1) * r["ci95"], 1 if pct else 3)
    for l, v in S.get("unst_range", {}).items():
        put(f"v1_unstrange|{l}|min", v["min"], float("nan"), 2)
        put(f"v1_unstrange|{l}|max", v["max"], float("nan"), 2)
    for k, v in S.get("impact", {}).items():
        put(f"v1_impact|{k}", 100 * v["mean"], 100 * v["ci95"], 1)
    for k, v in S.get("ablation", {}).items():
        put(f"v1_abl|{k}", 100 * v["mean"], 100 * v["ci95"], 1)
    for p, v in S.get("sweep_range", {}).items():
        for c, mm in v.items():
            pct = c not in ("grid_over_qr", "in_season_grid_over_qr")
            put(f"v1_sweeprange|{p}|{c}|min", (100 if pct else 1) * mm["min"], float("nan"), 1 if pct else 3)
            put(f"v1_sweeprange|{p}|{c}|max", (100 if pct else 1) * mm["max"], float("nan"), 1 if pct else 3)
    for k, v in S.get("retrain_agreement", {}).items():
        put(f"v1_retrain|{k}", (100 * v) if k != "n" else v, float("nan"), 1 if k != "n" else 0)
    if "addon_reps" in S:
        lines.append(f"\\expandafter\\def\\csname v@v1_reps\\endcsname{{{S['addon_reps']}}}")
    if "pairing_max_rel_diff" in S:
        mant, ex = f"{S['pairing_max_rel_diff']:.0e}".split("e")          # e.g. 8e-06 -> 8\times10^{-6}
        lines.append(f"\\expandafter\\def\\csname v@v1_pairing\\endcsname{{\\ensuremath{{{mant}\\times10^{{{int(ex)}}}}}}}")
    for k, v in S.get("aniso_lengths_km", {}).items():
        put(f"v1_aniso|{k}", v, float("nan"), 2)
    f = OUT / "v1_stations.csv"
    if f.exists():
        for _, r in pd.read_csv(f).iterrows():
            v, vc = _fmt(r["nrmse"], float("nan"))
            key = f"v1_st|{r['p']}|{r['placement']}|{r['season']}|{r['recon']}"
            lines.append(f"\\expandafter\\def\\csname v@{key}\\endcsname{{{v}}}")
            lines.append(f"\\expandafter\\def\\csname vc@{key}\\endcsname{{{v} ({r['ci_lo']:.3f}--{r['ci_hi']:.3f})}}")
        for _, r in pd.read_csv(OUT / "v1_stations_random.csv").iterrows():
            key = f"v1_st|{r['p']}|random|{r['season']}|{r['recon']}"
            lines.append(f"\\expandafter\\def\\csname v@{key}\\endcsname{{{r['mean']:.3f}}}")
            lines.append(f"\\expandafter\\def\\csname vc@{key}\\endcsname{{{r['mean']:.3f} ({r['q05']:.3f}--{r['q95']:.3f})}}")
    f = OUT / "v1_stations_calib.csv"
    if f.exists():
        for _, r in pd.read_csv(f).iterrows():
            for col in ("cov90", "bss", "exceed_rate"):
                put(f"v1_stcal|{col}|{r['season']}|{r['recon']}", 100 * r[col], float("nan"), 1)
    f = RES / "stations_correlation.csv"
    if f.exists():
        for _, r in pd.read_csv(f).iterrows():
            put(f"v1_stcorr|{r['season']}|{int(r['year'])}", r["mean_corr"], float("nan"), 2)
            if "mean_corr_anom" in r:
                put(f"v1_stcorra|{r['season']}|{int(r['year'])}", r["mean_corr_anom"], float("nan"), 2)
    f = RES / "stations_imputation.csv"
    if f.exists():
        r = pd.read_csv(f).iloc[0]
        put("v1_stimp|missing_pct", r["missing_pct"], float("nan"), 1)
        put("v1_stimp|complete_days", r["complete_days"], float("nan"), 0)
        put("v1_stimp|n_days", r["n_days"], float("nan"), 0)
        put("v1_stimp|observed_var", r["observed_var"], float("nan"), 0)
        put("v1_stimp|imputed_msd", r["imputed_msd"], float("nan"), 0)
    f = RES / "stations_variability.csv"
    if f.exists():
        for _, r in pd.read_csv(f).iterrows():
            put(f"v1_stvar|{r['season']}|{int(r['year'])}", r["mean_var"], float("nan"), 0)
    f = RES / "stations_monsoon_check.csv"
    if f.exists():
        mc = pd.read_csv(f)
        for _, r in mc.iterrows():
            key = r["name"].split(",")[0].replace(" ", "")
            put(f"v1_stmon|{key}|max_2026", r["max_2026"], float("nan"), 0)
            put(f"v1_stmon|{key}|ratio", 100 * (r["ratio_2026_2025"] - 1), float("nan"), 0)
            put(f"v1_stmon|{key}|sd_2026", r["sd_2026"], float("nan"), 0)
        put("v1_stmon|median_sd_2026", float(mc.sd_2026.median()), float("nan"), 0)
    f = RES / "cams_minimax_diagnostic.csv"
    if f.exists():
        dg = pd.read_csv(f)
        put("v1_cams_shrink|lw", 100 * dg.shrink_lw.mean(), float("nan"), 0)
        put("v1_cams_shrink|oas", 100 * dg.shrink_oas.mean(), float("nan"), 0)
    for k, v in S.get("stations", {}).items():
        lines.append(f"\\expandafter\\def\\csname v@v1_st|{k}\\endcsname{{{v}}}")
    f = RES / "cams_moment_shift.csv"
    if f.exists():
        for _, r in pd.read_csv(f).iterrows():
            for col in ("design_vs_test", "bootstrap_mean", "design_year1_vs_year2"):
                put(f"v1_camsshift|{r['season']}|{col}", 100 * r[col], float("nan"), 0)
    (ROOT / "paper" / "numbers_v1.tex").write_text(
        "% generated by src/summarise_v1.py from results/; do not edit\n\\makeatletter\n" + "\n".join(lines)
        + "\n\\makeatother\n")


def main():
    OUT.mkdir(exist_ok=True)
    S = {}
    for f in (addon, calibration, sweep, unsteady, stations, impact):
        f(S)
    (OUT / "summary_v1.json").write_text(json.dumps(S, indent=1, default=float))
    write_macros(S)
    return S


if __name__ == "__main__":
    print(json.dumps(main(), indent=1, default=float)[:6000])
