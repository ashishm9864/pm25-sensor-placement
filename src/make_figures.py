"""
Figures for the v3 paper, from results/ (bench_rep*.csv, risk_rep*.csv, placements_rep*.json,
cams_crossover.csv) and the cached ERA5 roses. Plain matplotlib; every panel states n and what its
interval is. Usage: python src/make_figures.py [results_dir] [figures_dir]
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt          # noqa: E402
import matplotlib.ticker                  # noqa: E402
import numpy as np                       # noqa: E402
import pandas as pd                      # noqa: E402
from scipy import stats                  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))

plt.rcParams.update({
    "font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9, "legend.fontsize": 8,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False, "axes.spines.right": False,
    "axes.titlelocation": "left", "legend.frameon": False, "savefig.dpi": 400, "savefig.bbox": "tight",
    "pdf.fonttype": 42, "xtick.direction": "out", "ytick.direction": "out",
})
FULL, HALF = 7.2, 3.5
META_GREY = "#6b6b6b"

REGIMES = ["delhi_winter", "winter_rot30", "winter_rot60", "winter_rot90", "winter_rot180",
           "delhi_postmonsoon", "delhi_monsoon", "mumbai_all"]
REG_LABEL = {"delhi_winter": "Delhi winter\n(training)", "winter_rot30": "rot 30°", "winter_rot60": "rot 60°",
             "winter_rot90": "rot 90°", "winter_rot180": "rot 180°", "delhi_postmonsoon": "Delhi\npost-monsoon",
             "delhi_monsoon": "Delhi\nmonsoon", "mumbai_all": "Mumbai"}
PLACEMENTS = ["qr", "tpgr", "aopt", "gumbel", "hybrid25", "hybrid50", "hybrid75", "grid", "random",
              "minimax", "minimax_ws"]
PL_LABEL = {"qr": "QR", "tpgr": "TPGR", "aopt": "A-optimal", "gumbel": "Gumbel-softmax",
            "hybrid25": "hybrid 25%", "hybrid50": "hybrid 50%", "hybrid75": "hybrid 75%", "grid": "grid",
            "random": "random", "minimax": "minimax (Alg. 1)", "minimax_ws": "minimax, wind stats only"}
PL_COLOR = {"qr": "#c45a00", "tpgr": "#e08a3c", "aopt": "#a0522d", "gumbel": "#e3b35c",
            "hybrid25": "#9fd3c7", "hybrid50": "#4fa89a", "hybrid75": "#23766b",
            "grid": "#1f5fa8", "random": "#9a9a9a", "minimax": "#6a2c91", "minimax_ws": "#b28ad1"}
RECONS = ["ls", "bayes_nominal", "bayes_eb", "kriging", "vcnn", "pivcnn"]
RC_LABEL = {"ls": "least squares", "bayes_nominal": "Bayes (spec noise)", "bayes_eb": "Bayes (emp. Bayes)",
            "kriging": "kriging", "vcnn": "Voronoi-CNN", "pivcnn": "PI-VCNN"}
RC_COLOR = {"ls": "#9a9a9a", "bayes_nominal": "#8fb3dd", "bayes_eb": "#1f5fa8", "kriging": "#2e8b57",
            "vcnn": "#e08a3c", "pivcnn": "#6a2c91"}
SHORT = {"delhi_winter": "Delhi winter", "winter_rot30": "rot 30°", "winter_rot60": "rot 60°",
         "winter_rot90": "rot 90°", "winter_rot180": "rot 180°", "delhi_postmonsoon": "post-\nmonsoon",
         "delhi_monsoon": "monsoon", "mumbai_all": "Mumbai"}
SURR_LABEL = {"exact": "exact model", "kappa_x0.5": "κ × 0.5", "kappa_x3": "κ × 3",
              "missing_hotspot": "missing hotspot", "coarse_rose": "8-sector rose",
              "wind_stats_only": "wind statistics only"}


def letter(ax, s, dx=-0.16, dy=1.04):
    ax.text(dx, dy, s, transform=ax.transAxes, fontweight="bold", fontsize=10, va="bottom")


def tci(x):
    x = np.asarray(x, float)
    if len(x) < 2:
        return float(np.mean(x)), np.nan
    return float(x.mean()), float(stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x)))


def rep_nrmse(df, keys):
    g = df.groupby(keys + ["rep"])[["sse", "denom"]].sum()
    return np.sqrt(g.sse / g.denom).rename("nrmse").reset_index()


def load(res: Path):
    b = pd.concat([pd.read_csv(f) for f in sorted(res.glob("bench_rep*.csv"))], ignore_index=True)
    r = pd.concat([pd.read_csv(f) for f in sorted(res.glob("risk_rep*.csv"))], ignore_index=True)
    return b, r


# ------------------------------------------------------------------------------------------------
def fig_setup(res: Path, roses: dict):
    """Fig. 1: seasonal ERA5 wind roses; one Delhi-winter map with p = 36 sites of three methods."""
    import placements as P
    from city import City, Regime
    fig = plt.figure(figsize=(FULL, 4.3))
    names = ["delhi_winter", "delhi_postmonsoon", "delhi_monsoon", "mumbai_all"]
    for k, nm in enumerate(names):
        ax = fig.add_axes([0.035 + 0.23 * k, 0.56, 0.17, 0.34], projection="polar")
        ro = roses[nm]
        th = np.deg2rad(ro.dir_deg)
        ax.bar(th, ro.prob.sum(1) * 100, width=np.deg2rad(10), color="#1f5fa8", alpha=0.85, linewidth=0)
        ax.set_theta_zero_location("N")
        ax.set_theta_direction(-1)
        ax.set_xticks(np.deg2rad([0, 90, 180, 270]))
        ax.set_xticklabels(["N", "E", "S", "W"])
        ax.tick_params(labelsize=7, pad=-2)
        ax.set_yticklabels([])
        ax.set_title(REG_LABEL[nm].replace("\n", " ").replace(" (training)", ""), fontsize=8, loc="center", pad=8)
        if k == 0:
            ax.text(-0.25, 1.18, "a", transform=ax.transAxes, fontweight="bold", fontsize=10)
    fig.text(0.02, 0.50, "Bars: share of hours the wind blows from each 10° sector (ERA5 2022–2024).",
             fontsize=7, color=META_GREY)
    meta = json.loads(sorted(res.glob("placements_rep*.json"))[0].read_text())
    sites = {k: np.array(v) for k, v in meta["sites"].items()}
    c = City()
    X, *_ = c.maps(Regime("w", roses["delhi_winter"], np.array([0.6])), 1, np.random.default_rng(7))
    for k, pl in enumerate(["grid", "qr", "minimax"]):
        ax = fig.add_axes([0.07 + 0.27 * k, 0.05, 0.21, 0.38])
        im = ax.imshow(X[:, 0].reshape(64, 64).T, origin="lower", extent=[0, 10, 0, 10], cmap="magma_r",
                       vmin=0, vmax=float(X.max()))
        S = sites[f"{pl}|36"]
        i, j = np.divmod(S, 64)
        ax.plot((i + 0.5) * 10 / 64, (j + 0.5) * 10 / 64, "o", ms=3.2, mfc="white", mec="black", mew=0.6)
        ax.set_title(f"{PL_LABEL[pl]}, p = 36", fontsize=8)
        ax.set_xticks([0, 5, 10])
        ax.set_yticks([0, 5, 10])
        if k == 0:
            ax.set_ylabel("y (km)")
            ax.text(-0.3, 1.04, "b", transform=ax.transAxes, fontweight="bold", fontsize=10)
        ax.set_xlabel("x (km)")
    cax = fig.add_axes([0.86, 0.07, 0.012, 0.34])
    cb = fig.colorbar(im, cax=cax)
    cb.set_label("concentration (a.u.)")
    cb.ax.tick_params(labelsize=7)
    return fig


def fig_benchmark(b: pd.DataFrame, abl: pd.DataFrame | None = None):
    """Fig. 2: (a) nRMSE per placement and regime at p = 36 (empirical-Bayes reconstructor);
    (b) grid/QR error ratio against the rotation of the Delhi winter rose; (c) on real seasons."""
    fig = plt.figure(figsize=(FULL, 5.4))
    gtop = fig.add_gridspec(1, 1, left=0.1, right=0.71, top=0.96, bottom=0.62)
    gs = fig.add_gridspec(1, 3, wspace=0.45, left=0.12, right=0.97, top=0.47, bottom=0.2)
    ax = fig.add_subplot(gtop[0, 0])
    d = rep_nrmse(b[(b.recon == "bayes_eb") & (b.p == 36)], ["placement", "regime"])
    xs = np.arange(len(REGIMES))
    w = 0.8 / len(PLACEMENTS)
    for k, pl in enumerate(PLACEMENTS):
        m, ci = zip(*[tci(d[(d.placement == pl) & (d.regime == r)].nrmse) for r in REGIMES])
        ax.errorbar(xs - 0.4 + (k + 0.5) * w, m, yerr=ci, fmt="o", ms=2.8, lw=0.8, color=PL_COLOR[pl],
                    label=PL_LABEL[pl], zorder=3 if pl in ("grid", "qr", "minimax") else 2)
    ax.set_xticks(xs)
    ax.set_xticklabels([SHORT[r] for r in REGIMES])
    ax.set_ylabel("normalised RMSE")
    ax.set_title("Error of every placement in every test regime (p = 36)")
    ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.5), fontsize=7, handletextpad=0.2)
    letter(ax, "a", dx=-0.07)
    d = rep_nrmse(b[(b.recon == "bayes_eb") & b.placement.isin(["grid", "qr"])], ["p", "placement", "regime"])
    piv = d.pivot_table(index=["p", "regime", "rep"], columns="placement", values="nrmse").reset_index()
    piv["ratio"] = piv.grid / piv.qr
    cols = {16: "#8fb3dd", 36: "#1f5fa8", 64: "#0b2f5c"}
    ax = fig.add_subplot(gs[0, 0])
    rot = ["delhi_winter"] + [f"winter_rot{a}" for a in (30, 60, 90, 180)]
    ang = [0, 30, 60, 90, 180]
    for p, mk in zip((16, 36, 64), ("o", "s", "^")):
        m, ci = zip(*[tci(piv[(piv.p == p) & (piv.regime == r)].ratio) for r in rot])
        ax.errorbar(ang, m, yerr=ci, fmt=mk + "-", ms=3, lw=0.8, label=f"p = {p}", color=cols[p])
    ax.axhline(1, color=META_GREY, lw=0.6, ls="--")
    ax.set_xticks(ang)
    ax.set_xlabel("rotation of winter rose (°)")
    ax.set_ylabel("grid error / QR error\n(below 1: grid wins)")
    ax.set_title("Controlled wind shift")
    ax.legend(fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.32), ncol=3, columnspacing=0.8,
              handletextpad=0.3)
    letter(ax, "b", dx=-0.2)
    ax = fig.add_subplot(gs[0, 1], sharey=ax)
    seas = ["delhi_winter", "delhi_postmonsoon", "delhi_monsoon", "mumbai_all"]
    for p, mk in zip((16, 36, 64), ("o", "s", "^")):
        m, ci = zip(*[tci(piv[(piv.p == p) & (piv.regime == r)].ratio) for r in seas])
        ax.errorbar(np.arange(4) + (p - 36) / 150, m, yerr=ci, fmt=mk, ms=3, lw=0.8, color=cols[p])
    ax.axhline(1, color=META_GREY, lw=0.6, ls="--")
    ax.set_xticks(np.arange(4))
    ax.set_xticklabels(["winter", "post-mons.", "monsoon", "Mumbai"], rotation=35, ha="right")
    ax.set_title("Real seasons and city")
    ax.tick_params(labelleft=False)
    letter(ax, "c", dx=-0.12)
    if abl is None:
        ax.text(1.03, 0.5, "below 1:\ngrid wins", transform=ax.transAxes, fontsize=7, color=META_GREY, va="center")
    if abl is not None:
        ax = fig.add_subplot(gs[0, 2])
        q = abl[abl.p == 36].assign(ratio=lambda t: t.grid / t.qr)
        for rose, col, ls_, lab_ in (("real", "#1f5fa8", "-", "real ERA5 rose"), ("narrow", "#c45a00", "--", "narrowed to ±20°")):
            m, ci = zip(*[tci(q[(q.rose == rose) & (q.rotation == a)].ratio) for a in (0, 90, 180)])
            ax.errorbar([0, 90, 180], m, yerr=ci, fmt="o" + ls_, ms=3, lw=0.8, color=col, label=lab_)
        ax.axhline(1, color=META_GREY, lw=0.6, ls="--")
        ax.set_xticks([0, 90, 180])
        ax.set_xlabel("rotation (°), 1% noise")
        ax.set_title("Why: breadth of the rose")
        ax.legend(fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.32), ncol=1, handletextpad=0.3)
        letter(ax, "d", dx=-0.25)
    return fig


def fig_stress(b: pd.DataFrame, r: pd.DataFrame):
    """Fig. 3: pre-deployment risk from surrogates vs measured error of the nominal Bayes estimator."""
    meas = rep_nrmse(b[b.recon == "bayes_nominal"], ["p", "placement", "regime"])
    j = r.merge(meas, on=["rep", "p", "placement", "regime"])
    fig = plt.figure(figsize=(FULL, 3.6))
    gs = fig.add_gridspec(2, 2, width_ratios=[1, 1.15], hspace=0.95, wspace=0.62,
                          left=0.08, right=0.98, top=0.92, bottom=0.14)
    ax = fig.add_subplot(gs[:, 0])
    e = j[j.surrogate == "exact"]
    ax.scatter(e.pred_nrmse, e.nrmse, s=4, alpha=0.35, color="#1f5fa8", linewidths=0)
    ax.plot([0, 1.5], [0, 1.5], color=META_GREY, lw=0.6, ls="--")
    ax.set_xlim(0, 1.5)
    ax.set_ylim(0, 1.5)
    ax.set_aspect("equal")
    ax.set_xlabel("predicted nRMSE (exact surrogate)")
    ax.set_ylabel("measured nRMSE")
    ax.set_title("Predicted against measured error")
    ins = ax.inset_axes([0.56, 0.1, 0.4, 0.3])
    res = e.nrmse - e.pred_nrmse
    ins.hist(res, bins=40, color="#1f5fa8")
    ins.axvline(0, color=META_GREY, lw=0.5)
    ins.set_title("measured − predicted", fontsize=7, loc="center", pad=2)
    ins.tick_params(labelsize=7)
    ins.set_yticks([])
    for side in ("top", "right", "left"):
        ins.spines[side].set_visible(False)
    letter(ax, "a", dx=-0.2)
    order = list(SURR_LABEL)
    rows = []
    for (rep, p, reg, sv), g in j.groupby(["rep", "p", "regime", "surrogate"]):
        rows.append(dict(rep=rep, surrogate=sv, rho=stats.spearmanr(g.pred_nrmse, g.nrmse).statistic))
    rho = pd.DataFrame(rows).groupby(["surrogate", "rep"]).rho.mean().reset_index()
    gq = j[j.placement.isin(["grid", "qr"])].pivot_table(index=["rep", "p", "regime", "surrogate"],
                                                         columns="placement", values=["pred_nrmse", "nrmse"])
    acc = ((gq[("pred_nrmse", "grid")] < gq[("pred_nrmse", "qr")]) ==
           (gq[("nrmse", "grid")] < gq[("nrmse", "qr")])).rename("ok").reset_index()
    acc = acc.groupby(["surrogate", "rep"]).ok.mean().reset_index()
    for k, (vals, col, xl, tt, lt) in enumerate([
            (rho.rename(columns={"rho": "v"}), "#8fb3dd", "Spearman ρ over the 11 placements", "Ranking of placements", "b"),
            (acc.rename(columns={"ok": "v"}), "#4fa89a", "share of right grid-or-QR calls", "Grid-or-QR decision", "c")]):
        ax = fig.add_subplot(gs[k, 1])
        m, ci = zip(*[tci(vals[vals.surrogate == s_].v) for s_ in order])
        ax.barh(np.arange(len(order)), m, xerr=ci, color=col, height=0.65, error_kw=dict(lw=0.8))
        ax.set_yticks(np.arange(len(order)))
        ax.set_yticklabels([SURR_LABEL[s_] for s_ in order])
        ax.invert_yaxis()
        ax.set_xlim(0, 1.1)
        ax.set_xticks([0, 0.25, 0.5, 0.75, 1])
        if k == 1:
            ax.axvline(0.5, color=META_GREY, lw=0.6, ls="--")
        ax.set_xlabel(xl)
        ax.set_title(tt)
        letter(ax, lt, dx=-0.5)
    return fig


def fig_pareto(b: pd.DataFrame):
    """Fig. 4: in-distribution vs worst-case error for every placement (Algorithm 1)."""
    d = rep_nrmse(b[b.recon == "bayes_eb"], ["p", "placement", "regime"])
    fig, axs = plt.subplots(1, 3, figsize=(FULL, 2.5))
    fig.subplots_adjust(left=0.08, right=0.75, wspace=0.42, bottom=0.18, top=0.88)
    for ax, p in zip(axs, (16, 36, 64)):
        g = d[d.p == p]
        indist = g[g.regime == "delhi_winter"].set_index(["placement", "rep"]).nrmse
        worst = g.groupby(["placement", "rep"]).nrmse.max()
        for pl in PLACEMENTS:
            xm, xc = tci(indist.loc[pl])
            ym, yc = tci(worst.loc[pl])
            ax.errorbar(xm, ym, xerr=xc, yerr=yc, fmt="o", ms=4.5 if pl.startswith("minimax") else 3.2,
                        color=PL_COLOR[pl], lw=0.7, label=PL_LABEL[pl])
        ax.set_title(f"p = {p}")
        ax.set_xlabel("nRMSE, Delhi winter")
        ax.margins(0.1)
    axs[0].set_ylabel("worst nRMSE, 8 regimes")
    axs[2].legend(fontsize=7, loc="center left", bbox_to_anchor=(1.02, 0.5), handletextpad=0.2)
    return fig


def fig_recon(b: pd.DataFrame):
    """Fig. 5: reconstructors on grid sites (p = 36) across regimes, and tail recovery."""
    fig = plt.figure(figsize=(FULL, 3.5))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.25, 1], wspace=0.72, left=0.09, right=0.97, top=0.9, bottom=0.34)
    d = rep_nrmse(b[(b.p == 36) & (b.placement == "grid")], ["recon", "regime"])
    xs = np.arange(len(REGIMES))
    ax = fig.add_subplot(gs[0])
    shown = [rc for rc in RECONS if rc != "ls"]       # least squares (100-200x the mean-map error) is quoted in the text
    for k, rc in enumerate(shown):
        m, ci = zip(*[tci(d[(d.recon == rc) & (d.regime == rg)].nrmse) for rg in REGIMES])
        ax.errorbar(xs - 0.24 + 0.12 * k, m, yerr=ci, fmt="o", ms=2.8, lw=0.8, color=RC_COLOR[rc], label=RC_LABEL[rc])
    ax.set_xticks(xs)
    ax.set_xticklabels([SHORT[r].replace("-\n", "-").replace("\n", " ") for r in REGIMES], rotation=40, ha="right")
    ax.set_ylabel("normalised RMSE")
    ax.set_title("Five reconstructors on grid sites (p = 36)")
    ax.legend(fontsize=7, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.3), handletextpad=0.2, columnspacing=0.8)
    letter(ax, "a", dx=-0.14)
    g = b[(b.p == 36) & b.placement.isin(["grid", "qr"]) & b.regime.isin(["delhi_winter", "winter_rot90"])]
    g = g.groupby(["placement", "recon", "regime", "rep"])[["tail", "tail_truth"]].sum().reset_index()
    g["rec"] = 1 - g["tail"] / g["tail_truth"]
    ax = fig.add_subplot(gs[1])
    for k, (pl, rg) in enumerate([("qr", "delhi_winter"), ("qr", "winter_rot90"), ("grid", "delhi_winter"),
                                  ("grid", "winter_rot90")]):
        m, ci = zip(*[tci(g[(g.placement == pl) & (g.recon == rc) & (g.regime == rg)].rec) for rc in RECONS])
        ax.barh(np.arange(len(RECONS)) + (k - 1.5) * 0.2, m, xerr=ci, height=0.19,
                color=PL_COLOR[pl], alpha=1.0 if rg == "delhi_winter" else 0.45, error_kw=dict(lw=0.6),
                label=f"{PL_LABEL[pl]}, {'training season' if rg == 'delhi_winter' else 'rot 90°'}")
    i_ls = RECONS.index("ls")
    ax.text(0.004, i_ls, "0 by construction", va="center", ha="left", fontsize=7, color=META_GREY)
    ax.set_yticks(np.arange(len(RECONS)))
    ax.set_yticklabels([RC_LABEL[r] for r in RECONS])
    ax.invert_yaxis()
    ax.axvline(0, color=META_GREY, lw=0.6)
    ax.set_xlabel("share of tail energy recovered")
    ax.set_title("Tail recovery (p = 36)")
    ax.legend(fontsize=7, loc="upper center", bbox_to_anchor=(0.3, -0.18), ncol=2, handletextpad=0.3)
    letter(ax, "b", dx=-0.6)
    return fig


def fig_cams(c: pd.DataFrame, diag: pd.DataFrame | None = None):
    """Fig. 6: real-data test on CAMS PM2.5 (held-out seasons, August 2024 - November 2026)."""
    regs = ["test_winter", "test_postmonsoon", "test_monsoon"]
    lab = {"test_winter": "winter", "test_postmonsoon": "post-\nmonsoon", "test_monsoon": "monsoon"}
    fig = plt.figure(figsize=(FULL, 3.6))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.15, 1, 0.85], wspace=0.55, left=0.09, right=0.98, top=0.9, bottom=0.38)
    d = rep_nrmse(c, ["p", "placement", "regime", "recon"])
    ax = fig.add_subplot(gs[0])
    pls = ["qr", "aopt", "hybrid50", "grid", "random", "minimax"]
    xs = np.arange(len(regs))
    e = d[(d.recon == "bayes_eb") & (d.p == 16)]
    for k, pl in enumerate(pls):
        m, ci = zip(*[tci(e[(e.placement == pl) & (e.regime == r)].nrmse) for r in regs])
        ax.errorbar(xs - 0.3 + 0.12 * k, m, yerr=ci, fmt="o", ms=3, lw=0.8, color=PL_COLOR[pl], label=PL_LABEL[pl])
    ax.set_xticks(xs)
    ax.set_xticklabels([lab[r] for r in regs])
    ax.set_ylabel("normalised RMSE")
    ax.set_title("Empirical-Bayes POD, p = 16")
    ax.legend(fontsize=7, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.2), handletextpad=0.2, columnspacing=0.8)
    letter(ax, "a", dx=-0.17)
    ax = fig.add_subplot(gs[1])
    cols = {9: "#8fb3dd", 16: "#1f5fa8", 25: "#0b2f5c"}
    for rc, ls_, mk in (("bayes_eb", "-", "o"), ("kriging", ":", "s")):
        q = d[(d.recon == rc) & d.placement.isin(["grid", "qr"])].pivot_table(
            index=["p", "regime", "rep"], columns="placement", values="nrmse").reset_index()
        q["ratio"] = q.grid / q.qr
        for p in (9, 16, 25):
            m, ci = zip(*[tci(q[(q.p == p) & (q.regime == r)].ratio) for r in regs])
            ax.errorbar(xs + (p - 16) / 60, m, yerr=ci, fmt=mk + ls_, ms=3, lw=0.8, color=cols[p],
                        label=f"{'Bayes' if rc == 'bayes_eb' else 'kriging'}, p = {p}")
    ax.axhline(1, color=META_GREY, lw=0.6, ls="--")
    ax.set_xticks(xs)
    ax.set_xticklabels([lab[r] for r in regs])
    ax.set_ylabel("grid error / QR error")
    ax.set_title("Below 1: the grid wins")
    ax.legend(fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, handlelength=1.8, columnspacing=0.8)
    letter(ax, "b", dx=-0.25)
    if diag is not None:
        ax = fig.add_subplot(gs[2])
        dg = diag.assign(set=np.where(diag.regime.str.startswith("test"), "held-out years", "design years"))
        w = dg.groupby(["rep", "p", "placement", "set"]).pred_nrmse.max().reset_index()
        w = w[w.p == 16]
        colors = {**PL_COLOR, "minimax_lw": "#d9b8f0"}
        for k, pl in enumerate(["qr", "aopt", "hybrid50", "grid", "minimax", "minimax_lw"]):
            if pl not in set(w.placement):
                continue
            for j, st in enumerate(["design years", "held-out years"]):
                m, ci = tci(w[(w.placement == pl) & (w.set == st)].pred_nrmse)
                ax.errorbar(j + (k - 2.5) * 0.09, m, yerr=ci, fmt="D" if pl == "minimax_lw" else "o",
                            ms=3.5 if pl.startswith("minimax") else 3, lw=0.8, color=colors[pl],
                            label="minimax,\nLedoit-Wolf" if (pl == "minimax_lw" and j == 0) else None)
        ax.legend(fontsize=6.5, loc="upper right", handletextpad=0.2)
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["design\nyears", "held-out\nyears"])
        ax.set_xlim(-0.5, 1.5)
        ax.set_ylabel("predicted worst-season nRMSE")
        ax.set_title("Minimax, p = 16")
        letter(ax, "c", dx=-0.35)
    return fig


def main(res: Path, figdir: Path, roses=None):
    figdir.mkdir(parents=True, exist_ok=True)
    b, r = load(res)
    figs = {}
    if roses is not None:
        figs["fig1_setup"] = fig_setup(res, roses)
    abl = pd.read_csv(res / "spread_mechanism.csv") if (res / "spread_mechanism.csv").exists() else None
    figs["fig2_benchmark"] = fig_benchmark(b, abl)
    figs["fig3_stress_test"] = fig_stress(b, r)
    figs["fig4_pareto"] = fig_pareto(b)
    figs["fig5_reconstructors"] = fig_recon(b)
    if (res / "cams_crossover.csv").exists():
        diag = pd.read_csv(res / "cams_minimax_diagnostic.csv") if (res / "cams_minimax_diagnostic.csv").exists() else None
        figs["fig6_cams"] = fig_cams(pd.read_csv(res / "cams_crossover.csv"), diag)
    for k, f in figs.items():
        f.savefig(figdir / f"{k}.png")
    return figs


def close_all(figs):
    for f in figs.values():
        plt.close(f)


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    res = Path(sys.argv[1]) if len(sys.argv) > 1 else root / "results"
    out = Path(sys.argv[2]) if len(sys.argv) > 2 else root / "figures"
    from analysis import load_regimes
    roses, _, _ = load_regimes(dev=False)
    main(res, out, roses)
