"""
Figures 7-9 of the version-1 paper (add-on experiments), from results/ and results/summary/.
Same style as make_figures.py. Every panel states n and its interval.
Usage: python src/make_figures_v1.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt          # noqa: E402
import numpy as np                       # noqa: E402
import pandas as pd                      # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))
from make_figures import FULL, META_GREY, SHORT, letter, rep_nrmse, tci   # noqa: E402  (also sets rcParams)

ROOT = Path(__file__).resolve().parents[1]
RES, FIG = ROOT / "results", ROOT / "figures"
STRUCT = ["qr", "tpgr", "aopt", "gumbel", "hybrid25", "hybrid50", "hybrid75", "grid", "minimax", "minimax_ws"]
REG9 = ["delhi_winter", "winter_rot30", "winter_rot60", "winter_rot90", "winter_rot180", "delhi_postmonsoon",
        "delhi_monsoon", "mumbai_all", "relocated_city"]
SHORT9 = {**SHORT, "relocated_city": "relocated\ncity"}
V_LABEL = {"cnn_none": "CNN: neither", "cnn_phys": "CNN: physics loss", "cnn_wind": "CNN: wind input",
           "cnn_both": "CNN: both (PI-VCNN)", "pod_wind": "wind-matched POD", "bayes_eb": "Bayesian POD",
           "kriging": "kriging (isotropic)", "kriging_aniso": "kriging (wind-aligned)", "gp_green": "Green's-function GP"}
V_COLOR = {"cnn_none": "#e3b35c", "cnn_phys": "#c45a00", "cnn_wind": "#b28ad1", "cnn_both": "#6a2c91",
           "pod_wind": "#1f5fa8", "bayes_eb": "#7f9fc4", "kriging": "#2e8b57", "kriging_aniso": "#7cc49a",
           "gp_green": "#a0522d"}


def _ci_points(ax, xs, ms, hs, color, marker="o", label=None, ms_size=4):
    ax.errorbar(xs, ms, yerr=hs, fmt=marker, color=color, ms=ms_size, lw=1, capsize=2, label=label)


def fig_wind_physics():
    a = pd.concat(pd.read_csv(f) for f in sorted(RES.glob("addon_rep??.csv")))
    n = a.rep.nunique()
    d = rep_nrmse(a, ["p", "placement", "regime", "recon"])
    w = d.pivot_table(index=["rep", "p", "placement", "regime"], columns="recon", values="nrmse").reset_index()
    w = w[w.placement.isin(STRUCT)]
    fig, axs = plt.subplots(2, 2, figsize=(FULL, 5.8))
    # (a) gain over Bayesian POD, pooled over the eight original regimes
    ax = axs[0, 0]
    vs = ["cnn_none", "cnn_phys", "cnn_wind", "cnn_both", "pod_wind"]
    orig = w[w.regime != "relocated_city"]
    for k, v in enumerate(vs):
        g = (100 * (1 - orig[v] / orig["bayes_eb"])).groupby([orig.rep, orig.p]).mean().reset_index(name="gain")
        for i, p in enumerate((16, 36, 64)):
            m, h = tci(g[g.p == p].gain)
            _ci_points(ax, [i + (k - 2) * 0.13], [m], [h], V_COLOR[v], label=V_LABEL[v] if i == 0 else None)
    ax.axhline(0, color=META_GREY, lw=0.8, ls="--")
    ax.set_xticks([0, 1, 2], ["16", "36", "64"])
    ax.set_xlabel("sensors, p")
    ax.set_ylabel("gain over Bayesian POD (%)")
    ax.set_title("Gain by ingredient, all regimes")
    ax.set_ylim(top=ax.get_ylim()[1] + 8.5)   # room for the legend above the bars
    ax.legend(fontsize=6.5, loc="upper center", ncol=2, handletextpad=0.3, columnspacing=0.8)
    letter(ax, "a")
    # (b) relocated city vs the training city, p = 36
    ax = axs[0, 1]
    q = w[(w.p == 36) & w.regime.isin(["delhi_winter", "relocated_city"])]
    for k, v in enumerate(vs):
        g = (100 * (1 - q[v] / q["bayes_eb"])).groupby([q.rep, q.regime]).mean().reset_index(name="gain")
        for i, rg in enumerate(("delhi_winter", "relocated_city")):
            m, h = tci(g[g.regime == rg].gain)
            _ci_points(ax, [i + (k - 2) * 0.13], [m], [h], V_COLOR[v])
    ax.axhline(0, color=META_GREY, lw=0.8, ls="--")
    ax.set_xticks([0, 1], ["Delhi winter\n(training city)", "relocated city\n(hotspots moved,\nκ × 1.5)"])
    ax.set_ylabel("gain over Bayesian POD (%)")
    ax.set_title("A new city (p = 36)")
    letter(ax, "b")
    # (c) kriging variants across regimes, p = 36, mean over structured placements
    ax = axs[1, 0]
    q = w[w.p == 36]
    R7 = ["delhi_winter", "winter_rot90", "winter_rot180", "delhi_postmonsoon", "delhi_monsoon", "mumbai_all",
          "relocated_city"]
    xs = np.arange(len(R7))
    for k, v in enumerate(["kriging", "kriging_aniso", "gp_green", "bayes_eb", "pod_wind", "cnn_both"]):
        g = q.groupby(["rep", "regime"])[v].mean().reset_index()
        ms, hs = zip(*[tci(g[g.regime == rg][v]) for rg in R7])
        ax.errorbar(xs + (k - 2.5) * 0.09, ms, yerr=hs, fmt="o-", color=V_COLOR[v], ms=2.8, lw=0.8, elinewidth=0.6,
                    capsize=0, label=V_LABEL[v])
    LBL = {"delhi_winter": "winter", "winter_rot90": "rot\n90°", "winter_rot180": "rot\n180°",
           "delhi_postmonsoon": "post-\nmon-\nsoon", "delhi_monsoon": "mon-\nsoon", "mumbai_all": "Mumbai",
           "relocated_city": "new\ncity"}
    ax.set_xticks(xs, [LBL[r] for r in R7], fontsize=6.5)
    ax.set_ylabel("normalised RMSE")
    ax.set_title("Kriging variants and the priors (p = 36)")
    lo, hi = ax.get_ylim(); ax.set_ylim(lo, hi + 0.45 * (hi - lo))   # room for the legend above the lines
    ax.legend(fontsize=6, ncol=2, loc="upper left", handletextpad=0.3, columnspacing=0.8)
    letter(ax, "c")
    # (d) calibration: 90% coverage, in season and under shift
    ax = axs[1, 1]
    c = pd.concat(pd.read_csv(f) for f in sorted(RES.glob("calib_rep??.csv")))
    fix = sorted(RES.glob("calib_green_exact_rep??.csv"))
    if fix:
        c = pd.concat([c[c.recon != "gp_green"], pd.concat(pd.read_csv(f) for f in fix)])
    c["shift"] = np.where(c.regime == "delhi_winter", "in season", "shifted")
    rr = ["bayes_eb", "pod_wind", "kriging", "kriging_aniso", "gp_green"]
    r = c.groupby(["rep", "recon", "shift"]).cov90.mean().reset_index()
    for i, v in enumerate(rr):
        for j, sh in enumerate(("in season", "shifted")):
            m, h = tci(100 * r[(r.recon == v) & (r["shift"] == sh)].cov90)
            _ci_points(ax, [i + (j - 0.5) * 0.25], [m], [h], V_COLOR[v], marker="o" if j == 0 else "s")
    ax.axhline(90, color=META_GREY, lw=0.8, ls="--")
    TL = {"bayes_eb": "Bayesian\nPOD", "pod_wind": "wind-\nmatched\nPOD", "kriging": "kriging\n(isotropic)",
          "kriging_aniso": "kriging\n(wind-\naligned)", "gp_green": "Green's-\nfunction\nGP"}
    ax.set_xticks(range(len(rr)), [TL[v] for v in rr], fontsize=6.5)
    ax.set_ylabel("cells inside 90% interval (%)")
    ax.set_title("Coverage (● in season, ■ shifted; p = 36)")
    letter(ax, "d")
    for ax in axs.ravel():
        for t in ax.texts:
            if t.get_text() in "abcd" and len(t.get_text()) == 1:
                t.set_x(-0.2)
    # n, intervals and sample sizes are stated in the LaTeX caption, not in the image
    fig.tight_layout(w_pad=2.5)
    return fig


def fig_robustness():
    s = pd.read_csv(RES / "summary" / "v1_sweep.csv")
    u = pd.read_csv(RES / "summary" / "v1_unsteady.csv")
    fig = plt.figure(figsize=(FULL, 5.0))
    gs = fig.add_gridspec(2, 3, height_ratios=[1, 1])
    ka, la = sorted(s.kappa.unique()), sorted(s.lam.unique())

    def heat(ax, what, rg, p, title, fmt, cmap, center=None, scale=1):
        q = s[(s.what == what) & (s.regime == rg) & (s.p == p)].pivot(index="lam", columns="kappa", values="mean") * scale
        q = q.loc[la, ka]
        if center is not None:
            dv = np.nanmax(np.abs(q.values - center))
            im = ax.imshow(q.values, cmap=cmap, vmin=center - dv, vmax=center + dv, origin="lower", aspect="auto")
        else:
            im = ax.imshow(q.values, cmap=cmap, origin="lower", aspect="auto")
        for i in range(len(la)):
            for j in range(len(ka)):
                r, g, b, _ = im.cmap(im.norm(q.values[i, j]))
                lum = 0.2126 * r + 0.7152 * g + 0.0722 * b
                ax.text(j, i, fmt.format(q.values[i, j]), ha="center", va="center", fontsize=6.5,
                        color="white" if lum < 0.45 else "black")
        ax.set_xticks(range(len(ka)), [f"{k:g}" for k in ka])
        ax.set_yticks(range(len(la)), [f"{l:g}" for l in la])
        ax.set_xlabel("diffusivity κ (km²/h)")
        ax.set_ylabel("decay rate λ (1/h)")
        ax.set_title(title)
        return im

    ax = fig.add_subplot(gs[0, 0])
    heat(ax, "grid_over_qr", "delhi_winter", 36, "Grid / QR error, in season", "{:.2f}", "PuOr_r", center=1.0)
    letter(ax, "a", dx=-0.3)
    ax = fig.add_subplot(gs[0, 1])
    heat(ax, "grid_over_qr", "winter_rot90", 36, "Grid / QR error, rotated 90°", "{:.2f}", "PuOr_r", center=1.0)
    letter(ax, "b", dx=-0.3)
    ax = fig.add_subplot(gs[0, 2])
    heat(ax, "spread", "delhi_winter", 36, "Spread of structured placements (%)", "{:.0f}", "Greys", scale=100)
    letter(ax, "c", dx=-0.3)
    # (d) unsteady vs steady grid/QR by regime
    ax = fig.add_subplot(gs[1, :2])
    regs = ["delhi_winter", "winter_rot90", "winter_rot180", "delhi_postmonsoon", "delhi_monsoon", "mumbai_all"]
    q = u[(u.what == "grid_over_qr") & (u.p == 36)]
    style = {(1.0, "steady"): ("#7f9fc4", "o"), (1.0, "unsteady"): ("#1f5fa8", "s"),
             (0.25, "steady"): ("#e3b35c", "o"), (0.25, "unsteady"): ("#c45a00", "s")}
    for k, ((lam, tr), (col, mk)) in enumerate(style.items()):
        g = q[(q.lam == lam) & (q.transport == tr)].set_index("regime")
        if g.empty:
            continue
        xs = np.arange(len(regs)) + (k - 1.5) * 0.12
        ax.errorbar(xs, g.loc[regs, "mean"], yerr=g.loc[regs, "ci95"], fmt=mk, color=col, ms=4, lw=1, capsize=2,
                    label=f"λ = {lam:g}/h, {tr} (n = {int(g.n.iloc[0])})")
    ax.axhline(1, color=META_GREY, lw=0.8, ls="--")
    ax.set_xticks(range(len(regs)), [SHORT[r] for r in regs], fontsize=7)
    ax.set_ylabel("grid / QR error (p = 36)")
    ax.set_title("Real hourly wind history vs one steady wind")
    ax.set_ylim(0.84, 1.13)
    ax.legend(fontsize=6.5, ncol=2, loc="lower left")
    letter(ax, "d", dx=-0.08)
    # (e) jittered grid
    ax = fig.add_subplot(gs[1, 2])
    q = s[(s.what == "jitter_excess") & (s.lam == 1.0) & (s.kappa == 0.2)]
    for k, p in enumerate((16, 36, 64)):
        g = q[q.p == p].set_index("regime")
        rr = ["delhi_winter", "winter_rot90", "winter_rot180", "delhi_monsoon"]
        ax.errorbar(np.arange(4) + (k - 1) * 0.15, 100 * g.loc[rr, "mean"], yerr=100 * g.loc[rr, "ci95"], fmt="o",
                    ms=3.5, lw=1, capsize=2, color=["#9fd3c7", "#4fa89a", "#23766b"][k], label=f"p = {p}")
    ax.axhline(0, color=META_GREY, lw=0.8, ls="--")
    ax.set_xticks(range(4), ["winter", "rot\n90°", "rot\n180°", "mon-\nsoon"], fontsize=7)
    ax.set_ylabel("error change (%)")
    ax.set_ylim(-2.5, 14)
    ax.set_title("Grid sites moved 200-500 m")
    ax.legend(fontsize=6.5, ncol=3, loc="upper center", handletextpad=0.1, columnspacing=0.6)
    letter(ax, "e", dx=-0.3)
    # n, intervals and sample sizes are stated in the LaTeX caption, not in the image
    fig.tight_layout()
    return fig


def fig_stations():
    meta = json.loads((RES / "stations_meta.json").read_text())
    st = {r["id"]: r for r in meta["stations"]}
    kept = meta["kept"]
    s = pd.read_csv(RES / "summary" / "v1_stations.csv")
    rnd = pd.read_csv(RES / "summary" / "v1_stations_random.csv")
    fig, axs = plt.subplots(1, 3, figsize=(FULL, 3.1), gridspec_kw=dict(width_ratios=[1.0, 1.2, 1.2]))
    axs[2].sharey(axs[1])
    ax = axs[0]
    lat0 = np.mean([st[i]["lat"] for i in kept])
    lon0 = np.mean([st[i]["lon"] for i in kept])
    xy = {i: ((st[i]["lon"] - lon0) * 111.32 * np.cos(np.radians(lat0)), (st[i]["lat"] - lat0) * 110.57) for i in kept}
    ax.scatter(*zip(*xy.values()), s=10, color="#bbbbbb", label=f"{len(kept)} monitors")
    for pl, col, mk, sz in (("qr", "#c45a00", "o", 40), ("spread", "#1f5fa8", "s", 28)):
        sel = meta["sites"][f"{pl}|12"]
        ax.scatter(*zip(*[xy[i] for i in sel]), s=sz, facecolors="none", edgecolors=col, marker=mk, lw=1.1,
                   label={"qr": "QR", "spread": "spread-out"}[pl] + " (p = 12)")
    ax.set_aspect("equal")
    ax.set_xlabel("east (km)")
    ax.set_ylabel("north (km)")
    ax.set_title("Delhi NCR monitors")
    ax.legend(fontsize=6, loc="upper center", bbox_to_anchor=(0.5, -0.3), ncol=1, handletextpad=0.2)
    letter(ax, "a", dx=-0.35)
    seasons = ["winter", "postmonsoon", "monsoon", "year"]
    lab = {"winter": "winter", "postmonsoon": "post-\nmonsoon", "monsoon": "monsoon", "year": "all of\n2026"}
    for k, rec in enumerate(("bayes_eb", "kriging")):
        ax = axs[k + 1]
        for j, (pl, col) in enumerate((("qr", "#c45a00"), ("aopt", "#a0522d"), ("spread", "#1f5fa8"))):
            g = s[(s.p == 12) & (s.placement == pl) & (s.recon == rec)].set_index("season").loc[seasons]
            xs = np.arange(4) + (j - 1) * 0.18
            ax.errorbar(xs, g.nrmse, yerr=[g.nrmse - g.ci_lo, g.ci_hi - g.nrmse], fmt="o", color=col, ms=3.5, lw=1,
                        capsize=2, label={"qr": "QR", "aopt": "A-optimal", "spread": "spread-out"}[pl])
        g = rnd[(rnd.p == 12) & (rnd.recon == rec)].set_index("season").loc[seasons]
        ax.errorbar(np.arange(4) + 0.3, g["mean"], yerr=[g["mean"] - g.q05, g.q95 - g["mean"]], fmt="D",
                    color="#9a9a9a", ms=3, lw=1, capsize=2, label="random (mean, 5-95%)")
        ax.set_xticks(range(4), [lab[x] for x in seasons], fontsize=7)
        if k == 0:
            ax.set_ylabel("NRMSE at held-out stations")
            ax.legend(fontsize=6, loc="upper left")
        else:
            ax.tick_params(labelleft=False)
        ax.set_title({"bayes_eb": "Bayesian POD", "kriging": "Kriging"}[rec] + ", p = 12, 2026")
        letter(ax, "bc"[k], dx=-0.12 if k else -0.2)
    # n, intervals and sample sizes are stated in the LaTeX caption, not in the image
    fig.tight_layout()
    return fig


def save(fig, name):
    FIG.mkdir(exist_ok=True)
    fig.savefig(FIG / name)
    plt.close(fig)


if __name__ == "__main__":
    which = sys.argv[1:] or ["7", "8", "9"]
    if "7" in which:
        save(fig_wind_physics(), "fig7_wind_physics.png")
    if "8" in which:
        save(fig_robustness(), "fig8_robustness.png")
    if "9" in which:
        save(fig_stations(), "fig9_stations.png")
