"""Make the report figures from analysis/out/*.csv.

Run from the repository root after build_tables.py:  python analysis/make_figures.py
Writes figures/fig_accuracy.pdf and figures/fig_cost.pdf.
"""
import os
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
FONT = "TeX Gyre Termes" if any("termes" in f.lower() for f in fm.findSystemFonts()) else "serif"
for f in fm.findSystemFonts():
    if "termes" in f.lower(): fm.fontManager.addfont(f)
O, F = "analysis/out", "figures"
os.makedirs(F, exist_ok=True)
plt.rcParams.update({"font.family": FONT, "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8.5,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7, "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#666666", "axes.linewidth": 0.6, "xtick.color": "#444444", "ytick.color": "#444444",
    "axes.labelcolor": "#191919", "xtick.major.width": 0.6, "ytick.major.width": 0.6, "pdf.fonttype": 42, "lines.linewidth": 1.2})
COL = {"rocksalt": "#257de0", "zincblende": "#f47230", "wurtzite": "#00b894"}
MK = {"rocksalt": "o", "zincblende": "s", "wurtzite": "^"}
GRID = "#e6e6e6"; INK = "#191919"; SEC = "#666666"
B = pd.read_csv(f"{O}/mlip_binaries.csv"); D = pd.read_csv(f"{O}/four_way.csv"); LC = pd.read_csv(f"{O}/dft_lc.csv"); FB = pd.read_csv(f"{O}/fixed.csv")
TYPES = ["rocksalt", "zincblende", "wurtzite"]
def grid(ax, axis="both"):
    ax.grid(True, axis=axis, color=GRID, lw=0.5, zorder=0); ax.set_axisbelow(True)
# ---------------- Figure: accuracy ----------------
fig, ax = plt.subplots(1, 3, figsize=(6.75, 2.15), gridspec_kw=dict(wspace=0.42))
a = ax[0]
for t in TYPES:
    s = B[B.type == t]
    a.scatter(s.k_dft, s.k_mfd, s=14, marker=MK[t], facecolor=COL[t], edgecolor="white", lw=0.5, label=t, zorder=3)
lim = [0.15, 3000]; a.plot(lim, lim, color=SEC, lw=0.7, zorder=2)
a.fill_between(lim, [l / 1.2 for l in lim], [l * 1.2 for l in lim], color="#f0f0f0", zorder=1, lw=0)
a.set_xscale("log"); a.set_yscale("log"); a.set_xlim(lim); a.set_ylim(lim)
a.set_xlabel(r"$\kappa$ DFT + FD (W m$^{-1}$K$^{-1}$)"); a.set_ylabel(r"$\kappa$ MLIP + FD")
a.set_title("(a) MLIP + FD vs DFT + FD", loc="left"); grid(a)
a.legend(frameon=False, loc="upper left", handletextpad=0.2, borderaxespad=0.1)
a.text(0.97, 0.04, "shaded: ±20%", transform=a.transAxes, ha="right", va="bottom", fontsize=6.5, color=SEC)
a = ax[1]
for t in TYPES:
    s = B[B.type == t].sort_values("sre_ols_fd")
    a.scatter(s.n_ols, 100 * s.sre_ols_fd, s=14, marker=MK[t], facecolor=COL[t], edgecolor="white", lw=0.5, label=t, zorder=3)
a.set_xscale("log"); a.set_ylim(0, 5.5); a.set_xlim(10, 1500)
a.set_xlabel("snapshots used by MLIP + OLS"); a.set_ylabel(r"$\kappa$ difference vs MLIP + FD (%)")
a.set_title("(b) MLIP + OLS vs MLIP + FD", loc="left"); grid(a)
a = ax[2]
for (mp, nm), s in LC.groupby(["mp_id", "name"]):
    t = {225: "rocksalt", 216: "zincblende", 186: "wurtzite"}[s.sg.iloc[0]]
    a.plot([2, 4, 8, 16, 25.6][:len(s)], 100 * s.sre_vs_fd.values, color=COL[t], lw=1.0, marker=MK[t], ms=3.2, mec="white", mew=0.4, zorder=3)
a.axhline(1, color=SEC, lw=0.6, ls=(0, (3, 2)))
a.set_xscale("log"); a.set_yscale("log"); a.set_xticks([2, 4, 8, 16, 25.6]); a.set_xticklabels(["2", "4", "8", "16", "25.6"])
a.minorticks_off(); a.set_ylim(0.02, 60)
a.set_yticks([0.1, 1, 10]); a.set_yticklabels(["0.1", "1", "10"])
a.set_xlabel("equations per unknown"); a.set_ylabel(r"DFT + OLS error vs DFT + FD (%)")
a.set_title("(c) DFT + OLS learning curves", loc="left"); grid(a)
fig.savefig(f"{F}/fig_accuracy.pdf", bbox_inches="tight"); fig.savefig(f"{F}/fig_accuracy.png", dpi=200, bbox_inches="tight")
# ---------------- Figure: cost ----------------
T = pd.read_csv(f"{O}/by_type.csv", index_col=0)
fig, ax = plt.subplots(1, 3, figsize=(6.75, 2.15), gridspec_kw=dict(wspace=0.42, width_ratios=[1.15, 1, 1]))
a = ax[0]; x = np.arange(3); w = 0.26
ser = [("t_fd", "MLIP + FD", "#4d4d4d"), ("t_ols", "MLIP + OLS, converged stage only", "#b3b3b3"), ("t_ver", "MLIP + OLS, incl. verification", "#f47230")]
for i, (col, lab, c) in enumerate(ser):
    v = T.loc[TYPES, col].values / 60
    a.bar(x + (i - 1) * (w + 0.02), v, w, color=c, label=lab, zorder=3)
    for xi, vi in zip(x, v): a.text(xi + (i - 1) * (w + 0.02), vi + 0.08, f"{vi:.2f}", ha="center", va="bottom", fontsize=5.8, color=INK)
a.set_xticks(x); a.set_xticklabels(TYPES); a.set_ylabel("median minutes per compound"); a.set_ylim(0, 8.4)
a.set_title("(a) MLIP pipelines, 64-core node", loc="left"); grid(a, "y")
a.legend(frameon=False, loc="upper left", fontsize=6.3, handlelength=1, borderaxespad=0.1)
a = ax[1]
m = D[D.name == "MgO"].iloc[0]
lab = ["DFT + FD", "DFT + OLS", "MLIP + FD", "MLIP + OLS"]; vals = [m.t_dfd, m.t_dols, m.t_mfd, m.t_mver]
y = np.arange(4)[::-1]
a.barh(y, vals, 0.6, color="#257de0", zorder=3)
for yi, v in zip(y, vals):
    a.text(v * 1.15, yi, (f"{v/60:.1f} min" if v > 120 else f"{v:.0f} s") + f"  ({vals[0]/v:.0f}×)" if v != vals[0] else f"{v/60:.0f} min", va="center", fontsize=6.5, color=INK)
a.set_xscale("log"); a.set_xlim(10, 2e5); a.set_yticks(y); a.set_yticklabels(lab)
a.set_xlabel("end-to-end seconds (log)"); a.set_title("(b) MgO, all four pipelines", loc="left"); grid(a, "x")
a = ax[2]
rng = np.random.default_rng(0)
for i, t in enumerate(TYPES):
    sg = {"rocksalt": 225, "zincblende": 216, "wurtzite": 186}[t]; v = 100 * FB[FB.sg == sg].sre_ols_fd.values
    a.scatter(i + rng.uniform(-0.18, 0.18, len(v)), v, s=9, marker=MK[t], facecolor=COL[t], edgecolor="white", lw=0.4, zorder=3)
    a.plot([i - 0.28, i + 0.28], [np.median(v)] * 2, color=INK, lw=1.2, zorder=4)
a.axhline(5, color=SEC, lw=0.6, ls=(0, (3, 2))); a.text(2.45, 3.7, "5%", fontsize=6.5, color=SEC, ha="right", va="top")
a.set_yscale("log"); a.set_ylim(0.005, 200); a.set_yticks([0.01, 0.1, 1, 10, 100]); a.set_yticklabels(["0.01", "0.1", "1", "10", "100"])
a.set_xticks(range(3)); a.set_xticklabels(TYPES); a.set_ylabel(r"$\kappa$ error vs MLIP + FD (%)")
a.set_title("(c) Fixed budget: 50 MLIP snapshots", loc="left"); grid(a, "y")
fig.savefig(f"{F}/fig_cost.pdf", bbox_inches="tight"); fig.savefig(f"{F}/fig_cost.png", dpi=200, bbox_inches="tight")
print("ok")
