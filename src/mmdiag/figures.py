"""Figures. Each function draws from data passed in and writes one PNG; no number is typed here."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from . import vizstyle as vz

vz.apply()
BLUE, ORANGE, AQUA = vz.SERIES[:3]


def fig_residuals(fits: dict, out, dpi: int) -> None:
    """Homework step 3: residuals against fitted values, residuals over time, and a normal Q-Q plot per ticker."""
    names = list(fits)
    fig, axes = plt.subplots(3, len(names), figsize=(3.1 * len(names), 8.4))
    for j, a in enumerate(names):
        r = fits[a]
        e, f = r.resid, r.fittedvalues
        ax = axes[0, j]
        ax.scatter(f, e, s=14, color=BLUE, edgecolor="white", linewidth=0.6)
        ax.axhline(0, color=vz.NEUTRAL, lw=0.8)
        ax.set_title(a)
        ax.set_xlabel("Fitted excess return")
        ax = axes[1, j]
        ax.plot(e.index.to_timestamp(), e.to_numpy(), color=BLUE, lw=1.1)
        ax.axhline(0, color=vz.NEUTRAL, lw=0.8)
        ax.tick_params(axis="x", labelrotation=45)
        ax = axes[2, j]
        (osm, osr), (slope, icpt, _) = stats.probplot(e.to_numpy(), dist="norm")
        ax.scatter(osm, osr, s=14, color=BLUE, edgecolor="white", linewidth=0.6)
        ax.plot(osm, slope * np.asarray(osm) + icpt, color=ORANGE, lw=1.4)
        ax.set_xlabel("Normal quantile")
        for row in range(3):
            axes[row, j].yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    axes[0, 0].set_ylabel("Residual")
    axes[1, 0].set_ylabel("Residual over time")
    axes[2, 0].set_ylabel("Ordered residual")
    fig.tight_layout()
    fig.savefig(out, dpi=dpi)
    plt.close(fig)


def fig_pvalues(pv: pd.DataFrame, level: float, out, dpi: int) -> None:
    """p-value of every diagnostic test for every asset; cells under the 5% level are outlined."""
    fig, ax = plt.subplots(figsize=(8.8, 7.6))
    im = ax.imshow(pv.to_numpy(), cmap="Blues_r", vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(pv.shape[1]), pv.columns, rotation=30, ha="right")
    ax.set_yticks(range(pv.shape[0]), pv.index)
    ax.grid(False)
    for i in range(pv.shape[0]):
        for j in range(pv.shape[1]):
            v = pv.iat[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7.5, color="white" if v < 0.35 else vz.INK,
                    fontweight="bold" if v < level else "normal")
            if v < level:
                ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, edgecolor=ORANGE, lw=2))
    fig.colorbar(im, ax=ax, fraction=0.04, pad=0.03, label="p-value (low = assumption rejected)")
    ax.set_title("Diagnostic tests on the market model, 2021 to 2025 (outlined: p below 5%)")
    fig.savefig(out, dpi=dpi)
    plt.close(fig)


def fig_bootstrap(rows: dict, out, dpi: int) -> None:
    """Per ticker: the full bootstrap distribution of beta, the OLS beta and where 95% of 10-iteration averages fall."""
    names = list(rows)
    fig, axes = plt.subplots(1, len(names), figsize=(3.1 * len(names), 3.6), sharey=False)
    for ax, a in zip(axes, names):
        r = rows[a]
        ax.hist(r["draws"], bins=30, color=vz.BLUE_RAMP[1], edgecolor="white")
        ax.axvspan(r["mc_lo"], r["mc_hi"], color=AQUA, alpha=0.25, lw=0, label="95% of 10-iteration averages")
        ax.axvline(r["ols"], color=vz.INK, lw=1.6, label="OLS beta")
        ax.axvline(r["home"], color=ORANGE, lw=1.6, ls="--", label="My 10-iteration average")
        ax.set_title(a)
        ax.set_xlabel("Beta")
        ax.set_yticks([])
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.06))
    fig.suptitle("Bootstrap distribution of beta, 2,000 draws", fontsize=11, fontweight="semibold", color=vz.INK)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(out, dpi=dpi)
    plt.close(fig)


def fig_beta_stability(ch: pd.DataFrame, slope: float, icpt: float, level: float, out, dpi: int) -> None:
    """Beta in 2016-2020 against beta in 2021-2025, with the 45-degree line and the cross-sectional fit."""
    fig, ax = plt.subplots(figsize=(6.8, 5.6))
    rej = ch["p"] < level
    ax.scatter(ch.loc[~rej, "beta_1"], ch.loc[~rej, "beta_2"], s=36, color=BLUE, edgecolor="white", lw=1.4,
               label="Chow test: no evidence of change", zorder=3)
    ax.scatter(ch.loc[rej, "beta_1"], ch.loc[rej, "beta_2"], s=46, color=ORANGE, marker="D", edgecolor="white", lw=1.4,
               label="Chow test rejects at 5%", zorder=3)
    # label placement: try four spots around each point and take the first one clear of labels already placed
    # a label that has to move away from its point gets a thin leader line, so it is clear which point it names
    spots = [((4, 3), "left", 0.0, 0.0), ((22, -14), "left", 0.12, -0.08), ((-22, 12), "right", -0.25, 0.07),
             ((-22, -14), "right", -0.25, -0.08)]
    placed = []
    for n, r in ch.sort_values("beta_2", ascending=False).iterrows():
        others = [(b1 + 0.05, b2) for m, (b1, b2) in ch[["beta_1", "beta_2"]].iterrows() if m != n]
        for k, (off, ha, dx, dy) in enumerate(spots):
            pos = (r["beta_1"] + dx, r["beta_2"] + dy)
            if all(abs(pos[0] - q[0]) > 0.14 or abs(pos[1] - q[1]) > 0.045 for q in placed + others):
                break
        placed.append(pos)
        ax.annotate(n, (r["beta_1"], r["beta_2"]), xytext=off, textcoords="offset points", ha=ha, va="center" if k else "baseline",
                    fontsize=7.5, color=vz.INK_2,
                    arrowprops={"arrowstyle": "-", "color": vz.NEUTRAL, "lw": 0.6, "shrinkB": 3} if k else None)
    lo, hi = min(ch[["beta_1", "beta_2"]].min()) - 0.1, max(ch[["beta_1", "beta_2"]].max()) + 0.1
    g = np.linspace(lo, hi, 2)
    ax.plot(g, g, color=vz.NEUTRAL, lw=1, ls="--", label="Same beta in both periods")
    ax.plot(g, icpt + slope * g, color=BLUE, lw=1.6, label=f"Fit across assets, slope {slope:.2f}")
    ax.set_xlabel("Beta, 2016 to 2020")
    ax.set_ylabel("Beta, 2021 to 2025")
    ax.set_title("Is beta stable?")
    ax.legend(loc="upper left", fontsize=8)
    fig.savefig(out, dpi=dpi)
    plt.close(fig)


def fig_ff3(mat: pd.DataFrame, out, dpi: int) -> None:
    """Homework step 5: the beta, size and value loadings of the five matrix tickers."""
    rows = ["Beta", "Size", "Value"]
    fig, ax = plt.subplots(figsize=(9.6, 3.9))
    ax.set_axisbelow(True)
    x = np.arange(mat.shape[1])
    w = 0.26
    for k, (r, c) in enumerate(zip(rows, vz.SERIES[:3])):
        ax.bar(x + (k - 1) * w, mat.loc[r].to_numpy(dtype=float), width=w - 0.03, color=c, label=r)
    ax.axhline(0, color=vz.NEUTRAL, lw=0.8)
    ax.set_xticks(x, mat.columns)
    ax.set_ylabel("Loading")
    ax.set_title("Three-factor loadings, 2021 to 2025")
    ax.legend(loc="upper right", ncol=3)
    fig.savefig(out, dpi=dpi)
    plt.close(fig)
