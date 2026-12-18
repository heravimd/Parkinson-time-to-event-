"""Figures: C-index heatmaps and Kaplan-Meier risk-group curves."""
import math

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from lifelines import KaplanMeierFitter

LOW_COLOUR, HIGH_COLOUR = "#1f77b4", "#ff7f0e"


def cindex_heatmap(summary, value_col, title, path, row_order, col_order):
    table = summary.pivot(index="feature_set", columns="model", values=value_col)
    table = table.reindex(index=row_order, columns=col_order)
    fig, ax = plt.subplots(figsize=(7.5, 0.55 * len(row_order) + 1.6))
    sns.heatmap(table, annot=True, fmt=".3f", cmap="viridis", vmin=0.4, vmax=0.85,
                cbar_kws={"label": "Harrell's C-index"}, linewidths=0.5, ax=ax)
    ax.set_xlabel("")
    ax.set_ylabel("")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=300)
    plt.close(fig)


def km_risk_groups(panels, time, event, path, time_label="Time (years)"):
    """panels: list of dicts with keys title, risk, c_index, p."""
    n = len(panels)
    ncols = min(4, n)
    nrows = math.ceil(n / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.3 * ncols, 3.8 * nrows),
                             sharey=True, squeeze=False)
    for ax, panel, letter in zip(axes.flat, panels, "abcdefghijklmnop"):
        high = panel["risk"] >= np.median(panel["risk"])
        for mask, label, colour in [(~high, "Low risk", LOW_COLOUR), (high, "High risk", HIGH_COLOUR)]:
            kmf = KaplanMeierFitter(label=f"{label} (n={mask.sum()})")
            kmf.fit(time[mask], event[mask])
            kmf.plot_survival_function(ax=ax, ci_show=True, color=colour)
        ax.set_title(f"({letter}) {panel['title']}\nlog-rank p = {panel['p']:.3f}, "
                     f"C-index = {panel['c_index']:.3f}", fontsize=8.5)
        ax.set_xlabel(time_label)
        ax.set_ylabel("Cognitive impairment-free survival")
        ax.set_ylim(0, 1.05)
        ax.legend(fontsize=7, loc="lower left")
    for ax in list(axes.flat)[n:]:
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=300)
    plt.close(fig)
