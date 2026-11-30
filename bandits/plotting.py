"""Figure helpers. Every algorithm keeps the same colour in every figure."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_2 = "#52514e"
GRID = "#e4e3df"
REFERENCE = "#8a8984"

# fixed colour per algorithm (validated categorical order; colour follows the entity)
COLORS = {
    "ts": "#2a78d6",        # blue
    "ucb1": "#eb6834",      # orange
    "eps": "#1baf7a",       # aqua
    "epsdecay": "#eda100",  # yellow
    "uniform": "#e87ba4",   # magenta
    "dts": "#008300",       # green
    "ab": "#6250d6",        # violet
    "oracle": INK_2,        # neutral reference
    # contextual stretch
    "linucb": "#e34948",    # red
    "tsblind": "#2a78d6",   # same algorithm as TS -> same blue
    "tsdevice": "#184f95",  # TS family, darker blue + dash-dot
}
STYLES = {"oracle": "--", "tsdevice": "-."}


def setup():
    plt.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "axes.edgecolor": GRID, "axes.labelcolor": INK_2, "axes.titlecolor": INK,
        "axes.titlesize": 11, "axes.titleweight": "bold", "axes.labelsize": 9.5,
        "xtick.color": INK_2, "ytick.color": INK_2, "xtick.labelsize": 8.5, "ytick.labelsize": 8.5,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
        "axes.spines.top": False, "axes.spines.right": False,
        "legend.frameon": False, "legend.fontsize": 8.5, "legend.labelcolor": INK,
        "font.size": 9.5, "lines.linewidth": 1.8, "figure.dpi": 110,
    })


def color(key: str) -> str:
    return COLORS.get(key.split("_")[0], INK_2)


def band(ax, x, mean, lo, hi, key, label, scale_x=1.0, alpha=0.18):
    c = color(key)
    ax.plot(np.asarray(x) / scale_x, mean, color=c, ls=STYLES.get(key, "-"), label=label)
    ax.fill_between(np.asarray(x) / scale_x, lo, hi, color=c, alpha=alpha, linewidth=0)


def note(ax, text, loc="upper left"):
    ax.text(0.02 if "left" in loc else 0.98, 0.97 if "upper" in loc else 0.03, text,
            transform=ax.transAxes, ha="left" if "left" in loc else "right",
            va="top" if "upper" in loc else "bottom", fontsize=8.3, color=INK_2)


def save(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)
