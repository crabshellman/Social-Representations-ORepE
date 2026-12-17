"""Shared publication visual style matching the paper figures."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Iterable

import matplotlib
import numpy as np

# Only switch to headless Agg when no interactive or inline Jupyter backend is active.
if not os.environ.get("DISPLAY") and "inline" not in matplotlib.get_backend().lower():
    matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

RED = "#C45D57"
BLUE = "#2F6DB5"
GREEN = "#4C9A45"
EMERALD = "#17735C"
TEAL = "#2D9382"
ORANGE = "#D98C3B"
BURNT_ORANGE = "#D96B27"
GRAY = "#85898E"
BASE_COLOR = "#A3A7AC"
LIGHT = "#E3E6E9"
INK = "#2B2B2B"
TEXT = "#5A5D61"
GRID = "#ECEEF0"

LW_MAIN = 1.30
LW_SEC = 1.05
LW_DOT = 1.15
LW_FIT = 0.85
LW_REF = 0.65
LW_RIM = 0.65
DASH = (0, (2.8, 1.5))

MODEL_ORDER: tuple[str, ...] = ("qwen3.5-27b", "mistral-small-3.2-24b", "llama-3.3-70b")
MODEL_META: dict[str, tuple[str, str, int]] = {
    "qwen3.5-27b": ("Qwen", RED, 64),
    "mistral-small-3.2-24b": ("Mistral", BLUE, 40),
    "llama-3.3-70b": ("Llama", GREEN, 80),
}

DIVERGING_CMAP = LinearSegmentedColormap.from_list(
    "orepe_div",
    [BLUE, "#A9C3E0", "#F5F5F4", "#E6B0AB", RED],
)

TEXT_WIDTH = 6.3  # inches


def relative_depth(layer: np.ndarray | Iterable[int] | int, num_layers: int) -> np.ndarray:
    """Convert zero-indexed layer ``l`` to relative depth ``(l + 1) / L``."""
    return (np.asarray(layer, dtype=np.float64) + 1.0) / float(num_layers)


def setup_style() -> None:
    """Configure Matplotlib rcParams for crisp publication figures."""
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["TeX Gyre Heros", "Helvetica", "Arial", "DejaVu Sans"],
            "font.size": 7.5,
            "axes.titlesize": 7.8,
            "axes.titleweight": "bold",
            "axes.titlecolor": INK,
            "axes.titlelocation": "left",
            "axes.titlepad": 6,
            "axes.labelsize": 7.3,
            "xtick.labelsize": 6.8,
            "ytick.labelsize": 6.8,
            "legend.fontsize": 6.8,
            "axes.edgecolor": "#9EA2A7",
            "axes.labelcolor": TEXT,
            "text.color": INK,
            "xtick.color": "#9EA2A7",
            "ytick.color": "#9EA2A7",
            "xtick.labelcolor": TEXT,
            "ytick.labelcolor": TEXT,
            "axes.linewidth": 0.6,
            "xtick.major.width": 0.6,
            "ytick.major.width": 0.6,
            "xtick.major.size": 2.5,
            "ytick.major.size": 0,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.spines.left": False,
            "axes.grid": True,
            "axes.grid.axis": "y",
            "grid.color": GRID,
            "grid.linewidth": 0.7,
            "axes.axisbelow": True,
            "lines.linewidth": LW_MAIN,
            "lines.solid_capstyle": "round",
            "legend.frameon": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "savefig.dpi": 300,
        }
    )


def add_panel_labels(
    fig: plt.Figure,
    items: list[tuple[plt.Axes, str, float]],
    *,
    y: float | None = None,
    dy: float = 0.025,
) -> None:
    """Place bold lowercase panel letters aligned above each subplot row."""
    top_y = y if y is not None else max(ax.get_position().y1 for ax, _, _ in items) + dy
    for _ax, letter, x_pos in items:
        fig.text(x_pos, top_y, letter, fontsize=10, fontweight="bold", color="black", va="top", ha="left")


def save_figure(
    fig: plt.Figure,
    output_dir: Path,
    stem: str,
    formats: tuple[str, ...] = ("pdf", "png"),
) -> list[Path]:
    """Save a figure in the requested formats and close it."""
    output_dir.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []
    for ext in formats:
        dest = output_dir / f"{stem}.{ext}"
        save_kwargs: dict = {"bbox_inches": "tight", "pad_inches": 0.03}
        if ext.lower() == "pdf":
            save_kwargs["metadata"] = {"CreationDate": None}
        fig.savefig(dest, **save_kwargs)
        saved.append(dest)
    plt.close(fig)
    return saved
