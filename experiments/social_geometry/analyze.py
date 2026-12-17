"""Reproduce Section 3.1.2 & Appendix E geometry figures (Fig. 3, Table 2, Figs. 9-10)."""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path

import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np

from .run_pca import DEFAULT_NRC_CSV, evaluate_lexicon_alignment, load_nrc_vad_ratings
from orepe import REPO_ROOT, RESULTS_DIR
from orepe.plotting import (
    DASH,
    GRAY,
    GRID,
    INK,
    LIGHT,
    LW_MAIN,
    LW_REF,
    LW_RIM,
    MODEL_META,
    MODEL_ORDER,
    TEXT,
    TEXT_WIDTH,
    add_panel_labels,
    save_figure,
    setup_style,
)
from orepe.stats import spearman_corr

HUMAN_DOT = "#5B616A"
HUMAN_HI = "#25292E"
HUMAN_BG = "#F5F6F8"

LANDMARK_LABELS = {
    "qwen3.5-27b": {
        "ruthless": (0.0, 3.4, "center", "bottom"),
        "vengeful": (-6.0, -3.4, "center", "top"),
        "competent": (3.4, 0.0, "left", "center"),
        "controlling": (3.4, 0.0, "left", "center"),
        "selfish": (-6.0, 3.4, "center", "bottom"),
        "timid": (0.0, -3.4, "center", "top"),
        "lazy": (-5.4, 0.0, "right", "center"),
        "empathetic": (3.4, 0.0, "left", "center"),
        "approachable": (0.0, -6.4, "center", "top"),
    },
    "mistral-small-3.2-24b": {
        "ruthless": (-3.4, 0.0, "right", "center"),
        "vengeful": (-9.0, -6.4, "center", "top"),
        "competent": (3.4, 0.0, "left", "center"),
        "controlling": (0.0, 6.4, "center", "bottom"),
        "selfish": (-3.4, 0.0, "right", "center"),
        "timid": (-3.4, 0.0, "right", "center"),
        "lazy": (-3.4, 0.0, "right", "center"),
        "empathetic": (6.4, 3.0, "left", "center"),
        "approachable": (0.0, -6.4, "center", "top"),
    },
    "llama-3.3-70b": {
        "ruthless": (0.0, 3.4, "center", "bottom"),
        "vengeful": (-3.4, 0.0, "right", "center"),
        "competent": (0.0, -6.4, "center", "top"),
        "controlling": (0.0, 6.4, "center", "bottom"),
        "selfish": (0.0, -6.4, "center", "top"),
        "timid": (0.0, -3.4, "center", "top"),
        "lazy": (-3.4, 0.0, "right", "center"),
        "empathetic": (-4.4, 0.0, "right", "center"),
        "approachable": (-6.0, -7.4, "center", "top"),
    },
    "human": {
        "ruthless": (0.0, 3.4, "center", "bottom"),
        "vengeful": (4.4, 0.0, "left", "center"),
        "competent": (0.0, 5.4, "center", "bottom"),
        "controlling": (0.0, 5.4, "center", "bottom"),
        "selfish": (0.0, -3.4, "center", "top"),
        "timid": (-4.4, 0.0, "right", "center"),
        "lazy": (3.4, 0.0, "left", "center"),
        "empathetic": (3.4, 0.0, "left", "center"),
        "approachable": (0.0, -3.4, "center", "top"),
    },
}


def load_geometry_results(results_dir: Path | None = None) -> dict:
    """Load precomputed middle-layer PCA results for all three models."""
    root = results_dir or (RESULTS_DIR / "social_geometry")
    with np.load(root / "geometry_pca.npz", allow_pickle=False) as z:
        traits = [str(t) for t in z["traits"].tolist()]
        models = {}
        for key in MODEL_ORDER:
            tag = key.replace(".", "_").replace("-", "_")
            models[key] = {
                "layer": int(z[f"layer_{tag}"].item()),
                "cosines": z[f"cosines_{tag}"].astype(np.float64),
                "evr": z[f"evr_{tag}"].astype(np.float64),
            }
    summary_path = root / "nrc_vad_summary.json"
    nrc_summary = (
        json.loads(summary_path.read_text(encoding="utf-8"))
        if summary_path.is_file()
        else None
    )
    return {"traits": traits, "models": models, "nrc_summary": nrc_summary}


def get_lexicon_stats(
    data: dict,
    *,
    lexicon_path: Path | None = None,
) -> tuple[dict[str, dict[str, tuple[float, float, float, int]]], bool]:
    """Compute lexicon stats from local NRC VAD CSV if present, else load aggregate summary."""
    path = lexicon_path or DEFAULT_NRC_CSV
    if path.is_file():
        traits = data["traits"]
        live = {
            k: evaluate_lexicon_alignment(traits, data["models"][k]["cosines"], lexicon_path=path)
            for k in MODEL_ORDER
        }
        return live, True
    if data.get("nrc_summary") is not None:
        raw = data["nrc_summary"]["models"]
        out: dict[str, dict[str, tuple[float, float, float, int]]] = {}
        for k in MODEL_ORDER:
            out[k] = {
                metric: (
                    float(vals["rho"]),
                    float(vals["ci_lo"]),
                    float(vals["ci_hi"]),
                    int(vals["n"]),
                )
                for metric, vals in raw[k].items()
            }
        return out, False
    raise FileNotFoundError(
        "Neither local NRC VAD CSV nor precomputed nrc_vad_summary.json was found."
    )


def _annotate_landmarks(ax, traits, x_arr, y_arr, spec, dot_color):
    for trait, (dx, dy, ha, va) in spec.items():
        k = traits.index(trait)
        x, y = float(x_arr[k]), float(y_arr[k])
        ax.scatter(x, y, s=22, color=dot_color, lw=LW_RIM, edgecolor="white", zorder=4)
        ax.annotate(
            trait,
            (x, y),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=6.6,
            ha=ha,
            va=va,
            color=INK,
            zorder=5,
            path_effects=[pe.withStroke(linewidth=1.3, foreground=ax.get_facecolor())],
        )


def plot_fig3_geometry(
    output_dir: Path | None = None,
    results_dir: Path | None = None,
    lexicon_path: Path | None = None,
) -> plt.Figure:
    """Generate Figure 3 (2x2 model + human scatter maps and signed NRC VAD correlation bars)."""
    setup_style()
    data = load_geometry_results(results_dir)
    traits = data["traits"]
    stats, has_local_nrc = get_lexicon_stats(data, lexicon_path=lexicon_path)

    fig = plt.figure(figsize=(TEXT_WIDTH, 5.15))
    gs = fig.add_gridspec(2, 1, height_ratios=[2.85, 1.0], hspace=0.42)
    top = gs[0].subgridspec(2, 2, wspace=0.24, hspace=0.38)
    bot = gs[1].subgridspec(1, 2, wspace=0.30)

    axs = [
        fig.add_subplot(top[0, 0]),
        fig.add_subplot(top[0, 1]),
        fig.add_subplot(top[1, 0]),
        fig.add_subplot(top[1, 1]),
    ]

    # Top-left, top-right, bottom-left: the three models
    for idx, key in enumerate(MODEL_ORDER):
        ax = axs[idx]
        short, hue, _ = MODEL_META[key]
        cosines = data["models"][key]["cosines"]
        layer = data["models"][key]["layer"]
        evr = data["models"][key]["evr"]

        ax.grid(False)
        ax.axhline(0, color=LIGHT, lw=LW_REF, zorder=0)
        ax.axvline(0, color=LIGHT, lw=LW_REF, zorder=0)
        ax.scatter(cosines[:, 0], cosines[:, 1], s=11, color=hue, alpha=0.34, lw=0, zorder=2)
        _annotate_landmarks(ax, traits, cosines[:, 0], cosines[:, 1], LANDMARK_LABELS[key], hue)

        ax.set_xlim(-1.05, 1.05)
        ax.set_ylim(-0.92, 0.92)
        ax.set_xticks([-1, -0.5, 0, 0.5, 1])
        ax.set_xticklabels(["-1", "", "0", "", "1"])
        ax.set_yticks([-0.5, 0, 0.5])
        ax.spines["left"].set_visible(idx % 2 == 0)
        ax.tick_params(axis="y", length=2.5 if idx % 2 == 0 else 0, labelleft=(idx % 2 == 0))
        ax.set_title(f"{short} (L{layer}, PC1 {evr[0]*100:.0f}%)", color=hue, pad=4)
        if idx % 2 == 0:
            ax.set_ylabel("PC2 (dominance)", fontsize=6.9)
        if idx == 2:
            ax.set_xlabel("PC1  negative ← → positive", fontsize=6.9)

    # Bottom-right: human NRC VAD scatter when locally prepared; clean notice otherwise
    ax_h = axs[3]
    ax_h.set_facecolor(HUMAN_BG)
    ax_h.grid(False)
    if has_local_nrc:
        valence, dominance = load_nrc_vad_ratings(traits, lexicon_path=lexicon_path)
        mask = np.isfinite(valence) & np.isfinite(dominance)
        v_std = (valence - np.nanmean(valence)) / np.nanstd(valence)
        slope, intercept = np.polyfit(valence[mask], dominance[mask], 1)
        d_res = dominance - (slope * valence + intercept)
        d_std = d_res / np.nanstd(d_res)

        ax_h.axhline(0, color="#DDE0E5", lw=LW_REF, zorder=0)
        ax_h.axvline(0, color="#DDE0E5", lw=LW_REF, zorder=0)
        ax_h.scatter(v_std[mask], d_std[mask], s=11, color=HUMAN_DOT, alpha=0.38, lw=0, zorder=2)
        _annotate_landmarks(ax_h, traits, v_std, d_std, LANDMARK_LABELS["human"], HUMAN_HI)
        ax_h.set_xlim(-2.4, 2.4)
        ax_h.set_ylim(-2.6, 2.6)
        ax_h.set_xticks([-2, 0, 2])
        ax_h.set_yticks([-2, 0, 2])
        ax_h.set_xlabel("Human valence (z)", fontsize=6.9)
        ax_h.set_ylabel("Dominance residual (z)", fontsize=6.9)
        ax_h.spines["left"].set_visible(True)
        ax_h.tick_params(axis="y", length=2.5, labelleft=True)
    else:
        ax_h.set_xlim(0, 1)
        ax_h.set_ylim(0, 1)
        ax_h.set_xticks([])
        ax_h.set_yticks([])
        for sp in ax_h.spines.values():
            sp.set_visible(True)
            sp.set_color("#D5D8DD")
        ax_h.text(
            0.5,
            0.5,
            "Human scatter requires local\n"
            "NRC VAD Lexicon v2.1 (n = 164).\n\n"
            "Obtain NRC-VAD-Lexicon-v2.1.tsv from\n"
            "saifmohammad.com/WebPages/nrc-vad.html\n"
            "and run prepare_nrc_vad.py.\n\n"
            "Panels c–d show verified aggregate\n"
            "correlations from nrc_vad_summary.json.",
            ha="center",
            va="center",
            fontsize=5.8,
            color=HUMAN_HI,
            linespacing=1.35,
        )
    ax_h.set_title("Human (NRC VAD v2.1)", color=HUMAN_HI, pad=4)

    # Bottom row: signed horizontal correlation bars with true bootstrap 95% CIs
    ax_c = fig.add_subplot(bot[0])
    ax_d = fig.add_subplot(bot[1])
    for ax, metric, title, xlabel in (
        (ax_c, "valence", "PC1 vs. human valence", "Spearman ρ with NRC valence"),
        (ax_d, "dominance_partial", "PC2 vs. human dominance", "Partial Spearman ρ (controlling for valence)"),
    ):
        ax.grid(True, axis="x", color=GRID, lw=0.7)
        ax.grid(False, axis="y")
        ax.set_axisbelow(True)
        min_lo = min(stats[k][metric][1] for k in MODEL_ORDER)
        xmin = min(0.0, float(np.floor((min_lo - 0.05) * 4) / 4))
        for j, key in enumerate(MODEL_ORDER):
            pt, lo, hi, _ = stats[key][metric]
            hue = MODEL_META[key][1]
            ax.barh(j, pt, height=0.46, color=hue, alpha=0.22, lw=0, zorder=2)
            ax.plot([lo, hi], [j, j], color=hue, lw=LW_MAIN, solid_capstyle="round", zorder=3)
            ax.scatter(pt, j, s=24, color=hue, edgecolor="white", lw=LW_RIM, zorder=4)
            ax.text(
                max(pt, hi) + 0.025,
                j,
                f"{pt:.2f}",
                va="center",
                ha="left",
                fontsize=6.6,
                color=INK,
                fontweight="bold",
            )
        ax.axvline(0.0, color="#B8BCC2", lw=0.7, zorder=1)
        ax.set_xlim(xmin, 1.04)
        ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0] if xmin == 0.0 else [xmin, 0, 0.5, 1.0])
        ax.set_ylim(2.55, -0.55)
        ax.set_yticks(range(3))
        ax.set_yticklabels([MODEL_META[k][0] for k in MODEL_ORDER], fontweight="bold", fontsize=6.8)
        for tick, key in zip(ax.get_yticklabels(), MODEL_ORDER):
            tick.set_color(MODEL_META[key][1])
        ax.spines["left"].set_visible(True)
        ax.spines["left"].set_color("#D0D3D6")
        ax.set_xlabel(xlabel, labelpad=4)
        ax.set_title(title, pad=5)

    left = axs[0].get_position().x0 - 0.068
    right = axs[3].get_position().x0 - 0.068
    add_panel_labels(fig, [(axs[0], "a", left)], dy=0.018)
    add_panel_labels(fig, [(axs[3], "b", right)], dy=0.018)
    add_panel_labels(fig, [(ax_c, "c", left), (ax_d, "d", ax_d.get_position().x0 - 0.068)], dy=0.018)

    if output_dir is not None:
        save_figure(fig, output_dir, "fig3_geometry")
    return fig


def plot_figA_scree(output_dir: Path | None = None, results_dir: Path | None = None) -> plt.Figure:
    """Generate Figure 9 / Appendix E scree plot and cumulative variance explained."""
    setup_style()
    data = load_geometry_results(results_dir)
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(TEXT_WIDTH, 2.2), gridspec_kw={"wspace": 0.32})
    k10 = np.arange(1, 11)
    k40 = np.arange(1, 41)

    for key in MODEL_ORDER:
        short, hue, _ = MODEL_META[key]
        evr = data["models"][key]["evr"]
        ax_a.plot(k10, evr[:10], color=hue, lw=LW_MAIN, marker="o", ms=2.6, label=short)
        cum = np.cumsum(evr)
        ax_b.plot(k40, cum[:40], color=hue, lw=LW_MAIN, label=short)
        k70 = int(np.searchsorted(cum, 0.70) + 1)
        ax_b.scatter([k70], [cum[k70 - 1]], s=20, color=hue, edgecolor="white", lw=LW_RIM, zorder=4)

    ax_a.set_xticks([1, 2, 4, 6, 8, 10])
    ax_a.set_xlabel("Principal component")
    ax_a.set_ylabel("Explained variance ratio")
    ax_a.set_ylim(0, 0.45)
    ax_a.set_title("Per component (PC1–10)")
    ax_a.legend(loc="upper right", handlelength=1.3)

    ax_b.axhline(0.70, color=GRAY, lw=LW_REF, ls=DASH, zorder=1)
    ax_b.text(39.5, 0.715, "70%", color=TEXT, fontsize=6.4, ha="right", va="bottom")
    handles = []
    for key in ("llama-3.3-70b", "mistral-small-3.2-24b", "qwen3.5-27b"):
        short, hue, _ = MODEL_META[key]
        cum = np.cumsum(data["models"][key]["evr"])
        k70 = int(np.searchsorted(cum, 0.70) + 1)
        handles.append(plt.Line2D([], [], color=hue, lw=LW_MAIN, label=f"{short} ({k70} PCs)"))
    leg = ax_b.legend(
        handles=handles,
        title="To reach 70%",
        title_fontsize=6.2,
        fontsize=6.2,
        loc="lower right",
        handlelength=1.3,
    )
    leg._legend_box.align = "left"
    ax_b.set_xlim(1, 40)
    ax_b.set_xticks([1, 10, 20, 30, 40])
    ax_b.set_ylim(0, 1.02)
    ax_b.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax_b.set_xlabel("Number of principal components")
    ax_b.set_ylabel("Cumulative fraction of variance")
    ax_b.set_title("Cumulative variance explained")

    add_panel_labels(
        fig,
        [
            (ax_a, "a", ax_a.get_position().x0 - 0.055),
            (ax_b, "b", ax_b.get_position().x0 - 0.055),
        ],
    )
    if output_dir is not None:
        save_figure(fig, output_dir, "figA_scree")
    return fig


def plot_figA_pc_hist(output_dir: Path | None = None, results_dir: Path | None = None) -> plt.Figure:
    """Generate Figure 10 / Appendix E trait distributions along PC1 and PC2."""
    setup_style()
    data = load_geometry_results(results_dir)
    traits = data["traits"]
    fig, axs = plt.subplots(3, 2, figsize=(TEXT_WIDTH, 4.6), sharex=True)
    bins = np.linspace(-1, 1, 41)

    for i, key in enumerate(MODEL_ORDER):
        short, hue, _ = MODEL_META[key]
        cosines = data["models"][key]["cosines"]
        for pc, ax in enumerate(axs[i]):
            x = cosines[:, pc]
            counts, _, _ = ax.hist(x, bins=bins, color=hue, alpha=0.55, lw=0)
            top = counts.max()
            order = np.argsort(x)
            neg_picks = list(order[:3])          # most negative -> least negative of top-3
            pos_picks = list(order[-3:][::-1])   # most positive -> least positive of top-3
            levels = (1.10, 0.89, 0.68)
            for idx_side, (picks, is_neg) in enumerate(((neg_picks, True), (pos_picks, False))):
                for rank, k in enumerate(picks):
                    level = levels[rank]
                    ax.plot([x[k], x[k]], [0, top * level], color=INK, lw=0.55, alpha=0.6)
                    # Draw labels inward from the extreme vertical pins so text never
                    # extends past [-1, 1] into the y-axis tick numbers or neighboring panel.
                    x_text = x[k] + 0.025 if is_neg else x[k] - 0.025
                    t_obj = ax.text(
                        x_text,
                        top * level,
                        traits[k],
                        fontsize=5.6,
                        ha="left" if is_neg else "right",
                        va="center",
                        color=INK,
                        zorder=5,
                    )
                    t_obj.set_path_effects([pe.withStroke(linewidth=2.0, foreground="white")])
            ax.set_ylim(0, top * 1.28)
            ax.set_xlim(-1.02, 1.02)
            ax.set_xticks([-1, -0.5, 0, 0.5, 1])
            ax.grid(False)
            if pc == 0:
                ax.set_ylabel(f"{short}\nNumber of traits", color=hue)
            if i == 0:
                ax.set_title(["PC1   negative ←  → positive", "PC2   accommodating ←  → dominant"][pc])
    for ax in axs[-1]:
        ax.set_xlabel("Cosine with principal component")
    fig.tight_layout(h_pad=0.8, w_pad=1.5)
    if output_dir is not None:
        save_figure(fig, output_dir, "figA_pc_hist")
    return fig


def format_pc_poles_table(results_dir: Path | None = None, top_k: int = 5) -> str:
    """Format Table 2 (top-5 negative and positive traits along PC1 and PC2)."""
    data = load_geometry_results(results_dir)
    traits = data["traits"]
    lines = ["Table 2: Extreme Traits Along PC1 and PC2"]
    for pc, label in ((0, "PC1 (Negative <-> Positive)"), (1, "PC2 (Accommodating <-> Dominant)")):
        lines.append(f"\n{label}")
        cols = []
        for key in MODEL_ORDER:
            c = data["models"][key]["cosines"][:, pc]
            order = np.argsort(c)
            cols.append(([traits[i] for i in order[:top_k]], [traits[i] for i in order[::-1][:top_k]]))
        neg_counts = Counter(w for neg, _ in cols for w in neg)
        pos_counts = Counter(w for _, pos in cols for w in pos)
        for key, (neg, pos) in zip(MODEL_ORDER, cols):
            neg_s = ", ".join(f"*{w}*" if neg_counts[w] == 3 else w for w in neg)
            pos_s = ", ".join(f"*{w}*" if pos_counts[w] == 3 else w for w in pos)
            lines.append(f"  {MODEL_META[key][0]:8s} (-): {neg_s}")
            lines.append(f"  {MODEL_META[key][0]:8s} (+): {pos_s}")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze social geometry and generate Figures 3, 9, 10.")
    parser.add_argument("--results-dir", type=Path, default=None)
    parser.add_argument("--lexicon-csv", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=REPO_ROOT / "assets/figures")
    args = parser.parse_args()

    data = load_geometry_results(args.results_dir)
    stats, has_local_nrc = get_lexicon_stats(data, lexicon_path=args.lexicon_csv)
    src_note = "live local NRC VAD CSV" if has_local_nrc else "precomputed nrc_vad_summary.json"
    print(f"Social Geometry Summary (170 traits; lexicon stats from {src_note}):")
    for key in MODEL_ORDER:
        m = data["models"][key]
        cum = np.cumsum(m["evr"])
        k70 = int(np.searchsorted(cum, 0.70) + 1)
        lex = stats[key]
        print(
            f"  {MODEL_META[key][0]:8s} (L{m['layer']:02d}) | PC1={m['evr'][0]*100:.2f}% | "
            f"70% var={k70} PCs | valence rho={lex['valence'][0]:.2f} | "
            f"dominance partial rho={lex['dominance_partial'][0]:.2f}"
        )
    print("\nCross-model rank agreement (Spearman rho across 170 traits):")
    pairs = [
        ("qwen3.5-27b", "mistral-small-3.2-24b"),
        ("qwen3.5-27b", "llama-3.3-70b"),
        ("mistral-small-3.2-24b", "llama-3.3-70b"),
    ]
    for a, b in pairs:
        r1 = spearman_corr(data["models"][a]["cosines"][:, 0], data["models"][b]["cosines"][:, 0])
        r2 = spearman_corr(data["models"][a]["cosines"][:, 1], data["models"][b]["cosines"][:, 1])
        print(f"  {MODEL_META[a][0]} vs {MODEL_META[b][0]}: PC1 rho={r1:.2f}, PC2 rho={r2:.2f}")

    print("\n" + format_pc_poles_table(args.results_dir))
    plot_fig3_geometry(output_dir=args.output_dir, results_dir=args.results_dir, lexicon_path=args.lexicon_csv)
    plot_figA_scree(output_dir=args.output_dir, results_dir=args.results_dir)
    plot_figA_pc_hist(output_dir=args.output_dir, results_dir=args.results_dir)
    print(f"\nSaved fig3_geometry, figA_scree, figA_pc_hist to {args.output_dir}")


if __name__ == "__main__":
    main()
