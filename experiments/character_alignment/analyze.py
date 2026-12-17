"""Reproduce Section 3.1.1 character alignment statistics and Figure 2."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.legend_handler import HandlerBase, HandlerTuple
from matplotlib.lines import Line2D
import numpy as np

from .evaluate_readout import compute_layer_correlations
from orepe import BENCHMARKS_DIR, REPO_ROOT, RESULTS_DIR
from orepe.plotting import (
    DASH,
    GRAY,
    INK,
    LW_FIT,
    LW_MAIN,
    LW_REF,
    LW_RIM,
    LW_SEC,
    MODEL_META,
    MODEL_ORDER,
    TEXT_WIDTH,
    add_panel_labels,
    relative_depth,
    save_figure,
    setup_style,
)
from orepe.stats import bootstrap_ci

SCATTER_SPECS = (
    (
        "optimistic",
        "human",
        {
            "Buzz Lightyear": (-4.5, 1.0, "right", "center"),
            "Jay Gatsby": (-4.5, 1.5, "right", "bottom"),
            "Sherlock Holmes": (4.5, 0.0, "left", "center"),
            "Darth Vader": (4.5, -1.0, "left", "center"),
        },
    ),
    (
        "methodical",
        "human",
        {
            "Monica Geller": (-4.5, 1.5, "right", "center"),
            "Woody": (-4.5, 0.5, "right", "center"),
            "Jack Sparrow": (4.5, 1.0, "left", "center"),
            "Han Solo": (4.5, -1.5, "left", "center"),
        },
    ),
    (
        "impulsive",
        "model",
        {
            "Romeo Montague": (-4.5, 1.0, "right", "center"),
            "Tony Stark": (-4.5, 0.0, "right", "center"),
            "Mufasa": (4.5, 0.5, "left", "center"),
            "Obi-Wan Kenobi": (4.5, -1.0, "left", "center"),
        },
    ),
    (
        "cruel",
        "model",
        {
            "Scar": (-4.5, 0.5, "right", "center"),
            "Thanos": (-4.5, -1.5, "right", "center"),
            "Pumbaa": (4.5, 0.5, "left", "center"),
            "Joey Tribbiani": (4.5, 0.0, "left", "center"),
        },
    ),
)


class _TriLineHandler(HandlerBase):
    """Draw a 3-color solid or dashed bar in a legend entry."""

    def __init__(self, dashed: bool = False, lw: float = LW_MAIN) -> None:
        super().__init__()
        self.dashed = dashed
        self.lw = lw

    def create_artists(self, legend, orig_handle, xdescent, ydescent, width, height, fontsize, trans):
        y = ydescent + 0.5 * height
        x0 = xdescent
        colors = orig_handle[1:]
        artists = []
        if not self.dashed:
            seg = width / len(colors)
            for i, col in enumerate(colors):
                artists.append(
                    Line2D(
                        [x0 + i * seg, x0 + (i + 1) * seg],
                        [y, y],
                        color=col,
                        lw=self.lw,
                        solid_capstyle="butt",
                        transform=trans,
                    )
                )
        else:
            dash_w = 0.24 * width
            gap = (width - len(colors) * dash_w) / (len(colors) - 1)
            for i, col in enumerate(colors):
                xs = x0 + i * (dash_w + gap)
                artists.append(
                    Line2D(
                        [xs, xs + dash_w],
                        [y, y],
                        color=col,
                        lw=self.lw,
                        solid_capstyle="butt",
                        transform=trans,
                    )
                )
        return artists


def aggregate_alignment_runs(
    readout_paths: dict[str, Path],
    pairwise_paths: dict[str, Path],
    *,
    output_path: Path | None = None,
    qwen_scatter_layer: int = 34,
    require_metadata: bool = True,
    require_complete_layers: bool = True,
) -> dict:
    """Aggregate raw outputs from ``evaluate_readout.py`` and ``evaluate_pairwise.py``.

    Produces the exact ``alignment_results.npz`` schema consumed by ``load_alignment_results``
    and ``plot_fig2_alignment``. When ``require_metadata=True`` (default), enforces that
    both readout and pairwise files record matching ``model_key`` and ``character_ids``.
    """
    missing_models = [m for m in MODEL_ORDER if m not in readout_paths or m not in pairwise_paths]
    if missing_models:
        raise ValueError(
            f"readout_paths and pairwise_paths must both include all models {MODEL_ORDER}; "
            f"missing {missing_models}."
        )

    traits_ref: list[str] | None = None
    char_ids_ref: list[list[str]] | None = None
    human_ratings_ref: np.ndarray | None = None
    payload: dict[str, np.ndarray] = {}
    out: dict = {"human": {}, "model": {}}

    for model_key in MODEL_ORDER:
        tag = model_key.replace(".", "_").replace("-", "_")
        expected_n_layers = MODEL_META[model_key][2] - 1
        with np.load(readout_paths[model_key], allow_pickle=False) as zr:
            if require_metadata and ("model_key" not in zr.files or "character_ids" not in zr.files):
                raise ValueError(
                    f"Readout file {readout_paths[model_key]} is missing required 'model_key' or 'character_ids'."
                )
            if "model_key" in zr.files and str(zr["model_key"].item()) != model_key:
                raise ValueError(
                    f"Readout file {readout_paths[model_key]} belongs to {zr['model_key'].item()!r}, "
                    f"expected {model_key!r}."
                )
            r_traits = [str(t) for t in zr["traits"].tolist()]
            layers = zr["layers"].astype(np.int32)
            scores = zr["scores"].astype(np.float32)
            human_ratings = zr["human_ratings"].astype(np.float32)
            r_char_ids = (
                [[str(c) for c in row] for row in zr["character_ids"].tolist()]
                if "character_ids" in zr.files
                else None
            )
        with np.load(pairwise_paths[model_key], allow_pickle=False) as zp:
            if require_metadata and ("model_key" not in zp.files or "character_ids" not in zp.files):
                raise ValueError(
                    f"Pairwise file {pairwise_paths[model_key]} is missing required 'model_key' or 'character_ids'."
                )
            if "model_key" in zp.files and str(zp["model_key"].item()) != model_key:
                raise ValueError(
                    f"Pairwise file {pairwise_paths[model_key]} belongs to {zp['model_key'].item()!r}, "
                    f"expected {model_key!r}."
                )
            p_traits = [str(t) for t in zp["traits"].tolist()]
            winrates = zp["winrates"].astype(np.float32)
            p_char_ids = (
                [[str(c) for c in row] for row in zp["character_ids"].tolist()]
                if "character_ids" in zp.files
                else None
            )

        if layers.ndim != 1 or len(layers) == 0 or not np.all(np.diff(layers) > 0):
            raise ValueError(f"Readout layers for {model_key} must be 1D, non-empty, and strictly increasing.")
        if require_complete_layers and layers.tolist() != list(range(expected_n_layers)):
            raise ValueError(
                f"Readout file for {model_key} has layers {layers.tolist()[:5]}.. "
                f"(len={len(layers)}); expected complete nonterminal grid 0..{expected_n_layers - 1}."
            )

        if r_traits != p_traits:
            raise ValueError(
                f"Trait ordering mismatch between readout and pairwise files for {model_key}."
            )
        if scores.ndim != 3 or scores.shape[0] != len(layers) or scores.shape[1] != len(r_traits):
            raise ValueError(
                f"Invalid readout scores shape {scores.shape} for {model_key} "
                f"(layers={len(layers)}, traits={len(r_traits)})."
            )
        if human_ratings.shape != scores.shape[1:] or winrates.shape != scores.shape[1:]:
            raise ValueError(
                f"Character-matrix shape mismatch for {model_key}: scores={scores.shape}, "
                f"human={human_ratings.shape}, winrates={winrates.shape}."
            )
        if not (np.isfinite(scores).all() and np.isfinite(human_ratings).all() and np.isfinite(winrates).all()):
            raise ValueError(f"Non-finite values encountered in readout/pairwise arrays for {model_key}.")
        n_traits_m, n_chars_m = scores.shape[1], scores.shape[2]
        for lbl, cids in (("readout", r_char_ids), ("pairwise", p_char_ids)):
            if cids is not None:
                if (
                    not isinstance(cids, list)
                    or len(cids) != n_traits_m
                    or any(not isinstance(row, list) or len(row) != n_chars_m for row in cids)
                ):
                    raise ValueError(
                        f"{lbl} character_ids for {model_key} must have shape ({n_traits_m}, {n_chars_m})."
                    )
                if any(not cid or len(set(row)) != n_chars_m for row in cids for cid in row):
                    raise ValueError(
                        f"{lbl} character_ids for {model_key} must contain non-empty unique IDs per trait."
                    )
        if r_char_ids is not None and p_char_ids is not None and r_char_ids != p_char_ids:
            raise ValueError(
                f"Character ID ordering mismatch between readout and pairwise files for {model_key}."
            )
        if traits_ref is None:
            traits_ref = r_traits
            payload["traits"] = np.asarray(traits_ref)
            out["traits"] = traits_ref
        elif r_traits != traits_ref:
            raise ValueError(f"Trait ordering mismatch across models for {model_key}.")
        cur_cids = r_char_ids if r_char_ids is not None else p_char_ids
        if cur_cids is not None:
            if char_ids_ref is None:
                char_ids_ref = cur_cids
            elif cur_cids != char_ids_ref:
                raise ValueError(f"Character ID ordering mismatch across models for {model_key}.")
        if human_ratings_ref is None:
            human_ratings_ref = human_ratings
        elif not np.allclose(human_ratings, human_ratings_ref, atol=1e-4):
            raise ValueError(
                f"human_ratings for {model_key} disagree with the shared cohort ratings across models."
            )

        pearson_h = compute_layer_correlations(scores, human_ratings).astype(np.float32)
        pearson_m = compute_layer_correlations(scores, winrates).astype(np.float32)
        payload[f"pearson_human_{tag}"] = pearson_h
        payload[f"pearson_model_{tag}"] = pearson_m
        out["human"][model_key] = pearson_h
        out["model"][model_key] = pearson_m

        if model_key == "qwen3.5-27b":
            matches = np.flatnonzero(layers == qwen_scatter_layer)
            if len(matches) != 1:
                raise ValueError(
                    f"qwen_scatter_layer={qwen_scatter_layer} not found in Qwen layers."
                )
            li = int(matches[0])
            payload["qwen_scatter_layer"] = np.asarray(qwen_scatter_layer, dtype=np.int32)
            payload["qwen_scatter_scores"] = scores[li]
            payload["qwen_human_ratings"] = human_ratings
            payload["qwen_model_judgments"] = winrates
            out["qwen_scatter_layer"] = qwen_scatter_layer
            out["qwen_scatter_scores"] = scores[li]
            out["qwen_human_ratings"] = human_ratings
            out["qwen_model_judgments"] = winrates

    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(output_path, **payload)
    return out


def load_alignment_results(results_dir: Path | None = None) -> dict:
    """Load curated alignment correlations and Qwen layer-34 scatter scores."""
    root = results_dir or (RESULTS_DIR / "character_alignment")
    with np.load(root / "alignment_results.npz", allow_pickle=False) as z:
        out = {
            "traits": [str(t) for t in z["traits"].tolist()],
            "qwen_scatter_layer": int(z["qwen_scatter_layer"].item()),
            "qwen_scatter_scores": z["qwen_scatter_scores"],
            "qwen_human_ratings": z["qwen_human_ratings"],
            "qwen_model_judgments": z["qwen_model_judgments"],
            "human": {},
            "model": {},
        }
        for model_key in MODEL_ORDER:
            tag = model_key.replace(".", "_").replace("-", "_")
            out["human"][model_key] = z[f"pearson_human_{tag}"]
            out["model"][model_key] = z[f"pearson_model_{tag}"]
    return out


def summarize_alignment(data: dict) -> dict[str, dict[str, float]]:
    """Compute Section 3.1.1 summary statistics for all three models."""
    summary: dict[str, dict[str, float]] = {}
    for model_key in MODEL_ORDER:
        arr_h = data["human"][model_key]
        arr_m = data["model"][model_key]
        best_h = int(np.argmax(arr_h.mean(axis=1)))
        best_m = int(np.argmax(arr_m.mean(axis=1)))
        summary[model_key] = {
            "best_layer_human": best_h,
            "best_layer_model": best_m,
            "single_layer_human_r": float(arr_h[best_h].mean()),
            "single_layer_model_r": float(arr_m[best_m].mean()),
            "per_trait_best_human_r": float(arr_h.max(axis=0).mean()),
            "per_trait_best_model_r": float(arr_m.max(axis=0).mean()),
        }
    return summary


def plot_fig2_alignment(
    output_dir: Path | None = None,
    results_dir: Path | None = None,
    cohorts_path: Path | None = None,
) -> plt.Figure:
    """Generate Figure 2 (character scatter plots, layer curves, per-trait distributions)."""
    setup_style()
    data = load_alignment_results(results_dir)
    cohorts = json.loads(
        (cohorts_path or (BENCHMARKS_DIR / "character_alignment/cohorts.json")).read_text(
            encoding="utf-8"
        )
    )
    traits = data["traits"]

    fig = plt.figure(figsize=(TEXT_WIDTH, 4.35))
    gs = fig.add_gridspec(2, 1, height_ratios=[1.0, 1.0], hspace=0.50)
    top = gs[0].subgridspec(1, 4, wspace=0.18)
    bot = gs[1].subgridspec(1, 2, width_ratios=[1.35, 1.0], wspace=0.28)
    ax_a = [fig.add_subplot(top[i]) for i in range(4)]
    ax_b, ax_c = fig.add_subplot(bot[0]), fig.add_subplot(bot[1])

    qwen_hue = MODEL_META["qwen3.5-27b"][1]
    for ax, (trait, target_kind, labels) in zip(ax_a, SCATTER_SPECS):
        ti = traits.index(trait)
        s = data["qwen_scatter_scores"][ti].astype(np.float64)
        s = (s - s.mean()) / s.std()
        names = [c["name"] for c in cohorts[trait]]

        if target_kind == "human":
            xval = data["qwen_human_ratings"][ti].astype(np.float64)
            xs = np.array([3.0, 97.0])
            ax.set_xlim(0, 100)
            ax.set_xticks([0, 50, 100])
            ax.set_xlabel("Human rating", fontsize=6.9)
        else:
            xval = data["qwen_model_judgments"][ti].astype(np.float64)
            xs = np.array([0.02, 0.98])
            ax.set_xlim(-0.02, 1.02)
            ax.set_xticks([0, 0.5, 1])
            ax.set_xticklabels(["0", "0.5", "1"])
            ax.set_xlabel("Model judgment", fontsize=6.9)

        r = float(np.corrcoef(xval, s)[0, 1])
        ax.scatter(xval, s, s=11, color=qwen_hue, alpha=0.34, lw=0)
        fit = np.polyfit(xval, s, 1)
        ax.plot(xs, np.polyval(fit, xs), color=GRAY, lw=LW_FIT, zorder=1)

        for name, (dx, dy, ha, va) in labels.items():
            k = names.index(name)
            ax.scatter(xval[k], s[k], s=20, facecolor=qwen_hue, edgecolor="white", lw=LW_RIM, zorder=4)
            ax.annotate(
                name,
                (xval[k], s[k]),
                xytext=(dx, dy),
                textcoords="offset points",
                ha=ha,
                va=va,
                fontsize=5.65,
                color=INK,
                zorder=5,
            )
        ax.set_ylim(-3.25, 2.85)
        ax.set_yticks([-2, 0, 2])
        ax.set_title(f'"{trait.capitalize()}" (r = {r:.2f})', fontsize=7.4)

    ax_a[0].set_ylabel("ORepE trait score (z)")
    for ax in ax_a[1:]:
        ax.tick_params(labelleft=False)

    # Panel b: Mean Pearson r across relative depth
    ax_b.axhline(0, color="#C9CDD1", lw=LW_REF, zorder=1)
    label_pos = {
        "qwen3.5-27b": (0.81, 0.48),
        "mistral-small-3.2-24b": (0.28, 0.56),
        "llama-3.3-70b": (0.15, 0.37),
    }
    for key in MODEL_ORDER:
        short, hue, num_layers = MODEL_META[key]
        mean_h, lo_h, hi_h = bootstrap_ci(data["human"][key], axis=1)
        mean_m, lo_m, hi_m = bootstrap_ci(data["model"][key], axis=1)
        x = relative_depth(np.arange(len(mean_h)), num_layers)
        ax_b.fill_between(x, lo_m, hi_m, color=hue, alpha=0.11, lw=0, zorder=2)
        ax_b.fill_between(x, lo_h, hi_h, color=hue, alpha=0.06, lw=0, zorder=1.9)
        ax_b.plot(x, mean_m, color=hue, lw=LW_MAIN, ls="-", zorder=3.6)
        ax_b.plot(x, mean_h, color=hue, lw=LW_SEC, ls=DASH, zorder=3.2)
        ax_b.text(*label_pos[key], short, color=hue, fontsize=7.0, fontweight="bold", ha="center")

    hues = tuple(MODEL_META[k][1] for k in MODEL_ORDER)
    m_key = ("solid",) + hues
    h_key = ("dashed",) + hues
    ax_b.legend(
        handles=[m_key, h_key],
        labels=["Model judgments", "Human ratings"],
        handler_map={
            m_key: _TriLineHandler(dashed=False, lw=LW_MAIN),
            h_key: _TriLineHandler(dashed=True, lw=LW_SEC),
        },
        loc="upper center",
        ncol=2,
        handlelength=1.85,
        columnspacing=1.0,
        handletextpad=0.40,
        borderaxespad=0.1,
        fontsize=6.2,
    )
    ax_b.set_xlim(0, 1)
    ax_b.set_ylim(-0.1, 0.80)
    ax_b.set_yticks([0, 0.2, 0.4, 0.6])
    ax_b.set_xticks([0, 0.5, 1])
    ax_b.set_xticklabels(["0", "0.5", "1"])
    ax_b.set_ylabel("Mean Pearson r")
    ax_b.set_xlabel("Relative depth")
    ax_b.set_title("All 50 traits, across layers")

    # Panel c: Per-trait Pearson r at each model's best single layer
    rng = np.random.default_rng(1)
    ax_c.axhline(0, color="#C9CDD1", lw=LW_REF, zorder=1)
    offsets = (-0.17, 0.17)
    for i, key in enumerate(MODEL_ORDER):
        _, hue, _ = MODEL_META[key]
        arr_h = data["human"][key]
        arr_m = data["model"][key]
        best = int(np.argmax(arr_h.mean(axis=1)))
        for off, vals, filled in ((offsets[0], arr_m[best], True), (offsets[1], arr_h[best], False)):
            x0 = i + off
            jit = x0 + rng.uniform(-0.085, 0.085, len(vals))
            if filled:
                ax_c.scatter(jit, vals, s=9.5, color=hue, alpha=0.62, lw=0, zorder=3)
            else:
                ax_c.scatter(jit, vals, s=9.5, facecolor="none", edgecolor=hue, lw=0.7, alpha=0.82, zorder=3)
            med = float(np.median(vals))
            ax_c.plot([x0 - 0.11, x0 + 0.11], [med, med], color=INK, lw=LW_MAIN, zorder=4, solid_capstyle="butt")

    m_dot = tuple(Line2D([], [], marker="o", ls="none", ms=3.4, color=h, alpha=0.78) for h in hues)
    h_dot = tuple(Line2D([], [], marker="o", ls="none", ms=3.4, mfc="none", mec=h, mew=0.75) for h in hues)
    ax_c.legend(
        handles=[m_dot, h_dot],
        labels=["Model judgments", "Human ratings"],
        handler_map={tuple: HandlerTuple(ndivide=None, pad=0.12)},
        loc="upper center",
        ncol=2,
        handlelength=1.4,
        columnspacing=0.9,
        handletextpad=0.35,
        borderaxespad=0.1,
        fontsize=6.2,
    )
    ax_c.set_xlim(-0.52, 2.52)
    ax_c.set_xticks(range(3))
    ax_c.set_xticklabels([MODEL_META[k][0] for k in MODEL_ORDER])
    ax_c.tick_params(axis="x", length=0)
    ax_c.set_ylim(-0.15, 0.98)
    ax_c.set_yticks([0, 0.2, 0.4, 0.6, 0.8])
    ax_c.set_ylabel("Pearson r")
    ax_c.set_title("Per trait, best layer")

    left = ax_a[0].get_position().x0 - 0.042
    right = ax_c.get_position().x0 - 0.042
    add_panel_labels(fig, [(ax_a[0], "a", left)])
    add_panel_labels(fig, [(ax_b, "b", left), (ax_c, "c", right)])

    if output_dir is not None:
        save_figure(fig, output_dir, "fig2_alignment")
    return fig


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze character alignment and render Figure 2.")
    parser.add_argument("--results-dir", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=REPO_ROOT / "assets/figures")
    args = parser.parse_args()

    data = load_alignment_results(args.results_dir)
    summary = summarize_alignment(data)
    print("Character Alignment Summary (50 traits x 100 characters):")
    for model_key, stats in summary.items():
        print(
            f"  {MODEL_META[model_key][0]:8s} | best layer L{stats['best_layer_human']:02d} | "
            f"human r = {stats['single_layer_human_r']:.2f} (per-trait best {stats['per_trait_best_human_r']:.2f}) | "
            f"model r = {stats['single_layer_model_r']:.2f} (per-trait best {stats['per_trait_best_model_r']:.2f})"
        )
    plot_fig2_alignment(output_dir=args.output_dir, results_dir=args.results_dir)
    print(f"Saved fig2_alignment.{{pdf,png}} to {args.output_dir}")


if __name__ == "__main__":
    main()
