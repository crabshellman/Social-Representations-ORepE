"""Reproduce Section 3.2.1, Table 1, Figure 4b, Table 5, Figures 11-12, and raw aggregation."""

from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
from typing import Sequence

import matplotlib.pyplot as plt
from matplotlib.legend_handler import HandlerBase
from matplotlib.lines import Line2D
import numpy as np

from .prompts import TWENTY_QUADRANT_TRAITS
from orepe import REPO_ROOT, RESULTS_DIR
from orepe.plotting import (
    DASH,
    INK,
    LW_DOT,
    LW_MAIN,
    LW_REF,
    LW_SEC,
    MODEL_META,
    MODEL_ORDER,
    TEXT,
    TEXT_WIDTH,
    add_panel_labels,
    relative_depth,
    save_figure,
    setup_style,
)

EVID_COLOR = "#6E737B"
MOTOR_COLOR = "#A5ABB3"
PEER2_COLOR = "#2B2E33"

READ_PEAK_LAYER = {
    "qwen3.5-27b": 42,
    "mistral-small-3.2-24b": 16,
    "llama-3.3-70b": 30,
}
PREFILL_PEAK_LAYERS = {
    "qwen3.5-27b": {"orepe": 16, "evidence_activation": 24, "motor_activation": 16},
    "mistral-small-3.2-24b": {"orepe": 12, "evidence_activation": 12, "motor_activation": 12},
    "llama-3.3-70b": {"orepe": 19, "evidence_activation": 28, "motor_activation": 19},
}
DECODE_PEAK_LAYER = {
    "qwen3.5-27b": 52,
    "mistral-small-3.2-24b": 35,
    "llama-3.3-70b": 38,
}
DECODE_MAX_BETA = {
    "qwen3.5-27b": 0.6,
    "mistral-small-3.2-24b": 0.6,
    "llama-3.3-70b": 0.8,
}

SUMMARY_CSV_FIELDS = (
    "model",
    "method",
    "steering_mode",
    "layer",
    "beta",
    "analysis_mode",
    "n_total",
    "n_paired",
    "n_traits_scorable",
    "parse_fail_rate",
    "target",
    "target_lo",
    "target_hi",
    "target_pooled_valid",
    "untouched",
    "untouched_lo",
    "untouched_hi",
    "untouched_pooled_valid",
    "selectivity",
    "selectivity_lo",
    "selectivity_hi",
)

PER_TRAIT_CSV_FIELDS = (
    "model",
    "method",
    "steering_mode",
    "layer",
    "beta",
    "stage",
    "analysis_mode",
    "trait",
    "n_valid",
    "target",
    "untouched",
    "selectivity",
)


class _TriLineHandler(HandlerBase):
    """Draw a 3-color solid or dotted legend stroke across the three model hues."""

    def __init__(self, dotted: bool = False, lw: float = LW_MAIN) -> None:
        super().__init__()
        self.dotted = dotted
        self.lw = lw

    def create_artists(self, legend, orig_handle, xdescent, ydescent, width, height, fontsize, trans):
        y = ydescent + 0.5 * height
        x0 = xdescent
        colors = orig_handle[1:]
        artists = []
        if not self.dotted:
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
            for k in range(6):
                artists.append(
                    Line2D(
                        [x0 + (k + 0.5) * width / 6.0],
                        [y],
                        marker="o",
                        ms=self.lw * 1.15,
                        color=colors[k // 2],
                        ls="none",
                        transform=trans,
                    )
                )
        return artists


def _load_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _filter_mode(rows: list[dict[str, str]], analysis_mode: str = "paired") -> list[dict[str, str]]:
    """Filter rows by analysis_mode ('paired' or 'all_attempts'), backwards-compatible if omitted."""
    if not rows or "analysis_mode" not in rows[0]:
        return rows
    return [r for r in rows if r["analysis_mode"] == analysis_mode]


def aggregate_judged_records(
    judged_rows: list[dict],
    *,
    output_csv: Path | None = None,
    output_per_trait_csv: Path | None = None,
    stage: str = "dose",
    n_boot: int = 5000,
    seed: int = 104729,
    require_complete_pairing: bool = True,
    trait_order: Sequence[str] | None = TWENTY_QUADRANT_TRAITS,
) -> list[dict]:
    """Aggregate judged JSONL outputs from ``judge.py`` into ``dose_curves.csv`` / ``depth_sweep.csv`` format.

    Preserves the frozen ``TWENTY_QUADRANT_TRAITS`` ordering for bootstrap resampling,
    enforces unique condition coordinates and complete baseline pairing by default, and
    computes BOTH:
      - ``analysis_mode="paired"``: equally weighted surviving-trait means (``target``),
        trait coverage (``n_traits_scorable``), and completion-weighted pooled means over
        surviving paired completions (``target_pooled_valid``).
      - ``analysis_mode="all_attempts"``: conservative intent-to-treat sensitivity assigning
        0.0 to unscorable or format-failed attempts.
    """
    baseline_lookup: dict[tuple[str, str, int, str], tuple[float | None, float | None]] = {}
    groups: dict[tuple[str, str, str, int, float], list[dict]] = defaultdict(list)
    seen_steered_coords: set[tuple[str, str, str, int, float, str, int, str]] = set()

    for row in judged_rows:
        if row["mode"] == "unsteered" or row["method"] == "unsteered":
            bkey = (str(row["model_key"]), str(row["context_id"]), int(row["seed"]), str(row["trait"]))
            if bkey in baseline_lookup:
                raise ValueError(f"Duplicate unsteered baseline record for {bkey}.")
            baseline_lookup[bkey] = (row.get("target_score"), row.get("untouched_score"))
        else:
            key = (
                str(row["model_key"]),
                str(row["method"]),
                str(row["mode"]),
                int(row["layer"]),
                float(row["beta"]),
            )
            obs_key = (*key, str(row["context_id"]), int(row["seed"]), str(row["trait"]))
            if obs_key in seen_steered_coords:
                raise ValueError(f"Duplicate steered observation for {obs_key}.")
            seen_steered_coords.add(obs_key)
            groups[key].append(row)

    summary_rows: list[dict] = []
    per_trait_rows: list[dict] = []

    for (model_key, method, mode, layer, beta), grp in sorted(groups.items()):
        n_total = len(grp)
        parse_fail = sum(not bool(r.get("valid_format")) for r in grp)
        observed_traits = {str(r["trait"]) for r in grp}
        if trait_order is not None:
            unknown_traits = sorted(observed_traits - set(trait_order))
            if unknown_traits:
                raise ValueError(
                    f"Unexpected trait(s) outside canonical trait_order: {unknown_traits}."
                )
            traits = [t for t in trait_order if t in observed_traits]
        else:
            traits = sorted(observed_traits)

        paired_flags: list[bool] = []
        for r in grp:
            t_s, u_s = r.get("target_score"), r.get("untouched_score")
            both = t_s is not None and u_s is not None
            bkey = (model_key, str(r["context_id"]), int(r["seed"]), str(r["trait"]))
            if bkey in baseline_lookup:
                bt, bu = baseline_lookup[bkey]
                paired = both and bt is not None and bu is not None
            else:
                if require_complete_pairing:
                    raise ValueError(
                        f"Missing paired unsteered baseline for steered observation {bkey} "
                        f"at {(model_key, method, mode, layer, beta)}."
                    )
                paired = both
            paired_flags.append(paired)

        n_paired = int(sum(paired_flags))

        for analysis_mode in ("paired", "all_attempts"):
            trait_vals = np.full((len(traits), 3), np.nan, dtype=np.float64)
            pooled_t_vals: list[float] = []
            pooled_u_vals: list[float] = []
            n_traits_scorable = 0

            for ti, trait in enumerate(traits):
                t_list, u_list, sel_list = [], [], []
                for r, is_paired in zip(grp, paired_flags):
                    if str(r["trait"]) != trait:
                        continue
                    if analysis_mode == "paired" and not is_paired:
                        continue
                    t_v = 0.0 if r.get("target_score") is None else float(r["target_score"])
                    u_v = 0.0 if r.get("untouched_score") is None else float(r["untouched_score"])
                    bkey = (model_key, str(r["context_id"]), int(r["seed"]), trait)
                    if bkey in baseline_lookup:
                        bt, bu = baseline_lookup[bkey]
                        dt = t_v - (0.0 if bt is None else float(bt))
                        du = u_v - (0.0 if bu is None else float(bu))
                    else:
                        dt, du = t_v, u_v
                    t_list.append(t_v)
                    u_list.append(u_v)
                    sel_list.append(dt - du)
                if t_list:
                    n_traits_scorable += 1
                    pooled_t_vals.extend(t_list)
                    pooled_u_vals.extend(u_list)
                    trait_vals[ti, 0] = float(np.mean(t_list))
                    trait_vals[ti, 1] = float(np.mean(u_list))
                    trait_vals[ti, 2] = float(np.mean(sel_list))
                per_trait_rows.append(
                    {
                        "model": model_key,
                        "method": method,
                        "steering_mode": mode,
                        "layer": layer,
                        "beta": beta,
                        "stage": stage,
                        "analysis_mode": analysis_mode,
                        "trait": trait,
                        "n_valid": len(t_list),
                        "target": "" if not t_list else float(trait_vals[ti, 0]),
                        "untouched": "" if not t_list else float(trait_vals[ti, 1]),
                        "selectivity": "" if not t_list else float(trait_vals[ti, 2]),
                    }
                )

            rng = np.random.default_rng(seed)
            draws = rng.integers(0, len(traits), size=(n_boot, len(traits)))
            boot = np.nanmean(trait_vals[draws], axis=1)
            means = np.nanmean(trait_vals, axis=0)
            lo, hi = np.nanpercentile(boot, [2.5, 97.5], axis=0)
            target_pooled = float(np.mean(pooled_t_vals)) if pooled_t_vals else float("nan")
            untouched_pooled = float(np.mean(pooled_u_vals)) if pooled_u_vals else float("nan")

            summary_rows.append(
                {
                    "model": model_key,
                    "method": method,
                    "steering_mode": mode,
                    "layer": layer,
                    "beta": beta,
                    "analysis_mode": analysis_mode,
                    "n_total": n_total,
                    "n_paired": n_paired,
                    "n_traits_scorable": n_traits_scorable,
                    "parse_fail_rate": parse_fail / max(1, n_total),
                    "target": float(means[0]),
                    "target_lo": float(lo[0]),
                    "target_hi": float(hi[0]),
                    "target_pooled_valid": target_pooled,
                    "untouched": float(means[1]),
                    "untouched_lo": float(lo[1]),
                    "untouched_hi": float(hi[1]),
                    "untouched_pooled_valid": untouched_pooled,
                    "selectivity": float(means[2]),
                    "selectivity_lo": float(lo[2]),
                    "selectivity_hi": float(hi[2]),
                }
            )

    if output_csv is not None:
        output_csv.parent.mkdir(parents=True, exist_ok=True)
        with output_csv.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(SUMMARY_CSV_FIELDS))
            writer.writeheader()
            writer.writerows(summary_rows)
    if output_per_trait_csv is not None:
        output_per_trait_csv.parent.mkdir(parents=True, exist_ok=True)
        with output_per_trait_csv.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(PER_TRAIT_CSV_FIELDS))
            writer.writeheader()
            writer.writerows(per_trait_rows)
    return summary_rows


def plot_fig4_dose_curves(
    output_dir: Path | None = None,
    results_dir: Path | None = None,
) -> plt.Figure:
    """Generate Figure 4b (prefill dose-response curves comparing ORepE and activation baselines)."""
    setup_style()
    root = results_dir or (RESULTS_DIR / "entity_binding")
    rows = _filter_mode(_load_csv(root / "dose_curves.csv"), "paired")

    fig, axs = plt.subplots(1, 3, figsize=(TEXT_WIDTH, 2.05), sharey=True)
    fig.subplots_adjust(left=0.08, right=0.99, top=0.73, bottom=0.22, wspace=0.10)

    for i, (ax, key) in enumerate(zip(axs, MODEL_ORDER)):
        short, hue, _ = MODEL_META[key]
        for method, color, ls, lw, z in (
            ("motor_activation", MOTOR_COLOR, DASH, LW_SEC, 2.0),
            ("evidence_activation", EVID_COLOR, "-", LW_SEC, 2.5),
            ("orepe", hue, "-", LW_MAIN, 3.5),
        ):
            layer = PREFILL_PEAK_LAYERS[key][method]
            sub = sorted(
                [
                    r for r in rows
                    if r["model"] == key
                    and r["steering_mode"] == "prefill"
                    and r["method"] == method
                    and int(r["layer"]) == layer
                ],
                key=lambda r: float(r["beta"]),
            )
            betas = np.array([float(r["beta"]) for r in sub])
            tgt = np.array([float(r["target"]) for r in sub])
            t_lo = np.array([float(r["target_lo"]) for r in sub])
            t_hi = np.array([float(r["target_hi"]) for r in sub])

            if method == "orepe":
                oth = np.array([float(r["untouched"]) for r in sub])
                o_lo = np.array([float(r["untouched_lo"]) for r in sub])
                o_hi = np.array([float(r["untouched_hi"]) for r in sub])
                ax.fill_between(betas, t_lo, t_hi, color=hue, alpha=0.15, lw=0, zorder=2.6)
                ax.fill_between(betas, o_lo, o_hi, color=hue, alpha=0.08, lw=0, zorder=2.4)
                ax.plot(betas, tgt, color=hue, lw=lw, ls=ls, zorder=z)
                # Mark high-attrition points (paired coverage < 75%) with open circles
                for r, bv, tv in zip(sub, betas, tgt):
                    n_tot = int(r.get("n_total", 640))
                    cov = int(r["n_paired"]) / max(1, n_tot)
                    if cov < 0.75:
                        ax.scatter(
                            [bv], [tv], s=14, facecolor="white", edgecolor=hue, lw=0.9, zorder=z + 0.4
                        )
                    else:
                        ax.scatter([bv], [tv], s=10, color=hue, lw=0, zorder=z + 0.4)
                ax.plot(betas, oth, color=hue, lw=LW_DOT, ls=(0, (1.1, 1.5)), zorder=z - 0.2)
            else:
                ax.plot(betas, tgt, color=color, lw=lw, ls=ls, zorder=z)

        ax.set_title(short, color=hue, pad=5)
        ax.set_xlim(-0.05, 1.75)
        ax.set_ylim(-0.02, 0.80)
        ax.set_xticks([0, 0.5, 0.9, 1.3, 1.7])
        ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8])
        if i > 0:
            ax.tick_params(labelleft=False)

    axs[0].set_ylabel("Trait expression")
    axs[1].set_xlabel("Clamp strength β (open circle: <75% paired format coverage)")

    hues = tuple(MODEL_META[k][1] for k in MODEL_ORDER)
    tgt_h = ("solid",) + hues
    oth_h = ("dotted",) + hues
    ev_h = Line2D([], [], color=EVID_COLOR, lw=LW_SEC, ls="-")
    mo_h = Line2D([], [], color=MOTOR_COLOR, lw=LW_SEC, ls=DASH)
    fig.legend(
        handles=[tgt_h, oth_h, ev_h, mo_h],
        labels=["ORepE (target peer)", "ORepE (untouched peer)", "Evidence activation", "Motor activation"],
        handler_map={
            tgt_h: _TriLineHandler(dotted=False, lw=LW_MAIN),
            oth_h: _TriLineHandler(dotted=True, lw=LW_DOT),
        },
        loc="upper center",
        bbox_to_anchor=(0.53, 0.99),
        ncol=4,
        handlelength=1.7,
        columnspacing=1.0,
        fontsize=6.2,
    )
    if output_dir is not None:
        save_figure(fig, output_dir, "fig4_binding_curves")
    return fig


def plot_figA_steering_layers(
    output_dir: Path | None = None,
    results_dir: Path | None = None,
) -> plt.Figure:
    """Generate Figure 11 / Appendix F 8-layer prefill entity-binding sweep across depth."""
    setup_style()
    root = results_dir or (RESULTS_DIR / "entity_binding")
    rows = _filter_mode(_load_csv(root / "depth_sweep.csv"), "paired")

    fig, axs = plt.subplots(1, 3, figsize=(TEXT_WIDTH, 2.05), sharey=True)
    fig.subplots_adjust(left=0.08, right=0.99, top=0.73, bottom=0.22, wspace=0.10)

    for i, (ax, key) in enumerate(zip(axs, MODEL_ORDER)):
        short, hue, n_layers = MODEL_META[key]
        read_d = float(relative_depth(READ_PEAK_LAYER[key], n_layers))
        ax.axvline(read_d, color="#AEB3BA", lw=LW_REF, ls=DASH, zorder=1)
        ax.text(read_d - 0.025, 0.72, "reading\npeak", fontsize=5.4, color=TEXT, ha="right", va="top")

        for method, color, ls, lw, z in (
            ("motor_activation", MOTOR_COLOR, DASH, LW_SEC, 2.0),
            ("evidence_activation", EVID_COLOR, "-", LW_SEC, 2.5),
            ("orepe", hue, "-", LW_MAIN, 3.5),
        ):
            sub = sorted(
                [
                    r for r in rows
                    if r["model"] == key
                    and r["steering_mode"] == "prefill"
                    and r["method"] == method
                ],
                key=lambda r: int(r["layer"]),
            )
            x = relative_depth([int(r["layer"]) for r in sub], n_layers)
            tgt = np.array([float(r["target"]) for r in sub])
            t_lo = np.array([float(r["target_lo"]) for r in sub])
            t_hi = np.array([float(r["target_hi"]) for r in sub])

            if method == "orepe":
                oth = np.array([float(r["untouched"]) for r in sub])
                ax.fill_between(x, t_lo, t_hi, color=hue, alpha=0.15, lw=0, zorder=2.6)
                ax.plot(x, tgt, color=hue, lw=lw, ls=ls, marker="o", ms=2.3, zorder=z)
                ax.plot(x, oth, color=hue, lw=LW_DOT, ls=(0, (1.1, 1.5)), zorder=z - 0.2)
            else:
                ax.plot(x, tgt, color=color, lw=lw, ls=ls, marker="o", ms=1.6, zorder=z)

        ax.set_title(short, color=hue, pad=5)
        ax.set_xlim(0.05, 1.0)
        ax.set_ylim(-0.02, 0.76)
        ax.set_xticks([0.2, 0.5, 0.8])
        ax.set_yticks([0, 0.2, 0.4, 0.6])
        if i > 0:
            ax.tick_params(labelleft=False)

    axs[0].set_ylabel("Trait expression")
    axs[1].set_xlabel("Relative depth")

    hues = tuple(MODEL_META[k][1] for k in MODEL_ORDER)
    tgt_h = ("solid",) + hues
    oth_h = ("dotted",) + hues
    ev_h = Line2D([], [], color=EVID_COLOR, lw=LW_SEC, ls="-")
    mo_h = Line2D([], [], color=MOTOR_COLOR, lw=LW_SEC, ls=DASH)
    fig.legend(
        handles=[tgt_h, oth_h, ev_h, mo_h],
        labels=["ORepE (target peer)", "ORepE (untouched peer)", "Evidence activation", "Motor activation"],
        handler_map={
            tgt_h: _TriLineHandler(dotted=False, lw=LW_MAIN),
            oth_h: _TriLineHandler(dotted=True, lw=LW_DOT),
        },
        loc="upper center",
        bbox_to_anchor=(0.53, 0.99),
        ncol=4,
        handlelength=1.7,
        columnspacing=1.0,
        fontsize=6.2,
    )
    if output_dir is not None:
        save_figure(fig, output_dir, "figA_steering_layers")
    return fig


def plot_figA_subject_steering(
    output_dir: Path | None = None,
    results_dir: Path | None = None,
) -> plt.Figure:
    """Generate Figure 12 / Appendix H (subject-side decode Motor steering lacks entity binding).

    Displays separate 95% confidence bands for Peer 1 and Peer 2, uses directly measured
    prefill coordinates (without interpolating missing endpoints), and explicitly labels
    both decode β and prefill β in Panel b.
    """
    setup_style()
    root = results_dir or (RESULTS_DIR / "entity_binding")
    dose_rows = _filter_mode(_load_csv(root / "dose_curves.csv"), "paired")
    depth_rows = _filter_mode(_load_csv(root / "depth_sweep.csv"), "paired")

    fw, fh = TEXT_WIDTH, 3.05
    fig = plt.figure(figsize=(fw, fh))
    x0_left, gap_x = 0.082, 0.034
    panel_w = (0.992 - x0_left - 2 * gap_x) / 3.0
    row_h = 0.88 / fh
    b_y0 = 0.34 / fh
    a_y0 = (0.34 + 0.88 + 0.60) / fh

    axs_a = [fig.add_axes([x0_left + i * (panel_w + gap_x), a_y0, panel_w, row_h]) for i in range(3)]
    axs_b = [fig.add_axes([x0_left + i * (panel_w + gap_x), b_y0, panel_w, row_h]) for i in range(3)]

    for i, (ax, key) in enumerate(zip(axs_a, MODEL_ORDER)):
        short, hue, _ = MODEL_META[key]
        layer = DECODE_PEAK_LAYER[key]
        bmax = DECODE_MAX_BETA[key]

        g_dec = sorted(
            [
                r for r in dose_rows
                if r["model"] == key
                and r["steering_mode"] == "decode"
                and r["method"] == "motor_activation"
                and int(r["layer"]) == layer
            ],
            key=lambda r: float(r["beta"]),
        )
        g_pre = sorted(
            [
                r for r in dose_rows
                if r["model"] == key
                and r["steering_mode"] == "prefill"
                and r["method"] == "motor_activation"
                and int(r["layer"]) == layer
            ],
            key=lambda r: float(r["beta"]),
        )
        x = np.array([float(r["beta"]) for r in g_dec])
        p1 = np.array([float(r["target"]) for r in g_dec])
        p1_lo = np.array([float(r["target_lo"]) for r in g_dec])
        p1_hi = np.array([float(r["target_hi"]) for r in g_dec])
        p2 = np.array([float(r["untouched"]) for r in g_dec])
        p2_lo = np.array([float(r["untouched_lo"]) for r in g_dec])
        p2_hi = np.array([float(r["untouched_hi"]) for r in g_dec])

        # Plot directly measured prefill coordinates only (clipped by x-axis limits)
        xp = np.array([float(r["beta"]) for r in g_pre])
        yp = np.array([float(r["target"]) for r in g_pre])
        ax.plot(xp, yp, color=MOTOR_COLOR, ls=DASH, lw=LW_SEC, marker="s", ms=2.0, zorder=2)

        # Separate 95% bootstrap confidence bands for Peer 1 and Peer 2
        ax.fill_between(x, p1_lo, p1_hi, color=hue, alpha=0.14, lw=0, zorder=2.2)
        ax.fill_between(x, p2_lo, p2_hi, color=PEER2_COLOR, alpha=0.08, lw=0, zorder=2.1)
        ax.plot(x, p1, color=hue, ls="-", lw=LW_MAIN, marker="o", ms=2.6, zorder=3.5)
        ax.plot(
            x, p2, color=PEER2_COLOR, ls=(0, (1.1, 1.6)), lw=LW_DOT,
            marker="o", ms=2.3, mfc="white", mec=PEER2_COLOR, mew=0.65, zorder=4.2,
        )
        ax.set_title(f"{short} (layer {layer})", color=hue, pad=5)
        ax.set_xlim(-0.03 * (bmax / 0.6), bmax * 1.055)
        ax.set_ylim(-0.02, 0.84)
        ax.set_xticks([0, 0.2, 0.4, 0.6] if bmax <= 0.61 else [0, 0.2, 0.4, 0.6, 0.8])
        ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8])
        if i > 0:
            ax.tick_params(labelleft=False)
    axs_a[0].set_ylabel("Trait expression")
    axs_a[1].set_xlabel("Clamp strength β")

    for i, (ax, key) in enumerate(zip(axs_b, MODEL_ORDER)):
        short, hue, n_layers = MODEL_META[key]
        read_d = float(relative_depth(READ_PEAK_LAYER[key], n_layers))
        ax.axvline(read_d, color="#AEB3BA", lw=LW_REF, ls=DASH, zorder=1)
        ax.text(read_d - 0.025, 0.56, "reading\npeak", fontsize=5.4, color=TEXT, ha="right", va="top")

        g_dec = sorted(
            [r for r in depth_rows if r["model"] == key and r["steering_mode"] == "decode" and r["method"] == "motor_activation"],
            key=lambda r: int(r["layer"]),
        )
        g_pre = sorted(
            [r for r in depth_rows if r["model"] == key and r["steering_mode"] == "prefill" and r["method"] == "motor_activation"],
            key=lambda r: int(r["layer"]),
        )
        x = relative_depth([int(r["layer"]) for r in g_dec], n_layers)
        p1 = np.array([float(r["target"]) for r in g_dec])
        p1_lo = np.array([float(r["target_lo"]) for r in g_dec])
        p1_hi = np.array([float(r["target_hi"]) for r in g_dec])
        p2 = np.array([float(r["untouched"]) for r in g_dec])
        p2_lo = np.array([float(r["untouched_lo"]) for r in g_dec])
        p2_hi = np.array([float(r["untouched_hi"]) for r in g_dec])
        xp = relative_depth([int(r["layer"]) for r in g_pre], n_layers)
        yp = np.array([float(r["target"]) for r in g_pre])

        ax.plot(xp, yp, color=MOTOR_COLOR, ls=DASH, lw=LW_SEC, marker="s", ms=1.6, zorder=2)
        ax.fill_between(x, p1_lo, p1_hi, color=hue, alpha=0.14, lw=0, zorder=2.2)
        ax.fill_between(x, p2_lo, p2_hi, color=PEER2_COLOR, alpha=0.08, lw=0, zorder=2.1)
        ax.plot(x, p1, color=hue, ls="-", lw=LW_MAIN, marker="o", ms=2.4, zorder=3.5)
        ax.plot(
            x, p2, color=PEER2_COLOR, ls=(0, (1.1, 1.6)), lw=LW_DOT,
            marker="o", ms=2.1, mfc="white", mec=PEER2_COLOR, mew=0.65, zorder=4.2,
        )
        dec_beta = float(g_dec[0]["beta"])
        pre_beta = float(g_pre[0]["beta"])
        ax.set_title(
            f"{short} (dec. β={dec_beta:g}, pref. β={pre_beta:g})",
            color=hue,
            fontsize=6.5,
            pad=5,
        )
        ax.set_xlim(0.05, 1.0)
        ax.set_ylim(-0.02, 0.60)
        ax.set_xticks([0.2, 0.5, 0.8])
        ax.set_yticks([0, 0.2, 0.4, 0.6])
        if i > 0:
            ax.tick_params(labelleft=False)
    axs_b[0].set_ylabel("Trait expression")
    axs_b[1].set_xlabel("Relative depth")

    hues = tuple(MODEL_META[k][1] for k in MODEL_ORDER)
    p1_h = ("solid",) + hues
    p2_h = Line2D(
        [], [], color=PEER2_COLOR, ls=(0, (1.1, 1.6)), lw=LW_DOT,
        marker="o", ms=2.3, mfc="white", mec=PEER2_COLOR, mew=0.65,
    )
    obj_h = Line2D([], [], color=MOTOR_COLOR, lw=LW_SEC, ls=DASH, marker="s", ms=2.0)
    fig.legend(
        handles=[p1_h, p2_h, obj_h],
        labels=["Subject-side Motor (peer 1)", "Subject-side Motor (peer 2)", "Object-side Motor (target peer)"],
        handler_map={p1_h: _TriLineHandler(dotted=False, lw=LW_MAIN)},
        loc="lower center",
        bbox_to_anchor=(0.525, a_y0 + row_h + 0.20 / fh),
        ncol=3,
        handlelength=1.9,
        columnspacing=1.2,
        fontsize=6.3,
    )
    add_panel_labels(fig, [(axs_a[0], "a", 0.005)], y=a_y0 + row_h + 0.14 / fh)
    add_panel_labels(fig, [(axs_b[0], "b", 0.005)], y=b_y0 + row_h + 0.14 / fh)

    if output_dir is not None:
        save_figure(fig, output_dir, "figA_subject_steering")
    return fig


def format_binding_summary_table(results_dir: Path | None = None) -> str:
    """Format Table 5 across ORepE, Evidence, and Motor with trait/completion attrition sensitivity."""
    root = results_dir or (RESULTS_DIR / "entity_binding")
    raw_dose = _load_csv(root / "dose_curves.csv")
    paired_rows = _filter_mode(raw_dose, "paired")
    itt_rows = _filter_mode(raw_dose, "all_attempts")

    lines = [
        "Table 5: Two-Peer Prefill Steering Across Methods (20 target traits, 640 completions/condition)",
        "  Primary estimand: equally weighted surviving-trait mean over scorable traits (see per_trait_summary.csv).",
        "  Sensitivity reported: traits=k/20, paired/total completions, parse_fail%, pooled-valid target, all-attempts target.",
    ]
    method_labels = (
        ("orepe", "ORepE"),
        ("evidence_activation", "Evidence"),
        ("motor_activation", "Motor"),
    )
    for key in MODEL_ORDER:
        short = MODEL_META[key][0]
        lines.append(f"\n  [{short}]")
        for method_key, method_lbl in method_labels:
            layer = PREFILL_PEAK_LAYERS[key][method_key]
            p_map = {
                float(r["beta"]): r
                for r in paired_rows
                if r["model"] == key
                and r["steering_mode"] == "prefill"
                and r["method"] == method_key
                and int(r["layer"]) == layer
            }
            i_map = {
                float(r["beta"]): r
                for r in itt_rows
                if r["model"] == key
                and r["steering_mode"] == "prefill"
                and r["method"] == method_key
                and int(r["layer"]) == layer
            }
            lines.append(f"    {method_lbl:8s} (layer {layer}):")
            for b in sorted(p_map.keys()):
                rp = p_map[b]
                n_tot = int(rp.get("n_total", 640))
                n_pair = int(rp["n_paired"])
                n_tr = int(rp["n_traits_scorable"]) if "n_traits_scorable" in rp and rp["n_traits_scorable"] != "" else 20
                pfail = float(rp.get("parse_fail_rate", 0.0)) * 100.0
                pooled_str = (
                    f", pooled={float(rp['target_pooled_valid']):.3f}"
                    if "target_pooled_valid" in rp and rp["target_pooled_valid"] != ""
                    else ""
                )
                itt_str = (
                    f", all-attempts={float(i_map[b]['target']):.3f}" if b in i_map else ""
                )
                lines.append(
                    f"      beta={b:3.1f}: target={float(rp['target']):.3f} "
                    f"(untouched={float(rp['untouched']):.3f}) "
                    f"[traits={n_tr:2d}/20, paired={n_pair:3d}/{n_tot}, fail={pfail:4.1f}%{pooled_str}{itt_str}]"
                )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Analyze two-peer entity binding and render Figures 4b, 11, 12."
    )
    parser.add_argument("--results-dir", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=REPO_ROOT / "assets/figures")
    args = parser.parse_args()

    print(format_binding_summary_table(args.results_dir))
    plot_fig4_dose_curves(output_dir=args.output_dir, results_dir=args.results_dir)
    plot_figA_steering_layers(output_dir=args.output_dir, results_dir=args.results_dir)
    plot_figA_subject_steering(output_dir=args.output_dir, results_dir=args.results_dir)
    print(f"Saved fig4_binding_curves, figA_steering_layers, figA_subject_steering to {args.output_dir}")


if __name__ == "__main__":
    main()
