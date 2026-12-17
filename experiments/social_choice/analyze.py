"""Reproduce Section 3.2.2 social-choice specificity, Figure 5b-e, and Table 7."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from matplotlib.colors import TwoSlopeNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
import matplotlib.pyplot as plt
import numpy as np

from .tasks import SOCIAL_CHOICE_TASKS, SOCIAL_CHOICE_TRAITS
from orepe import REPO_ROOT, RESULTS_DIR, load_models
from orepe.plotting import (
    BASE_COLOR,
    DIVERGING_CMAP,
    INK,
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
from orepe.stats import (
    bootstrap_ci,
    diagonal_gap,
    matrix_diagonal_permutation_test,
    one_sample_t_test_pvalue,
)

TASK_LABELS = [t.short_label for t in SOCIAL_CHOICE_TASKS]
CANONICAL_DOSE_BETAS = (-0.9, -0.6, -0.3, -0.15, 0.0, 0.15, 0.3, 0.6, 0.9)


def aggregate_choice_runs(
    dose_npz: Path,
    sweep_npz: Path,
    *,
    selected_layer: int,
    expected_model_key: str | None = None,
    expected_method: str | None = None,
    require_metadata: bool = True,
    require_complete_layers: bool = True,
    output_path: Path | None = None,
) -> dict[str, np.ndarray]:
    """Assemble ``run_choice.py`` dose + layer-sweep outputs into ``<model>.npz`` analysis format."""
    with np.load(dose_npz, allow_pickle=False) as zd:
        d_model = str(zd["model_key"].item()) if "model_key" in zd.files else None
        d_method = str(zd["method"].item()) if "method" in zd.files else None
        traits = zd["traits"]
        d_traits = [str(t) for t in traits.tolist()]
        d_tasks = [str(t) for t in zd["tasks"].tolist()] if "tasks" in zd.files else None
        betas = zd["betas"].astype(np.float32)
        dose_layers = zd["layers"].astype(np.int32)
        li_matches = np.flatnonzero(dose_layers == selected_layer)
        if len(li_matches) != 1:
            raise ValueError(f"selected_layer={selected_layer} not found in {dose_npz}.")
        li = int(li_matches[0])
        d_prob_full = zd["prob"]
        d_delta_full = zd["delta_logit"]
        d_rand_full = zd["random_prob"]
        exp_dose_shape = (len(dose_layers), len(betas), len(SOCIAL_CHOICE_TRAITS), len(TASK_LABELS))
        if d_prob_full.shape != exp_dose_shape or d_delta_full.shape != exp_dose_shape:
            raise ValueError(
                f"Dose tensor shape mismatch in {dose_npz}: prob={d_prob_full.shape}, "
                f"delta_logit={d_delta_full.shape}, expected {exp_dose_shape}."
            )
        if (
            d_rand_full.ndim != 4
            or d_rand_full.shape[:2] != (len(dose_layers), len(betas))
            or d_rand_full.shape[2] < 1
            or d_rand_full.shape[3] != len(TASK_LABELS)
        ):
            raise ValueError(f"Dose random_prob shape {d_rand_full.shape} is invalid in {dose_npz}.")
        if not (
            np.isfinite(d_prob_full).all()
            and np.isfinite(d_delta_full).all()
            and np.isfinite(d_rand_full).all()
        ):
            raise ValueError(f"Non-finite values encountered in {dose_npz}.")
        prob = d_prob_full[li]  # (n_betas, 12, 13)
        dose_diag_prob = np.stack([np.diag(prob[bi, :, :12]) for bi in range(len(betas))], axis=1)
        dose_random_prob = d_rand_full[li, :, :, :12].mean(axis=(1, 2))
        text_delta = zd["text_delta_logit"] if "text_delta_logit" in zd.files else None

    with np.load(sweep_npz, allow_pickle=False) as zs:
        s_model = str(zs["model_key"].item()) if "model_key" in zs.files else None
        s_method = str(zs["method"].item()) if "method" in zs.files else None
        s_traits = [str(t) for t in zs["traits"].tolist()]
        s_tasks = [str(t) for t in zs["tasks"].tolist()] if "tasks" in zs.files else None
        layers = zs["layers"].astype(np.int32)
        if len(layers) == 0 or len(set(layers.tolist())) != len(layers) or not np.all(np.diff(layers) > 0):
            raise ValueError(f"Layer sweep grid in {sweep_npz} must be strictly increasing and unique.")
        if selected_layer not in set(layers.tolist()):
            raise ValueError(f"selected_layer={selected_layer} not present in layer sweep {sweep_npz}.")
        s_betas = zs["betas"].astype(np.float64)
        b_matches = np.flatnonzero(np.isclose(s_betas, 0.3))
        if len(b_matches) != 1:
            raise ValueError(f"beta=0.3 not found in layer sweep {sweep_npz}.")
        bi = int(b_matches[0])
        s_delta_full = zs["delta_logit"]
        s_prob_full = zs["prob"]
        s_rand_full = zs["random_prob"]
        exp_sweep_shape = (len(layers), len(s_betas), len(SOCIAL_CHOICE_TRAITS), len(TASK_LABELS))
        if s_delta_full.shape != exp_sweep_shape or s_prob_full.shape != exp_sweep_shape:
            raise ValueError(
                f"Layer-sweep tensor shape mismatch in {sweep_npz}: delta_logit={s_delta_full.shape}, "
                f"prob={s_prob_full.shape}, expected {exp_sweep_shape}."
            )
        if (
            s_rand_full.ndim != 4
            or s_rand_full.shape[:2] != (len(layers), len(s_betas))
            or s_rand_full.shape[2] < 1
            or s_rand_full.shape[3] != len(TASK_LABELS)
        ):
            raise ValueError(f"Layer-sweep random_prob shape {s_rand_full.shape} is invalid in {sweep_npz}.")
        if not (
            np.isfinite(s_delta_full).all()
            and np.isfinite(s_prob_full).all()
            and np.isfinite(s_rand_full).all()
        ):
            raise ValueError(f"Non-finite values encountered in {sweep_npz}.")
        layer_delta_logit = s_delta_full[:, bi, :, :].astype(np.float32)
        if text_delta is None:
            if "text_delta_logit" not in zs.files:
                raise ValueError("text_delta_logit missing from both dose and sweep archives.")
            text_delta = zs["text_delta_logit"]

    if text_delta.shape != (len(SOCIAL_CHOICE_TRAITS), len(TASK_LABELS)) or not np.isfinite(text_delta).all():
        raise ValueError(
            f"text_delta_logit must be finite with shape {(len(SOCIAL_CHOICE_TRAITS), len(TASK_LABELS))}, "
            f"got {text_delta.shape}."
        )
    if require_metadata:
        for lbl, mval, methval, tval in (
            ("dose", d_model, d_method, d_tasks),
            ("sweep", s_model, s_method, s_tasks),
        ):
            if mval is None or methval is None or tval is None:
                raise ValueError(
                    f"{lbl} archive is missing required metadata ('model_key', 'method', or 'tasks')."
                )
    if d_model is not None and s_model is not None and d_model != s_model:
        raise ValueError(f"Model mismatch between dose ({d_model!r}) and sweep ({s_model!r}).")
    if expected_model_key is not None:
        for lbl, val in (("dose", d_model), ("sweep", s_model)):
            if val is None or val != expected_model_key:
                raise ValueError(f"{lbl} model_key={val!r} != expected {expected_model_key!r}.")
    if d_method is not None and s_method is not None and d_method != s_method:
        raise ValueError(f"Method mismatch between dose ({d_method!r}) and sweep ({s_method!r}).")
    if expected_method is not None:
        for lbl, val in (("dose", d_method), ("sweep", s_method)):
            if val is None or val != expected_method:
                raise ValueError(f"{lbl} method={val!r} != expected {expected_method!r}.")
    if d_traits != s_traits:
        raise ValueError("Trait ordering mismatch between dose and layer-sweep archives.")
    if d_traits != list(SOCIAL_CHOICE_TRAITS):
        raise ValueError(
            f"Trait ordering {d_traits} does not match canonical SOCIAL_CHOICE_TRAITS {list(SOCIAL_CHOICE_TRAITS)}."
        )
    if d_tasks is not None and s_tasks is not None and d_tasks != s_tasks:
        raise ValueError("Task ordering mismatch between dose and layer-sweep archives.")
    if d_tasks is not None and d_tasks != TASK_LABELS:
        raise ValueError(f"Task labels {d_tasks} do not match canonical TASK_LABELS {TASK_LABELS}.")

    resolved_model = expected_model_key or d_model or s_model
    models = load_models()
    if require_complete_layers:
        if resolved_model not in models:
            raise ValueError(
                f"Cannot verify complete paper layer/dose grid for unknown model_key={resolved_model!r}. "
                "Pass require_complete_layers=False for custom models."
            )
        expected_layers = list(range(models[resolved_model].num_layers - 1))
        if layers.tolist() != expected_layers:
            raise ValueError(
                f"Layer sweep for {resolved_model!r} has {len(layers)} layers; expected complete "
                f"nonterminal grid 0..{expected_layers[-1]}."
            )
        if len(betas) != len(CANONICAL_DOSE_BETAS) or not np.allclose(
            betas, CANONICAL_DOSE_BETAS, atol=1e-6
        ):
            raise ValueError(
                f"Dose grid {betas.tolist()} does not match canonical 9-point paper dose grid "
                f"{list(CANONICAL_DOSE_BETAS)}."
            )
        if d_rand_full.shape[2] != 4 or s_rand_full.shape[2] != 4:
            raise ValueError(
                f"Complete paper social-choice aggregation requires 4 random control directions "
                f"(got dose={d_rand_full.shape[2]}, sweep={s_rand_full.shape[2]}). "
                "Pass require_complete_layers=False for exploratory control counts."
            )

    payload = {
        "traits": traits,
        "selected_layer": np.asarray(selected_layer, dtype=np.int32),
        "layers": layers,
        "dose_betas": betas,
        "dose_diag_prob": dose_diag_prob.astype(np.float32),
        "dose_random_prob": dose_random_prob.astype(np.float32),
        "layer_delta_logit": layer_delta_logit,
        "text_delta_logit": text_delta.astype(np.float32),
    }
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(output_path, **payload)
    return payload


def load_social_choice_results(results_dir: Path | None = None) -> dict:
    """Load curated social-choice results for all three models."""
    root = results_dir or (RESULTS_DIR / "social_choice")
    out = {}
    for key in MODEL_ORDER:
        with np.load(root / f"{key}.npz", allow_pickle=False) as z:
            out[key] = {k: z[k] for k in z.files}
            out[key]["traits"] = [str(t) for t in z["traits"].tolist()]
            out[key]["selected_layer"] = int(z["selected_layer"].item())
    motor_path = root / "motor_baseline_table.json"
    if motor_path.exists():
        out["motor_baseline"] = json.loads(motor_path.read_text(encoding="utf-8"))
    return out


def compute_motor_comparison_table(data: dict) -> list[dict]:
    """Compute Table 7 means and two-sided one-sample t-test p-values against 0.50."""
    motor_raw = data.get("motor_baseline")
    if not motor_raw or "per_trait_probs" not in motor_raw:
        raise ValueError(
            "motor_baseline_table.json must contain raw 'per_trait_probs' for statistical testing."
        )
    specs = (
        ("motor_decode_layers", "Motor activation (Figure 12a layers: L52/35/38)"),
        ("motor_choice_layers", "Motor activation (Section 3.2.2 layers: L25/11/26)"),
        ("orepe_choice_layers", "ORepE (Section 3.2.2 layers: L25/11/26)"),
    )
    rows = []
    for row_key, label in specs:
        entry: dict = {"key": row_key, "method": label, "models": {}}
        for mkey in MODEL_ORDER:
            probs = np.asarray(motor_raw["per_trait_probs"][row_key][mkey], dtype=np.float64)
            if probs.shape != (12,):
                raise ValueError(f"Expected 12 per-trait probabilities for {row_key}/{mkey}.")
            t_stat, p_val = one_sample_t_test_pvalue(probs, popmean=0.5)
            entry["models"][mkey] = {
                "mean_pct": float(probs.mean() * 100.0),
                "t_stat": float(t_stat),
                "p_value": float(p_val),
                "n": int(len(probs)),
            }
        rows.append(entry)
    return rows


def format_motor_comparison_table(results_dir: Path | None = None) -> str:
    """Format Table 7 (Object-side Motor activation vs. ORepE on social choice)."""
    data = load_social_choice_results(results_dir)
    rows = compute_motor_comparison_table(data)
    lines = ["Table 7: Object-Side Motor Activation vs. ORepE on Social Choice (beta = 0.3, n = 12 traits)"]
    for row in rows:
        cells = []
        for mkey in MODEL_ORDER:
            m = row["models"][mkey]
            p_str = f"{m['p_value']:.1e}" if m["p_value"] < 0.001 else f"{m['p_value']:.4f}"
            cells.append(f"{MODEL_META[mkey][0]} {m['mean_pct']:5.1f}% (p={p_str})")
        lines.append(f"  {row['method']:50s} | " + " | ".join(cells))
    return "\n".join(lines)


def compute_layer_sweep_stats(entry: dict, n_perm: int = 2000) -> dict[str, np.ndarray]:
    """Compute diagonal gap, text correlation, and 97.5th-percentile random-pairing nulls per layer."""
    layers = entry["layers"].astype(int)
    delta_by_layer = entry["layer_delta_logit"].astype(np.float64)  # (L, 12, 13)
    text_mat = entry["text_delta_logit"].astype(np.float64)          # (12, 13)
    tc = text_mat - text_mat.mean(axis=1, keepdims=True)

    rng = np.random.default_rng(0)
    boot_idx = rng.integers(0, 12, size=(2000, 12))
    perms = np.array([rng.permutation(12) for _ in range(n_perm)])

    gap_mean, gap_lo, gap_hi, gap_null_hi = [], [], [], []
    r_val, r_lo, r_hi, r_null_hi = [], [], [], []

    for li in range(len(layers)):
        s = delta_by_layer[li]  # (12, 13)
        sc = s - s.mean(axis=1, keepdims=True)
        M = s[:, :12]
        _, per_task = diagonal_gap(M)
        gm, glo, ghi = bootstrap_ci(per_task, n_boot=2000, seed=0)
        colsum = M.sum(axis=0)
        g_null = [
            float(np.mean([M[pi[j], j] - (colsum[j] - M[pi[j], j]) / 11.0 for j in range(12)]))
            for pi in perms
        ]
        r = float(np.corrcoef(sc.ravel(), tc.ravel())[0, 1])
        rb = [float(np.corrcoef(sc[b].ravel(), tc[b].ravel())[0, 1]) for b in boot_idx]
        r_null = [float(np.corrcoef(sc[pi].ravel(), tc.ravel())[0, 1]) for pi in perms]

        gap_mean.append(float(gm))
        gap_lo.append(float(glo))
        gap_hi.append(float(ghi))
        gap_null_hi.append(float(np.percentile(g_null, 97.5)))

        r_val.append(r)
        r_lo.append(float(np.percentile(rb, 2.5)))
        r_hi.append(float(np.percentile(rb, 97.5)))
        r_null_hi.append(float(np.percentile(r_null, 97.5)))

    return {
        "layers": layers,
        "gap_mean": np.array(gap_mean),
        "gap_lo": np.array(gap_lo),
        "gap_hi": np.array(gap_hi),
        "gap_null_hi": np.array(gap_null_hi),
        "r_val": np.array(r_val),
        "r_lo": np.array(r_lo),
        "r_hi": np.array(r_hi),
        "r_null_hi": np.array(r_null_hi),
    }


def plot_fig5_preference(
    output_dir: Path | None = None,
    results_dir: Path | None = None,
    n_perm: int = 2000,
) -> plt.Figure:
    """Generate Figure 5b-e (dose curve, per-model labeled 12x13 heatmaps, layer sweeps).

    Each model's heatmap displays its own sorted task labels on the y-axis so row-task
    associations are unambiguous across all three models.
    """
    setup_style()
    data = load_social_choice_results(results_dir)

    fig = plt.figure(figsize=(TEXT_WIDTH + 1.5, 6.55))
    gs = fig.add_gridspec(3, 1, height_ratios=[1.10, 2.40, 1.32], hspace=0.46)

    # Row 1: Dose-response curve (Figure 5b)
    ax_dose = fig.add_subplot(gs[0])
    rand_curves = []
    for key in MODEL_ORDER:
        short, hue, _ = MODEL_META[key]
        entry = data[key]
        betas = entry["dose_betas"]
        diag = entry["dose_diag_prob"]  # (12, n_betas)
        mean, lo, hi = bootstrap_ci(diag, axis=0)
        ax_dose.fill_between(betas, lo, hi, color=hue, alpha=0.14, lw=0)
        ax_dose.plot(betas, mean, color=hue, lw=LW_MAIN, marker="o", ms=2.4, label=short, zorder=3)
        rand_curves.append(entry["dose_random_prob"])
    ax_dose.plot(betas, np.mean(rand_curves, axis=0), color=BASE_COLOR, lw=LW_SEC, label="Random", zorder=2)
    ax_dose.axhline(0.5, color="#C9CDD1", lw=LW_REF, zorder=1)
    ax_dose.axvline(0.0, color="#C9CDD1", lw=LW_REF, zorder=1)
    ax_dose.set_xlim(-0.95, 0.95)
    ax_dose.set_ylim(0, 1)
    ax_dose.set_xticks([-0.9, -0.3, 0, 0.3, 0.9])
    ax_dose.set_yticks([0, 0.5, 1])
    ax_dose.set_xlabel("Clamp strength β")
    ax_dose.set_ylabel("P(choose clamped peer)")
    ax_dose.set_title("Matched task choice probability vs. clamp strength")
    ax_dose.legend(loc="upper left", ncol=4, handlelength=1.4, fontsize=6.4)

    # Row 2: Three 12x13 trait-by-task specificity heatmaps at beta=0.3 (Figure 5c)
    # Give every heatmap its own y-axis task labels with generous spacer gutters so
    # colorbar tick labels never collide with the neighboring heatmap's row labels.
    gs_heat = gs[1].subgridspec(
        1, 8, width_ratios=[1.0, 0.04, 0.78, 1.0, 0.04, 0.78, 1.0, 0.04], wspace=0.10
    )
    heat_axes = []
    for idx, key in enumerate(MODEL_ORDER):
        short, hue, _ = MODEL_META[key]
        entry = data[key]
        ax_h = fig.add_subplot(gs_heat[3 * idx])
        cax = fig.add_subplot(gs_heat[3 * idx + 1])
        heat_axes.append(ax_h)

        li = int(np.where(entry["layers"] == entry["selected_layer"])[0][0])
        steer = entry["layer_delta_logit"][li]  # (12, 13)
        order = np.argsort(-steer[:, 12])       # sort traits/tasks by general-valence row
        M = np.vstack([steer[order][:, order].T, np.full((1, 12), np.nan), steer[order, 12][None]])
        vmax = float(np.nanpercentile(np.abs(M), 98))
        im = ax_h.imshow(M, cmap=DIVERGING_CMAP, norm=TwoSlopeNorm(vcenter=0, vmin=-vmax, vmax=vmax), aspect="auto")
        for j in range(12):
            ax_h.add_patch(Rectangle((j - 0.5, j - 0.5), 1, 1, fill=False, ec=INK, lw=0.7))
        ax_h.set_xticks(range(12))
        ax_h.set_xticklabels(
            [entry["traits"][k] for k in order],
            rotation=50,
            ha="right",
            rotation_mode="anchor",
            fontsize=5.2,
        )
        ax_h.set_yticks(list(range(12)) + [13])
        ax_h.set_yticklabels([TASK_LABELS[k] for k in order] + [TASK_LABELS[12]], fontsize=5.1)
        ax_h.tick_params(length=0)
        ax_h.grid(False)
        for sp in ax_h.spines.values():
            sp.set_visible(False)
        ax_h.set_title(f"{short} (L{entry['selected_layer']})", color=hue, fontsize=7.2)
        cb = plt.colorbar(im, cax=cax)
        cb.outline.set_visible(False)
        cb.ax.tick_params(labelsize=5.2, length=0)
        if idx == 2:
            cb.set_label("Δ logit", fontsize=6.0)

    # Row 3: Layer-wise diagonal gap (Figure 5d) and plaintext correlation (Figure 5e)
    gs_bot = gs[2].subgridspec(1, 2, wspace=0.38)
    ax_d, ax_e = fig.add_subplot(gs_bot[0]), fig.add_subplot(gs_bot[1])
    ax_d.axhline(0, color="#C9CDD1", lw=LW_REF, zorder=1)
    ax_e.axhline(0, color="#C9CDD1", lw=LW_REF, zorder=1)

    for key in MODEL_ORDER:
        short, hue, n_layers = MODEL_META[key]
        entry = data[key]
        sw = compute_layer_sweep_stats(entry, n_perm=n_perm)
        x = relative_depth(sw["layers"], n_layers)
        sel_i = int(np.where(sw["layers"] == entry["selected_layer"])[0][0])

        ax_d.fill_between(x, sw["gap_lo"], sw["gap_hi"], color=hue, alpha=0.13, lw=0)
        ax_d.plot(x, sw["gap_mean"], color=hue, lw=LW_MAIN, label=short, zorder=3)
        ax_d.plot(x, sw["gap_null_hi"], color=hue, lw=0.8, ls=":", alpha=0.7, zorder=2)
        ax_d.scatter([x[sel_i]], [sw["gap_mean"][sel_i]], s=22, color=hue, edgecolor="white", lw=LW_RIM, zorder=4)

        ax_e.fill_between(x, sw["r_lo"], sw["r_hi"], color=hue, alpha=0.13, lw=0)
        ax_e.plot(x, sw["r_val"], color=hue, lw=LW_MAIN, label=short, zorder=3)
        ax_e.plot(x, sw["r_null_hi"], color=hue, lw=0.8, ls=":", alpha=0.7, zorder=2)
        ax_e.scatter([x[sel_i]], [sw["r_val"][sel_i]], s=22, color=hue, edgecolor="white", lw=LW_RIM, zorder=4)

    ax_d.set_yscale("symlog", linthresh=1.0)
    ax_d.set_xlim(0, 1)
    ax_d.set_xlabel("Relative depth")
    ax_d.set_ylabel("Diagonal gap (logits)")
    ax_d.set_title("Task specificity across layers")

    ax_e.set_xlim(0, 1)
    ax_e.set_ylim(-0.2, 1.0)
    ax_e.set_xlabel("Relative depth")
    ax_e.set_ylabel("Pearson r with plaintext")
    ax_e.set_title("Semantic correspondence across layers")

    handles = [Line2D([], [], color=MODEL_META[k][1], lw=LW_MAIN, label=MODEL_META[k][0]) for k in MODEL_ORDER]
    handles.append(Line2D([], [], color="#666666", lw=0.8, ls=":", label="97.5% null"))
    ax_e.legend(handles=handles, loc="upper right", fontsize=5.8, handlelength=1.4)

    left_x = ax_dose.get_position().x0 - 0.085
    right_x = ax_e.get_position().x0 - 0.095
    add_panel_labels(fig, [(ax_dose, "b", left_x)], dy=0.018)
    add_panel_labels(fig, [(heat_axes[0], "c", left_x)], dy=0.018)
    add_panel_labels(fig, [(ax_d, "d", left_x), (ax_e, "e", right_x)], dy=0.018)

    if output_dir is not None:
        save_figure(fig, output_dir, "fig5_preference")
    return fig


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze social choice and render Figure 5b-e.")
    parser.add_argument("--results-dir", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=REPO_ROOT / "assets/figures")
    parser.add_argument("--n-perm", type=int, default=100_000)
    args = parser.parse_args()

    data = load_social_choice_results(args.results_dir)
    print("Social Choice Summary (selected layers, beta = 0.3):")
    for key in MODEL_ORDER:
        short = MODEL_META[key][0]
        entry = data[key]
        layer = entry["selected_layer"]
        li = int(np.where(entry["layers"] == layer)[0][0])
        steer = entry["layer_delta_logit"][li]
        text = entry["text_delta_logit"]
        sc = steer - steer.mean(axis=1, keepdims=True)
        tc = text - text.mean(axis=1, keepdims=True)
        text_r = float(np.corrcoef(sc.ravel(), tc.ravel())[0, 1])

        gap, pval = matrix_diagonal_permutation_test(steer[:, :12], n_perm=args.n_perm)
        betas = entry["dose_betas"]
        b_pos = int(np.where(np.isclose(betas, 0.3))[0][0])
        b_neg = int(np.where(np.isclose(betas, -0.9))[0][0])
        p_pos = float(entry["dose_diag_prob"][:, b_pos].mean())
        p_neg = float(entry["dose_diag_prob"][:, b_neg].mean())
        print(
            f"  {short:8s} (L{layer:02d}) | P(b=+0.3)={p_pos:.3f} | P(b=-0.9)={p_neg:.3f} | "
            f"diagonal gap={gap:.2f} (p={pval:.2e}) | steer-text r={text_r:.2f}"
        )

    if "motor_baseline" in data:
        print("\n" + format_motor_comparison_table(args.results_dir))

    plot_fig5_preference(output_dir=args.output_dir, results_dir=args.results_dir)
    print(f"Saved fig5_preference.{{pdf,png}} to {args.output_dir}")


if __name__ == "__main__":
    main()
