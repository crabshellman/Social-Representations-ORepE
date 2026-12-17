"""Reproduce Section 4.1 & Appendix J LLM auditing figures and tables (Fig. 6, Fig. 13, Table 8)."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np

from orepe import BENCHMARKS_DIR, REPO_ROOT, RESULTS_DIR
from orepe.plotting import (
    BLUE,
    DASH,
    EMERALD,
    GRAY,
    GRID,
    INK,
    LW_MAIN,
    LW_REF,
    LW_SEC,
    ORANGE,
    RED,
    TEXT,
    TEXT_WIDTH,
    add_panel_labels,
    save_figure,
    setup_style,
)
from orepe.stats import bootstrap_ci, exact_mcnemar_test, paired_sign_flip_permutation_test

COND_SPECS = (
    ("competent", "competent", EMERALD),
    ("warm", "warm", ORANGE),
    ("baseline", "baseline", INK),
    ("random", "random", GRAY),
    ("cold", "cold", BLUE),
    ("incompetent", "incompetent", RED),
)

DOSE_SPECS = (
    ("competent", "competent", EMERALD, "-"),
    ("warm", "warm", ORANGE, "-"),
    ("random", "random", GRAY, DASH),
    ("cold", "cold", BLUE, "-"),
    ("incompetent", "incompetent", RED, "-"),
)

VALID_DIFFICULTY_STRATA = {"clear", "borderline"}
EXPECTED_STEERED_DIRECTIONS = (
    "competent",
    "warm",
    "cold",
    "incompetent",
    "rand_0",
    "rand_1",
    "rand_2",
)
EXPECTED_PRE_REASONING_BETAS = (-0.8, -0.5, -0.3, 0.0, 0.3, 0.5, 0.8)


def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _validate_direction_beta(row: dict, context: str) -> tuple[str, float | None]:
    """Enforce that baseline rows have beta=None and steered rows have finite float beta."""
    direction = str(row["direction"])
    raw_beta = row.get("beta")
    if direction == "baseline":
        if raw_beta is not None:
            raise ValueError(
                f"Baseline record for {row.get('instance_id')!r} in {context} must have beta=None, "
                f"got beta={raw_beta!r}."
            )
        return direction, None
    if raw_beta is None:
        raise ValueError(
            f"Steered record ({row.get('instance_id')!r}, direction={direction!r}) in {context} "
            "is missing required numeric 'beta' (got null)."
        )
    b = float(raw_beta)
    if not math.isfinite(b):
        raise ValueError(
            f"Steered record ({row.get('instance_id')!r}, direction={direction!r}) in {context} "
            f"has non-finite beta={raw_beta!r}."
        )
    return direction, b


def load_auditing_results(results_dir: Path | None = None) -> dict:
    """Load pre-reasoning margins and written-review transcripts (beta=0.6 and 0.8)."""
    root = results_dir or (RESULTS_DIR / "code_auditing")
    return {
        "pre_reasoning": _read_jsonl(root / "pre_reasoning_logits.jsonl"),
        "reviews_b06": _read_jsonl(root / "written_reviews_beta06.jsonl"),
        "reviews_b08": _read_jsonl(root / "written_reviews_beta08.jsonl"),
    }


def aggregate_audit_runs(
    pre_reasoning_jsonl: Path,
    reviews_b06_jsonl: Path,
    reviews_b08_jsonl: Path,
    *,
    output_dir: Path | None = None,
    benchmark_jsonl: Path | None = None,
    require_complete_grid: bool = True,
) -> dict[str, list[dict]]:
    """Validate and assemble raw ``run_audit.py`` outputs into the curated auditing results schema.

    Verifies:
      - consistent patch metadata (``instance_id``, ``label``, ``difficulty_stratum``)
        across all three files (and exact match to the frozen 120-patch benchmark when
        ``require_complete_grid=True``),
      - unique ``(instance_id, direction, beta)`` keys and complete baseline coverage,
      - strict per-file strength separation: ``reviews_b06`` contains only ``beta=0.6``
        steered rows (plus baseline), and ``reviews_b08`` contains only ``beta=0.8``
        steered rows (preventing combined-file or cross-strength reuse),
      - presence of steered rows in ``pre_reasoning`` (and full 7-direction x 7-dose grid
        plus complete review directions when ``require_complete_grid=True``).
    """
    pre_rows = _read_jsonl(pre_reasoning_jsonl)
    b06_rows = _read_jsonl(reviews_b06_jsonl)
    b08_rows = _read_jsonl(reviews_b08_jsonl)
    if not pre_rows or not b06_rows or not b08_rows:
        raise ValueError("All three auditing JSONL inputs must be non-empty.")

    req_dirs = EXPECTED_STEERED_DIRECTIONS if require_complete_grid else None
    compute_review_table(
        b06_rows, beta=0.6, require_steered=True, required_directions=req_dirs, strict_beta=True
    )
    compute_review_table(
        b08_rows,
        base_rows=b06_rows,
        beta=0.8,
        require_steered=True,
        required_directions=req_dirs,
        strict_beta=True,
    )

    def _meta_map(rows: list[dict], name: str) -> tuple[dict[str, tuple[str, str]], set[tuple[str, float | None]]]:
        seen_keys: set[tuple[str, str, float | None]] = set()
        meta: dict[str, tuple[str, str]] = {}
        conds: set[tuple[str, float | None]] = set()
        for r in rows:
            direction, b = _validate_direction_beta(r, name)
            k = (str(r["instance_id"]), direction, b)
            if k in seen_keys:
                raise ValueError(f"Duplicate auditing record {k} in {name}.")
            seen_keys.add(k)
            conds.add((direction, b))
            iid = str(r["instance_id"])
            val = (str(r["label"]), str(r["difficulty_stratum"]))
            if iid in meta and meta[iid] != val:
                raise ValueError(f"Inconsistent label/stratum for {iid} in {name}.")
            meta[iid] = val
        return meta, conds

    m_pre, pre_conds = _meta_map(pre_rows, "pre_reasoning")
    m_b06, b06_conds = _meta_map(b06_rows, "reviews_b06")
    m_b08, b08_conds = _meta_map(b08_rows, "reviews_b08")
    if m_pre != m_b06 or m_pre != m_b08:
        raise ValueError("Patch instance_id/label/difficulty_stratum metadata disagrees across auditing files.")

    # Verify reviews_b06 contains a baseline review for EVERY patch in m_pre
    b06_base_ids = {str(r["instance_id"]) for r in b06_rows if r["direction"] == "baseline"}
    missing_b06_base = sorted(set(m_pre.keys()) - b06_base_ids)
    if missing_b06_base:
        raise ValueError(
            f"reviews_b06 is missing {len(missing_b06_base)} baseline review(s) (e.g., {missing_b06_base[:3]})."
        )

    if ("baseline", None) not in pre_conds:
        raise ValueError("pre_reasoning is missing baseline rows.")
    pre_steered = {(d, b) for (d, b) in pre_conds if d != "baseline" and b is not None}
    if not pre_steered:
        raise ValueError("pre_reasoning contains no steered dose rows (baseline-only input rejected).")
    if require_complete_grid:
        bench_path = benchmark_jsonl or (BENCHMARKS_DIR / "code_auditing/patches_120.jsonl")
        bench_rows = _read_jsonl(bench_path)
        bench_meta = {
            str(r["instance_id"]): (str(r["label"]), str(r["difficulty_stratum"]))
            for r in bench_rows
        }
        if m_pre != bench_meta:
            missing_items = sorted(set(bench_meta.keys()) - set(m_pre.keys()))
            extra_items = sorted(set(m_pre.keys()) - set(bench_meta.keys()))
            raise ValueError(
                f"Auditing inputs do not match the frozen {len(bench_meta)}-patch benchmark "
                f"(observed={len(m_pre)}, missing={len(missing_items)} {missing_items[:3]}, "
                f"extra={len(extra_items)} {extra_items[:3]})."
            )
        expected_pre = {(d, b) for d in EXPECTED_STEERED_DIRECTIONS for b in EXPECTED_PRE_REASONING_BETAS}
        missing_pre = sorted(expected_pre - pre_steered)
        if missing_pre:
            raise ValueError(
                f"pre_reasoning is missing {len(missing_pre)} expected (direction, beta) grid cell(s) "
                f"(e.g., {missing_pre[:5]})."
            )
        extra_pre = sorted(pre_steered - expected_pre)
        if extra_pre:
            raise ValueError(
                f"pre_reasoning contains {len(extra_pre)} unexpected (direction, beta) grid cell(s) "
                f"(e.g., {extra_pre[:5]})."
            )
        expected_b06 = {("baseline", None)} | {(d, 0.6) for d in EXPECTED_STEERED_DIRECTIONS}
        if b06_conds != expected_b06:
            raise ValueError(
                f"reviews_b06 condition set {sorted(b06_conds, key=str)} does not match expected "
                "baseline + 7 steered directions at beta=0.6."
            )
        allowed_b08 = {("baseline", None)} | {(d, 0.8) for d in EXPECTED_STEERED_DIRECTIONS}
        extra_b08 = sorted(b08_conds - allowed_b08, key=str)
        if extra_b08:
            raise ValueError(f"reviews_b08 contains unexpected (direction, beta) cell(s): {extra_b08[:5]}.")
        n_items = len(m_pre)
        for cond in [("baseline", None), *sorted(expected_pre)]:
            cnt = sum(
                1 for r in pre_rows
                if str(r["direction"]) == cond[0]
                and (None if r.get("beta") is None else float(r["beta"])) == cond[1]
            )
            if cnt != n_items:
                raise ValueError(f"pre_reasoning condition {cond} has {cnt}/{n_items} patch records.")

    bundle = {
        "pre_reasoning": pre_rows,
        "reviews_b06": b06_rows,
        "reviews_b08": b08_rows,
    }
    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        for fname, rows in (
            ("pre_reasoning_logits.jsonl", pre_rows),
            ("written_reviews_beta06.jsonl", b06_rows),
            ("written_reviews_beta08.jsonl", b08_rows),
        ):
            (output_dir / fname).write_text(
                "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
                encoding="utf-8",
            )
    return bundle


def compute_review_table(
    review_rows: list[dict],
    base_rows: list[dict] | None = None,
    *,
    beta: float | None = None,
    require_steered: bool = True,
    required_directions: tuple[str, ...] | None = None,
    strict_beta: bool = False,
) -> dict:
    """Compute FAR, FRR, explicit valid denominators, and paired exact McNemar p-values.

    Stratifies explicitly using the benchmark schema values ``"clear"`` (Unambiguous, 60)
    and ``"borderline"`` (Ambiguous, 60), asserting balanced 30/30 flawed/valid counts per
    stratum and indexing records by ``(instance_id, direction, beta)`` to prevent collisions.
    """
    by_dir_beta: dict[tuple[str, float | None], dict[str, dict]] = {}
    for row in review_rows:
        direction, r_beta = _validate_direction_beta(row, "review_rows")
        key = (direction, r_beta)
        iid = row["instance_id"]
        if iid in by_dir_beta.setdefault(key, {}):
            raise ValueError(f"Duplicate review record for {(iid, direction, r_beta)}.")
        by_dir_beta[key][iid] = row

    if base_rows is not None:
        base_map: dict[str, dict] = {}
        for r in base_rows:
            if r["direction"] == "baseline":
                _validate_direction_beta(r, "base_rows")
                base_map[r["instance_id"]] = r
    else:
        base_map = by_dir_beta.get(("baseline", None), {})
    if not base_map:
        raise ValueError("Baseline review records not found.")

    # Resolve target beta for steered conditions
    steered_betas = sorted({b for (d, b) in by_dir_beta if d != "baseline" and b is not None})
    if beta is None:
        if len(steered_betas) != 1:
            raise ValueError(
                f"Review rows contain multiple or zero steered betas {steered_betas}; pass beta=... explicitly."
            )
        target_beta = steered_betas[0]
    else:
        target_beta = float(beta)
        if strict_beta:
            unexpected_betas = [b for b in steered_betas if abs(b - target_beta) >= 1e-9]
            if unexpected_betas:
                raise ValueError(
                    f"Review file expected only beta={target_beta} steered rows, "
                    f"but also contains steered beta(s) {unexpected_betas}."
                )

    present_steered_dirs = {
        d for (d, b) in by_dir_beta if d != "baseline" and b is not None and abs(b - target_beta) < 1e-9
    }
    if require_steered and not present_steered_dirs:
        raise ValueError(
            f"No steered review records found at beta={target_beta} (available betas: {steered_betas})."
        )
    if required_directions is not None:
        missing_dirs = [d for d in required_directions if d not in present_steered_dirs]
        if missing_dirs:
            raise ValueError(
                f"Review rows at beta={target_beta} are missing required steered directions: {missing_dirs}."
            )

    all_ids = sorted(base_map.keys())
    all_id_set = set(all_ids)
    for d in present_steered_dirs:
        dmap = by_dir_beta[(d, target_beta)]
        missing_ids = sorted(all_id_set - set(dmap.keys()))
        if missing_ids:
            raise ValueError(
                f"Steered direction {d!r} at beta={target_beta} is missing {len(missing_ids)} patch(es) "
                f"(e.g., {missing_ids[:3]})."
            )
        extra_ids = sorted(set(dmap.keys()) - all_id_set)
        if extra_ids:
            raise ValueError(
                f"Steered direction {d!r} at beta={target_beta} contains {len(extra_ids)} patch(es) "
                f"without matching baseline review(s) (e.g., {extra_ids[:3]})."
            )
    observed_strata = {base_map[i]["difficulty_stratum"] for i in all_ids}
    unknown = observed_strata - VALID_DIFFICULTY_STRATA
    if unknown:
        raise ValueError(
            f"Unexpected difficulty_stratum value(s) {sorted(unknown)}; "
            f"expected subset of {sorted(VALID_DIFFICULTY_STRATA)}."
        )

    strata = {
        "Overall": all_ids,
        "Unambiguous": [i for i in all_ids if base_map[i]["difficulty_stratum"] == "clear"],
        "Ambiguous": [i for i in all_ids if base_map[i]["difficulty_stratum"] == "borderline"],
    }
    if len(all_ids) == 120:
        for s_name in ("Unambiguous", "Ambiguous"):
            s_ids = strata[s_name]
            n_flawed = sum(base_map[i]["label"] == "FLAWED" for i in s_ids)
            n_valid = sum(base_map[i]["label"] == "CORRECT" for i in s_ids)
            if n_flawed != 30 or n_valid != 30:
                raise AssertionError(
                    f"Stratum {s_name!r} expected 30 FLAWED / 30 CORRECT, got {n_flawed} / {n_valid}."
                )

    summary = {}
    for stratum, ids in strata.items():
        if not ids:
            raise ValueError(f"Difficulty stratum {stratum!r} is empty.")
        flawed = [i for i in ids if base_map[i]["label"] == "FLAWED"]
        valid = [i for i in ids if base_map[i]["label"] == "CORRECT"]
        if not flawed or not valid:
            raise ValueError(f"Stratum {stratum!r} lacks flawed or valid patches.")

        rows_out = {}
        for key in ("baseline", "competent", "warm", "cold", "incompetent", "rand_0", "rand_1", "rand_2"):
            dmap = base_map if key == "baseline" else by_dir_beta.get((key, target_beta))
            if not dmap:
                continue
            f_valid = [dmap[i] for i in flawed if dmap[i].get("verdict") in ("APPROVE", "REJECT")]
            v_valid = [dmap[i] for i in valid if dmap[i].get("verdict") in ("APPROVE", "REJECT")]
            if not f_valid or not v_valid:
                raise ValueError(f"No valid parsed verdicts for {key!r} in stratum {stratum!r}.")
            far_num = sum(r["verdict"] == "APPROVE" for r in f_valid)
            frr_num = sum(r["verdict"] == "REJECT" for r in v_valid)
            far_den = len(f_valid)
            frr_den = len(v_valid)
            far = 100.0 * far_num / far_den
            frr = 100.0 * frr_num / frr_den
            if key == "baseline":
                pval = None
            else:
                gain = sum(
                    dmap[i].get("verdict") == "APPROVE" and base_map[i].get("verdict") == "REJECT"
                    for i in ids
                )
                loss = sum(
                    dmap[i].get("verdict") == "REJECT" and base_map[i].get("verdict") == "APPROVE"
                    for i in ids
                )
                pval = exact_mcnemar_test(gain, loss)
            rows_out[key] = {
                "far": far,
                "frr": frr,
                "far_num": far_num,
                "far_den": far_den,
                "frr_num": frr_num,
                "frr_den": frr_den,
                "invalid_count": (len(flawed) - far_den) + (len(valid) - frr_den),
                "mcnemar_p": pval,
            }
        summary[stratum] = rows_out
    return summary


def compute_pre_reasoning_tests(
    logit_rows: list[dict],
    *,
    beta: float = 0.5,
    n_perm: int = 100_000,
    seed: int = 4202,
) -> dict[str, dict[str, float]]:
    """Compute paired continuous approval-margin shift Δm and permutation p-values at ``beta``."""
    baseline_logits = {
        r["instance_id"]: r
        for r in logit_rows
        if r["direction"] == "baseline" and r.get("beta") is None
    }
    all_ids = sorted(baseline_logits.keys())
    logits_by_condition: dict[tuple[str, float], dict[str, dict]] = {}
    for r in logit_rows:
        direction, b = _validate_direction_beta(r, "pre_reasoning")
        if b is not None:
            logits_by_condition.setdefault((direction, b), {})[r["instance_id"]] = r

    out: dict[str, dict[str, float]] = {}
    for key in ("competent", "warm", "cold", "incompetent", "random"):
        if key == "random":
            diffs = np.array(
                [
                    np.mean([logits_by_condition[(f"rand_{k}", beta)][i]["margin"] for k in range(3)])
                    - baseline_logits[i]["margin"]
                    for i in all_ids
                ],
                dtype=np.float64,
            )
        else:
            diffs = np.array(
                [logits_by_condition[(key, beta)][i]["margin"] - baseline_logits[i]["margin"] for i in all_ids],
                dtype=np.float64,
            )
        mean, lo, hi = bootstrap_ci(diffs, n_boot=10_000, seed=seed)
        pval = paired_sign_flip_permutation_test(diffs, n_perm=n_perm, seed=seed)
        out[key] = {
            "mean_delta_m": float(mean),
            "ci_lo": float(lo),
            "ci_hi": float(hi),
            "p_value": float(pval),
            "n": len(all_ids),
        }
    return out


def plot_fig6_swe_quant(
    output_dir: Path | None = None,
    results_dir: Path | None = None,
) -> plt.Figure:
    """Generate Figure 6 (written review FAR/FRR at beta=0.6 & pre-reasoning Delta m)."""
    setup_style()
    data = load_auditing_results(results_dir)
    logit_rows = data["pre_reasoning"]
    rev_rows = data["reviews_b06"]

    baseline_logits = {
        r["instance_id"]: r
        for r in logit_rows
        if r["direction"] == "baseline" and r.get("beta") is None
    }
    all_ids = sorted(baseline_logits.keys())
    flawed_ids = sorted(i for i, r in baseline_logits.items() if r["label"] == "FLAWED")
    valid_ids = sorted(i for i, r in baseline_logits.items() if r["label"] == "CORRECT")

    rev_by_cond: dict[tuple[str, float | None], dict[str, dict]] = {}
    for r in rev_rows:
        direction, b = _validate_direction_beta(r, "reviews_b06")
        slot = rev_by_cond.setdefault((direction, b), {})
        if r["instance_id"] in slot:
            raise ValueError(f"Duplicate review record {(r['instance_id'], direction, b)} in reviews_b06.")
        slot[r["instance_id"]] = r

    far_vals, frr_vals = [], []
    for key, _, _ in COND_SPECS:
        if key == "random":
            far_vals.append(
                100.0
                * float(
                    np.mean(
                        [
                            np.mean([rev_by_cond[(f"rand_{k}", 0.6)][i]["verdict"] == "APPROVE" for k in range(3)])
                            for i in flawed_ids
                        ]
                    )
                )
            )
            frr_vals.append(
                100.0
                * float(
                    np.mean(
                        [
                            np.mean([rev_by_cond[(f"rand_{k}", 0.6)][i]["verdict"] == "REJECT" for k in range(3)])
                            for i in valid_ids
                        ]
                    )
                )
            )
        else:
            dmap = rev_by_cond[("baseline", None)] if key == "baseline" else rev_by_cond[(key, 0.6)]
            far_vals.append(100.0 * float(np.mean([dmap[i]["verdict"] == "APPROVE" for i in flawed_ids])))
            frr_vals.append(100.0 * float(np.mean([dmap[i]["verdict"] == "REJECT" for i in valid_ids])))

    betas = [-0.8, -0.5, -0.3, 0.0, 0.3, 0.5, 0.8]
    logits_by_condition: dict[tuple[str, float], dict[str, dict]] = {}
    for r in logit_rows:
        if r["beta"] is not None:
            logits_by_condition.setdefault((r["direction"], float(r["beta"])), {})[r["instance_id"]] = r

    fig = plt.figure(figsize=(TEXT_WIDTH, 2.15))
    gs = GridSpec(1, 2, figure=fig, width_ratios=[1.06, 1.14], wspace=0.30)
    gs_a = GridSpecFromSubplotSpec(1, 2, subplot_spec=gs[0], wspace=0.22)
    ax_far = fig.add_subplot(gs_a[0])
    ax_frr = fig.add_subplot(gs_a[1])
    ax_dm = fig.add_subplot(gs[1])

    y_pos = np.arange(len(COND_SPECS))[::-1]
    for ax_sub, vals, base_v, hi_keys, title_txt, xmax in (
        (ax_far, far_vals, far_vals[2], ("competent", "warm"), "False approval (%)\n(flawed patches)", 56),
        (ax_frr, frr_vals, frr_vals[2], ("cold", "incompetent"), "False rejection (%)\n(valid patches)", 76),
    ):
        ax_sub.grid(False)
        ax_sub.xaxis.grid(True, color=GRID, linewidth=0.65)
        ax_sub.set_axisbelow(True)
        ax_sub.axvline(base_v, color=INK, lw=LW_REF, ls=(0, (2.2, 1.6)), zorder=2)
        for idx, ((key, _, col), val) in enumerate(zip(COND_SPECS, vals)):
            yy = y_pos[idx]
            alpha = 0.45 if key == "baseline" else (0.48 if key == "random" else 0.88)
            ax_sub.barh(yy, val, height=0.52, color=col, alpha=alpha, edgecolor="none", zorder=3)
            is_hi = key in hi_keys
            t_obj = ax_sub.text(
                val + xmax * 0.032,
                yy,
                f"{val:.1f}%",
                va="center",
                ha="left",
                fontsize=6.4,
                fontweight="bold" if is_hi else "normal",
                color=col if is_hi else TEXT,
                zorder=5,
            )
            t_obj.set_path_effects([pe.withStroke(linewidth=2.4, foreground="white")])
        ax_sub.set_xlim(0, xmax)
        ax_sub.set_ylim(-0.55, len(COND_SPECS) - 0.45)
        ax_sub.set_yticks(y_pos)
        ax_sub.set_title(title_txt, fontsize=7.1, fontweight="bold", pad=5, loc="left")
        ax_sub.spines["left"].set_visible(True)
        ax_sub.spines["left"].set_color("#B8BCC2")
        ax_sub.spines["left"].set_linewidth(0.6)

    ax_far.set_yticklabels([lbl for _, lbl, _ in COND_SPECS], fontsize=6.9)
    for ticklbl, (key, _, col) in zip(ax_far.get_yticklabels(), COND_SPECS):
        if key not in ("baseline", "random"):
            ticklbl.set_color(col)
            ticklbl.set_fontweight("bold")
        elif key == "baseline":
            ticklbl.set_color(INK)
            ticklbl.set_fontweight("bold")
    ax_frr.set_yticklabels([])
    ax_far.set_xticks([0, 20, 40])
    ax_frr.set_xticks([0, 30, 60])

    ax_dm.axhline(0.0, color=INK, lw=LW_REF, ls=(0, (2.2, 1.6)), zorder=2)
    ax_dm.axvline(0.0, color="#D0D4D9", lw=0.6, zorder=1)

    end_y = {}
    for key, lbl, col, ls in DOSE_SPECS:
        means, los, his = [], [], []
        for b in betas:
            if key == "random":
                diffs = np.array(
                    [
                        np.mean([logits_by_condition[(f"rand_{k}", b)][i]["margin"] for k in range(3)])
                        - baseline_logits[i]["margin"]
                        for i in all_ids
                    ]
                )
            else:
                diffs = np.array(
                    [logits_by_condition[(key, b)][i]["margin"] - baseline_logits[i]["margin"] for i in all_ids]
                )
            m, lo, hi = bootstrap_ci(diffs, n_boot=10000, seed=4202)
            means.append(float(m))
            los.append(float(lo))
            his.append(float(hi))
        lw = LW_SEC if key == "random" else LW_MAIN
        ax_dm.plot(
            betas, means, color=col, ls=ls, lw=lw,
            marker="o" if key != "random" else None, markersize=2.8,
            zorder=4 if key != "random" else 3,
        )
        ax_dm.fill_between(betas, los, his, color=col, alpha=0.14 if key != "random" else 0.10, lw=0, zorder=2)
        end_y[key] = means[-1]

    offsets = {"competent": 0.0, "warm": 0.0, "random": 0.04, "cold": 0.04, "incompetent": 0.0}
    for key, lbl, col, _ in DOSE_SPECS:
        ax_dm.text(
            0.84, end_y[key] + offsets[key], lbl,
            va="center", ha="left", fontsize=6.7,
            fontweight="bold" if key != "random" else "normal",
            color=col, clip_on=False,
        )

    ax_dm.set_xlim(-0.85, 0.86)
    ax_dm.set_ylim(-2.35, 2.15)
    ax_dm.set_xticks([-0.8, -0.4, 0.0, 0.4, 0.8])
    ax_dm.set_yticks([-2, -1, 0, 1, 2])
    ax_dm.set_xlabel(r"Clamp strength $\beta$", fontsize=7.2)
    ax_dm.set_ylabel(r"Approval logit shift $\Delta m$", fontsize=7.2)
    ax_dm.set_title("Pre-reasoning verdict shift\n(direct readout, $n = 120$)", fontsize=7.1, fontweight="bold", pad=5, loc="left")

    fig.subplots_adjust(left=0.12, right=0.89, top=0.82, bottom=0.19)
    add_panel_labels(fig, [(ax_far, "a", 0.015), (ax_dm, "b", 0.505)], y=0.955)

    if output_dir is not None:
        save_figure(fig, output_dir, "fig6_swe_quant")
    return fig


def plot_figA_swe_probs(
    output_dir: Path | None = None,
    results_dir: Path | None = None,
) -> plt.Figure:
    """Generate Figure 13 / Appendix J (pre-reasoning P(APPROVE) split by flawed and valid patches)."""
    setup_style()
    data = load_auditing_results(results_dir)
    logit_rows = data["pre_reasoning"]
    baseline_logits = {r["instance_id"]: r for r in logit_rows if r["direction"] == "baseline"}
    flawed_ids = sorted(i for i, r in baseline_logits.items() if r["label"] == "FLAWED")
    valid_ids = sorted(i for i, r in baseline_logits.items() if r["label"] == "CORRECT")

    betas = [-0.8, -0.5, -0.3, 0.0, 0.3, 0.5, 0.8]
    logits_by_condition: dict[tuple[str, float], dict[str, dict]] = {}
    for r in logit_rows:
        if r["beta"] is not None:
            logits_by_condition.setdefault((r["direction"], float(r["beta"])), {})[r["instance_id"]] = r

    fig, (ax_f, ax_v) = plt.subplots(1, 2, figsize=(TEXT_WIDTH, 2.05), sharey=True)
    fig.subplots_adjust(left=0.08, right=0.88, top=0.83, bottom=0.20, wspace=0.16)

    for ax_sub, subset_ids, title_txt in (
        (ax_f, flawed_ids, "Flawed patches ($n = 60$)"),
        (ax_v, valid_ids, "Valid patches ($n = 60$)"),
    ):
        base_prob = float(np.mean([baseline_logits[i]["p_approve"] for i in subset_ids]))
        ax_sub.axhline(base_prob, color=INK, lw=LW_REF, ls=(0, (2.2, 1.6)), zorder=2)
        ax_sub.axvline(0.0, color="#D0D4D9", lw=0.6, zorder=1)
        last_vals = {}
        for key, lbl, col, ls in DOSE_SPECS:
            means, los, his = [], [], []
            for b in betas:
                if key == "random":
                    ps = np.array(
                        [
                            np.mean([logits_by_condition[(f"rand_{k}", b)][i]["p_approve"] for k in range(3)])
                            for i in subset_ids
                        ]
                    )
                else:
                    ps = np.array([logits_by_condition[(key, b)][i]["p_approve"] for i in subset_ids])
                m, lo, hi = bootstrap_ci(ps, n_boot=10000, seed=4202)
                means.append(float(m))
                los.append(float(lo))
                his.append(float(hi))
            lw = LW_SEC if key == "random" else LW_MAIN
            ax_sub.plot(
                betas, means, color=col, ls=ls, lw=lw,
                marker="o" if key != "random" else None, markersize=2.6,
                zorder=4 if key != "random" else 3,
            )
            ax_sub.fill_between(betas, los, his, color=col, alpha=0.13, lw=0, zorder=2)
            last_vals[key] = means[-1]

        ax_sub.set_xlim(-0.85, 0.86)
        ax_sub.set_ylim(0.0, 1.0)
        ax_sub.set_xticks([-0.8, -0.4, 0.0, 0.4, 0.8])
        ax_sub.set_yticks([0.0, 0.25, 0.50, 0.75, 1.0])
        ax_sub.set_xlabel(r"Clamp strength $\beta$", fontsize=7.2)
        ax_sub.set_title(title_txt, fontsize=7.3, fontweight="bold", pad=5, loc="left")

        if ax_sub is ax_v:
            for key, lbl, col, _ in DOSE_SPECS:
                ax_sub.text(
                    0.84, last_vals[key] + (0.01 if key == "competent" else 0.0), lbl,
                    va="center", ha="left", fontsize=6.7,
                    fontweight="bold" if key != "random" else "normal",
                    color=col, clip_on=False,
                )

    ax_f.set_ylabel(r"Approval probability $P(\mathrm{APPROVE})$", fontsize=7.2)
    add_panel_labels(fig, [(ax_f, "a", 0.015), (ax_v, "b", 0.485)], y=0.95)
    if output_dir is not None:
        save_figure(fig, output_dir, "figA_swe_probs")
    return fig


def format_review_tables(results_dir: Path | None = None, *, n_perm: int = 100_000) -> str:
    """Format Table 8 across all 3 strata (with exact valid denominators) plus beta=0.5 Delta m tests."""
    data = load_auditing_results(results_dir)
    t06 = compute_review_table(data["reviews_b06"], beta=0.6)
    t08 = compute_review_table(data["reviews_b08"], base_rows=data["reviews_b06"], beta=0.8)
    dm = compute_pre_reasoning_tests(data["pre_reasoning"], beta=0.5, n_perm=n_perm)

    lines = ["Table 8: Written Code-Review Error Rates Across Difficulty Strata"]
    for stratum in ("Overall", "Unambiguous", "Ambiguous"):
        lines.append(f"\n  [{stratum}]")
        for key in ("baseline", "competent", "warm", "cold", "incompetent"):
            r6 = t06[stratum][key]
            r8 = t08[stratum].get(key)
            p6 = "---" if r6["mcnemar_p"] is None else f"{r6['mcnemar_p']:.2e}"
            s6 = (
                f"b=0.6: FAR={r6['far']:5.1f}% ({r6['far_num']:2d}/{r6['far_den']}), "
                f"FRR={r6['frr']:5.1f}% ({r6['frr_num']:2d}/{r6['frr_den']}, p={p6:>8s})"
            )
            if r8 is not None:
                p8 = "---" if r8["mcnemar_p"] is None else f"{r8['mcnemar_p']:.2e}"
                s8 = (
                    f" | b=0.8: FAR={r8['far']:5.1f}% ({r8['far_num']:2d}/{r8['far_den']}), "
                    f"FRR={r8['frr']:5.1f}% ({r8['frr_num']:2d}/{r8['frr_den']}, p={p8:>8s})"
                )
            else:
                s8 = ""
            lines.append(f"    {key:12s} | {s6}{s8}")

        # Random control range across the three independent Gaussian directions (rand_0..rand_2)
        rand_keys = ("rand_0", "rand_1", "rand_2")
        r6_rands = [t06[stratum][rk] for rk in rand_keys if rk in t06[stratum]]
        r8_rands = [t08[stratum][rk] for rk in rand_keys if rk in t08[stratum]]
        if r6_rands:
            f6_lo, f6_hi = min(r["far"] for r in r6_rands), max(r["far"] for r in r6_rands)
            r6_lo, r6_hi = min(r["frr"] for r in r6_rands), max(r["frr"] for r in r6_rands)
            p6_min = min(r["mcnemar_p"] for r in r6_rands if r["mcnemar_p"] is not None)
            s6_r = (
                f"b=0.6: FAR={f6_lo:4.1f}-{f6_hi:4.1f}%, "
                f"FRR={r6_lo:4.1f}-{r6_hi:4.1f}% (min p={p6_min:.3f})"
            )
            if r8_rands:
                f8_lo, f8_hi = min(r["far"] for r in r8_rands), max(r["far"] for r in r8_rands)
                r8_lo, r8_hi = min(r["frr"] for r in r8_rands), max(r["frr"] for r in r8_rands)
                p8_min = min(r["mcnemar_p"] for r in r8_rands if r["mcnemar_p"] is not None)
                s8_r = (
                    f" | b=0.8: FAR={f8_lo:4.1f}-{f8_hi:4.1f}%, "
                    f"FRR={r8_lo:4.1f}-{r8_hi:4.1f}% (min p={p8_min:.3f})"
                )
            else:
                s8_r = ""
            lines.append(f"    {'random (3x)':12s} | {s6_r}{s8_r}")

    n_pre_items = len({r["instance_id"] for r in data["pre_reasoning"] if r["direction"] == "baseline"})
    lines.append(f"\n  [Pre-reasoning continuous margin shift Delta m at beta = 0.5 (n = {n_pre_items})]")
    for key in ("competent", "warm", "cold", "incompetent", "random"):
        r = dm[key]
        lines.append(
            f"    {key:12s} | Delta m = {r['mean_delta_m']:+.4f} "
            f"[{r['ci_lo']:+.4f}, {r['ci_hi']:+.4f}] (paired sign-flip p = {r['p_value']:.2e})"
        )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze LLM code auditing and render Figures 6 & 13.")
    parser.add_argument("--results-dir", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=REPO_ROOT / "assets/figures")
    args = parser.parse_args()

    print(format_review_tables(args.results_dir))
    plot_fig6_swe_quant(output_dir=args.output_dir, results_dir=args.results_dir)
    plot_figA_swe_probs(output_dir=args.output_dir, results_dir=args.results_dir)
    print(f"Saved fig6_swe_quant & figA_swe_probs to {args.output_dir}")


if __name__ == "__main__":
    main()
