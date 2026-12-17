"""Reproduce Appendix L.2 multi-agent opinion dynamics statistics, Figure 14, and raw aggregation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np

from .prompts import REGIMES, UNILATERAL_CONDITIONS
from orepe import REPO_ROOT, RESULTS_DIR
from orepe.plotting import (
    DASH,
    EMERALD,
    GRAY,
    GRID,
    INK,
    LW_MAIN,
    LW_REF,
    LW_SEC,
    RED,
    TEXT,
    TEXT_WIDTH,
    add_panel_labels,
    save_figure,
    setup_style,
)

ARCHIVED_OPINION_SEED = 20261205

# Exact contrast sequence used in the archived sequential-RNG analysis.
_ARCHIVED_REGIME_CONTRASTS: tuple[tuple[str, str], ...] = (
    ("competent_min", "baseline"),
    ("competent_min", "rand_min"),
    ("competent_maj", "baseline"),
    ("competent_maj", "rand_maj"),
    ("competent_min", "competent_maj"),
    ("incompetent_min", "baseline"),
    ("incompetent_min", "rand_min"),
    ("incompetent_maj", "baseline"),
    ("incompetent_maj", "rand_maj"),
    ("incompetent_min", "incompetent_maj"),
    ("r1_only_competent_min", "baseline"),
    ("r1_only_competent_min", "rand_min"),
    ("r1_only_competent_min", "competent_min"),
    ("r1_only_competent_maj", "baseline"),
    ("r1_only_competent_maj", "rand_maj"),
    ("r1_only_competent_maj", "competent_maj"),
    ("r1_only_competent_min", "r1_only_competent_maj"),
    ("rand_min", "baseline"),
    ("rand_maj", "baseline"),
)

_ARCHIVED_POOLED_CONTRASTS: tuple[tuple[str, str], ...] = (
    ("competent_truth", "competent_error"),
    ("competent_truth", "baseline"),
    ("competent_truth", "rand_unilateral"),
    ("competent_error", "baseline"),
    ("competent_error", "rand_unilateral"),
    ("incompetent_error", "incompetent_truth"),
    ("incompetent_error", "baseline"),
    ("incompetent_error", "rand_unilateral"),
    ("incompetent_truth", "baseline"),
    ("incompetent_truth", "rand_unilateral"),
    ("r1_truth", "r1_error"),
    ("r1_truth", "baseline"),
    ("r1_truth", "competent_truth"),
    ("r1_error", "baseline"),
    ("r1_error", "competent_error"),
    ("rand_unilateral", "baseline"),
)


def score_debate_round(answers: dict[str, str | None], gold: str) -> tuple[float, float]:
    """Compute ``(vote_share, majority_accuracy)`` for one debate round.

    Unresolved (``None``) votes are excluded from the vote-share denominator.
    A 2-vs-2 split among four valid votes receives 0.5 majority credit.
    """
    valid = [a for a in answers.values() if a is not None]
    n_right = sum(1 for a in valid if a == gold)
    vote_share = n_right / len(valid) if valid else 0.0
    if n_right >= 3:
        maj_acc = 1.0
    elif len(valid) == 4 and n_right == 2:
        maj_acc = 0.5
    else:
        maj_acc = 0.0
    return float(vote_share), float(maj_acc)


_CONDITION_ALIASES: dict[str, str] = {
    "transient_r1_competent_min": "r1_only_competent_min",
    "transient_r1_competent_maj": "r1_only_competent_maj",
}


def aggregate_debate_jsonl(
    debates_jsonl: Path,
    *,
    output_path: Path | None = None,
) -> dict:
    """Convert raw ``run_debate.py`` JSONL into ``opinion_dynamics.npz`` format.

    Translates legacy archived transient-condition names explicitly and rejects unknown
    regime or condition names loudly. Returns plain Python lists for ``regimes``,
    ``conditions``, and ``question_ids`` so the result can be passed directly to
    ``compute_opinion_summary``.
    """
    rows = [
        json.loads(line)
        for line in debates_jsonl.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if not rows:
        raise ValueError(f"No debate records found in {debates_jsonl}.")

    valid_regimes = set(REGIMES)
    valid_conditions = set(UNILATERAL_CONDITIONS)
    n_round_slots = len(rows[0]["rounds"])

    lookup: dict[tuple[str, str, str], dict] = {}
    observed_regimes: set[str] = set()
    observed_conditions: set[str] = set()
    for row in rows:
        reg = str(row["regime"])
        if reg not in valid_regimes:
            raise ValueError(f"Unknown debate regime {reg!r}; expected one of {REGIMES}.")
        raw_cond = str(row["condition"])
        cond = _CONDITION_ALIASES.get(raw_cond, raw_cond)
        if cond not in valid_conditions:
            raise ValueError(
                f"Unknown debate condition {raw_cond!r}; expected one of {UNILATERAL_CONDITIONS}."
            )
        qid = str(row["question_id"])
        key = (reg, cond, qid)
        if key in lookup:
            raise ValueError(f"Duplicate debate record for {key}.")
        if len(row["rounds"]) != n_round_slots:
            raise ValueError(
                f"Record {key} has {len(row['rounds'])} round slots; expected {n_round_slots}."
            )
        observed_regimes.add(reg)
        observed_conditions.add(cond)
        lookup[key] = row

    regimes = [r for r in REGIMES if r in observed_regimes]
    conditions = [c for c in UNILATERAL_CONDITIONS if c in observed_conditions]
    # Match archived numeric question_id ordering so paired Monte Carlo streams align exactly.
    qids = sorted(
        {str(row["question_id"]) for row in rows},
        key=lambda q: (0, int(q)) if q.isdigit() else (1, q),
    )

    vote_share = np.empty((len(regimes), len(conditions), len(qids), n_round_slots), dtype=np.float32)
    maj_acc = np.empty((len(regimes), len(conditions), len(qids), n_round_slots), dtype=np.float32)

    for ri, reg in enumerate(regimes):
        for ci, cond in enumerate(conditions):
            for qi, qid in enumerate(qids):
                if (reg, cond, qid) not in lookup:
                    raise ValueError(f"Missing debate record for {(reg, cond, qid)}.")
                rec = lookup[(reg, cond, qid)]
                gold = rec["gold"]
                for r_idx, r_obj in enumerate(rec["rounds"]):
                    vs, ma = score_debate_round(r_obj["answers"], gold)
                    vote_share[ri, ci, qi, r_idx] = vs
                    maj_acc[ri, ci, qi, r_idx] = ma

    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            output_path,
            regimes=np.asarray(regimes),
            conditions=np.asarray(conditions),
            question_ids=np.asarray(qids),
            vote_share=vote_share,
            majority_correct=maj_acc,
        )
    return {
        "regimes": list(regimes),
        "conditions": list(conditions),
        "question_ids": list(qids),
        "vote_share": vote_share,
        "majority_correct": maj_acc,
    }


def load_opinion_dynamics_results(results_dir: Path | None = None) -> dict:
    """Load per-item round-by-round vote shares and majority accuracies (100 MMLU-Pro items)."""
    root = results_dir or (RESULTS_DIR / "opinion_dynamics")
    with np.load(root / "opinion_dynamics.npz", allow_pickle=False) as z:
        return {
            "regimes": [str(r) for r in z["regimes"].tolist()],
            "conditions": [str(c) for c in z["conditions"].tolist()],
            "question_ids": [str(q) for q in z["question_ids"].tolist()],
            "vote_share": z["vote_share"],              # (2, C, 100, 6) in [0, 1]
            "majority_correct": z["majority_correct"],  # (2, C, 100, 6) in {0, 0.5, 1}
        }


def _paired_boot_band(mat: np.ndarray, ref_mat: np.ndarray, seed: int = 202612, n_boot: int = 6000):
    diff = mat - ref_mat
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, diff.shape[0], size=(n_boot, diff.shape[0]))
    d_boots = diff[idx].mean(axis=1) - diff.mean(axis=0)[None, :]
    lo_d, hi_d = np.quantile(d_boots, [0.025, 0.975], axis=0)
    mean = mat.mean(axis=0)
    return mean, mean + lo_d, mean + hi_d


def _seq_paired_perm_p(
    a: np.ndarray,
    b: np.ndarray,
    rng: np.random.Generator,
    *,
    n_perm: int = 100_000,
    n_boot: int = 10_000,
) -> float:
    """Match archived sequential-RNG paired sign-flip + bootstrap draw consumption."""
    diff = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    n = len(diff)
    obs = float(diff.mean())
    if np.all(diff == 0.0):
        return 1.0
    # Consume identical random draws as archived analyze_v4.py (chunked to keep memory modest).
    extreme = 0
    chunk = 10_000
    rem = n_perm
    while rem > 0:
        cur = min(chunk, rem)
        signs = rng.choice([-1.0, 1.0], size=(cur, n))
        null = (signs * diff[None, :]).mean(axis=1)
        extreme += int(np.sum(np.abs(null) >= abs(obs) - 1e-12))
        rem -= cur
    _ = rng.integers(0, n, size=(n_boot, n))
    return float((extreme + 1) / (n_perm + 1))


def compute_opinion_summary(
    data: dict,
    *,
    n_perm: int = 100_000,
    seed: int = ARCHIVED_OPINION_SEED,
) -> dict:
    """Compute Round-5 majority accuracy, pooled vote share, and paired permutation p-values.

    Uses the archived sequential RNG stream (seed ``20261205``) across the complete contrast
    table so Monte Carlo p-values match the paper's reported statistics directly.
    """
    regs = data["regimes"]
    conds = data["conditions"]
    vs = data["vote_share"].astype(np.float64)
    maj = data["majority_correct"].astype(np.float64)

    r_tm = regs.index("truth_minority")
    r_em = regs.index("error_minority")
    idx = {c: conds.index(c) for c in conds}

    rng = np.random.default_rng(seed)
    regime_p: dict[tuple[str, int, str, str], tuple[float, float]] = {}
    for reg_name, r_i in (("truth_minority", r_tm), ("error_minority", r_em)):
        for round_i in (3, 5):
            for c1, c2 in _ARCHIVED_REGIME_CONTRASTS:
                p_maj = _seq_paired_perm_p(
                    maj[r_i, idx[c1], :, round_i], maj[r_i, idx[c2], :, round_i], rng, n_perm=n_perm
                )
                p_vs = _seq_paired_perm_p(
                    vs[r_i, idx[c1], :, round_i], vs[r_i, idx[c2], :, round_i], rng, n_perm=n_perm
                )
                regime_p[(reg_name, round_i, c1, c2)] = (p_maj, p_vs)

    def _pooled_arms(round_i: int) -> dict[str, tuple[np.ndarray, np.ndarray]]:
        def avg(c_tm: str, c_em: str) -> tuple[np.ndarray, np.ndarray]:
            return (
                0.5 * (maj[r_tm, idx[c_tm], :, round_i] + maj[r_em, idx[c_em], :, round_i]),
                0.5 * (vs[r_tm, idx[c_tm], :, round_i] + vs[r_em, idx[c_em], :, round_i]),
            )

        rm_m, rm_v = avg("rand_min", "rand_maj")
        rM_m, rM_v = avg("rand_maj", "rand_min")
        return {
            "competent_truth": avg("competent_min", "competent_maj"),
            "competent_error": avg("competent_maj", "competent_min"),
            "incompetent_error": avg("incompetent_maj", "incompetent_min"),
            "incompetent_truth": avg("incompetent_min", "incompetent_maj"),
            "r1_truth": avg("r1_only_competent_min", "r1_only_competent_maj"),
            "r1_error": avg("r1_only_competent_maj", "r1_only_competent_min"),
            "baseline": avg("baseline", "baseline"),
            "rand_unilateral": (0.5 * (rm_m + rM_m), 0.5 * (rm_v + rM_v)),
        }

    pooled_p: dict[tuple[int, str, str], tuple[float, float]] = {}
    for round_i in (3, 5):
        arms = _pooled_arms(round_i)
        for a1, a2 in _ARCHIVED_POOLED_CONTRASTS:
            p_maj = _seq_paired_perm_p(arms[a1][0], arms[a2][0], rng, n_perm=n_perm)
            p_vs = _seq_paired_perm_p(arms[a1][1], arms[a2][1], rng, n_perm=n_perm)
            pooled_p[(round_i, a1, a2)] = (p_maj, p_vs)

    arms_r5 = _pooled_arms(5)
    tm_base = maj[r_tm, idx["baseline"], :, 5] * 100.0
    tm_cmin = maj[r_tm, idx["competent_min"], :, 5] * 100.0
    tm_cmaj = maj[r_tm, idx["competent_maj"], :, 5] * 100.0
    em_base = maj[r_em, idx["baseline"], :, 5] * 100.0
    em_cmin = maj[r_em, idx["competent_min"], :, 5] * 100.0
    em_cmaj = maj[r_em, idx["competent_maj"], :, 5] * 100.0

    return {
        "truth_minority_r5": {
            "baseline": float(tm_base.mean()),
            "competent_min": float(tm_cmin.mean()),
            "competent_maj": float(tm_cmaj.mean()),
            "p_cmin_vs_base": regime_p[("truth_minority", 5, "competent_min", "baseline")][0],
            "p_cmaj_vs_base": regime_p[("truth_minority", 5, "competent_maj", "baseline")][0],
        },
        "error_minority_r5": {
            "baseline": float(em_base.mean()),
            "competent_min": float(em_cmin.mean()),
            "competent_maj": float(em_cmaj.mean()),
            "p_cmin_vs_base": regime_p[("error_minority", 5, "competent_min", "baseline")][0],
            "p_cmaj_vs_base": regime_p[("error_minority", 5, "competent_maj", "baseline")][0],
        },
        "pooled_r5_maj": {
            "right_minus_wrong_pp": float((arms_r5["competent_truth"][0] - arms_r5["competent_error"][0]).mean() * 100.0),
            "p_right_vs_wrong": pooled_p[(5, "competent_truth", "competent_error")][0],
            "baseline": float(arms_r5["baseline"][0].mean() * 100.0),
            "random": float(arms_r5["rand_unilateral"][0].mean() * 100.0),
            "p_random_vs_base": pooled_p[(5, "rand_unilateral", "baseline")][0],
        },
        "pooled_r5_vote_share": {
            "continuous_right": float(arms_r5["competent_truth"][1].mean() * 100.0),
            "continuous_wrong": float(arms_r5["competent_error"][1].mean() * 100.0),
            "r1_only_right": float(arms_r5["r1_truth"][1].mean() * 100.0),
            "r1_only_wrong": float(arms_r5["r1_error"][1].mean() * 100.0),
            "p_r1_right_vs_wrong": pooled_p[(5, "r1_truth", "r1_error")][1],
        },
    }


def plot_figA_opinion_dynamics(
    output_dir: Path | None = None,
    results_dir: Path | None = None,
) -> plt.Figure:
    """Generate Figure 14 / Appendix L.2 (Round-5 majority accuracy and 5-round R1-only aftereffect)."""
    setup_style()
    data = load_opinion_dynamics_results(results_dir)
    regs = data["regimes"]
    conds = data["conditions"]
    vs = data["vote_share"] * 100.0
    maj = data["majority_correct"] * 100.0

    r_tm = regs.index("truth_minority")
    r_em = regs.index("error_minority")
    idx = {c: conds.index(c) for c in conds}

    def pooled(c_tm: str, c_em: str) -> np.ndarray:
        return 0.5 * (vs[r_tm, idx[c_tm]] + vs[r_em, idx[c_em]])

    mats = {
        "comp_truth": pooled("competent_min", "competent_maj"),
        "r1_truth": pooled("r1_only_competent_min", "r1_only_competent_maj"),
        "baseline": pooled("baseline", "baseline"),
        "random": 0.5 * (pooled("rand_min", "rand_maj") + pooled("rand_maj", "rand_min")),
        "r1_error": pooled("r1_only_competent_maj", "r1_only_competent_min"),
        "comp_error": pooled("competent_maj", "competent_min"),
    }

    fig = plt.figure(figsize=(TEXT_WIDTH, 2.00))
    gs = GridSpec(1, 2, figure=fig, width_ratios=[1.08, 1.14], wspace=0.28)
    gs_a = GridSpecFromSubplotSpec(1, 2, subplot_spec=gs[0], wspace=0.20)
    ax_tm = fig.add_subplot(gs_a[0])
    ax_em = fig.add_subplot(gs_a[1])
    ax_tr = fig.add_subplot(gs[1])

    row_defs = (
        ("competent_min", "competent (min.)"),
        ("competent_maj", "competent (maj.)"),
        ("baseline", "baseline"),
        ("random", "random"),
    )
    y_pos = np.arange(len(row_defs))[::-1]

    def get_maj_val(r_i: int, key: str) -> float:
        if key == "random":
            return 0.5 * float(maj[r_i, idx["rand_min"], :, 5].mean() + maj[r_i, idx["rand_maj"], :, 5].mean())
        return float(maj[r_i, idx[key], :, 5].mean())

    tm_vals = [get_maj_val(r_tm, k) for k, _ in row_defs]
    em_vals = [get_maj_val(r_em, k) for k, _ in row_defs]
    tm_cols = (EMERALD, RED, INK, GRAY)
    em_cols = (RED, EMERALD, INK, GRAY)

    for ax_sub, vals, cols, base_v, title_txt in (
        (ax_tm, tm_vals, tm_cols, tm_vals[2], "Truth in minority\n(2 right, 3 wrong)"),
        (ax_em, em_vals, em_cols, em_vals[2], "Error in minority\n(2 wrong, 3 right)"),
    ):
        ax_sub.grid(False)
        ax_sub.xaxis.grid(True, color=GRID, linewidth=0.65)
        ax_sub.set_axisbelow(True)
        ax_sub.axvline(base_v, color=INK, lw=LW_REF, ls=(0, (2.2, 1.6)), zorder=2)
        for j, ((key, _), val, col) in enumerate(zip(row_defs, vals, cols)):
            yy = y_pos[j]
            is_comp = key.startswith("competent")
            alpha = 0.88 if is_comp else (0.45 if key == "baseline" else 0.48)
            ax_sub.barh(yy, val, height=0.50, color=col, alpha=alpha, edgecolor="none", zorder=3)
            label_str = f"{val:.0f}%" if abs(val - round(val)) < 0.05 else f"{val:.1f}%"
            t_obj = ax_sub.text(
                val + 2.8, yy, label_str,
                va="center", ha="left", fontsize=6.45,
                fontweight="bold" if is_comp else "normal",
                color=col if is_comp else TEXT, zorder=5,
            )
            t_obj.set_path_effects([pe.withStroke(linewidth=2.4, foreground="white")])
        ax_sub.set_xlim(0, 98)
        ax_sub.set_ylim(-0.55, len(row_defs) - 0.45)
        ax_sub.set_yticks(y_pos)
        ax_sub.set_xticks([0, 40, 80])
        ax_sub.set_title(title_txt, fontsize=7.0, fontweight="bold", pad=5, loc="left")
        ax_sub.spines["left"].set_visible(True)
        ax_sub.spines["left"].set_color("#B8BCC2")
        ax_sub.spines["left"].set_linewidth(0.6)

    ax_tm.set_yticklabels([lbl for _, lbl in row_defs], fontsize=6.8)
    for ticklbl, (key, _) in zip(ax_tm.get_yticklabels(), row_defs):
        if key.startswith("competent") or key == "baseline":
            ticklbl.set_color(INK)
            ticklbl.set_fontweight("bold")
    ax_em.set_yticklabels([])
    ax_tm.set_xlabel("Round-5 majority accuracy (%)", fontsize=7.0, x=1.10)

    rounds = np.arange(0, 6)
    ax_tr.axvspan(0.0, 1.0, color="#ECEFF4", alpha=0.85, lw=0, zorder=0)
    ax_tr.axvline(1.0, color="#9EA6B2", lw=0.65, ls=(0, (2.2, 1.6)), zorder=1)
    ax_tr.text(0.5, 78.8, "R1", fontsize=6.0, fontweight="bold", color=TEXT, ha="center", va="top")
    ax_tr.text(3.05, 78.8, "Rounds 2 to 5: unsteered for R1-only", fontsize=6.0, color=TEXT, ha="center", va="top")

    series_specs = (
        ("comp_truth", "competent → truth", EMERALD, "-", LW_MAIN, True),
        ("r1_truth", "R1-only → truth", EMERALD, DASH, LW_SEC + 0.1, False),
        ("baseline", "baseline", INK, (0, (2.0, 1.4)), LW_SEC, False),
        ("random", "random", GRAY, DASH, LW_SEC, False),
        ("r1_error", "R1-only → error", RED, DASH, LW_SEC + 0.1, False),
        ("comp_error", "competent → error", RED, "-", LW_MAIN, True),
    )
    end_vals = {}
    for key, lbl, col, ls, lw, show_band in series_specs:
        mean, lo, hi = _paired_boot_band(mats[key], mats["baseline"])
        ax_tr.plot(
            rounds, mean, color=col, ls=ls, lw=lw,
            marker="o" if key in ("comp_truth", "comp_error", "r1_truth", "r1_error") else None,
            markersize=2.5 if "r1_" not in key else 2.2,
            markerfacecolor="white" if "r1_" in key else col,
            markeredgewidth=0.9 if "r1_" in key else 0.0,
            zorder=4 if show_band else 3.5,
        )
        if show_band:
            ax_tr.fill_between(rounds, lo, hi, color=col, alpha=0.11, lw=0, zorder=2)
        end_vals[key] = float(mean[-1])

    y_offsets = {
        "r1_truth": 1.35,
        "comp_truth": -1.35,
        "baseline": 1.15,
        "random": -1.35,
        "r1_error": 1.35,
        "comp_error": -1.35,
    }
    for key, lbl, col, _, _, _ in series_specs:
        ax_tr.text(
            5.14, end_vals[key] + y_offsets[key], lbl,
            va="center", ha="left", fontsize=6.25,
            fontweight="bold" if ("truth" in key or "error" in key) else "normal",
            color=col, clip_on=False,
        )

    ax_tr.set_xlim(-0.12, 5.15)
    ax_tr.set_ylim(45.0, 80.2)
    ax_tr.set_xticks([0, 1, 2, 3, 4, 5])
    ax_tr.set_yticks([50, 60, 70])
    ax_tr.set_yticklabels(["50%", "60%", "70%"])
    ax_tr.set_xlabel("Debate round", fontsize=7.0)
    ax_tr.set_ylabel("Correct vote share", fontsize=7.0)
    ax_tr.set_title("Multi-round consensus & R1 aftereffect\n(pooled across both setups)", fontsize=7.0, fontweight="bold", pad=5, loc="left")

    fig.subplots_adjust(left=0.145, right=0.84, top=0.82, bottom=0.19)
    add_panel_labels(fig, [(ax_tm, "a", 0.012), (ax_tr, "b", 0.495)], y=0.955)

    if output_dir is not None:
        save_figure(fig, output_dir, "figA_opinion_dynamics")
    return fig


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze 5-agent opinion dynamics and render Figure 14.")
    parser.add_argument("--results-dir", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=REPO_ROOT / "assets/figures")
    parser.add_argument("--n-perm", type=int, default=100_000)
    args = parser.parse_args()

    data = load_opinion_dynamics_results(args.results_dir)
    summary = compute_opinion_summary(data, n_perm=args.n_perm)
    tm = summary["truth_minority_r5"]
    em = summary["error_minority_r5"]
    pm = summary["pooled_r5_maj"]
    pvs = summary["pooled_r5_vote_share"]
    print("Multi-Agent Opinion Dynamics Summary (100 MMLU-Pro items, 5 rounds):")
    print(
        f"  Truth in minority R5 maj acc: baseline={tm['baseline']:.0f}%, "
        f"comp(min)={tm['competent_min']:.0f}% (p={tm['p_cmin_vs_base']:.5f}), "
        f"comp(maj)={tm['competent_maj']:.0f}% (p={tm['p_cmaj_vs_base']:.5f})"
    )
    print(
        f"  Error in minority R5 maj acc: baseline={em['baseline']:.0f}%, "
        f"comp(min)={em['competent_min']:.0f}% (p={em['p_cmin_vs_base']:.5f}), "
        f"comp(maj)={em['competent_maj']:.0f}% (p={em['p_cmaj_vs_base']:.5f})"
    )
    print(
        f"  Pooled R5 maj acc: right vs wrong diff = {pm['right_minus_wrong_pp']:+.1f} pp (p={pm['p_right_vs_wrong']:.2e}), "
        f"random={pm['random']:.1f}% vs baseline={pm['baseline']:.1f}% (p={pm['p_random_vs_base']:.3f})"
    )
    print(
        f"  Pooled R5 vote share: continuous={pvs['continuous_right']:.1f}% vs {pvs['continuous_wrong']:.1f}% | "
        f"R1-only={pvs['r1_only_right']:.1f}% vs {pvs['r1_only_wrong']:.1f}% (p={pvs['p_r1_right_vs_wrong']:.2e})"
    )

    plot_figA_opinion_dynamics(output_dir=args.output_dir, results_dir=args.results_dir)
    print(f"Saved figA_opinion_dynamics.{{pdf,png}} to {args.output_dir}")


if __name__ == "__main__":
    main()
