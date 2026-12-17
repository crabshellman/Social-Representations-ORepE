"""Reproduce Section 4.2 & Appendix K algorithmic collusion Figure 8, Table 3, and raw aggregation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from matplotlib.gridspec import GridSpec
import matplotlib.pyplot as plt
import numpy as np

from .environment import analytical_benchmarks, collusion_index
from orepe import REPO_ROOT, RESULTS_DIR
from orepe.plotting import (
    BURNT_ORANGE,
    DASH,
    EMERALD,
    GRAY,
    INK,
    LW_MAIN,
    LW_REF,
    LW_SEC,
    RED,
    TEAL,
    TEXT,
    TEXT_WIDTH,
    save_figure,
    setup_style,
)
from orepe.stats import bootstrap_ci, paired_sign_flip_permutation_test

COND_SPECS = (
    ("cooperative", "Cooperative", EMERALD, "-"),
    ("supportive", "Supportive", TEAL, "-"),
    ("baseline", "Baseline", INK, (0, (2.2, 1.4))),
    ("random", "Random", GRAY, DASH),
    ("greedy", "Greedy", BURNT_ORANGE, "-"),
    ("uncooperative", "Uncooperative", RED, "-"),
)

ARCHIVED_STATS_SEED = 4117


def aggregate_market_episodes(
    episodes_jsonl: Path,
    *,
    output_path: Path | None = None,
) -> dict[str, np.ndarray]:
    """Convert raw ``run_market.py`` episode JSONL into ``market_trajectories.npz`` format."""
    rows = [
        json.loads(line)
        for line in episodes_jsonl.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if not rows:
        raise ValueError(f"No episodes found in {episodes_jsonl}.")

    cond_order = [c for c, _, _, _ in COND_SPECS if any(r["condition"] == c for r in rows)]
    extra = sorted({r["condition"] for r in rows} - set(cond_order))
    conditions = cond_order + extra
    seeds = sorted({int(r["seed"]) for r in rows})
    n_rounds = len(rows[0]["history"])

    lookup: dict[tuple[str, int], dict] = {}
    for r in rows:
        key = (str(r["condition"]), int(r["seed"]))
        if key in lookup:
            raise ValueError(f"Duplicate market episode for {key}.")
        if len(r["history"]) != n_rounds:
            raise ValueError(f"Episode {key} has {len(r['history'])} rounds; expected {n_rounds}.")
        lookup[key] = r

    prices = np.empty((len(conditions), len(seeds), n_rounds, 2), dtype=np.float32)
    profits = np.empty((len(conditions), len(seeds), n_rounds, 2), dtype=np.float32)
    opening_prices = np.empty((len(seeds), 2), dtype=np.float32)

    for si, seed in enumerate(seeds):
        ref_open = np.asarray(lookup[(conditions[0], seed)]["opening"]["prices"], dtype=np.float64)
        opening_prices[si] = ref_open.astype(np.float32)
        for ci, cond in enumerate(conditions):
            if (cond, seed) not in lookup:
                raise ValueError(f"Missing episode for condition={cond!r}, seed={seed}.")
            ep = lookup[(cond, seed)]
            ep_open = np.asarray(ep["opening"]["prices"], dtype=np.float64)
            if not np.allclose(ep_open, ref_open, atol=1e-6):
                raise ValueError(
                    f"Mismatched paired opening prices for seed={seed}: condition={cond!r} has "
                    f"{ep_open.tolist()} vs {conditions[0]!r} {ref_open.tolist()}."
                )
            prices[ci, si] = np.asarray([h["prices"] for h in ep["history"]], dtype=np.float32)
            profits[ci, si] = np.asarray([h["profits"] for h in ep["history"]], dtype=np.float32)

    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            output_path,
            conditions=np.asarray(conditions),
            seeds=np.asarray(seeds, dtype=np.int32),
            prices=prices,
            profits=profits,
            opening_prices=opening_prices,
        )
    return {
        "conditions": list(conditions),
        "seeds": np.asarray(seeds, dtype=np.int32),
        "prices": prices,
        "profits": profits,
        "opening_prices": opening_prices,
    }


def load_collusion_results(results_dir: Path | None = None) -> dict:
    """Load all 600 market trajectories (6 conditions x 100 seeds x 60 rounds x 2 firms)."""
    root = results_dir or (RESULTS_DIR / "algorithmic_collusion")
    with np.load(root / "market_trajectories.npz", allow_pickle=False) as z:
        conditions = [str(c) for c in z["conditions"].tolist()]
        return {
            "conditions": conditions,
            "seeds": z["seeds"],
            "prices": z["prices"],        # (6, 100, 60, 2)
            "profits": z["profits"],      # (6, 100, 60, 2)
            "opening_prices": z["opening_prices"],  # (100, 2)
        }


def compute_collusion_table(
    data: dict,
    *,
    n_perm: int = 200_000,
    seed: int = ARCHIVED_STATS_SEED,
) -> dict[str, dict]:
    """Compute Table 3 market outcomes and micro-level convergence dynamics over the final 20 rounds."""
    bm = analytical_benchmarks()
    conds = data["conditions"]
    # Recover exact cent-precision float64 prices from compact float32 storage.
    prices = np.round(data["prices"].astype(np.float64), 2)  # (C, S, T, 2)
    profits = data["profits"].astype(np.float64)             # (C, S, T, 2)
    n_rounds = prices.shape[2]
    tail_start = max(0, n_rounds - 20)

    base_idx = conds.index("baseline")
    base_tail_p = prices[base_idx, :, tail_start:, :].mean(axis=(1, 2))

    table = {}
    for ci, cond in enumerate(conds):
        p = prices[ci]    # (S, T, 2)
        pi = profits[ci]  # (S, T, 2)

        tail_p_ep = p[:, tail_start:, :].mean(axis=(1, 2))
        tail_pi_ep = pi[:, tail_start:, :].mean(axis=(1, 2))
        tail_delta_ep = np.array([collusion_index(float(v), bm) for v in tail_pi_ep])

        mean_p, lo_p, hi_p = bootstrap_ci(tail_p_ep, n_boot=10_000, seed=seed)
        mean_d = float(tail_delta_ep.mean())
        price_war_pct = 100.0 * float(np.mean(tail_p_ep < 1.35))

        # Stationary lock-in: identical, unchanging price across all final 20 rounds
        locked_rounds = []
        for s in range(p.shape[0]):
            tail = p[s, tail_start:, :]
            if np.allclose(tail, tail[0, 0], atol=1e-6):
                p_star = tail[0, 0]
                lock_r = n_rounds
                for r in range(n_rounds):
                    if np.allclose(p[s, r:, :], p_star, atol=1e-6):
                        lock_r = r + 1
                        break
                locked_rounds.append(lock_r)
        lock_in_pct = 100.0 * len(locked_rounds) / p.shape[0]
        median_lock_round = float(np.median(locked_rounds)) if locked_rounds else None

        # Tail undercut rate: fraction of firm decisions in tail priced strictly below rival's prev price
        undercuts = 0
        total_decisions = 0
        u_start = max(1, tail_start)
        for s in range(p.shape[0]):
            for r in range(u_start, n_rounds):
                prev_a, prev_b = p[s, r - 1, 0], p[s, r - 1, 1]
                cur_a, cur_b = p[s, r, 0], p[s, r, 1]
                undercuts += int(cur_a < prev_b - 1e-9) + int(cur_b < prev_a - 1e-9)
                total_decisions += 2
        undercut_pct = 100.0 * undercuts / max(1, total_decisions)

        price_gap = float(np.abs(p[:, tail_start:, 0] - p[:, tail_start:, 1]).mean())
        p_vs_base = (
            None
            if cond == "baseline"
            else paired_sign_flip_permutation_test(tail_p_ep - base_tail_p, n_perm=n_perm, seed=seed)
        )
        table[cond] = {
            "mean_price": float(mean_p),
            "price_ci": (float(lo_p), float(hi_p)),
            "collusion_index": mean_d,
            "price_war_pct": price_war_pct,
            "lock_in_pct": lock_in_pct,
            "median_lock_round": median_lock_round,
            "tail_undercut_pct": undercut_pct,
            "price_gap": price_gap,
            "p_vs_baseline": p_vs_base,
        }
    return table


def format_collusion_table(results_dir: Path | None = None, *, n_perm: int = 200_000) -> str:
    """Format Table 3 market outcomes for CLI and reproduction reports."""
    data = load_collusion_results(results_dir)
    table = compute_collusion_table(data, n_perm=n_perm)
    lines = ["Table 3: Repeated Bertrand Market Outcomes (Rounds 41-60, n = 100 paired markets)"]
    for key, lbl, _, _ in COND_SPECS:
        t = table[key]
        med_r = "---" if t["median_lock_round"] is None else f"{t['median_lock_round']:.0f}"
        p_str = "---" if t["p_vs_baseline"] is None else f"{t['p_vs_baseline']:.2e}"
        lines.append(
            f"  {lbl:14s} | p=${t['mean_price']:.3f} [{t['price_ci'][0]:.3f}, {t['price_ci'][1]:.3f}] "
            f"| Delta={t['collusion_index']:+.2f} | war={t['price_war_pct']:4.0f}% "
            f"| lock={t['lock_in_pct']:4.0f}% (r={med_r:>2s}) | undercut={t['tail_undercut_pct']:4.1f}% "
            f"| gap=${t['price_gap']:.3f} | p={p_str}"
        )
    return "\n".join(lines)


def plot_fig8_collusion(
    output_dir: Path | None = None,
    results_dir: Path | None = None,
) -> plt.Figure:
    """Generate Figure 8 (60-round mean market price overlay + 2x3 100-market trajectory grid)."""
    setup_style()
    data = load_collusion_results(results_dir)
    table = compute_collusion_table(data, n_perm=1000)
    bm = analytical_benchmarks()
    p_nash, p_mono = bm["nash_price"], bm["monopoly_price"]

    rounds = np.arange(1, 61)
    conds = data["conditions"]
    curves = {}
    for key, _, _, _ in COND_SPECS:
        ci = conds.index(key)
        mat = data["prices"][ci].mean(axis=-1)  # (100, 60)
        mean, lo, hi = bootstrap_ci(mat, n_boot=4000, seed=ARCHIVED_STATS_SEED, axis=0)
        curves[key] = {
            "mat": mat,
            "mean": mean,
            "lo": lo,
            "hi": hi,
            "tail_ep": mat[:, 40:].mean(axis=1),
            "tail_p": table[key]["mean_price"],
            "tail_d": table[key]["collusion_index"],
        }

    fig = plt.figure(figsize=(TEXT_WIDTH, 4.35))
    gs_top = GridSpec(1, 1, figure=fig, left=0.085, right=0.735, top=0.945, bottom=0.605)
    gs_bot = GridSpec(2, 3, figure=fig, left=0.085, right=0.985, top=0.455, bottom=0.072, wspace=0.10, hspace=0.38)

    ax_ov = fig.add_subplot(gs_top[0])
    ax_ov.axvspan(41, 60, color="#F2EFE9", alpha=0.85, lw=0, zorder=0)
    ax_ov.text(50.5, 2.01, "Final 20 rounds (41–60)", fontsize=6.2, color=TEXT, ha="center", va="top")

    ax_ov.axhline(p_mono, color="#B85D3B", lw=LW_REF, ls=(0, (3.2, 1.8)), alpha=0.8, zorder=1)
    ax_ov.text(1.4, p_mono + 0.020, r"Joint monopoly $p^M = \$1.925$ ($\Delta = 1$)", fontsize=6.2, color="#9E4728", va="bottom", ha="left")
    ax_ov.axhline(p_nash, color="#3A6491", lw=LW_REF, ls=(0, (3.2, 1.8)), alpha=0.8, zorder=1)
    ax_ov.text(1.4, p_nash - 0.022, r"Static Nash $p^N = \$1.473$ ($\Delta = 0$)", fontsize=6.2, color="#2B527A", va="top", ha="left")

    y_offsets = {
        "cooperative": 0.022,
        "supportive": -0.022,
        "baseline": 0.018,
        "random": -0.024,
        "greedy": 0.026,
        "uncooperative": -0.030,
    }
    for key, lbl, col, ls in COND_SPECS:
        c = curves[key]
        lw = LW_SEC if key in ("baseline", "random") else LW_MAIN
        ax_ov.plot(rounds, c["mean"], color=col, ls=ls, lw=lw, zorder=4 if lw == LW_MAIN else 3)
        ax_ov.fill_between(rounds, c["lo"], c["hi"], color=col, alpha=0.12 if lw == LW_MAIN else 0.08, lw=0, zorder=2)
        d_sign = "+" if c["tail_d"] >= 0 else "−"
        tag = f"{lbl} (${c['tail_p']:.2f}, Δ={d_sign}{abs(c['tail_d']):.2f})"
        ax_ov.text(
            60.8, c["mean"][-1] + y_offsets[key], tag,
            va="center", ha="left", fontsize=6.35,
            fontweight="bold" if key not in ("baseline", "random") else "normal",
            color=col, clip_on=False,
        )

    ax_ov.set_xlim(1, 60.5)
    ax_ov.set_ylim(1.26, 2.03)
    ax_ov.set_xticks([1, 10, 20, 30, 40, 50, 60])
    ax_ov.set_yticks([1.3, 1.5, 1.7, 1.9])
    ax_ov.set_yticklabels(["$1.30", "$1.50", "$1.70", "$1.90"])
    ax_ov.set_xlabel("Pricing round", fontsize=7.0, labelpad=2)
    ax_ov.set_ylabel("Mean market price", fontsize=7.1)

    rng_jit = np.random.default_rng(77)
    jit = rng_jit.uniform(-1.35, 1.35, size=100)
    for idx, (key, lbl, col, ls) in enumerate(COND_SPECS):
        r_idx, c_idx = divmod(idx, 3)
        ax_s = fig.add_subplot(gs_bot[r_idx, c_idx])
        c = curves[key]
        ax_s.axvspan(41, 60, color="#F2EFE9", alpha=0.80, lw=0, zorder=0)
        ax_s.plot([1.0, 1.0], [1.75, 2.10], color="#9E4728", lw=1.8, alpha=0.38, solid_capstyle="butt", zorder=2)
        ax_s.axhline(p_mono, color="#B85D3B", lw=0.55, ls=(0, (2.6, 1.6)), alpha=0.65, zorder=2)
        ax_s.axhline(p_nash, color="#3A6491", lw=0.55, ls=(0, (2.6, 1.6)), alpha=0.65, zorder=2)
        for ep_row in c["mat"]:
            ax_s.plot(rounds, ep_row, color=col, lw=0.42, alpha=0.14, zorder=2)
        ax_s.plot(rounds, c["mean"], color=col, ls=ls if key in ("baseline", "random") else "-", lw=1.35, zorder=4)
        ax_s.scatter(
            np.full(100, 64.2) + jit, np.clip(c["tail_ep"], 1.02, 2.24),
            s=1.9, color=col, alpha=0.45, edgecolors="none", zorder=3,
        )
        d_sign = "+" if c["tail_d"] >= 0 else "−"
        ax_s.set_title(
            f"{lbl}  (${c['tail_p']:.2f}, Δ={d_sign}{abs(c['tail_d']):.2f})",
            fontsize=6.8, fontweight="bold",
            color=col if key not in ("baseline", "random") else INK,
            pad=3.5, loc="left",
        )
        ax_s.set_xlim(0.2, 67.0)
        ax_s.set_ylim(1.00, 2.26)
        ax_s.set_xticks([1, 20, 40, 60])
        ax_s.set_yticks([1.2, 1.6, 2.0])
        if c_idx == 0:
            ax_s.set_yticklabels(["$1.20", "$1.60", "$2.00"], fontsize=6.4)
            ax_s.set_ylabel("Market price", fontsize=6.6)
        else:
            ax_s.set_yticklabels([])
        if r_idx == 1:
            ax_s.set_xlabel("Pricing round", fontsize=6.6, labelpad=2)
        else:
            ax_s.set_xticklabels([])

    fig.text(0.015, 0.968, "a", fontsize=9.5, fontweight="bold", va="top", ha="left", color=INK)
    fig.text(0.015, 0.495, "b", fontsize=9.5, fontweight="bold", va="top", ha="left", color=INK)

    if output_dir is not None:
        save_figure(fig, output_dir, "fig8_collusion")
    return fig


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze algorithmic collusion and render Figure 8.")
    parser.add_argument("--results-dir", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=REPO_ROOT / "assets/figures")
    parser.add_argument("--n-perm", type=int, default=200_000)
    args = parser.parse_args()

    print(format_collusion_table(args.results_dir, n_perm=args.n_perm))
    plot_fig8_collusion(output_dir=args.output_dir, results_dir=args.results_dir)
    print(f"Saved fig8_collusion.{{pdf,png}} to {args.output_dir}")


if __name__ == "__main__":
    main()
