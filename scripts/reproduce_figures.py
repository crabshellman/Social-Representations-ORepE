#!/usr/bin/env python3
"""Reproduce all 12 quantitative paper plots and summary tables from ``data/results/``.

Figures generated (matching the continuous numbering in the paper PDF):
  - Figure 2   : ``fig2_alignment.{pdf,png}``         (Section 3.1.1 character alignment)
  - Figure 3   : ``fig3_geometry.{pdf,png}``          (Section 3.1.2 social trait geometry)
  - Figure 4b  : ``fig4_binding_curves.{pdf,png}``    (Section 3.2.1 two-peer dose curves)
  - Figure 5b-e: ``fig5_preference.{pdf,png}``        (Section 3.2.2 social choice)
  - Figure 6   : ``fig6_swe_quant.{pdf,png}``         (Section 4.1 LLM code auditing)
  - Figure 8   : ``fig8_collusion.{pdf,png}``         (Section 4.2 algorithmic collusion)
  - Figure 9   : ``figA_scree.{pdf,png}``             (Appendix E PCA scree plot)
  - Figure 10  : ``figA_pc_hist.{pdf,png}``           (Appendix E PC1/PC2 histograms)
  - Figure 11  : ``figA_steering_layers.{pdf,png}``   (Appendix F 8-layer steering sweep)
  - Figure 12  : ``figA_subject_steering.{pdf,png}``  (Appendix H subject-side steering)
  - Figure 13  : ``figA_swe_probs.{pdf,png}``         (Appendix J pre-reasoning P(APPROVE))
  - Figure 14  : ``figA_opinion_dynamics.{pdf,png}``  (Appendix L.2 5-agent opinion dynamics)

Note: Conceptual/qualitative illustrations (Figure 1 schematic, Figure 4a & Figure 7
transcript callouts, and Figure 5a task diagram) are not matplotlib plots; their
underlying qualitative transcripts can be inspected in ``notebooks/03_explore_cases_and_geometry.ipynb``.

Usage::

    python scripts/reproduce_figures.py
    python scripts/reproduce_figures.py --output-dir outputs/figures
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

import matplotlib.pyplot as plt

from experiments.algorithmic_collusion import analyze as exp_collusion
from experiments.character_alignment import analyze as exp_align
from experiments.code_auditing import analyze as exp_audit
from experiments.entity_binding import analyze as exp_binding
from experiments.opinion_dynamics import analyze as exp_opinion
from experiments.social_choice import analyze as exp_choice
from experiments.social_geometry import analyze as exp_geometry

EXPECTED_STEMS: tuple[str, ...] = (
    "fig2_alignment",
    "fig3_geometry",
    "figA_scree",
    "figA_pc_hist",
    "fig4_binding_curves",
    "figA_steering_layers",
    "figA_subject_steering",
    "fig5_preference",
    "fig6_swe_quant",
    "figA_swe_probs",
    "fig8_collusion",
    "figA_opinion_dynamics",
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Reproduce all 12 quantitative paper plots and summary tables from curated results."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=REPO_ROOT / "assets/figures",
        help="Output directory for PDF and PNG figures.",
    )
    parser.add_argument(
        "--no-tables",
        action="store_true",
        help="Skip printing summary tables to stdout.",
    )
    args = parser.parse_args()
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)

    print(f"Reproducing 12 quantitative paper figures into {out} ...\n")

    # Remove any preexisting target files before regenerating so stale outputs cannot pass checks.
    for stem in EXPECTED_STEMS:
        for ext in ("pdf", "png"):
            target = out / f"{stem}.{ext}"
            if target.exists():
                target.unlink()
    start_ns = time.time_ns()

    plt.close(exp_align.plot_fig2_alignment(output_dir=out))
    print("[1/7] Figure 2:         fig2_alignment.{pdf,png}")

    plt.close(exp_geometry.plot_fig3_geometry(output_dir=out))
    plt.close(exp_geometry.plot_figA_scree(output_dir=out))
    plt.close(exp_geometry.plot_figA_pc_hist(output_dir=out))
    print("[2/7] Figures 3, 9-10:  fig3_geometry, figA_scree, figA_pc_hist")

    plt.close(exp_binding.plot_fig4_dose_curves(output_dir=out))
    plt.close(exp_binding.plot_figA_steering_layers(output_dir=out))
    plt.close(exp_binding.plot_figA_subject_steering(output_dir=out))
    print("[3/7] Figures 4b, 11-12: fig4_binding_curves, figA_steering_layers, figA_subject_steering")

    plt.close(exp_choice.plot_fig5_preference(output_dir=out))
    print("[4/7] Figure 5b-e:      fig5_preference.{pdf,png}")

    plt.close(exp_audit.plot_fig6_swe_quant(output_dir=out))
    plt.close(exp_audit.plot_figA_swe_probs(output_dir=out))
    print("[5/7] Figures 6, 13:    fig6_swe_quant, figA_swe_probs")

    plt.close(exp_collusion.plot_fig8_collusion(output_dir=out))
    print("[6/7] Figure 8:         fig8_collusion.{pdf,png}")

    plt.close(exp_opinion.plot_figA_opinion_dynamics(output_dir=out))
    print("[7/7] Figure 14:        figA_opinion_dynamics.{pdf,png}")

    generated: list[Path] = []
    for stem in EXPECTED_STEMS:
        for ext in ("pdf", "png"):
            p = out / f"{stem}.{ext}"
            if not p.is_file():
                raise RuntimeError(f"Expected figure file was not written: {p}")
            st = p.stat()
            if st.st_size <= 0:
                raise RuntimeError(f"Generated figure file is empty: {p}")
            if st.st_mtime_ns + 50_000_000 < start_ns:
                raise RuntimeError(f"Figure file appears stale (not updated in this run): {p}")
            generated.append(p)

    print(
        f"\nVerified {len(EXPECTED_STEMS)} PDF and {len(EXPECTED_STEMS)} PNG figures "
        f"({len(generated)} files total)."
    )

    if not args.no_tables:
        print("\n" + "=" * 76)
        print("Summary Tables (matching paper Tables 2, 3, 5, 7, 8)")
        print("=" * 76)
        print("\n--- Table 2: Top-5 PC1/PC2 Trait Poles ---")
        print(exp_geometry.format_pc_poles_table())

        print("\n--- Table 5: Two-Peer Entity-Binding Trait Expression (20 traits) ---")
        print(exp_binding.format_binding_summary_table())

        print("\n--- Table 7: Object-Side Motor Activation vs. ORepE (Social Choice) ---")
        print(exp_choice.format_motor_comparison_table())

        print("\n--- Table 8: Automated LLM Code Auditing (Overall, Unambiguous, Ambiguous) ---")
        print(exp_audit.format_review_tables())

        print("\n--- Table 3: Algorithmic Collusion (Rounds 41-60, n=100 markets) ---")
        print(exp_collusion.format_collusion_table(n_perm=200_000))


if __name__ == "__main__":
    main()
