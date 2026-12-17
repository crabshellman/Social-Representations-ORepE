"""Run PCA on the 170 ORepE social-trait vectors and compare with NRC VAD norms (Sec. 3.1.2)."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

from orepe import BENCHMARKS_DIR, TraitDirectionBank, load_models
from orepe.stats import bootstrap_statistic_ci, spearman_corr

DEFAULT_NRC_CSV = BENCHMARKS_DIR / "social_geometry/nrc_vad_traits.csv"


def compute_trait_pca(
    vectors: np.ndarray,
    traits: list[str],
    *,
    n_components: int = 40,
) -> tuple[np.ndarray, np.ndarray]:
    """Run SVD-based PCA matching the paper's Section 3.1.2 / Appendix E geometry analysis.

    Centers the aggregated 170-trait gradient matrix ``vectors`` across traits, performs SVD
    on the centered matrix to obtain explained variance ratios ``s^2 / sum(s^2)``, and
    projects the unit-normalized centered trait vectors onto the top ``n_components``
    principal axes to obtain per-trait cosine coordinates.

    Sign orientation:
      - If ``n_components >= 1`` and ``"supportive"`` is present, PC1 is oriented so
        ``cosines["supportive", 0] >= 0`` (positive valence).
      - If ``n_components >= 2`` and ``"authoritative"`` is present, PC2 is oriented so
        ``cosines["authoritative", 1] >= 0`` (high dominance).
    """
    X = np.asarray(vectors, dtype=np.float64)
    if X.ndim != 2 or X.shape[0] < 2:
        raise ValueError(f"Expected 2D matrix with at least 2 traits, got shape {X.shape}.")
    if len(traits) != X.shape[0]:
        raise ValueError(f"traits length ({len(traits)}) != vectors rows ({X.shape[0]}).")
    if not np.isfinite(X).all():
        raise ValueError("PCA input vectors contain non-finite values.")
    if n_components < 1:
        raise ValueError(f"n_components must be >= 1, got {n_components}.")

    X_centered = X - X.mean(axis=0, keepdims=True)
    _, singular_values, vt = np.linalg.svd(X_centered, full_matrices=False)
    s2 = singular_values ** 2
    total = float(s2.sum())
    if total <= 0.0:
        raise ValueError("Centered trait matrix has zero total variance.")
    evr = s2 / total

    centered_norms = np.linalg.norm(X_centered, axis=1, keepdims=True)
    if np.any(centered_norms <= 0.0):
        raise ValueError("At least one centered trait vector has zero norm.")
    X_unit_centered = X_centered / centered_norms

    k = min(n_components, vt.shape[0])
    components = vt[:k]  # (k, D), unit-norm rows
    cosines = X_unit_centered @ components.T  # (N_traits, k)

    if k >= 1 and "supportive" in traits and cosines[traits.index("supportive"), 0] < 0:
        cosines[:, 0] *= -1.0
    if k >= 2 and "authoritative" in traits and cosines[traits.index("authoritative"), 1] < 0:
        cosines[:, 1] *= -1.0

    return cosines.astype(np.float32), evr.astype(np.float32)


def load_nrc_vad_ratings(
    traits: list[str],
    lexicon_path: Path | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Load local human valence and dominance ratings from NRC VAD Lexicon v2.1."""
    path = lexicon_path or DEFAULT_NRC_CSV
    if not path.is_file():
        raise FileNotFoundError(
            f"Local NRC VAD CSV not found at {path}. The NRC VAD v2.1 lexicon is not "
            "redistributed with this repository; obtain NRC-VAD-Lexicon-v2.1.tsv from "
            "https://saifmohammad.com/WebPages/nrc-vad.html and run:\n"
            "  python -m experiments.social_geometry.prepare_nrc_vad --nrc-tsv /path/to/NRC-VAD-Lexicon-v2.1.tsv"
        )
    lookup: dict[str, tuple[float, float]] = {}
    with path.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            lookup[row["trait"]] = (float(row["valence"]), float(row["dominance"]))

    valence = np.array([lookup[t][0] if t in lookup else np.nan for t in traits], dtype=np.float64)
    dominance = np.array([lookup[t][1] if t in lookup else np.nan for t in traits], dtype=np.float64)
    return valence, dominance


def evaluate_lexicon_alignment(
    traits: list[str],
    cosines: np.ndarray,
    *,
    lexicon_path: Path | None = None,
    n_boot: int = 2000,
) -> dict[str, tuple[float, float, float, int]]:
    """Compute Spearman correlations of PC1 with valence and partial PC2 with dominance."""
    valence, dominance = load_nrc_vad_ratings(traits, lexicon_path=lexicon_path)
    mask = np.isfinite(valence) & np.isfinite(dominance)
    n = int(mask.sum())
    c_m = cosines[mask]
    v_m = valence[mask]
    d_m = dominance[mask]

    out: dict[str, tuple[float, float, float, int]] = {}
    for metric, fn in (
        ("valence", lambda idx: spearman_corr(c_m[idx, 0], v_m[idx])),
        ("dominance_raw", lambda idx: spearman_corr(c_m[idx, 1], d_m[idx])),
        ("dominance_partial", lambda idx: spearman_corr(c_m[idx, 1], d_m[idx], control=v_m[idx])),
    ):
        pt, lo, hi = bootstrap_statistic_ci(n, fn, n_boot=n_boot, seed=0)
        out[metric] = (pt, lo, hi, n)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Compute PCA geometry from 170-trait ORepE banks.")
    parser.add_argument("--assets-dir", type=Path, default=None)
    parser.add_argument("--lexicon-csv", type=Path, default=DEFAULT_NRC_CSV)
    parser.add_argument(
        "--unit-vectors",
        action="store_true",
        help="Run sensitivity PCA on unit-normalized directions instead of raw aggregated gradients.",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    models = load_models()
    payload: dict[str, np.ndarray] = {}
    traits_ref: list[str] | None = None
    has_lexicon = args.lexicon_csv.is_file()

    for model_key, spec in models.items():
        bank = TraitDirectionBank.from_release_assets(
            model_key, method="orepe", assets_dir=args.assets_dir
        )
        layer = int(spec.paper_layers["geometry_layer"])
        mat = bank.layer_matrix(layer, unnormalized=not args.unit_vectors)
        cosines, evr = compute_trait_pca(mat, bank.traits)
        if traits_ref is None:
            traits_ref = bank.traits
            payload["traits"] = np.asarray(traits_ref)
        elif bank.traits != traits_ref:
            raise ValueError(f"Trait list mismatch across models for {model_key}.")

        tag = model_key.replace(".", "_").replace("-", "_")
        payload[f"layer_{tag}"] = np.asarray(layer, dtype=np.int32)
        payload[f"cosines_{tag}"] = cosines
        payload[f"evr_{tag}"] = evr
        k70 = int(np.searchsorted(np.cumsum(evr), 0.70) + 1)
        if has_lexicon:
            stats = evaluate_lexicon_alignment(
                bank.traits, cosines, lexicon_path=args.lexicon_csv
            )
            lex_msg = (
                f" | PC1-valence rho={stats['valence'][0]:.2f} | "
                f"PC2-dominance partial rho={stats['dominance_partial'][0]:.2f}"
            )
        else:
            lex_msg = " | (local NRC VAD CSV not present; skipped lexicon correlation)"
        print(
            f"  {spec.short_name:8s} (L{layer:02d}) | PC1 EVR={evr[0]*100:.2f}% | "
            f"70% var={k70} PCs{lex_msg}"
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, **payload)
    print(f"Saved PCA geometry results to {args.output}")


if __name__ == "__main__":
    main()
