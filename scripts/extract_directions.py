#!/usr/bin/env python3
"""Extract 170 social-trait directions via ORepE or activation baselines (Section 2).

Hardware note
-------------
Full FP32 gradient extraction on 24B–70B checkpoints requires multi-GPU sharding
(``device_map="auto"``; e.g., ~108 GB weights alone for Qwen 3.5 27B in FP32, or
~54 GB in BF16). Per-trait streaming collapses each completed trait into a single
``(L, D)`` float64 vector and frees its topic bins immediately (~1.3 GiB during
per-trait streaming including active topic buffers, and <3 GiB peak aggregator host
RAM during centered bank finalization even for Llama 3.3 70B), with optional
protocol-fingerprinted per-trait checkpoints via ``--checkpoint-dir``.

Examples
--------
Reproduce the exact paper ORepE bank using the released retention manifest::

    python scripts/extract_directions.py \\
        --model Qwen/Qwen3.5-27B \\
        --stories-dir release_assets/datasets/social_trait_stories/traits \\
        --retained-ids release_assets/directions/qwen3.5-27b/retained_story_ids.json \\
        --method orepe \\
        --checkpoint-dir outputs/qwen_orepe_ckpt \\
        --output outputs/qwen_orepe.npz

Extract ORepE directions for a subset of traits::

    python scripts/extract_directions.py \\
        --model Qwen/Qwen3.5-27B \\
        --stories-dir release_assets/datasets/social_trait_stories/traits \\
        --traits helpful competent warm cold \\
        --method orepe \\
        --output outputs/qwen_orepe_subset.npz

Extract Evidence activation or Motor activation baselines (full 170 traits required
for cross-trait centering unless ``--centering-mean`` or ``--allow-subset-centering``
is passed)::

    python scripts/extract_directions.py \\
        --model Qwen/Qwen3.5-27B \\
        --stories-dir release_assets/datasets/social_trait_stories/traits \\
        --retained-ids release_assets/directions/qwen3.5-27b/retained_story_ids.json \\
        --method evidence_activation \\
        --output outputs/qwen_evidence_activation.npz
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Iterator

import numpy as np

_SRC = Path(__file__).resolve().parents[1] / "src"
if _SRC.is_dir() and str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from orepe import (
    ORepEModel,
    extract_trait_bank,
    infer_model_key,
    load_retained_story_ids,
    load_topics,
    load_trait_names,
)


def resolve_story_files(stories_dir: Path, traits: list[str] | None = None) -> list[Path]:
    """Validate story directory and return ordered per-trait JSONL paths before model loading."""
    if not stories_dir.is_dir():
        raise FileNotFoundError(f"Stories directory does not exist: {stories_dir}")
    if traits:
        if len(set(traits)) != len(traits):
            raise ValueError("Duplicate trait names passed to --traits.")
        files = [stories_dir / f"{trait}.jsonl" for trait in traits]
        missing = [str(p) for p in files if not p.is_file()]
        if missing:
            raise FileNotFoundError(f"Missing trait story file(s): {', '.join(missing)}")
    else:
        files = sorted(stories_dir.glob("*.jsonl"))
        if not files:
            raise FileNotFoundError(f"No .jsonl story files found in {stories_dir}")
    return files


def iter_story_records(
    story_files: list[Path],
    max_stories_per_trait: int | None = None,
) -> Iterator[dict]:
    """Stream clean story JSONL records from validated trait files."""
    if max_stories_per_trait is not None and max_stories_per_trait <= 0:
        raise ValueError(f"max_stories_per_trait must be positive, got {max_stories_per_trait}.")
    for path in story_files:
        count = 0
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                yield json.loads(line)
                count += 1
                if max_stories_per_trait is not None and count >= max_stories_per_trait:
                    break


def load_retained_ids(path: Path, *, expected_model_key: str | None = None) -> set[str]:
    """Load and validate an explicit story-ID retention manifest."""
    return load_retained_story_ids(path, expected_model_key=expected_model_key)


def load_centering_mean(path: Path) -> np.ndarray:
    """Load a precomputed ``(L, D)`` cross-trait centering mean from a ``.npz`` or ``.npy`` file."""
    if not path.is_file():
        raise FileNotFoundError(f"Centering mean file not found: {path}")
    if path.suffix == ".npy":
        return np.asarray(np.load(path, allow_pickle=False), dtype=np.float64)
    with np.load(path, allow_pickle=False) as z:
        for key in ("centering_mean", "mean"):
            if key in z.files:
                return np.asarray(z[key], dtype=np.float64)
        raise KeyError(
            f"Centering mean archive {path} must contain 'centering_mean' or 'mean' (found {z.files})."
        )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Extract ORepE or baseline social-trait directions from stories."
    )
    parser.add_argument(
        "--model",
        required=True,
        help="HuggingFace model ID or local checkpoint path (e.g., Qwen/Qwen3.5-27B).",
    )
    parser.add_argument(
        "--model-key",
        default=None,
        help="Canonical model key stored in bank metadata (auto-inferred when omitted).",
    )
    parser.add_argument(
        "--stories-dir",
        type=Path,
        required=True,
        help="Directory containing per-trait JSONL story files.",
    )
    parser.add_argument(
        "--traits",
        nargs="*",
        default=None,
        help="Optional subset of trait names to extract (defaults to all 170 paper traits).",
    )
    parser.add_argument(
        "--max-stories-per-trait",
        type=int,
        default=None,
        help="Optional positive cap on stories per trait (for quick smoke tests).",
    )
    parser.add_argument(
        "--method",
        choices=["orepe", "evidence_activation", "motor_activation"],
        default="orepe",
        help="Direction extraction method (default: orepe).",
    )
    parser.add_argument(
        "--min-mass",
        type=float,
        default=0.80,
        help="Minimum p(yes) + p(no) probability mass required in both answer orders.",
    )
    parser.add_argument(
        "--retained-ids",
        type=Path,
        default=None,
        help="Optional JSON manifest of exact retained story IDs (overrides online sign/mass filter).",
    )
    parser.add_argument(
        "--agreement-traits",
        nargs="*",
        default=None,
        help=(
            "Explicit subset of traits enforcing answer-order sign agreement. "
            "When omitted (and --uniform-agreement is unset), automatically uses Qwen's "
            "archived 3-trait exception for qwen3.5-27b and uniform agreement for Mistral/Llama."
        ),
    )
    parser.add_argument(
        "--uniform-agreement",
        action="store_true",
        help="Enforce answer-order sign agreement uniformly on all traits (overrides Qwen historical exception).",
    )
    parser.add_argument(
        "--centering-mean",
        type=Path,
        default=None,
        help="Optional .npz/.npy holding precomputed (L, D) cross-trait centering mean for subset baseline runs.",
    )
    parser.add_argument(
        "--allow-subset-centering",
        action="store_true",
        help="Allow activation-baseline centering on fewer than 170 traits (not comparable to paper banks).",
    )
    parser.add_argument(
        "--allow-partial-topics",
        action="store_true",
        help="Disable the 100-topic completeness check (for custom or downsampled story sets).",
    )
    parser.add_argument(
        "--checkpoint-dir",
        type=Path,
        default=None,
        help="Optional directory for resumable per-trait .npz checkpoints.",
    )
    parser.add_argument(
        "--dtype",
        default="float32",
        choices=["float32", "bfloat16"],
        help="Model precision (float32 matches the paper's exact gradient extraction).",
    )
    parser.add_argument(
        "--attn-implementation",
        default="eager",
        help="Attention backend (eager matches the paper's exact float32 extraction).",
    )
    parser.add_argument(
        "--local-files-only",
        action="store_true",
        help="Load model weights from local HuggingFace cache only.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Destination path for the saved .npz direction bank.",
    )
    args = parser.parse_args()

    # Validate all inputs BEFORE expensive model loading.
    if args.max_stories_per_trait is not None and args.max_stories_per_trait <= 0:
        raise ValueError(f"--max-stories-per-trait must be positive, got {args.max_stories_per_trait}.")
    if not (0.0 < args.min_mass <= 1.0):
        raise ValueError(f"--min-mass must lie in (0, 1], got {args.min_mass}.")
    if args.agreement_traits is not None and args.uniform_agreement:
        raise ValueError("Cannot pass both --agreement-traits and --uniform-agreement.")

    model_key = infer_model_key(args.model, explicit=args.model_key, allow_unknown=True)
    story_files = resolve_story_files(args.stories_dir, traits=args.traits)
    canonical_traits = load_trait_names()
    canonical_topics = [t["id"] for t in load_topics()]
    selected_trait_names = [p.stem for p in story_files]

    full_paper_mode = (
        args.traits is None
        and args.max_stories_per_trait is None
        and not args.allow_partial_topics
    )
    if full_paper_mode:
        missing_files = sorted(set(canonical_traits) - set(selected_trait_names))
        if missing_files:
            raise ValueError(
                f"Full paper extraction requires all {len(canonical_traits)} trait files; "
                f"missing {len(missing_files)} (e.g., {missing_files[:5]}). "
                "Pass --traits explicitly for a partial extraction."
            )
        extra_files = sorted(set(selected_trait_names) - set(canonical_traits))
        if extra_files:
            raise ValueError(
                f"Unexpected non-canonical trait JSONL file(s) in {args.stories_dir}: {extra_files[:5]}."
            )
        # Validate exact 170 x 100 x 12 = 204,000 paper story corpus before loading the model
        canonical_topic_set = set(canonical_topics)
        seen_ids: set[str] = set()
        for fp in story_files:
            expected_trait = fp.stem
            topic_counts: dict[str, int] = {}
            inst_counts: dict[int, int] = {}
            n_rows = 0
            with fp.open("r", encoding="utf-8") as fin:
                for line in fin:
                    line = line.strip()
                    if not line:
                        continue
                    rec = json.loads(line)
                    sid = str(rec["id"])
                    if sid in seen_ids:
                        raise ValueError(f"Duplicate story_id {sid!r} in {fp}.")
                    seen_ids.add(sid)
                    if str(rec["trait"]) != expected_trait:
                        raise ValueError(
                            f"Trait file {fp.name} contains record for trait {rec['trait']!r}."
                        )
                    tid = str(rec["topic_id"])
                    topic_counts[tid] = topic_counts.get(tid, 0) + 1
                    idx = int(rec["instruction_idx"])
                    inst_counts[idx] = inst_counts.get(idx, 0) + 1
                    n_rows += 1
            if (
                n_rows != 1200
                or set(topic_counts.keys()) != canonical_topic_set
                or any(c != 12 for c in topic_counts.values())
                or inst_counts != {0: 240, 1: 240, 2: 240, 3: 240, 4: 240}
            ):
                raise ValueError(
                    f"Full paper extraction requires the complete 170 x 100 x 12 (204,000-story) "
                    f"corpus with 12 stories/topic and 240 stories/instruction_idx per trait; "
                    f"{fp.name} has {n_rows} stories across {len(topic_counts)} topics. "
                    "Pass --allow-partial-topics, --traits, or --max-stories-per-trait for "
                    "exploratory/subset corpora."
                )

    centering_mean = load_centering_mean(args.centering_mean) if args.centering_mean is not None else None
    if args.method in ("evidence_activation", "motor_activation") and centering_mean is None:
        if set(selected_trait_names) != set(canonical_traits):
            if not args.allow_subset_centering:
                raise ValueError(
                    f"Method {args.method!r} requires all 170 canonical traits for paper-faithful "
                    f"cross-trait centering (got {len(selected_trait_names)} traits). "
                    "Supply all 170 traits, pass --centering-mean, or pass --allow-subset-centering "
                    "for exploratory subset runs."
                )
            if len(selected_trait_names) < 2:
                raise ValueError(
                    f"Method {args.method!r} requires at least 2 traits for cross-trait centering."
                )

    retained_ids = (
        load_retained_story_ids(args.retained_ids, expected_model_key=model_key)
        if args.retained_ids is not None
        else None
    )

    expected_traits = canonical_traits if full_paper_mode else selected_trait_names
    expected_topics = canonical_topics if full_paper_mode else None

    wrapper = ORepEModel.from_pretrained(
        args.model,
        dtype=args.dtype,
        attn_implementation=args.attn_implementation,
        local_files_only=args.local_files_only,
    )
    stories = iter_story_records(story_files, max_stories_per_trait=args.max_stories_per_trait)
    bank = extract_trait_bank(
        wrapper,
        stories,
        method=args.method,
        model_key=model_key,
        min_mass=args.min_mass,
        expected_traits=expected_traits,
        expected_topics=expected_topics,
        agreement_traits=set(args.agreement_traits) if args.agreement_traits is not None else None,
        uniform_agreement=args.uniform_agreement,
        retained_ids=retained_ids,
        strict_retained_ids=full_paper_mode,
        centering_mean=centering_mean,
        allow_subset_centering=args.allow_subset_centering,
        grouped_by_trait=True,
        checkpoint_dir=args.checkpoint_dir,
        protocol_tag=f"model={args.model}|dtype={args.dtype}|attn={args.attn_implementation}",
    )
    dest = bank.save(args.output)
    print(
        f"Saved {args.method} direction bank to {dest} "
        f"(model={model_key}, layers={len(bank.layers)}, traits={len(bank.traits)}, "
        f"hidden={bank.hidden_size})."
    )


if __name__ == "__main__":
    main()
