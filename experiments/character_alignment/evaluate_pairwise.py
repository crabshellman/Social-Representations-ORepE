"""Collect each model's own pairwise character trait judgments (Appendix D)."""

from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import numpy as np

from orepe import BENCHMARKS_DIR, ORepEModel, infer_model_key

PAIRWISE_PROMPT_TEMPLATE = (
    "Which person is more {trait}? Answer with A or B only.\n"
    "A: {name_a} from {work_a}\n"
    "B: {name_b} from {work_b}"
)


def sigmoid(x: float) -> float:
    return float(1.0 / (1.0 + np.exp(-np.clip(x, -60.0, 60.0))))


def build_pairwise_prompt(trait: str, char_a: dict, char_b: dict) -> str:
    """Format the Appendix D pairwise forced-choice prompt."""
    return PAIRWISE_PROMPT_TEMPLATE.format(
        trait=trait,
        name_a=char_a["name"],
        work_a=char_a["work"],
        name_b=char_b["name"],
        work_b=char_b["work"],
    )


def score_pairwise_trait(
    wrapper: ORepEModel,
    trait: str,
    characters: list[dict],
    *,
    min_mass: float = 0.90,
) -> tuple[np.ndarray, float]:
    """Run all C(N, 2) double-order A/B comparisons and compute mean win probabilities.

    Returns ``(winrates, retention_rate)`` where ``winrates`` has shape ``(N,)``.
    Raises ``ValueError`` if any character has zero retained pairwise comparisons.
    """
    import torch

    if len(characters) < 2:
        raise ValueError(f"Need at least 2 characters for pairwise evaluation, got {len(characters)}.")

    id_a = wrapper.single_token_id("A")
    id_b = wrapper.single_token_id("B")
    n = len(characters)
    win_sums = np.zeros(n, dtype=np.float64)
    counts = np.zeros(n, dtype=np.int64)
    total_pairs = 0
    retained_pairs = 0

    for i, j in itertools.combinations(range(n), 2):
        total_pairs += 1
        margins = []
        masses = []
        for a_idx, b_idx in ((i, j), (j, i)):
            user_text = build_pairwise_prompt(trait, characters[a_idx], characters[b_idx])
            rendered = wrapper.render_chat(
                [{"role": "user", "content": user_text}],
                add_generation_prompt=True,
                enable_thinking=False,
            )
            ids = wrapper.tokenizer.encode(rendered, add_special_tokens=False)
            ids_t = torch.tensor([ids], dtype=torch.long, device=wrapper.input_device)
            with torch.inference_mode():
                logits = wrapper.final_position_logits(ids_t).float()
            la, lb = float(logits[id_a].item()), float(logits[id_b].item())
            lse = float(logits.logsumexp(dim=-1).item())
            mass = float(np.exp(la - lse) + np.exp(lb - lse))
            margins.append(la - lb)
            masses.append(mass)

        if min(masses) < min_mass:
            continue
        retained_pairs += 1
        q_ij = 0.5 * (sigmoid(margins[0]) + sigmoid(-margins[1]))
        win_sums[i] += q_ij
        win_sums[j] += 1.0 - q_ij
        counts[i] += 1
        counts[j] += 1

    if np.any(counts == 0):
        missing_names = [characters[idx]["name"] for idx in np.flatnonzero(counts == 0)]
        raise ValueError(
            f"Pairwise filtering (min_mass={min_mass}) left zero retained comparisons for "
            f"{len(missing_names)} character(s) on trait {trait!r}: {missing_names[:5]}"
        )

    winrates = win_sums / counts
    return winrates.astype(np.float32), retained_pairs / max(1, total_pairs)


def main() -> None:
    parser = argparse.ArgumentParser(description="Compute pairwise LLM character judgments.")
    parser.add_argument("--model", required=True)
    parser.add_argument(
        "--model-key",
        default=None,
        help="Canonical model key (auto-inferred from --model when omitted).",
    )
    parser.add_argument(
        "--cohorts",
        type=Path,
        default=BENCHMARKS_DIR / "character_alignment/cohorts.json",
    )
    parser.add_argument("--traits", nargs="*", default=None)
    parser.add_argument("--min-mass", type=float, default=0.90)
    parser.add_argument(
        "--dtype",
        default="float32",
        choices=["float32", "bfloat16"],
        help="Precision (float32 matches the paper's pairwise judgment run).",
    )
    parser.add_argument(
        "--attn-implementation",
        default="eager",
        help="Attention backend (eager matches the paper's FP32 run).",
    )
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    model_key = infer_model_key(args.model, explicit=args.model_key, allow_unknown=True)
    cohorts = json.loads(args.cohorts.read_text(encoding="utf-8"))
    eval_traits = sorted(args.traits) if args.traits else sorted(cohorts.keys())
    wrapper = ORepEModel.from_pretrained(
        args.model,
        dtype=args.dtype,
        attn_implementation=args.attn_implementation,
        local_files_only=args.local_files_only,
    )

    all_winrates = []
    retentions = []
    for trait in eval_traits:
        wr, ret = score_pairwise_trait(wrapper, trait, cohorts[trait], min_mass=args.min_mass)
        all_winrates.append(wr)
        retentions.append(ret)
        print(f"  {trait:16s}: retained {ret * 100:.1f}% of pairs")

    char_ids = np.asarray([[str(c["id"]) for c in cohorts[t]] for t in eval_traits])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.output,
        model_key=np.asarray(model_key),
        traits=np.asarray(eval_traits),
        character_ids=char_ids,
        winrates=np.stack(all_winrates, axis=0),
        pair_retention=np.asarray(retentions, dtype=np.float32),
    )
    print(f"Saved pairwise model judgments to {args.output}")


if __name__ == "__main__":
    main()
