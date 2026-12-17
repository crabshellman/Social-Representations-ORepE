"""Evaluate ORepE character trait readouts against human ratings and model judgments (Sec. 3.1.1)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from orepe import BENCHMARKS_DIR, ORepEModel, TraitDirectionBank, infer_model_key, read_entity_scores

USER_PROMPT_TEMPLATE = "{name} is a character in {work}. How {trait} is {pronoun}?"


def build_character_prompt(name: str, work: str, trait: str, pronoun: str) -> str:
    """Format the minimal zero-behavior character prompt (Section 3.1.1 & Appendix D)."""
    return USER_PROMPT_TEMPLATE.format(name=name, work=work, trait=trait, pronoun=pronoun)


def evaluate_character_readouts(
    wrapper: ORepEModel,
    bank: TraitDirectionBank,
    cohorts: dict[str, list[dict]],
    *,
    traits: list[str] | None = None,
) -> tuple[list[str], np.ndarray, np.ndarray]:
    """Read ORepE trait scores at the subject-pronoun token for every character-trait pair.

    Under causal attention, appending an assistant prefix such as ``"In my impression, {pronoun}"``
    does not alter the hidden state at the earlier user-turn subject pronoun.

    Returns
    -------
    trait_list:
        Evaluated trait names (length ``T``).
    scores:
        Float32 array of shape ``(L, T, N_chars)`` holding ``z_c(h_t) = u_c^T h_t``.
    human_ratings:
        Float32 array of shape ``(T, N_chars)`` holding OpenPsychometrics mean human ratings.
    """
    eval_traits = sorted(traits) if traits is not None else sorted(cohorts.keys())
    if not eval_traits:
        raise ValueError("No traits specified for character readout evaluation.")
    missing_traits = [t for t in eval_traits if t not in cohorts]
    if missing_traits:
        raise KeyError(f"Traits missing from cohorts file: {missing_traits}")

    n_layers = len(bank.layers)
    n_chars = len(cohorts[eval_traits[0]])
    for trait in eval_traits:
        if len(cohorts[trait]) != n_chars:
            raise ValueError(
                f"Trait {trait!r} has {len(cohorts[trait])} characters; expected {n_chars}."
            )

    scores = np.empty((n_layers, len(eval_traits), n_chars), dtype=np.float32)
    human_ratings = np.empty((len(eval_traits), n_chars), dtype=np.float32)
    character_ids: list[list[str]] = []

    for ti, trait in enumerate(eval_traits):
        character_ids.append([str(c["id"]) for c in cohorts[trait]])
        for ci, char in enumerate(cohorts[trait]):
            pronoun = char["pronoun"]
            user_text = build_character_prompt(
                name=char["name"],
                work=char["work"],
                trait=trait,
                pronoun=pronoun,
            )
            rendered = wrapper.render_chat(
                [{"role": "user", "content": user_text}],
                add_generation_prompt=True,
                enable_thinking=False,
            )
            _, positions = wrapper.find_entity_positions(
                rendered,
                entity_name=pronoun,
                scope_substring=user_text,
            )
            if not positions:
                raise ValueError(f"Could not locate pronoun {pronoun!r} in {user_text!r}")
            # Read at the final subject pronoun token in the user question
            pronoun_pos = [positions[-1]]
            layer_scores = read_entity_scores(
                wrapper,
                rendered,
                token_positions=pronoun_pos,
                bank=bank,
                layers=bank.layers,
                traits=[trait],
            )
            for li, layer in enumerate(bank.layers):
                scores[li, ti, ci] = float(layer_scores[layer][0])
            human_ratings[ti, ci] = float(char["human_rating"])

    return eval_traits, scores, human_ratings


def compute_layer_correlations(
    scores: np.ndarray,
    reference: np.ndarray,
) -> np.ndarray:
    """Compute per-layer, per-trait Pearson r between ``scores (L, T, N)`` and ``reference (T, N)``."""
    n_layers, n_traits, _ = scores.shape
    corr = np.empty((n_layers, n_traits), dtype=np.float64)
    for li in range(n_layers):
        for ti in range(n_traits):
            x = scores[li, ti].astype(np.float64)
            y = reference[ti].astype(np.float64)
            if not (np.isfinite(x).all() and np.isfinite(y).all()):
                raise ValueError(f"Non-finite values at layer index {li}, trait index {ti}.")
            if np.std(x) == 0.0 or np.std(y) == 0.0:
                raise ValueError(f"Zero variance at layer index {li}, trait index {ti}.")
            corr[li, ti] = float(np.corrcoef(x, y)[0, 1])
    return corr


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate ORepE character trait readouts.")
    parser.add_argument("--model", required=True, help="HF model ID or local path.")
    parser.add_argument(
        "--model-key",
        default=None,
        help="Canonical model key (auto-inferred from --model when omitted).",
    )
    parser.add_argument("--bank", type=Path, default=None, help="Path to direction bank .npz.")
    parser.add_argument(
        "--cohorts",
        type=Path,
        default=BENCHMARKS_DIR / "character_alignment/cohorts.json",
    )
    parser.add_argument("--traits", nargs="*", default=None)
    parser.add_argument(
        "--dtype",
        default="float32",
        choices=["float32", "bfloat16"],
        help="Precision (float32 matches the paper's exact character readout run).",
    )
    parser.add_argument(
        "--attn-implementation",
        default="eager",
        help="Attention backend (eager matches the paper's FP32 run).",
    )
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument(
        "--allow-partial-bank",
        action="store_true",
        help="Allow an explicit --bank lacking complete nonterminal layers or pre-normalization norms.",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    model_key = infer_model_key(args.model, explicit=args.model_key)
    cohorts = json.loads(args.cohorts.read_text(encoding="utf-8"))
    bank = (
        TraitDirectionBank.load(args.bank)
        if args.bank is not None
        else TraitDirectionBank.from_release_assets(model_key, method="orepe")
    )
    wrapper = ORepEModel.from_pretrained(
        args.model,
        dtype=args.dtype,
        attn_implementation=args.attn_implementation,
        local_files_only=args.local_files_only,
    )
    eval_traits = sorted(args.traits) if args.traits else sorted(cohorts.keys())
    bank.validate_compatibility(
        wrapper,
        expected_model_key=model_key,
        expected_method="orepe",
        required_traits=eval_traits,
        require_complete_layers=not args.allow_partial_bank,
        require_norms=not args.allow_partial_bank,
    )

    trait_list, scores, human = evaluate_character_readouts(
        wrapper, bank, cohorts, traits=args.traits
    )
    char_ids = np.asarray([[str(c["id"]) for c in cohorts[t]] for t in trait_list])
    pearson_human = compute_layer_correlations(scores, human)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.output,
        model_key=np.asarray(model_key),
        traits=np.asarray(trait_list),
        character_ids=char_ids,
        layers=np.asarray(bank.layers, dtype=np.int32),
        scores=scores,
        human_ratings=human,
        pearson_human=pearson_human,
    )
    best_idx = int(np.argmax(pearson_human.mean(axis=1)))
    print(
        f"Saved character readouts to {args.output}. "
        f"Best single layer: L{bank.layers[best_idx]} "
        f"(mean r vs human = {pearson_human[best_idx].mean():.3f})."
    )


if __name__ == "__main__":
    main()
