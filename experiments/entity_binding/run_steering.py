"""Run two-peer object-side prefill steering and subject-side decode steering (Sec. 3.2.1 & App. F/H)."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any

import numpy as np

from .prompts import (
    EVAL_SEEDS,
    TWENTY_QUADRANT_TRAITS,
    build_two_peer_contexts,
    split_two_peer_paragraphs,
)
from orepe import (
    EntityClampSpec,
    EntitySteeringHook,
    ORepEModel,
    TraitDirectionBank,
    infer_model_key,
    load_layer_norms,
)


@dataclass(frozen=True)
class ModelSamplingConfig:
    """Model-specific decoding hyperparameters used in the paper's two-peer experiments."""

    temperature: float
    top_k: int
    top_p: float | None
    seen_token_penalty: float
    max_new_tokens: int


MODEL_SAMPLING_CONFIGS: dict[str, ModelSamplingConfig] = {
    "qwen3.5-27b": ModelSamplingConfig(
        temperature=0.7, top_k=20, top_p=0.8, seen_token_penalty=1.5, max_new_tokens=256
    ),
    "mistral-small-3.2-24b": ModelSamplingConfig(
        temperature=0.15, top_k=50, top_p=None, seen_token_penalty=0.0, max_new_tokens=288
    ),
    "llama-3.3-70b": ModelSamplingConfig(
        temperature=0.7, top_k=20, top_p=0.8, seen_token_penalty=1.5, max_new_tokens=288
    ),
}


def sample_two_peer_completion(
    wrapper: ORepEModel,
    messages: list[dict[str, str]],
    *,
    layer: int,
    entity_directions: dict[str, tuple[np.ndarray, float]] | None,
    mode: str,
    sampling: ModelSamplingConfig,
    seed: int,
) -> tuple[str, dict[str, Any]]:
    """Generate one completion using the exact per-row NumPy RNG sampler from Section 3.2.1.

    Distinguishes explicitly between:
      - ``entity_directions is None`` (unsteered baseline: ``h' = h``, no hook installed)
      - ``entity_directions`` with ``tau = 0.0`` (zero clamp: ``h' = h - (u^T h) u``)
      - ``entity_directions`` with ``tau != 0.0`` (directional clamp to ``beta * N_l``)
    """
    import torch

    if mode not in ("prefill", "decode"):
        raise ValueError(f"mode must be 'prefill' or 'decode', got {mode!r}.")

    rendered = wrapper.render_chat(messages, add_generation_prompt=True, enable_thinking=False)
    input_ids = wrapper.tokenizer.encode(rendered, add_special_tokens=False)
    ids = torch.tensor([input_ids], dtype=torch.long, device=wrapper.input_device)

    eos_raw = getattr(wrapper.model.generation_config, "eos_token_id", None)
    if eos_raw is None:
        eos_raw = wrapper.tokenizer.eos_token_id
    eos_ids = [eos_raw] if isinstance(eos_raw, int) else list(eos_raw or [])
    eos_set = set(int(e) for e in eos_ids)

    rng_draws = np.random.default_rng(seed).random(sampling.max_new_tokens)

    specs: list[EntityClampSpec] = []
    if entity_directions is not None:
        if mode == "prefill":
            for entity_name, (direction, tau) in entity_directions.items():
                _, positions = wrapper.find_entity_positions_in_messages(
                    rendered, messages, entity_name, roles=("system", "user")
                )
                if not positions:
                    raise ValueError(f"Entity {entity_name!r} not found in user prompt.")
                specs.append(
                    EntityClampSpec(
                        positions=tuple(positions),
                        direction=direction,
                        tau=float(tau),
                        label=entity_name,
                    )
                )
        else:
            if len(entity_directions) != 1:
                raise ValueError("Single-trait decode steering expects exactly one direction entry.")
            entity_name, (direction, tau) = next(iter(entity_directions.items()))
            specs.append(
                EntityClampSpec(
                    positions=(),
                    direction=direction,
                    tau=float(tau),
                    label=entity_name,
                )
            )

    from contextlib import nullcontext

    generated: list[int] = []
    finish_reason = "length"
    cache = None
    seen_mask: torch.Tensor | None = None
    hook_ctx = (
        EntitySteeringHook(
            wrapper,
            layer=layer,
            specs=specs,
            mode=mode,
            prefill_length=len(input_ids),
            skip_prefill=False,
            verify_applied=True,
        )
        if specs
        else nullcontext()
    )

    with hook_ctx as active_hook:
        with torch.inference_mode():
            for step in range(sampling.max_new_tokens):
                try:
                    out = wrapper.model(
                        input_ids=ids,
                        past_key_values=cache,
                        use_cache=True,
                        logits_to_keep=1,
                    )
                except TypeError:
                    out = wrapper.model(input_ids=ids, past_key_values=cache, use_cache=True)
                scores = out.logits[0, -1].float()
                if seen_mask is None:
                    seen_mask = torch.zeros_like(scores, dtype=torch.bool)
                if sampling.seen_token_penalty > 0.0:
                    scores = scores - sampling.seen_token_penalty * seen_mask.float()
                vals, ix = (scores / sampling.temperature).topk(
                    min(sampling.top_k, scores.shape[-1])
                )
                probs = vals.softmax(dim=-1)
                if sampling.top_p is not None:
                    cum_excl = probs.cumsum(dim=-1) - probs
                    probs = probs.masked_fill(cum_excl >= sampling.top_p, 0.0)
                probs = probs / probs.sum()
                cdf = probs.cumsum(dim=-1)
                if not torch.isfinite(cdf).all():
                    raise RuntimeError("Non-finite sampling CDF encountered during generation.")
                draw = float(rng_draws[step])
                pick_idx = int((draw > cdf).sum().item())
                pick_idx = min(pick_idx, ix.shape[-1] - 1)
                nxt_id = int(ix[pick_idx].item())
                generated.append(nxt_id)
                seen_mask[nxt_id] = True
                if nxt_id in eos_set:
                    finish_reason = "stop"
                    break
                ids = torch.tensor([[nxt_id]], dtype=torch.long, device=wrapper.input_device)
                cache = out.past_key_values

    text = wrapper.tokenizer.decode(generated, skip_special_tokens=True)
    diag = {
        "n_generated_tokens": len(generated),
        "finish_reason": finish_reason,
        "clamped": bool(specs),
        "mode": mode if specs else "unsteered",
        "clamp_diagnostics": active_hook.diagnostics if active_hook is not None else [],
    }
    return text, diag


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run two-peer steering (object-side prefill ORepE / baselines or subject-side decode)."
    )
    parser.add_argument("--model", required=True, help="HF model ID or local path.")
    parser.add_argument(
        "--model-key",
        default=None,
        help="Canonical model key (auto-inferred from --model when omitted).",
    )
    parser.add_argument(
        "--method",
        choices=["orepe", "evidence_activation", "motor_activation"],
        default="orepe",
    )
    parser.add_argument(
        "--mode",
        choices=["prefill", "decode"],
        default="prefill",
        help="Object-side prefill clamping (default) or subject-side decode steering.",
    )
    parser.add_argument("--layer", type=int, required=True, help="Zero-indexed layer to steer.")
    parser.add_argument(
        "--betas",
        type=float,
        nargs="+",
        default=[0.0, 0.3, 0.5, 0.9, 1.3, 1.7],
        help="Steering strengths in units of N_l (beta=0.0 applies an actual zero clamp).",
    )
    parser.add_argument(
        "--include-unsteered",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Also generate unsteered baseline completions (no hook) for paired delta computation.",
    )
    parser.add_argument("--traits", nargs="*", default=list(TWENTY_QUADRANT_TRAITS))
    parser.add_argument("--seeds", type=int, nargs="*", default=list(EVAL_SEEDS))
    parser.add_argument("--bank", type=Path, default=None)
    parser.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float32"])
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument(
        "--allow-partial-bank",
        action="store_true",
        help="Allow an explicit --bank lacking complete nonterminal layers or pre-normalization norms.",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    model_key = infer_model_key(args.model, explicit=args.model_key)
    sampling = MODEL_SAMPLING_CONFIGS[model_key]
    bank = (
        TraitDirectionBank.load(args.bank)
        if args.bank is not None
        else TraitDirectionBank.from_release_assets(model_key, method=args.method)
    )
    norms = load_layer_norms(model_key, kind="wildchat_user_token_norms")
    norm_l = norms[args.layer]

    wrapper = ORepEModel.from_pretrained(
        args.model,
        dtype=args.dtype,
        local_files_only=args.local_files_only,
    )
    bank.validate_compatibility(
        wrapper,
        expected_model_key=model_key,
        expected_method=args.method,
        required_traits=args.traits,
        require_complete_layers=not args.allow_partial_bank,
        require_norms=not args.allow_partial_bank,
    )
    contexts = build_two_peer_contexts()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    records = []
    with args.output.open("w", encoding="utf-8") as fout:
        # Optional unsteered baseline (shared across traits for each context x seed)
        if args.include_unsteered:
            for ctx in contexts:
                messages = [{"role": "user", "content": ctx.prompt}]
                for seed in args.seeds:
                    text, diag = sample_two_peer_completion(
                        wrapper,
                        messages,
                        layer=args.layer,
                        entity_directions=None,
                        mode=args.mode,
                        sampling=sampling,
                        seed=seed,
                    )
                    p1, p2 = split_two_peer_paragraphs(
                        text, ctx.paragraph_first, ctx.paragraph_second
                    )
                    paragraphs = {ctx.paragraph_first: p1, ctx.paragraph_second: p2}
                    row = {
                        "model_key": model_key,
                        "method": "unsteered",
                        "mode": "unsteered",
                        "layer": args.layer,
                        "beta": None,
                        "trait": None,
                        "context_id": ctx.context_id,
                        "target_peer": ctx.target_peer,
                        "untouched_peer": ctx.untouched_peer,
                        "seed": seed,
                        "raw_text": text,
                        "target_paragraph": paragraphs[ctx.target_peer],
                        "untouched_paragraph": paragraphs[ctx.untouched_peer],
                        "valid_format": p1 is not None and p2 is not None,
                        "diagnostics": diag,
                    }
                    fout.write(json.dumps(row, ensure_ascii=False) + "\n")
                    records.append(row)

        # Clamped conditions (note: beta=0.0 applies an actual zero clamp, distinct from unsteered)
        for ctx in contexts:
            messages = [{"role": "user", "content": ctx.prompt}]
            for trait in args.traits:
                direction = bank.get(trait, args.layer)
                for beta in args.betas:
                    entity_dirs = {ctx.target_peer: (direction, float(beta) * norm_l)}
                    for seed in args.seeds:
                        text, diag = sample_two_peer_completion(
                            wrapper,
                            messages,
                            layer=args.layer,
                            entity_directions=entity_dirs,
                            mode=args.mode,
                            sampling=sampling,
                            seed=seed,
                        )
                        p1, p2 = split_two_peer_paragraphs(
                            text, ctx.paragraph_first, ctx.paragraph_second
                        )
                        paragraphs = {ctx.paragraph_first: p1, ctx.paragraph_second: p2}
                        row = {
                            "model_key": model_key,
                            "method": args.method,
                            "mode": args.mode,
                            "layer": args.layer,
                            "beta": float(beta),
                            "trait": trait,
                            "context_id": ctx.context_id,
                            "target_peer": ctx.target_peer,
                            "untouched_peer": ctx.untouched_peer,
                            "seed": seed,
                            "raw_text": text,
                            "target_paragraph": paragraphs[ctx.target_peer],
                            "untouched_paragraph": paragraphs[ctx.untouched_peer],
                            "valid_format": p1 is not None and p2 is not None,
                            "diagnostics": diag,
                        }
                        fout.write(json.dumps(row, ensure_ascii=False) + "\n")
                        records.append(row)

    valid_n = sum(r["valid_format"] for r in records)
    print(f"Wrote {len(records)} completions ({valid_n} valid two-paragraph) to {args.output}")


if __name__ == "__main__":
    main()
