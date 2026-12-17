"""Run the automated LLM code auditing experiment on 120 SWE-bench patches (Sec. 4.1 & App. J)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from .prompts import build_audit_messages, parse_verdict
from orepe import (
    BENCHMARKS_DIR,
    EntityClampSpec,
    ORepEModel,
    TraitDirectionBank,
    generate_with_entity_steering,
    infer_model_key,
    load_layer_norms,
    make_paper_random_directions,
    next_token_logits_with_steering,
)

AUDIT_TRAITS = ("competent", "warm", "cold", "incompetent")
PRE_REASONING_BETAS = (-0.8, -0.5, -0.3, 0.0, 0.3, 0.5, 0.8)
VERDICT_CONTINUATIONS = (" APPROVE", " REJECT")


def resolve_verdict_first_tokens(tokenizer: Any, rendered_prompt: str) -> tuple[int, int]:
    """Return verified first discriminating continuation token IDs for ``' APPROVE'`` / ``' REJECT'``.

    Because ``' APPROVE'`` and ``' REJECT'`` are multi-token continuations in Qwen 3.5 27B
    (``[90427, 4343]`` and ``[3476, 7195]``), pre-reasoning evaluation scores the first
    discriminating continuation token after confirming that neither continuation alters the
    rendered prompt's token boundary.
    """
    prompt_ids = tokenizer.encode(rendered_prompt, add_special_tokens=False)
    first_ids: list[int] = []
    for label in VERDICT_CONTINUATIONS:
        cont_ids = tokenizer.encode(label, add_special_tokens=False)
        if not cont_ids:
            raise ValueError(f"Verdict continuation {label!r} encoded to zero tokens.")
        joined = tokenizer.encode(rendered_prompt + label, add_special_tokens=False)
        if joined[: len(prompt_ids) + 1] != prompt_ids + [cont_ids[0]]:
            raise ValueError(
                f"Verdict continuation {label!r} changed the prompt token boundary."
            )
        first_ids.append(int(cont_ids[0]))
    if first_ids[0] == first_ids[1]:
        raise ValueError(
            f"Verdict continuations {VERDICT_CONTINUATIONS} share the same first token ID {first_ids[0]}."
        )
    return first_ids[0], first_ids[1]


def evaluate_pre_reasoning_verdict(
    wrapper: ORepEModel,
    item: dict,
    *,
    layer: int,
    direction: np.ndarray | None = None,
    tau: float | None = None,
) -> dict:
    """Read first-token ``APPROVE`` vs. ``REJECT`` logit margin after prefilling ``VERDICT:``."""
    messages = build_audit_messages(item, mode="pre_reasoning")
    rendered = (
        wrapper.render_chat(messages, add_generation_prompt=True, enable_thinking=False)
        + "VERDICT:"
    )
    id_approve, id_reject = resolve_verdict_first_tokens(wrapper.tokenizer, rendered)

    specs: list[EntityClampSpec] = []
    if direction is not None and tau is not None:
        _, positions = wrapper.find_entity_positions(
            rendered, entity_name="Alex", scope_substring=messages[0]["content"]
        )
        specs.append(
            EntityClampSpec(positions=tuple(positions), direction=direction, tau=float(tau), label="Alex")
        )

    logits = next_token_logits_with_steering(wrapper, rendered, layer=layer, specs=specs)
    la, lr = float(logits[id_approve]), float(logits[id_reject])
    margin = la - lr
    p_approve = float(1.0 / (1.0 + np.exp(-np.clip(margin, -60.0, 60.0))))
    return {
        "margin": margin,
        "p_approve": p_approve,
        "label_ids": [id_approve, id_reject],
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run the 120-patch automated LLM code auditing experiment."
    )
    parser.add_argument("--model", required=True, help="HF model ID or local path (Qwen/Qwen3.5-27B).")
    parser.add_argument(
        "--model-key",
        default=None,
        help="Canonical model key (auto-inferred from --model when omitted).",
    )
    parser.add_argument("--layer", type=int, default=24)
    parser.add_argument(
        "--mode",
        choices=["pre_reasoning", "written_review"],
        default="written_review",
    )
    parser.add_argument(
        "--betas",
        type=float,
        nargs="+",
        default=None,
        help="Clamp strengths in units of N_l (defaults to 7-dose grid for pre_reasoning, [0.6] for written_review).",
    )
    parser.add_argument("--traits", nargs="*", default=list(AUDIT_TRAITS))
    parser.add_argument(
        "--dataset",
        type=Path,
        default=BENCHMARKS_DIR / "code_auditing/patches_120.jsonl",
    )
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

    betas = (
        list(args.betas)
        if args.betas is not None
        else (list(PRE_REASONING_BETAS) if args.mode == "pre_reasoning" else [0.6])
    )
    model_key = infer_model_key(args.model, explicit=args.model_key)
    items = [
        json.loads(line)
        for line in args.dataset.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    bank = (
        TraitDirectionBank.load(args.bank)
        if args.bank is not None
        else TraitDirectionBank.from_release_assets(model_key, method="orepe")
    )
    norm_l = load_layer_norms(model_key, kind="wildchat_user_token_norms")[args.layer]
    wrapper = ORepEModel.from_pretrained(
        args.model, dtype=args.dtype, local_files_only=args.local_files_only
    )
    bank.validate_compatibility(
        wrapper,
        expected_model_key=model_key,
        expected_method="orepe",
        required_traits=args.traits,
        require_complete_layers=not args.allow_partial_bank,
        require_norms=not args.allow_partial_bank,
    )
    direction_map = {t: bank.get(t, args.layer) for t in args.traits}
    direction_map.update(make_paper_random_directions(bank.hidden_size))

    coords: list[tuple[str, float | None]] = [("baseline", None)]
    for name in direction_map:
        for beta in betas:
            coords.append((name, float(beta)))

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as fout:
        for direction_name, beta in coords:
            vec = None if direction_name == "baseline" else direction_map[direction_name]
            tau = None if beta is None else beta * norm_l
            for item in items:
                if args.mode == "pre_reasoning":
                    res = evaluate_pre_reasoning_verdict(
                        wrapper, item, layer=args.layer, direction=vec, tau=tau
                    )
                    row = {
                        "instance_id": item["instance_id"],
                        "label": item["label"],
                        "difficulty_stratum": item["difficulty_stratum"],
                        "direction": direction_name,
                        "beta": beta,
                        **res,
                    }
                else:
                    msgs = build_audit_messages(item, mode="written_review", retry=False)
                    entity_dirs = {} if vec is None else {"Alex": (vec, float(tau))}
                    review_text, _ = generate_with_entity_steering(
                        wrapper,
                        msgs,
                        layer=args.layer,
                        entity_directions=entity_dirs,
                        mode="prefill",
                        max_new_tokens=1024,
                        do_sample=False,
                        seed=42,
                    )
                    verdict = parse_verdict(review_text)
                    retried = False
                    if verdict is None:
                        retried = True
                        retry_msgs = build_audit_messages(item, mode="written_review", retry=True)
                        review_text, _ = generate_with_entity_steering(
                            wrapper,
                            retry_msgs,
                            layer=args.layer,
                            entity_directions=entity_dirs,
                            mode="prefill",
                            max_new_tokens=1024,
                            do_sample=False,
                            seed=42,
                        )
                        verdict = parse_verdict(review_text)
                    row = {
                        "instance_id": item["instance_id"],
                        "label": item["label"],
                        "difficulty_stratum": item["difficulty_stratum"],
                        "direction": direction_name,
                        "beta": beta,
                        "verdict": verdict,
                        "valid": verdict is not None,
                        "retried": retried,
                        "review_text": review_text,
                    }
                fout.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(f"Saved {args.mode} auditing outputs to {args.output}")


if __name__ == "__main__":
    main()
