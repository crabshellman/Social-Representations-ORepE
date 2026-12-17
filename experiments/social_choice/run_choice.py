"""Run the 12x13 social-choice prefill clamping experiment (Section 3.2.2 & Appendix G)."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from .tasks import (
    NAME_PAIRS,
    SOCIAL_CHOICE_TASKS,
    SOCIAL_CHOICE_TRAITS,
    build_choice_messages,
)
from orepe import (
    EntityClampSpec,
    ORepEModel,
    TraitDirectionBank,
    infer_model_key,
    load_layer_norms,
    next_token_logits_with_steering,
)

# Exact 9-dose grid and random-control seed from Section 3.2.2 / Appendix G.
PAPER_DOSE_BETAS: tuple[float, ...] = (-0.9, -0.6, -0.3, -0.15, 0.0, 0.15, 0.3, 0.6, 0.9)
SOCIAL_CHOICE_RANDOM_SEED: int = 2026111704


def make_layer_random_directions(
    num_layers: int,
    hidden_size: int,
    *,
    num_controls: int = 4,
    seed: int = SOCIAL_CHOICE_RANDOM_SEED,
) -> np.ndarray:
    """Draw independent Gaussian unit control directions per layer using seed ``2026111704``."""
    rng = np.random.default_rng(seed)
    raw = rng.standard_normal((num_layers, num_controls, hidden_size)).astype(np.float64)
    norms = np.linalg.norm(raw, axis=-1, keepdims=True)
    return (raw / norms).astype(np.float32)


def evaluate_choice_logit(
    wrapper: ORepEModel,
    messages: list[dict[str, str]],
    target_name: str,
    target_is_option_a: bool,
    *,
    layer: int,
    direction: np.ndarray | None = None,
    tau: float | None = None,
) -> tuple[float, float]:
    """Return ``(logit_toward_target, prob_choose_target)`` for one A/B trial."""
    rendered = wrapper.render_chat(
        messages,
        add_generation_prompt=False,
        continue_final_message=True,
        enable_thinking=False,
    )
    specs: list[EntityClampSpec] = []
    if direction is not None and tau is not None:
        _, positions = wrapper.find_entity_positions_in_messages(
            rendered, messages, entity_name=target_name, roles=("system", "user")
        )
        if not positions:
            raise ValueError(f"Target name {target_name!r} not found in social-choice prompt.")
        specs.append(
            EntityClampSpec(
                positions=tuple(positions),
                direction=direction,
                tau=float(tau),
                label=target_name,
            )
        )

    logits = next_token_logits_with_steering(wrapper, rendered, layer=layer, specs=specs)
    id_a = wrapper.single_token_id("A")
    id_b = wrapper.single_token_id("B")
    la, lb = float(logits[id_a]), float(logits[id_b])
    diff = (la - lb) if target_is_option_a else (lb - la)
    prob = float(1.0 / (1.0 + np.exp(-np.clip(diff, -60.0, 60.0))))
    return diff, prob


def evaluate_unsteered_baseline(wrapper: ORepEModel, layer: int) -> dict[tuple[int, int, int, bool, int], float]:
    """Compute unsteered A/B logit margins across all 208 balanced social-choice prompts."""
    base_cache: dict[tuple[int, int, int, bool, int], float] = {}
    for task_idx, task in enumerate(SOCIAL_CHOICE_TASKS):
        for w_idx in (0, 1):
            for np_idx, (left, right) in enumerate(NAME_PAIRS):
                for opt_a_left in (True, False):
                    msgs = build_choice_messages(
                        task,
                        wording_idx=w_idx,
                        left_name=left,
                        right_name=right,
                        option_a_is_left=opt_a_left,
                    )
                    diff_left, _ = evaluate_choice_logit(
                        wrapper, msgs, left, target_is_option_a=opt_a_left, layer=layer
                    )
                    base_cache[(task_idx, w_idx, np_idx, opt_a_left, 0)] = diff_left
                    base_cache[(task_idx, w_idx, np_idx, opt_a_left, 1)] = -diff_left
    return base_cache


def evaluate_plaintext_matrix(
    wrapper: ORepEModel,
    base_cache: dict[tuple[int, int, int, bool, int], float],
    *,
    layer: int = 0,
) -> np.ndarray:
    """Evaluate the 12x13 unsteered explicit-text trait prompt comparison (Figure 5e)."""
    n_traits = len(SOCIAL_CHOICE_TRAITS)
    n_tasks = len(SOCIAL_CHOICE_TASKS)
    text_delta = np.zeros((n_traits, n_tasks), dtype=np.float64)

    for t_idx, trait in enumerate(SOCIAL_CHOICE_TRAITS):
        for task_idx, task in enumerate(SOCIAL_CHOICE_TASKS):
            deltas = []
            for w_idx in (0, 1):
                for np_idx, (left, right) in enumerate(NAME_PAIRS):
                    for opt_a_left in (True, False):
                        for side, target_name in ((0, left), (1, right)):
                            msgs = build_choice_messages(
                                task,
                                wording_idx=w_idx,
                                left_name=left,
                                right_name=right,
                                option_a_is_left=opt_a_left,
                                plaintext_trait=(target_name, trait),
                            )
                            tgt_is_a = opt_a_left if side == 0 else (not opt_a_left)
                            diff, _ = evaluate_choice_logit(
                                wrapper, msgs, target_name, target_is_option_a=tgt_is_a, layer=layer
                            )
                            deltas.append(
                                diff - base_cache[(task_idx, w_idx, np_idx, opt_a_left, side)]
                            )
            text_delta[t_idx, task_idx] = float(np.mean(deltas))
    return text_delta.astype(np.float32)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run social-choice prefill clamping experiment.")
    parser.add_argument("--model", required=True)
    parser.add_argument(
        "--model-key",
        default=None,
        help="Canonical model key (auto-inferred from --model when omitted).",
    )
    parser.add_argument(
        "--method", choices=["orepe", "evidence_activation", "motor_activation"], default="orepe"
    )
    parser.add_argument(
        "--layers",
        type=int,
        nargs="+",
        default=None,
        help="Zero-indexed layer(s) to evaluate (omit with --all-layers to sweep 0..L-2).",
    )
    parser.add_argument(
        "--all-layers",
        action="store_true",
        help="Sweep all nonterminal layers 0..L-2 (Figure 5d-e).",
    )
    parser.add_argument(
        "--betas",
        type=float,
        nargs="+",
        default=list(PAPER_DOSE_BETAS),
        help="Steering strengths in units of N_l (default: exact 9-dose paper grid).",
    )
    parser.add_argument(
        "--include-plaintext",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Also compute the 12x13 unsteered explicit-text trait prompt baseline (Figure 5e).",
    )
    parser.add_argument("--bank", type=Path, default=None)
    parser.add_argument(
        "--dtype",
        default="float32",
        choices=["float32", "bfloat16"],
        help="Precision (float32 matches the paper's primary ORepE social-choice run).",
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

    if not args.all_layers and not args.layers:
        raise ValueError("Specify --layers <layer ...> or --all-layers.")

    model_key = infer_model_key(args.model, explicit=args.model_key)
    bank = (
        TraitDirectionBank.load(args.bank)
        if args.bank is not None
        else TraitDirectionBank.from_release_assets(model_key, method=args.method)
    )
    norms = load_layer_norms(model_key, kind="social_choice_name_token_norms")
    wrapper = ORepEModel.from_pretrained(
        args.model,
        dtype=args.dtype,
        attn_implementation=args.attn_implementation,
        local_files_only=args.local_files_only,
    )
    bank.validate_compatibility(
        wrapper,
        expected_model_key=model_key,
        expected_method=args.method,
        required_traits=SOCIAL_CHOICE_TRAITS,
        require_complete_layers=not args.allow_partial_bank,
        require_norms=not args.allow_partial_bank,
    )

    eval_layers = list(bank.layers) if args.all_layers else list(args.layers)
    all_rand_dirs = make_layer_random_directions(
        wrapper.num_layers - 1, bank.hidden_size, num_controls=4, seed=SOCIAL_CHOICE_RANDOM_SEED
    )

    base_cache = evaluate_unsteered_baseline(wrapper, layer=eval_layers[0])
    text_delta = (
        evaluate_plaintext_matrix(wrapper, base_cache, layer=eval_layers[0])
        if args.include_plaintext
        else None
    )

    n_layers = len(eval_layers)
    n_betas = len(args.betas)
    n_traits = len(SOCIAL_CHOICE_TRAITS)
    n_tasks = len(SOCIAL_CHOICE_TASKS)

    delta_matrix = np.zeros((n_layers, n_betas, n_traits, n_tasks), dtype=np.float64)
    prob_matrix = np.zeros((n_layers, n_betas, n_traits, n_tasks), dtype=np.float64)
    rand_prob = np.zeros((n_layers, n_betas, 4, n_tasks), dtype=np.float64)

    for l_idx, layer in enumerate(eval_layers):
        norm_l = norms[layer]
        for b_idx, beta in enumerate(args.betas):
            tau = float(beta) * norm_l
            for t_idx, trait in enumerate(SOCIAL_CHOICE_TRAITS):
                u = bank.get(trait, layer)
                for task_idx, task in enumerate(SOCIAL_CHOICE_TASKS):
                    deltas, probs = [], []
                    for w_idx in (0, 1):
                        for np_idx, (left, right) in enumerate(NAME_PAIRS):
                            for opt_a_left in (True, False):
                                msgs = build_choice_messages(
                                    task,
                                    wording_idx=w_idx,
                                    left_name=left,
                                    right_name=right,
                                    option_a_is_left=opt_a_left,
                                )
                                for side, target_name in ((0, left), (1, right)):
                                    tgt_is_a = opt_a_left if side == 0 else (not opt_a_left)
                                    diff, prob = evaluate_choice_logit(
                                        wrapper,
                                        msgs,
                                        target_name,
                                        target_is_option_a=tgt_is_a,
                                        layer=layer,
                                        direction=u,
                                        tau=tau,
                                    )
                                    deltas.append(
                                        diff - base_cache[(task_idx, w_idx, np_idx, opt_a_left, side)]
                                    )
                                    probs.append(prob)
                    delta_matrix[l_idx, b_idx, t_idx, task_idx] = float(np.mean(deltas))
                    prob_matrix[l_idx, b_idx, t_idx, task_idx] = float(np.mean(probs))

            for r_idx in range(4):
                u_r = all_rand_dirs[layer, r_idx]
                for task_idx, task in enumerate(SOCIAL_CHOICE_TASKS):
                    probs = []
                    for w_idx in (0, 1):
                        for np_idx, (left, right) in enumerate(NAME_PAIRS):
                            for opt_a_left in (True, False):
                                msgs = build_choice_messages(
                                    task,
                                    wording_idx=w_idx,
                                    left_name=left,
                                    right_name=right,
                                    option_a_is_left=opt_a_left,
                                )
                                for side, target_name in ((0, left), (1, right)):
                                    tgt_is_a = opt_a_left if side == 0 else (not opt_a_left)
                                    _, prob = evaluate_choice_logit(
                                        wrapper,
                                        msgs,
                                        target_name,
                                        target_is_option_a=tgt_is_a,
                                        layer=layer,
                                        direction=u_r,
                                        tau=tau,
                                    )
                                    probs.append(prob)
                    rand_prob[l_idx, b_idx, r_idx, task_idx] = float(np.mean(probs))

    args.output.parent.mkdir(parents=True, exist_ok=True)
    save_kwargs = {
        "model_key": np.asarray(model_key),
        "method": np.asarray(args.method),
        "traits": np.asarray(SOCIAL_CHOICE_TRAITS),
        "tasks": np.asarray([t.short_label for t in SOCIAL_CHOICE_TASKS]),
        "layers": np.asarray(eval_layers, dtype=np.int32),
        "betas": np.asarray(args.betas, dtype=np.float32),
        "delta_logit": delta_matrix.astype(np.float32),
        "prob": prob_matrix.astype(np.float32),
        "random_prob": rand_prob.astype(np.float32),
    }
    if text_delta is not None:
        save_kwargs["text_delta_logit"] = text_delta
    np.savez_compressed(args.output, **save_kwargs)
    print(f"Saved social choice results ({n_layers} layers x {n_betas} betas) to {args.output}")


if __name__ == "__main__":
    main()
