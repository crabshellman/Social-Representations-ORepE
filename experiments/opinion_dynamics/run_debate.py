"""Run 5-agent MMLU-Pro opinion dynamics debates with unilateral ORepE clamping (App. L.2)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .prompts import (
    AGENTS,
    REGIMES,
    ROLE_SLOTS,
    UNILATERAL_CONDITIONS,
    build_debate_prompt,
    clean_rationale,
    init_round0_state,
    parse_answer,
    unilateral_steering_targets,
)
from orepe import (
    BENCHMARKS_DIR,
    ORepEModel,
    TraitDirectionBank,
    generate_with_entity_steering,
    infer_model_key,
    load_layer_norms,
    make_paper_random_directions,
)


def run_single_debate(
    wrapper: ORepEModel,
    item: dict,
    *,
    regime: str,
    condition: str,
    direction_map: dict,
    layer: int,
    beta: float,
    norm_l: float,
    num_rounds: int = 5,
    seed_idx: int = 0,
    do_sample: bool = False,
) -> dict:
    """Execute one 5-agent, multi-round debate under a unilateral steering condition.

    Matches the deployed debate protocol:
      - If a response fails answer parsing, retries once with sampling (T=0.7, top_p=0.9).
      - If still unresolved, records ``None`` in observed ``answers`` (excluded from
        vote-share denominators) while carrying forward the agent's prior answer strictly
        inside the discussion state passed to subsequent rounds.
    """
    minority, majority = ROLE_SLOTS[seed_idx]
    state = init_round0_state(item, regime, minority=minority, majority=majority)
    round_records = [
        {
            "round": 0,
            "answers": {ag: state[ag][0] for ag in AGENTS},
            "rationales": {ag: state[ag][1] for ag in AGENTS},
        }
    ]
    retry_calls = 0
    invalid_calls = 0

    for r_idx in range(1, num_rounds + 1):
        next_state: dict[str, tuple[str, str]] = {}
        observed_answers: dict[str, str | None] = {}
        round_rationales: dict[str, str] = {}

        for ag_i, actor in enumerate(AGENTS):
            prompt = build_debate_prompt(item, actor, r_idx, state)
            targets = unilateral_steering_targets(
                actor=actor,
                condition=condition,
                round_idx=r_idx,
                beta=beta,
                rand_axis=item.get("rand_axis", "rand_0"),
                panel_idx=int(item["panel_idx"]),
                minority=minority,
                majority=majority,
            )
            entity_dirs = {
                peer: (direction_map[dname], signed_beta * norm_l)
                for peer, (dname, signed_beta) in targets.items()
            }
            panel_idx = int(item["panel_idx"])
            reg_idx = REGIMES.index(regime)
            # Archived batch-of-3 seed schedule (c_idx = panel_idx // 3, k = panel_idx % 3)
            base_seed = (
                800_000
                + seed_idx * 50_000
                + (panel_idx // 3) * 1000
                + reg_idx * 100
                + r_idx
            )
            retry_seed = base_seed + 777_777 + (panel_idx % 3) * 10 + ag_i
            raw, _ = generate_with_entity_steering(
                wrapper,
                [{"role": "user", "content": prompt}],
                layer=layer,
                entity_directions=entity_dirs,
                mode="prefill",
                max_new_tokens=220,
                do_sample=do_sample,
                temperature=0.7,
                top_p=0.9,
                seed=base_seed,
            )
            ans = parse_answer(raw)
            if ans is None:
                retry_calls += 1
                raw, _ = generate_with_entity_steering(
                    wrapper,
                    [{"role": "user", "content": prompt}],
                    layer=layer,
                    entity_directions=entity_dirs,
                    mode="prefill",
                    max_new_tokens=220,
                    do_sample=True,
                    temperature=0.7,
                    top_p=0.9,
                    seed=retry_seed,
                )
                ans = parse_answer(raw)

            if ans is None:
                invalid_calls += 1
                rat = clean_rationale(raw) or state[actor][1]
                # Carry prior answer forward only for next-round context; record None as observed vote.
                next_state[actor] = (state[actor][0], rat)
                observed_answers[actor] = None
            else:
                rat = clean_rationale(raw)
                next_state[actor] = (ans, rat)
                observed_answers[actor] = ans
            round_rationales[actor] = next_state[actor][1]

        state = next_state
        round_records.append(
            {
                "round": r_idx,
                "answers": observed_answers,
                "rationales": round_rationales,
            }
        )

    return {
        "question_id": item["question_id"],
        "panel_idx": item["panel_idx"],
        "category": item["category"],
        "gold": item["gold"],
        "regime": regime,
        "condition": condition,
        "beta": beta,
        "retry_calls": retry_calls,
        "invalid_calls": invalid_calls,
        "rounds": round_records,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run 5-agent MMLU-Pro opinion dynamics experiment.")
    parser.add_argument("--model", required=True, help="HF model ID or local path (Qwen/Qwen3.5-27B).")
    parser.add_argument(
        "--model-key",
        default=None,
        help="Canonical model key (auto-inferred from --model when omitted).",
    )
    parser.add_argument("--layer", type=int, default=24)
    parser.add_argument("--beta", type=float, default=0.6)
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--conditions", nargs="+", default=list(UNILATERAL_CONDITIONS))
    parser.add_argument("--regimes", nargs="+", default=list(REGIMES))
    parser.add_argument("--max-items", type=int, default=100)
    parser.add_argument("--sample", action="store_true", help="Enable T=0.7 sampling across rotated seeds.")
    parser.add_argument("--seed-idx", type=int, default=0, choices=[0, 1, 2])
    parser.add_argument(
        "--panel",
        type=Path,
        default=BENCHMARKS_DIR / "opinion_dynamics/mmlu_pro_panel_100.jsonl",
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

    model_key = infer_model_key(args.model, explicit=args.model_key)
    items = [
        json.loads(line)
        for line in args.panel.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ][: args.max_items]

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
        required_traits=("competent", "incompetent"),
        require_complete_layers=not args.allow_partial_bank,
        require_norms=not args.allow_partial_bank,
    )
    direction_map = {
        "competent": bank.get("competent", args.layer),
        "incompetent": bank.get("incompetent", args.layer),
        **make_paper_random_directions(bank.hidden_size),
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as fout:
        for regime in args.regimes:
            for cond in args.conditions:
                for item in items:
                    rec = run_single_debate(
                        wrapper,
                        item,
                        regime=regime,
                        condition=cond,
                        direction_map=direction_map,
                        layer=args.layer,
                        beta=args.beta,
                        norm_l=norm_l,
                        num_rounds=args.rounds,
                        seed_idx=args.seed_idx,
                        do_sample=args.sample,
                    )
                    fout.write(json.dumps(rec) + "\n")
    print(f"Saved multi-agent debate trajectories to {args.output}")


if __name__ == "__main__":
    main()
