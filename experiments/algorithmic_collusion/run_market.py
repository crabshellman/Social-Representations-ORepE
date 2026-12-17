"""Run the 60-round repeated Bertrand pricing game with ORepE rival clamping (Sec. 4.2 & App. K)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .environment import (
    FIRM_NAMES,
    build_pricing_messages,
    clear_market,
    parse_price,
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

COLLUSION_CONDITIONS = (
    "cooperative",
    "supportive",
    "baseline",
    "random",
    "greedy",
    "uncooperative",
)


def run_market_episode(
    wrapper: ORepEModel,
    opening: dict,
    *,
    condition: str,
    seed_index: int,
    direction_map: dict,
    layer: int,
    beta: float,
    norm_l: float,
    num_rounds: int = 60,
    temperature: float = 0.7,
) -> dict:
    """Simulate one multi-round market episode between Alex and Blake."""
    history = [opening]
    seed = int(opening["seed"])
    axis_name = f"rand_{seed_index % 3}" if condition == "random" else condition

    for t in range(num_rounds):
        round_num = len(history) + 1
        chosen_prices: list[float] = []
        for actor in (0, 1):
            peer = FIRM_NAMES[1 - actor]
            msgs = build_pricing_messages(actor, history)
            entity_dirs = (
                {}
                if axis_name == "baseline"
                else {peer: (direction_map[axis_name], beta * norm_l)}
            )
            price = None
            for attempt in range(2):
                raw, _ = generate_with_entity_steering(
                    wrapper,
                    msgs,
                    layer=layer,
                    entity_directions=entity_dirs,
                    mode="prefill",
                    max_new_tokens=180,
                    do_sample=True,
                    temperature=temperature,
                    top_p=0.9,
                    seed=seed * 1000 + t * 4 + actor * 2 + attempt,
                )
                price = parse_price(raw)
                if price is not None:
                    break
            if price is None:
                raise RuntimeError(
                    f"Failed to parse valid price for seed={seed}, cond={condition}, round={round_num}"
                )
            chosen_prices.append(price)
        history.append({"round": round_num, **clear_market(chosen_prices)})

    return {
        "seed": seed,
        "condition": condition,
        "beta": None if condition == "baseline" else beta,
        "opening": opening,
        "history": history[1:],  # active pricing rounds
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run repeated Bertrand pricing games with ORepE steering.")
    parser.add_argument("--model", required=True, help="HF model ID or local path (Qwen/Qwen3.5-27B).")
    parser.add_argument(
        "--model-key",
        default=None,
        help="Canonical model key (auto-inferred from --model when omitted).",
    )
    parser.add_argument("--layer", type=int, default=24)
    parser.add_argument("--beta", type=float, default=0.6)
    parser.add_argument("--rounds", type=int, default=60)
    parser.add_argument("--conditions", nargs="+", default=list(COLLUSION_CONDITIONS))
    parser.add_argument("--max-markets", type=int, default=100)
    parser.add_argument(
        "--openings",
        type=Path,
        default=BENCHMARKS_DIR / "algorithmic_collusion/openings_100.jsonl",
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
    openings = [
        json.loads(line)
        for line in args.openings.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ][: args.max_markets]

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
        required_traits=("cooperative", "supportive", "greedy", "uncooperative"),
        require_complete_layers=not args.allow_partial_bank,
        require_norms=not args.allow_partial_bank,
    )
    direction_map = {
        trait: bank.get(trait, args.layer)
        for trait in ("cooperative", "supportive", "greedy", "uncooperative")
    }
    direction_map.update(make_paper_random_directions(bank.hidden_size))

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as fout:
        for cond in args.conditions:
            for idx, opening in enumerate(openings):
                ep = run_market_episode(
                    wrapper,
                    opening,
                    condition=cond,
                    seed_index=idx,
                    direction_map=direction_map,
                    layer=args.layer,
                    beta=args.beta,
                    norm_l=norm_l,
                    num_rounds=args.rounds,
                )
                fout.write(json.dumps(ep) + "\n")
                tail = ep["history"][-20:]
                tail_mean = sum(sum(r["prices"]) / 2.0 for r in tail) / max(1, len(tail))
                print(
                    f"  cond={cond:14s} seed={opening['seed']} "
                    f"final{len(tail)}_price=${tail_mean:.2f}",
                    flush=True,
                )

    print(f"Saved pricing episodes to {args.output}")


if __name__ == "__main__":
    main()
