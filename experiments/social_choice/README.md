# Social Choice (Section 3.2.2, Appendix G & Appendix H Table 7)

Tests whether clamping a trait direction onto one of two named acquaintances drives functionally specific, semantically meaningful partner selection across 13 forced-choice scenarios (12 trait-matched tasks + 1 general-valence control).

## Protocol
- **Counterbalancing:** 2 wordings × 4 name pairs (`Joe/Fay`, `Emma/Liam`, `Noah/Maya`, `Iris/Owen`) × 2 A/B orders × 2 clamped sides = 32 observations per trait–task cell.
- **Primary layers:** Qwen 3.5 27B (layer 25), Mistral Small 3.2 24B (layer 11), Llama 3.3 70B (layer 26).
- **Dose & layer sweeps:** 9-dose grid $\beta \in \{-0.9, -0.6, -0.3, -0.15, 0.0, 0.15, 0.3, 0.6, 0.9\}$ (`PAPER_DOSE_BETAS`) and full nonterminal-layer sweep (`--all-layers` at $\beta = 0.3$), FP32 with eager attention by default.
- **Controls:** Four independent Gaussian unit directions per layer (seed `2026111704`) and unsteered explicit-text trait prompts (`"{name} is very {trait}."`).
- **Motor comparison (Table 7):** `motor_baseline_table.json` stores the 12 per-trait matched probabilities for Motor activation and ORepE so `analyze.py` computes exact two-sided one-sample $t$-tests against $50\%$ dynamically.

## Commands

```bash
# Reproduce Figure 5b-e, diagonal gap permutation tests, plaintext correlations, and Table 7 on CPU
python -m experiments.social_choice.analyze

# Run 9-dose evaluation at a selected layer + plaintext baseline on GPU
python -m experiments.social_choice.run_choice \
    --model Qwen/Qwen3.5-27B --layers 25 --output outputs/qwen_social_choice_dose.npz

# Run full nonterminal-layer sweep at beta=0.3 on GPU
python -m experiments.social_choice.run_choice \
    --model Qwen/Qwen3.5-27B --all-layers --betas 0.3 --no-include-plaintext \
    --output outputs/qwen_social_choice_sweep.npz
```

Combine dose and sweep archives into the `<model>.npz` plotting format via `experiments.social_choice.analyze.aggregate_choice_runs(...)`.
