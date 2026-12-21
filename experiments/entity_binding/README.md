# Entity-Bound Two-Peer Steering & Subject-Side Comparison (Section 3.2.1, Table 1, Appendices F & H)

Tests causality and entity selectivity in a counterbalanced two-peer setting (*"John and Mary are two acquaintances of yours..."*) across 20 traits spanning all four quadrants of the valence–dominance map.

## Methods
- **ORepE (object-side prefill clamping):** Clamps the target peer's name tokens to $\tau = \beta N_\ell$ during prefill only, leaving the co-present peer and generated tokens untouched. Note that $\beta = 0.0$ applies an explicit zero clamp ($h' = h - (u^\top h)u$), distinct from the unsteered baseline ($h' = h$).
- **Evidence activation baseline (prefill):** Same prefill clamp using cross-trait centered activations averaged on evidence tokens.
- **Motor activation baseline (prefill & subject-side decode):** Cross-trait centered final-token (`:`) activations on the impression-completion prompt, evaluated both during prefill (Section 3.2.1) and at every decoding step (Table 1 & Appendix H, Figure 12).
- **Blind grading & analysis:** `judge.py` grades target and untouched paragraphs independently under a structured JSON rubric. `analyze.py` computes both the primary paired valid-completion curves (`paired`) and conservative intent-to-treat curves (`all_attempts`, assigning zero to unparseable completions), alongside per-trait breakdowns in `data/results/entity_binding/per_trait_summary.csv`.

## Commands

```bash
# Reproduce Figure 4b, Table 5, Figure 11, and Figure 12 on CPU
python -m experiments.entity_binding.analyze

# Run two-peer steering generation on GPU
python -m experiments.entity_binding.run_steering \
    --model Qwen/Qwen3.5-27B --method orepe --mode prefill \
    --layer 16 --betas 0.0 0.3 0.5 0.9 1.3 1.7 --output outputs/qwen_prefill.jsonl

# Grade completions with a blind OpenAI-compatible LLM judge
python -m experiments.entity_binding.judge \
    --input outputs/qwen_prefill.jsonl --output outputs/qwen_prefill_judged.jsonl
```

Aggregate raw judged JSONL into analysis CSVs via `experiments.entity_binding.analyze.aggregate_judged_records(...)`.
