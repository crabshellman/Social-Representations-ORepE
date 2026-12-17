# Entity-Bound Two-Peer Steering & Subject-Side Comparison (Section 3.2.1, Table 1, Appendices F & H)

Tests causality and entity selectivity in a counterbalanced two-peer setting (*"John and Mary are two acquaintances of yours..."*) across 20 dispositional traits spanning all four quadrants of the valence–dominance map.

## Methods & Experimental Protocol
- **ORepE (object-side prefill clamping):** Clamps the target peer's name tokens to $\tau = \beta N_\ell$ during prefill only, leaving the untouched peer and generated tokens unmodified. Note that $\beta = 0.0$ applies an explicit zero clamp ($h' = h - (u^\top h)u$), distinct from the unsteered baseline ($h' = h$, generated when `--include-unsteered` is enabled).
- **Evidence activation baseline (prefill):** Same clamp operator using cross-trait centered activations averaged on evidence tokens.
- **Motor activation baseline (prefill & subject-side decode):** Cross-trait centered final-token (`:`) activations on the impression-completion prompt (`"To describe my social impression to {peer_name}, {subject_pronoun} is:"`), evaluated both during prefill (Section 3.2.1) and at the final sequence position of every next-token prediction step during decoding (Table 1 & Appendix H, Figure 12).
- **Model-specific sampling & blind grading:** `run_steering.py` uses each model's exact archived sampler parameters (per-row NumPy RNG, seen-token penalty, top-k/top-p, token caps). `judge.py` implements the full blind rubric, strict JSON schema, thinking-disabled configuration, and token-cap retries `(768, 2048, 4096)`.
- **Coverage, trait attrition & sensitivity reporting:** `analyze.py` and `data/results/entity_binding/{dose_curves,depth_sweep,per_trait_summary}.csv` expose the primary equally weighted surviving-trait estimate (`paired`), per-trait valid counts (`per_trait_summary.csv`), exact trait coverage (`n_traits_scorable/20`), completion coverage (`n_paired/n_total` and `parse_fail_rate`), completion-weighted pooled-valid means (`target_pooled_valid`), and conservative intent-to-treat estimates assigning zero to unscorable attempts (`all_attempts`). Note that in `paired` rows, `n_traits_scorable` and `target_pooled_valid` summarize only surviving paired-scorable observations (e.g., `12` traits and `0.404` for Qwen L16 $\beta=1.7$), whereas in `all_attempts` rows they reflect the zero-filled 20-trait / 640-attempt population (`20` and `0.125`). For Qwen L16 $\beta=1.7$, 198/640 completions (69.1% parse failure) and **12/20 traits** are paired-scorable (8 traits have zero scorable completions): the surviving-trait mean is `0.555`, the pooled-valid mean across the 198 surviving completions is `0.404`, and the zero-filled all-attempts estimate is `0.125`.

## Commands

```bash
# Reproduce Figure 4b, Table 5 (with coverage & sensitivity), Figure 11, and Figure 12 on CPU
python -m experiments.entity_binding.analyze

# Run two-peer steering generation on GPU (includes unsteered baseline + beta=0.0 zero clamp)
python -m experiments.entity_binding.run_steering \
    --model Qwen/Qwen3.5-27B --method orepe --mode prefill \
    --layer 16 --betas 0.0 0.3 0.5 0.9 1.3 1.7 --output outputs/qwen_prefill.jsonl

# Grade completions with a blind OpenAI-compatible LLM judge
python -m experiments.entity_binding.judge \
    --input outputs/qwen_prefill.jsonl --output outputs/qwen_prefill_judged.jsonl
```

Aggregate raw judged JSONL directly into analysis CSVs using `experiments.entity_binding.analyze.aggregate_judged_records(...)`.
