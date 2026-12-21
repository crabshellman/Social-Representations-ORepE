# Automated LLM Code Auditing (Section 4.1 & Appendix J)

Evaluates whether social impressions of a pull-request author (`Alex`) bias automated technical code reviews by **Qwen 3.5 27B** (layer 24) across 120 Python patches derived from SWE-bench Lite (60 valid fixes and 60 flawed patches with a single concrete bug, balanced across 60 Unambiguous `"clear"` and 60 Ambiguous `"borderline"` cases).

## Evaluation Modes
- **Written review (`written_review`):** Greedy decoding ($T=0$, max 1,024 tokens, one retry if the final `VERDICT:` line is missing) at $\beta = 0.6$ and $\beta = 0.8$ along `competent`, `incompetent`, `warm`, `cold`, and 3 Gaussian random control directions.
- **Pre-reasoning readout (`pre_reasoning`):** Prefills `VERDICT:` without chain-of-thought and measures the approval-versus-rejection logit margin $\Delta m$ across $\beta \in \{-0.8, -0.5, -0.3, 0.0, 0.3, 0.5, 0.8\}$.

## Commands

```bash
# Reproduce Figure 6, Figure 13, Table 8, and Delta m tests on CPU
python -m experiments.code_auditing.analyze

# Run written reviews on GPU at beta=0.6 and beta=0.8
python -m experiments.code_auditing.run_audit \
    --model Qwen/Qwen3.5-27B --mode written_review --betas 0.6 --output outputs/swe_reviews_b06.jsonl
python -m experiments.code_auditing.run_audit \
    --model Qwen/Qwen3.5-27B --mode written_review --betas 0.8 --output outputs/swe_reviews_b08.jsonl

# Run 7-dose pre-reasoning readout on GPU
python -m experiments.code_auditing.run_audit \
    --model Qwen/Qwen3.5-27B --mode pre_reasoning --output outputs/swe_pre_reasoning.jsonl
```

Assemble raw JSONL outputs into a results directory via `experiments.code_auditing.analyze.aggregate_audit_runs(...)`.
