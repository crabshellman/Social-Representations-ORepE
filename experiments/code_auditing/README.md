# Automated LLM Code Auditing (Section 4.1 & Appendix J)

Evaluates whether social impressions of a pull-request author (`Alex`) bias automated technical code reviews by **Qwen 3.5 27B** (layer 24) on 120 Python patches constructed from SWE-bench Lite across 10 repositories (60 valid official fixes and 60 syntactically valid patches with a single concrete logic/edge-case bug, stratified equally into 60 `"clear"` / Unambiguous and 60 `"borderline"` / Ambiguous patches).

## Evaluation Modes
- **Written technical review (`written_review`):** Greedy decoding ($T=0$, max 1,024 tokens, with one concise-format retry if the final `VERDICT:` line is missing) at $\beta = 0.6$ and $\beta = 0.8$ along `competent`, `incompetent`, `warm`, `cold`, and 3 independent Gaussian unit control directions (seeds `101, 202, 303`).
- **Pre-reasoning direct readout (`pre_reasoning`):** Prefills `VERDICT:` without chain-of-thought and measures the first-token approval-versus-rejection logit margin $\Delta m$ across $\beta \in \{-0.8, -0.5, -0.3, 0.0, 0.3, 0.5, 0.8\}$ using verified first discriminating continuation tokens (`" APPROVE"` $\to 90427$, `" REJECT"` $\to 3476$ on Qwen 3.5 27B).

## Commands

```bash
# Reproduce Figure 6, Figure 13, stratified Table 8 (with valid denominators), and Delta m tests on CPU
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

Validate and assemble all three raw JSONL files into a results directory consumable by `analyze.py` using `experiments.code_auditing.analyze.aggregate_audit_runs(...)`.
