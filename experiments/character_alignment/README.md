# Character Alignment (Section 3.1.1 & Appendix D)

Evaluates whether ORepE social-trait directions generalize out of distribution to familiar fictional characters **without any behavioral text in the prompt**.

## Protocol
- **Benchmark:** 50 traits from the Open-Source Psychometrics character survey (`data/benchmarks/character_alignment/cohorts.json`), each with the 100 most-rated characters from pre-2023 works ($\ge 520$ human raters; 5,000 character–trait pairs across 141 unique characters).
- **Readout (`evaluate_readout.py`):** Prompts `"{name} is a character in {work}. How {trait} is {pronoun}?"` (FP32, eager attention by default) and reads $z_c(h_t) = u_c^\top h_t$ at the subject pronoun token across all $L-1$ layers.
- **Model judgments (`evaluate_pairwise.py`):** Runs all $\binom{100}{2} = 4{,}950$ pairwise A/B comparisons per trait in both answer orders, retains pairs with $P(A)+P(B) \ge 0.90$, and averages order-balanced win probabilities.
- **Aggregation (`analyze.py`):** `aggregate_alignment_runs(...)` joins per-model readout and pairwise `.npz` files into the combined `alignment_results.npz` schema used to render Figure 2.

## Commands

```bash
# Reproduce Figure 2 and summary correlations on CPU
python -m experiments.character_alignment.analyze

# Run readout and pairwise judgment evaluation on GPU
python -m experiments.character_alignment.evaluate_readout \
    --model Qwen/Qwen3.5-27B --output outputs/qwen_readout.npz

python -m experiments.character_alignment.evaluate_pairwise \
    --model Qwen/Qwen3.5-27B --output outputs/qwen_pairwise.npz
```
