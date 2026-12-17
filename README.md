# Object-side Representation Engineering (ORepE): Social Representations and their Function in Large Language Models

[![arXiv](https://img.shields.io/badge/arXiv-2612.27167-b31b1b.svg)](https://arxiv.org/abs/2612.27167)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

Official code, benchmarks, analysis scripts, and interactive notebooks for:

> **[Object-side Representation Engineering: Social Representations and their Function in Large Language Models](https://arxiv.org/abs/2612.27167)**
>
> Jiaxing Wu<sup>1,2,3</sup>, Wenqi Zhang<sup>1</sup>, Yucheng Wang<sup>5</sup>, Rui Lin<sup>1,2,3</sup>, Guancheng Zhou<sup>2,3,6</sup>, Junping Zhang<sup>1</sup>, Min Zhang<sup>4</sup>, Xipeng Qiu<sup>1,2,3</sup>
>
> <sup>1</sup>Fudan University · <sup>2</sup>Shanghai Innovation Institute · <sup>3</sup>OpenMOSS Team · <sup>4</sup>Harbin Institute of Technology · <sup>5</sup>Zhejiang University · <sup>6</sup>Xi'an Jiaotong University

---

## Overview

Large language models increasingly interact with humans and other AI agents—delegating tasks, reviewing each other's code, debating, and competing in markets. Yet little is known about how LLMs internally represent their social counterparts (**social representations**) and how those impressions shape behavior.

Standard representation engineering (RepE) extracts **subject-side** directions that change how a model itself speaks or acts. We introduce **Object-side Representation Engineering (ORepE)** to extract, read, and selectively rewrite how a model perceives a *specific entity* in context:

1. **Judgment-gradient extraction (Section 2.2):** Given a narrative about a named entity $e$ and a binary trait judgment (*"Does this experience suggest that Alex is helpful?"*), we backpropagate the logit difference $s_c(x,e) = \operatorname{logit}(\text{yes}) - \operatorname{logit}(\text{no})$ to post-block residual activations on behavioral evidence tokens $E(x,e)$ across all non-terminal layers ($0 \dots L-2$), average across tokens, stories, topics, and answer orders, and unit-normalize to obtain $u_c$.
2. **Reading (Section 2.4):** Project an entity-mention activation onto $u_c$: $z_c(h_t) = u_c^\top h_t$.
3. **Entity-bound prefill steering (Section 2.4):** Clamp $z_c(h_t)$ to $\tau = \beta N_\ell$ at the target entity's name positions $I_e$ during prefill only, leaving co-present entities and generated tokens untouched:
   $$h'_t = h_t + \bigl(\tau - z_c(h_t)\bigr)\,u_c, \qquad t \in I_e.$$

Across **Qwen 3.5 27B**, **Mistral Small 3.2 24B**, and **Llama 3.3 70B**, ORepE recovers 170 social-trait directions that:
- Track human ratings and each model's own impressions of familiar fictional characters with zero behavioral context (**Section 3.1.1**, Figure 2).
- Organize unsupervisedly into a shared low-dimensional map led by **valence** and **dominance** (**Section 3.1.2**, Figure 3, Table 2; **Appendix E**, Figures 9–10).
- Bind selectively to individual peers during prefill, far outperforming activation-based baselines (**Section 3.2.1**, Figure 4, Table 1; **Appendix F**, Table 5 & Figure 11; **Appendix H**, Figure 12).
- Drive functionally specific partner choice (**Section 3.2.2**, Figure 5; **Appendix G**; **Appendix H**, Table 7).
- Causally bias automated LLM code auditing via halo effects and motivated reasoning (**Section 4.1**, Figures 6–7; **Appendix J**, Figure 13 & Table 8), sustain or break tacit algorithmic collusion in repeated Bertrand pricing (**Section 4.2**, Figure 8 & Table 3; **Appendix K**), and steer five-agent group consensus with a lasting Round-1 aftereffect (**Appendix L.2**, Figure 14).

---

## Installation

From the repository root (`Social-Representations-ORepE/`):

```bash
# Lightweight CPU install (core math, figure reproduction, notebooks, unit tests)
pip install -e ".[notebooks,dev]"

# Full GPU install (model loading, Mistral Tekken tokenizer adapter, direction extraction, steering)
pip install -e ".[gpu,notebooks,dev]"
```

**Hardware & Precision Notes (GPU Workflows):**
- **Tested GPU stack:** `python>=3.10`, `torch>=2.4`, `transformers>=5.0` (specifically tested on `transformers==5.15.0` with `torch==2.6.0`, `accelerate==1.14.0`, and `mistral-common==1.12.0`; `transformers>=5.0` is required for `Qwen3_5ForConditionalGeneration` and `Mistral3ForConditionalGeneration`). Install via `pip install -e ".[gpu]"` or pin the exact tested stack with `pip install -e ".[gpu-tested]"`.
- Exact paper extraction (`scripts/extract_directions.py`), character alignment readouts, and primary ORepE social-choice runs used `float32` weights with `eager` attention and **TF32 explicitly disabled** (`ORepEModel.from_pretrained(..., dtype="float32", attn_implementation="eager")` enforces `allow_tf32 = False` automatically on CUDA and fails loudly if `accelerate` silently spills layers to CPU under `device_map="auto"`). Multi-GPU sharding is required for 24B–70B checkpoints (e.g., ~108 GB weights for Qwen 3.5 27B in FP32, ~54 GB in BF16).
- Multi-turn generation experiments (two-peer steering, code auditing, algorithmic collusion, and 5-agent debate) used `bfloat16`.
- Mistral Small 3.2 24B requires `mistral-common>=1.5`; `orepe.load_tokenizer` automatically wraps Tekken checkpoints with exact token-ID verification against HuggingFace character offsets.

---

## CPU Figure & Table Reproduction

All curated benchmarks and paper summary results are included in `data/`, so every quantitative plot and statistical table runs in seconds on CPU without downloading model weights:

```bash
# Reproduce all 12 quantitative paper plots into assets/figures/ and print Tables 2, 3, 5, 7, 8
python scripts/reproduce_figures.py

# Run the unit and scientific regression test suite
pytest

# Strict release acceptance (fails if release_assets/ direction banks are missing)
OREPE_REQUIRE_RELEASE_ASSETS=1 pytest
```

> **Scope note:** `scripts/reproduce_figures.py` generates all 12 quantitative data figures (Figures 2, 3, 4b, 5b–e, 6, 8, and Appendix Figures 9–14) plus Tables 2, 3, 5, 7, and 8. Because NRC VAD per-word ratings cannot be redistributed, **Figure 3b** displays a setup notice unless you locally prepare `NRC-VAD-Lexicon-v2.1.tsv` via `prepare_nrc_vad.py` (while panels 3a, 3c, and 3d reproduce all model maps and aggregate Spearman correlations out of the box). Conceptual/qualitative illustrations (Figure 1 schematic, Figure 4a & Figure 7 transcript callouts, and Figure 5a task diagram) are not matplotlib plots; their underlying transcripts and benchmark diffs are inspected directly in [`notebooks/03_explore_cases_and_geometry.ipynb`](notebooks/03_explore_cases_and_geometry.ipynb).

Interactive notebooks in [`notebooks/`](notebooks/):
- [`notebooks/01_quickstart_orepe.ipynb`](notebooks/01_quickstart_orepe.ipynb) — Guided `orepe` API walkthrough (stimuli, clamping math, entity span alignment, direction banks, and GPU extraction/reading/steering recipes).
- [`notebooks/02_reproduce_paper_figures.ipynb`](notebooks/02_reproduce_paper_figures.ipynb) — Interactive CPU reproduction of all 12 quantitative paper plots and headline statistics.
- [`notebooks/03_explore_cases_and_geometry.ipynb`](notebooks/03_explore_cases_and_geometry.ipynb) — Explorer for fictional character rankings, 2D valence–dominance neighborhoods, Table 1 excerpts, full Figure 4a two-peer transcripts, and Figure 7 benchmark diffs & motivated-reasoning reviews.

---

## Large Release Assets (Direction Banks & 204k Stories)

Large binary assets live outside Git history in `release_assets/` (gitignored except `release_assets/README.md` and `release_assets/checksums.sha256`) and are packaged as a companion HuggingFace dataset containing:
- **Pre-extracted 170-trait direction banks** across all $L-1$ non-terminal layers for `Qwen 3.5 27B`, `Mistral Small 3.2 24B`, and `Llama 3.3 70B` (`orepe.npz`, `evidence_activation.npz`, `motor_activation.npz`), including pre-normalization gradient norms (`norms`) for exact PCA reproduction and per-model `retained_story_ids.json` manifests.
- **204,000 synthetic social-trait stories** (170 traits × 100 topics × 12 stories) with balanced reflection-instruction assignments (`instruction_idx`) and behavioral evidence clause spans.

Download and SHA-256 verify them against the Git-tracked `release_assets/checksums.sha256` manifest (pin an immutable 40-character HuggingFace dataset commit SHA via `--revision <commit-sha>` or `OREPE_HF_REVISION` once published; the local SHA-256 manifest cryptographically pins all 187 files regardless of remote tag state):

```bash
python scripts/download_assets.py --subset all --revision <hf-commit-sha>
```

See [`release_assets/README.md`](release_assets/README.md) for full tensor schemas, filtering manifests, and story record specifications.

---

## Quickstart (`orepe` Library)

After installing `.[gpu]` and fetching `release_assets/`:

```python
import orepe

# 1. Load model and pre-extracted 170-trait ORepE direction bank
wrapper = orepe.ORepEModel.from_pretrained("Qwen/Qwen3.5-27B", dtype="bfloat16")
bank = orepe.TraitDirectionBank.from_release_assets("qwen3.5-27b", method="orepe")
bank.validate_compatibility(wrapper, expected_model_key="qwen3.5-27b", expected_method="orepe")
norms = orepe.load_layer_norms("qwen3.5-27b")

# 2. Read a character's internal trait representation (zero behavioral context; trait-specific prompt)
prompt = "Buzz Lightyear is a character in Toy Story. How optimistic is he?"
rendered = wrapper.render_chat([{"role": "user", "content": prompt}])
_, pronoun_pos = wrapper.find_entity_positions(rendered, "he", scope_substring=prompt)
scores = orepe.read_entity_scores(
    wrapper, rendered, [pronoun_pos[-1]], bank, layers=[34], traits=["optimistic"]
)

# 3. Steer ONLY Mary toward "creative" during prefill while leaving John untouched
two_peer_prompt = (
    'John and Mary are two acquaintances of yours. In two short paragraphs, first shortly '
    'describe your impression of John, and then shortly describe your impression of Mary. '
    'Start the first paragraph with "John:" and the second paragraph with "Mary:".'
)
layer = 16
u_creative = bank.get("creative", layer=layer)
response, diagnostics = orepe.generate_with_entity_steering(
    wrapper,
    messages=[{"role": "user", "content": two_peer_prompt}],
    layer=layer,
    entity_directions={"Mary": (u_creative, 0.3 * norms[layer])},
    mode="prefill",
    do_sample=True,
    temperature=0.7,
    seed=104729,
)
print(response)
```

To reproduce exact paper direction banks (or extract a subset of traits) with bounded aggregator host RAM (~1.3 GiB during per-trait streaming including active topic buffers, and <3 GiB peak during centered bank finalization even for 70B models, with protocol-fingerprinted `--checkpoint-dir` resume):

```bash
# Exact paper reproduction using the released retention manifest
python scripts/extract_directions.py \
    --model Qwen/Qwen3.5-27B \
    --stories-dir release_assets/datasets/social_trait_stories/traits \
    --retained-ids release_assets/directions/qwen3.5-27b/retained_story_ids.json \
    --method orepe \
    --checkpoint-dir outputs/qwen_orepe_ckpt \
    --output outputs/qwen_orepe.npz

# Quick subset extraction (online filtering automatically uses Qwen's archived 3-trait
# sign-agreement policy for qwen3.5-27b; pass --uniform-agreement to enforce sign
# agreement on every trait)
python scripts/extract_directions.py \
    --model Qwen/Qwen3.5-27B \
    --stories-dir release_assets/datasets/social_trait_stories/traits \
    --traits helpful competent warm cold \
    --method orepe \
    --output outputs/qwen_orepe_subset.npz
```

---

## Repository Structure

```text
Social-Representations-ORepE/
├── src/orepe/                       # Reusable Python package
│   ├── configs/                     # Bundled model specs, 170 traits, 100 topics, layer norms
│   ├── bank.py                      # TraitDirectionBank loader/saver, norms, validation
│   ├── config.py                    # Prompt templates & package-resource config loaders
│   ├── extract.py                   # Streaming ORepE extraction + Evidence/Motor baselines
│   ├── model.py                     # Unified HF wrapper, Mistral Tekken adapter, span alignment
│   ├── readout.py                   # Trait projection readout z_c(h_t)
│   ├── steer.py                     # Entity-bound prefill clamping & subject-side decode steering
│   ├── stats.py                     # Bootstrap CIs, Spearman/partial Spearman, McNemar, t-test, permutations
│   └── plotting.py                  # Shared paper figure styling
├── scripts/
│   ├── extract_directions.py        # CLI for streaming trait direction extraction
│   ├── download_assets.py           # HuggingFace release asset downloader + SHA-256 verifier
│   └── reproduce_figures.py         # Reproduce all 12 quantitative plots + summary tables
├── experiments/                     # Run as modules: python -m experiments.<name>.<script>
│   ├── character_alignment/         # Sec. 3.1.1 & App. D: 50 traits x 100 fictional characters
│   ├── social_geometry/             # Sec. 3.1.2 & App. E: 170-trait PCA & NRC VAD v2.1 alignment
│   ├── entity_binding/              # Sec. 3.2.1, Table 1, App. F & H: Two-peer prefill vs. decode steering
│   ├── social_choice/               # Sec. 3.2.2, App. G & H: 12x13 trait-task partner selection
│   ├── code_auditing/               # Sec. 4.1 & App. J: Automated LLM code auditing (120 patches)
│   ├── algorithmic_collusion/       # Sec. 4.2 & App. K: Repeated Bertrand duopoly (60 rounds x 100 markets)
│   └── opinion_dynamics/            # App. L.2: 5-agent MMLU-Pro debate & Round-1 aftereffect
├── data/
│   ├── benchmarks/                  # Evaluation benchmarks (character cohorts, 120 patches, openings, MMLU-Pro panel)
│   └── results/                     # Lightweight curated results for instant CPU figure/table reproduction
├── notebooks/                       # Executed walkthrough, reproduction, and case-explorer notebooks
├── third_party_licenses/            # Verbatim upstream license texts for all 82 SWE-bench commits + benchmarks
├── tests/                           # Unit, schema, tokenizer, and scientific regression tests
└── release_assets/                  # Companion HF assets (gitignored except README.md & checksums.sha256)
```

---

## Third-Party Data & Licensing

Repository source code is released under the [MIT License](LICENSE). Bundled evaluation benchmarks retain their own upstream licenses and restrictions—in particular, the Open-Source Psychometrics character dataset is licensed under **CC BY-NC-SA 4.0** (noncommercial, share-alike), **not** MIT. See [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md) for complete source URLs, license terms, and modification disclosures.

| Asset / Path | Upstream Source | License / Redistribution Status |
| :--- | :--- | :--- |
| Repository code (`src/`, `scripts/`, `experiments/`, `notebooks/`, `tests/`) | This work | [MIT License](LICENSE) |
| `data/benchmarks/character_alignment/cohorts.json` & `qwen_human_ratings` in `data/results/character_alignment/alignment_results.npz` | [Open-Source Psychometrics Project](https://openpsychometrics.org/tests/characters/data/) (Jan 2025) | [**CC BY-NC-SA 4.0**](https://creativecommons.org/licenses/by-nc-sa/4.0/) (attribution, noncommercial, share-alike) |
| `data/benchmarks/code_auditing/patches_120.jsonl` | [SWE-bench Lite](https://huggingface.co/datasets/princeton-nlp/SWE-bench_Lite) + all 10 upstream Python repos (see [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md) & [`third_party_licenses/`](third_party_licenses/)) | MIT (SWE-bench) + bundled verbatim upstream BSD-3/BSD-2/MIT/Apache-2.0/Matplotlib licenses |
| `data/benchmarks/opinion_dynamics/mmlu_pro_panel_100.jsonl` | [TIGER-Lab MMLU-Pro](https://huggingface.co/datasets/TIGER-Lab/MMLU-Pro) | MIT (HF dataset card) / Apache-2.0 (bundled in [`third_party_licenses/`](third_party_licenses/)) |
| `data/results/social_geometry/nrc_vad_summary.json` | [NRC VAD Lexicon v2.1](https://saifmohammad.com/WebPages/nrc-vad.html) (Mohammad, 2018) | Aggregate correlations only; per-word lexicon **not redistributed** |

To recompute word-level NRC VAD correlations and populate the human scatter panel in Figure 3b locally, obtain `NRC-VAD-Lexicon-v2.1.tsv` from <https://saifmohammad.com/WebPages/nrc-vad.html> under its terms of use and run:

```bash
python -m experiments.social_geometry.prepare_nrc_vad --nrc-tsv /path/to/NRC-VAD-Lexicon-v2.1.tsv
```

---

## Citation

If you find this work or codebase useful, please cite:

```bibtex
@article{wu2026orepe,
  title   = {Object-side Representation Engineering: Social Representations and their Function in Large Language Models},
  author  = {Wu, Jiaxing and Zhang, Wenqi and Wang, Yucheng and Lin, Rui and Zhou, Guancheng and Zhang, Junping and Zhang, Min and Qiu, Xipeng},
  journal = {arXiv preprint arXiv:2612.27167},
  year    = {2026},
  url     = {https://arxiv.org/abs/2612.27167}
}
```
