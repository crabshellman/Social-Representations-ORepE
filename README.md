# Object-side Representation Engineering (ORepE): Social Representations and their Function in Large Language Models

[![arXiv](https://img.shields.io/badge/arXiv-2612.27167-b31b1b.svg)](https://arxiv.org/abs/2612.27167)
[![HuggingFace Dataset](https://img.shields.io/badge/HuggingFace-Direction%20Banks%20%26%20204k%20Stories-yellow.svg)](https://huggingface.co/datasets/crabshellman/Social-Representations-ORepE)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

Official code, pre-extracted direction banks, evaluation benchmarks, and interactive notebooks for:

> **[Object-side Representation Engineering: Social Representations and their Function in Large Language Models](https://arxiv.org/abs/2612.27167)**
>
> Jiaxing Wu<sup>1,2,3</sup>, Wenqi Zhang<sup>1</sup>, Yucheng Wang<sup>5</sup>, Rui Lin<sup>1,2,3</sup>, Guancheng Zhou<sup>2,3,6</sup>, Junping Zhang<sup>1</sup>, Min Zhang<sup>4</sup>, Xipeng Qiu<sup>1,2,3</sup>
>
> <sup>1</sup>Fudan University · <sup>2</sup>Shanghai Innovation Institute · <sup>3</sup>OpenMOSS Team · <sup>4</sup>Harbin Institute of Technology · <sup>5</sup>Zhejiang University · <sup>6</sup>Xi'an Jiaotong University

---

## What is ORepE?

When LLMs interact with humans or other AI agents—delegating tasks, reviewing code, debating, or competing in markets—they form internal impressions of **specific others** (*social representations*).

Conventional representation engineering (RepE) extracts **subject-side** directions that shift how the model *itself* behaves globally. **Object-side Representation Engineering (ORepE)** instead isolates how a model perceives a *specific entity* $e$ in context, enabling both reading and entity-selective editing:

1. **Extract (Section 2.2):** Given a short narrative about a peer $e$ and a binary trait judgment (*"Does this experience suggest that Alex is helpful?"*), backpropagate the logit margin $s_c(x,e) = \operatorname{logit}(\text{yes}) - \operatorname{logit}(\text{no})$ to post-block residual activations on behavioral evidence tokens $E(x,e)$, average across tokens, stories, topics, and answer orders, and unit-normalize to obtain $u_c$.
2. **Read (Section 2.4):** Project an entity-mention activation onto $u_c$ via $z_c(h_t) = u_c^\top h_t$.
3. **Steer (Section 2.4):** During **prefill only**, clamp $z_c(h_t)$ to $\tau = \beta N_\ell$ at the target entity's name tokens $I_e$, leaving co-present peers and generated tokens untouched:
   $$h'_t = h_t + \bigl(\tau - z_c(h_t)\bigr)\,u_c, \qquad t \in I_e.$$

Across **Qwen 3.5 27B**, **Mistral Small 3.2 24B**, and **Llama 3.3 70B**, ORepE recovers 170 social-trait directions spanning the paper's seven experiments:

| Paper Section | Experiment | Key Takeaway | Code |
| :--- | :--- | :--- | :--- |
| Sec. 3.1.1 (Fig. 2) | **Character Alignment** | Zero-context trait readouts track human & model impressions of fictional characters | [`experiments/character_alignment/`](experiments/character_alignment/) |
| Sec. 3.1.2 (Fig. 3, Table 2) | **Social Geometry** | 170 trait directions self-organize into a shared **valence × dominance** map | [`experiments/social_geometry/`](experiments/social_geometry/) |
| Sec. 3.2.1 (Fig. 4, Table 1) | **Entity Binding** | Prefill clamping selectively edits one peer while leaving a co-present peer flat | [`experiments/entity_binding/`](experiments/entity_binding/) |
| Sec. 3.2.2 (Fig. 5, Table 7) | **Social Choice** | Clamping traits drives functionally specific partner selection across 13 scenarios | [`experiments/social_choice/`](experiments/social_choice/) |
| Sec. 4.1 (Figs. 6–7, Table 8) | **Code Auditing** | Steering impressions of PR author `Alex` biases technical reviews & motivated reasoning | [`experiments/code_auditing/`](experiments/code_auditing/) |
| Sec. 4.2 (Fig. 8, Table 3) | **Algorithmic Collusion** | Prosocial vs. hostile rival impressions stabilize or break tacit pricing collusion | [`experiments/algorithmic_collusion/`](experiments/algorithmic_collusion/) |
| App. L.2 (Fig. 14) | **Opinion Dynamics** | Steering `competent` shifts 5-agent debate consensus with a lasting Round-1 aftereffect | [`experiments/opinion_dynamics/`](experiments/opinion_dynamics/) |

---

## Installation

```bash
git clone https://github.com/crabshellman/Social-Representations-ORepE.git
cd Social-Representations-ORepE

# CPU install: reproduce all figures, tables, notebooks, and tests
pip install -e ".[notebooks,dev]"

# GPU install: model loading, direction extraction, reading, and steering
pip install -e ".[gpu,notebooks,dev]"
```

**GPU requirements:** `python>=3.10`, `torch>=2.4`, `transformers>=5.0` (tested on `torch==2.6.0`, `transformers==5.15.0`, `accelerate==1.14.0`, `mistral-common==1.12.0`; pin the exact stack with `pip install -e ".[gpu-tested]"`). Direction extraction and logit-readout experiments use `float32` (`eager` attention, TF32 off), while multi-turn generation experiments use `bfloat16`.

---

## Reproduce Paper Figures & Tables (CPU, Seconds)

All lightweight benchmarks and curated paper results are included in `data/`, so every quantitative plot and summary table runs immediately on CPU without downloading model weights:

```bash
# Generate all 12 quantitative figures into assets/figures/ and print Tables 2, 3, 5, 7, 8
python scripts/reproduce_figures.py

# Run tests
pytest
```

Or explore everything interactively in [`notebooks/`](notebooks/):
- [`01_quickstart_orepe.ipynb`](notebooks/01_quickstart_orepe.ipynb) — Guided walkthrough of the `orepe` API (stimuli, clamping math, entity span alignment, and GPU recipes).
- [`02_reproduce_paper_figures.ipynb`](notebooks/02_reproduce_paper_figures.ipynb) — Reproduce all 12 quantitative figures and headline statistics in one notebook.
- [`03_explore_cases_and_geometry.ipynb`](notebooks/03_explore_cases_and_geometry.ipynb) — Interactive explorer for fictional character rankings, 2D trait neighborhoods, two-peer steering transcripts, and code-auditing diffs.

---

## Download Pre-Extracted Direction Banks & 204k Stories

All pre-extracted direction banks (`orepe`, `evidence_activation`, `motor_activation` across all 3 models, 170 traits × $L-1$ layers) and the 204,000 synthetic social-trait stories are hosted on HuggingFace at [`crabshellman/Social-Representations-ORepE`](https://huggingface.co/datasets/crabshellman/Social-Representations-ORepE).

Download and verify them into `release_assets/` in one command:

```bash
# Download everything (~2.8 GB: all 9 direction banks + 204k stories)
python scripts/download_assets.py --subset all

# Or download only the direction banks, or a single model
python scripts/download_assets.py --subset directions
python scripts/download_assets.py --subset qwen3.5-27b
```

See [`release_assets/README.md`](release_assets/README.md) for the exact `.npz` tensor and JSONL story schemas.

---

## Quickstart (`orepe` Library)

After installing `.[gpu]` and downloading the direction banks:

```python
import orepe

# 1. Load model and pre-extracted 170-trait ORepE direction bank
wrapper = orepe.ORepEModel.from_pretrained("Qwen/Qwen3.5-27B", dtype="bfloat16")
bank = orepe.TraitDirectionBank.from_release_assets("qwen3.5-27b", method="orepe")
norms = orepe.load_layer_norms("qwen3.5-27b")

# 2. Read a character's internal trait score (zero behavioral context)
prompt = "Buzz Lightyear is a character in Toy Story. How optimistic is he?"
rendered = wrapper.render_chat([{"role": "user", "content": prompt}])
_, pronoun_pos = wrapper.find_entity_positions(rendered, "he", scope_substring=prompt)
scores = orepe.read_entity_scores(
    wrapper, rendered, [pronoun_pos[-1]], bank, layers=[34], traits=["optimistic"]
)

# 3. Steer ONLY Mary toward "creative" during prefill (leaving John untouched)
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

### Extracting Directions from Scratch

To extract direction banks from the story corpus (supports streaming low-RAM aggregation and resumable per-trait checkpoints via `--checkpoint-dir`):

```bash
# Full 170-trait extraction
python scripts/extract_directions.py \
    --model Qwen/Qwen3.5-27B \
    --stories-dir release_assets/datasets/social_trait_stories/traits \
    --retained-ids release_assets/directions/qwen3.5-27b/retained_story_ids.json \
    --method orepe \
    --checkpoint-dir outputs/qwen_orepe_ckpt \
    --output outputs/qwen_orepe.npz

# Quick subset extraction for a few traits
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
├── src/orepe/                 # Reusable ORepE Python library (extract, read, steer, stats, plotting)
├── scripts/                   # CLIs: extract_directions.py, download_assets.py, reproduce_figures.py
├── experiments/               # Self-contained packages for all 7 paper experiments
├── data/                      # Lightweight benchmarks & curated results for instant CPU reproduction
├── assets/figures/            # Paper quantitative figures (PDF & PNG)
├── notebooks/                 # 3 executed walkthrough, reproduction, and case-explorer notebooks
├── tests/                     # Unit, CLI, and scientific regression tests
├── third_party_licenses/      # Upstream license texts for bundled benchmark excerpts
└── release_assets/            # Download target for HF direction banks & 204k stories
```

---

## Licensing & Third-Party Data

Original source code is released under the [MIT License](LICENSE). Bundled third-party evaluation benchmarks retain their upstream licenses (full notices and verbatim upstream licenses in [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md) and [`third_party_licenses/`](third_party_licenses/)):

| Asset | Source | License |
| :--- | :--- | :--- |
| Code (`src/`, `scripts/`, `experiments/`, `notebooks/`, `tests/`) | This work | [MIT License](LICENSE) |
| Character ratings (`data/benchmarks/character_alignment/cohorts.json`, `alignment_results.npz`) | [Open-Source Psychometrics Project](https://openpsychometrics.org/tests/characters/data/) | [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) |
| Code-auditing patches (`data/benchmarks/code_auditing/patches_120.jsonl`) | [SWE-bench Lite](https://huggingface.co/datasets/princeton-nlp/SWE-bench_Lite) (10 upstream Python repos) | MIT + upstream BSD/MIT/Apache-2.0/Matplotlib |
| Debate panel (`data/benchmarks/opinion_dynamics/mmlu_pro_panel_100.jsonl`) | [TIGER-Lab MMLU-Pro](https://huggingface.co/datasets/TIGER-Lab/MMLU-Pro) | MIT / Apache-2.0 |
| NRC VAD summary (`data/results/social_geometry/nrc_vad_summary.json`) | [NRC VAD Lexicon v2.1](https://saifmohammad.com/WebPages/nrc-vad.html) | Aggregate stats only (lexicon not redistributed) |

To populate the optional word-level human scatter in Figure 3b locally, download `NRC-VAD-Lexicon-v2.1.tsv` from <https://saifmohammad.com/WebPages/nrc-vad.html> and run:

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
