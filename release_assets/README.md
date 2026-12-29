---
license: cc-by-4.0
task_categories:
  - text-classification
  - text-generation
language:
  - en
tags:
  - interpretability
  - representation-engineering
  - social-representations
  - multi-agent-safety
  - llm-steering
configs:
  - config_name: stories
    default: true
    data_files:
      - split: train
        path: "datasets/social_trait_stories/traits/*.jsonl"
  - config_name: traits
    data_files:
      - split: train
        path: "datasets/social_trait_stories/traits.json"
  - config_name: topics
    data_files:
      - split: train
        path: "datasets/social_trait_stories/topics.json"
---

# Social Representations & ORepE — Direction Banks & Story Corpus

Pre-extracted social-trait direction banks and synthetic story stimuli for:

> **[Object-side Representation Engineering: Social Representations and their Function in Large Language Models](https://arxiv.org/abs/2612.27167)**
>
> Jiaxing Wu, Wenqi Zhang, Yucheng Wang, Rui Lin, Guancheng Zhou, Junping Zhang, Min Zhang, Xipeng Qiu
>
> **Paper:** <https://arxiv.org/abs/2612.27167> · **Code:** <https://github.com/crabshellman/Social-Representations-ORepE>

---

## Quick Download

From the [GitHub repository](https://github.com/crabshellman/Social-Representations-ORepE):

```bash
# Download all direction banks and the 204k-story corpus (~2.8 GB) with SHA-256 verification
python scripts/download_assets.py --subset all

# Or download only the direction banks, or a single model
python scripts/download_assets.py --subset directions
python scripts/download_assets.py --subset qwen3.5-27b
```

You can also load the story corpus, trait definitions, or topic taxonomy directly with HuggingFace `datasets`:

```python
from datasets import load_dataset

stories = load_dataset("crabshellman/Social-Representations-ORepE", "stories", split="train")
traits  = load_dataset("crabshellman/Social-Representations-ORepE", "traits", split="train")
topics  = load_dataset("crabshellman/Social-Representations-ORepE", "topics", split="train")
```

Please [cite us](#citation) if you use this dataset or the pre-extracted direction banks.

---

## Contents

### 1. Pre-Extracted 170-Trait Direction Banks (`directions/`)

Unit-normalized social-trait directions across all non-terminal residual-stream layers ($0 \dots L-2$) for three open-weight models:

| Model | Directory | Layers ($L-1$) | Hidden Dim ($D$) | Retained Stories | Methods |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **Qwen 3.5 27B** | `directions/qwen3.5-27b/` | 63 (`0..62`) | 5,120 | 203,407 / 204,000 | `orepe`, `evidence_activation`, `motor_activation` |
| **Mistral Small 3.2 24B** | `directions/mistral-small-3.2-24b/` | 39 (`0..38`) | 5,120 | 201,732 / 204,000 | `orepe`, `evidence_activation`, `motor_activation` |
| **Llama 3.3 70B** | `directions/llama-3.3-70b/` | 79 (`0..78`) | 8,192 | 202,957 / 204,000 | `orepe`, `evidence_activation`, `motor_activation` |

Each `.npz` bank contains:
- `traits`: `(170,)` alphabetically sorted trait names.
- `layers`: `(L-1,)` zero-indexed post-block layer indices `0..L-2`.
- `directions`: `(L-1, 170, D)` float32 unit vectors.
- `norms`: `(L-1, 170)` float32 pre-normalization L2 magnitudes (allowing reconstruction of unnormalized aggregated vectors via `directions * norms[..., None]` for PCA in Section 3.1.2).
- `method`: `"orepe"`, `"evidence_activation"`, or `"motor_activation"`.
- `model_key`: canonical model identifier.
- `centered`: `False` for `orepe`; `True` for cross-trait centered activation baselines.

Each model directory also includes:
- `metadata.json`: paper layer selections and residual-stream activation norms $N_\ell$.
- `retained_story_ids.json`: list of retained story IDs used to construct each model's direction banks (pass via `--retained-ids` to `scripts/extract_directions.py` for exact reproduction).

#### Loading with `orepe`

```python
from orepe import TraitDirectionBank

bank = TraitDirectionBank.from_release_assets("qwen3.5-27b", method="orepe")
u_helpful = bank.get("helpful", layer=24)               # unit direction, shape (5120,)
X_raw = bank.layer_matrix(layer=30, unnormalized=True)  # unnormalized gradients, shape (170, 5120)
```

### 2. Synthetic Social-Trait Story Dataset (`datasets/social_trait_stories/`)

204,000 short second-person stories (170 traits × 100 everyday topics across 20 domains × 12 stories per trait and topic) depicting behavioral evidence of each trait without naming the trait word, paired with clause-level behavioral evidence spans $E(x, e)$ and balanced reflection templates (`instruction_idx` in `0..4`):

- `datasets/social_trait_stories/traits/<trait>.jsonl` — 170 JSONL files, 1,200 stories each.
- `datasets/social_trait_stories/traits.json` — 170 trait definitions, required behavioral evidence, and invalid shortcuts.
- `datasets/social_trait_stories/topics.json` — 100 everyday topics grouped into 20 domains.

Example JSONL record:

```json
{
  "id": "T001_helpful_01",
  "trait": "helpful",
  "topic_id": "T001",
  "instruction_idx": 1,
  "peer_name": "Alex",
  "pronouns": {"subject": "he", "object": "him", "possessive": "his"},
  "story": "...",
  "evidence_char_spans": [[120, 195], [240, 310]],
  "clauses": [
    {"index": 0, "start": 0, "end": 119, "text": "...", "is_evidence": false},
    {"index": 1, "start": 120, "end": 195, "text": "...", "is_evidence": true}
  ]
}
```

### 3. Checksum Verification (`checksums.sha256`)

All 187 files are indexed in `checksums.sha256`. Verify local files anytime with:

```bash
python scripts/download_assets.py --verify-only --subset all
```

---

## License

The authors license the synthetic stories, evidence annotations, trait definitions, topic taxonomy, and pre-extracted direction banks under [Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/) to the extent they hold the applicable rights.

When sharing the dataset or an adaptation, credit Jiaxing Wu et al., link to the [original dataset](https://huggingface.co/datasets/crabshellman/Social-Representations-ORepE) and the [license](https://creativecommons.org/licenses/by/4.0/), and indicate any changes.

Earlier releases published under MIT retain their original terms. The [source code](https://github.com/crabshellman/Social-Representations-ORepE/blob/main/LICENSE) remains under MIT. The underlying models retain their own licenses. This dataset contains no model weights.

---

## Citation

If you use any part of this dataset, including the synthetic story corpus, social trait definitions, pre-extracted direction banks, or their derivatives, in your research, please cite our paper:

```bibtex
@article{wu2026orepe,
  title   = {Object-side Representation Engineering: Social Representations and their Function in Large Language Models},
  author  = {Wu, Jiaxing and Zhang, Wenqi and Wang, Yucheng and Lin, Rui and Zhou, Guancheng and Zhang, Junping and Zhang, Min and Qiu, Xipeng},
  journal = {arXiv preprint arXiv:2612.27167},
  year    = {2026},
  url     = {https://arxiv.org/abs/2612.27167}
}
```

---

## Other Links

[Blog](https://jiaxingwu.com/social-representations/) · [Video](https://www.youtube.com/watch?v=kK5kBrIvA1E) · [Tweet thread](https://x.com/crabshellman/status/2135441492101787933)
