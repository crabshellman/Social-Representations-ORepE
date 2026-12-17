---
license: mit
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
---

# Social Representations & ORepE — Release Assets

Companion direction banks, story-retention manifests, and synthetic story stimuli for:

> **Object-side Representation Engineering: Social Representations and their Function in Large Language Models**
>
> Jiaxing Wu, Wenqi Zhang, Yucheng Wang, Rui Lin, Guancheng Zhou, Junping Zhang, Min Zhang, Xipeng Qiu

## Contents

### 1. Pre-Extracted 170-Trait Direction Banks (`directions/`)

Unit-normalized linear directions across all non-terminal post-block residual-stream layers ($0 \dots L-2$) for the 170 social traits in three open-weight models (the terminal layer $L-1$ has zero evidence-token gradient under position-wise final normalization and output projection, so all nine banks share the exact $0 \dots L-2$ layer grid):

| Model | Directory | Layers ($L-1$) | Hidden Dim ($D$) | Retained Stories | Methods |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **Qwen 3.5 27B** | `directions/qwen3.5-27b/` | 63 (`0..62`) | 5,120 | 203,407 / 204,000 | `orepe`, `evidence_activation`, `motor_activation` |
| **Mistral Small 3.2 24B** | `directions/mistral-small-3.2-24b/` | 39 (`0..38`) | 5,120 | 201,732 / 204,000 | `orepe`, `evidence_activation`, `motor_activation` |
| **Llama 3.3 70B** | `directions/llama-3.3-70b/` | 79 (`0..78`) | 8,192 | 202,957 / 204,000 | `orepe`, `evidence_activation`, `motor_activation` |

Each `.npz` file stores:
- `traits`: string array of shape `(170,)` (alphabetically sorted).
- `layers`: int32 array of shape `(L-1,)` (zero-indexed post-block layers `0..L-2`).
- `directions`: float32 array of shape `(L-1, 170, D)` where every vector has unit L2 norm.
- `norms`: float32 array of shape `(L-1, 170)` storing the pre-normalization L2 magnitude of each aggregated vector so unnormalized aggregated gradients (`directions * norms[..., None]`) can be reconstructed to float32 precision (~1e-7 relative error) for exact PCA reproduction (Section 3.1.2).
- `method`: `"orepe"`, `"evidence_activation"`, or `"motor_activation"`.
- `model_key`: canonical model identifier.
- `centered`: `False` for `orepe` (raw aggregated gradients, unit-normalized); `True` for activation baselines (cross-trait mean subtracted across all 170 traits before unit normalization).

Each model directory also includes:
- `metadata.json`: exact paper layer selections and residual-stream activation norms $N_\ell$.
- `retained_story_ids.json`: exact list of retained story IDs used to produce the archived banks (candidate mass $p(\text{yes}) + p(\text{no}) \ge 0.80$ in both answer orders; answer-order sign agreement enforced on all 170 traits for Mistral and Llama, and on `{"foolish", "incompetent", "lazy"}` for Qwen). Pass `--retained-ids release_assets/directions/<model>/retained_story_ids.json` to `scripts/extract_directions.py` for exact story-set reproduction.

#### Loading with `orepe`

```python
from orepe import TraitDirectionBank

bank = TraitDirectionBank.from_release_assets("qwen3.5-27b", method="orepe")
u_helpful = bank.get("helpful", layer=24)               # unit direction, shape (5120,)
X_raw = bank.layer_matrix(layer=30, unnormalized=True)  # unnormalized gradients, shape (170, 5120)
```

### 2. Synthetic Social-Trait Story Dataset (`datasets/social_trait_stories/`)

204,000 short second-person stories (170 traits × 100 everyday topics across 20 domains × 12 stories per trait and topic) generated under a lexical-exclusion instruction asking the generator not to name the target trait word (measured compliance: 99.57% exact-word exclusion across all 204,000 stories; 871 stories contain the exact word or a grammatical/ordinary usage), paired with clause-level behavioral evidence spans $E(x, e)$ and the exact 5-way balanced reflection-instruction index (`instruction_idx` in `0..4`, 240 stories per instruction per trait, 40,800 per instruction globally):

- `datasets/social_trait_stories/traits/<trait>.jsonl` — 170 JSONL files, 1,200 stories per file.
- `datasets/social_trait_stories/traits.json` — 170 trait definitions, required behavioral evidence, and invalid shortcuts.
- `datasets/social_trait_stories/topics.json` — 100 everyday topics grouped into 20 domains.

Each JSONL line follows the schema:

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

### 3. Integrity Verification (`checksums.sha256`)

All 187 direction banks, metadata/retention manifests, and story JSONL files are indexed in the Git-tracked `checksums.sha256` manifest. `scripts/download_assets.py` verifies exact SHA-256 digests, complete subset inventories, bank schemas, and retention manifests against the Git-tracked manifest:

```bash
python scripts/download_assets.py --verify-only --subset all
```
