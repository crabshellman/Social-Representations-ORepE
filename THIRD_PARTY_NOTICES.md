# Third-Party Data and Software Notices

The **source code** in this repository (`src/`, `scripts/`, `experiments/`, `tests/`, and `notebooks/`) is released under the [MIT License](LICENSE).

The [ORepE dataset](release_assets/README.md#license) is licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) for the rights held by the authors. This license does not cover third-party evaluation data or model weights.

Evaluation benchmarks and derived result arrays under `data/` that originate from third-party datasets or upstream open-source repositories retain their respective upstream licenses, attribution notices, and usage restrictions. The repository's MIT License applies solely to original software authored for this project and does **not** supersede third-party data or upstream source-code licenses.

---

## 1. Open-Source Psychometrics Project — Statistical "Which Character" Personality Quiz Dataset

- **Repository files covered:**
  - `data/benchmarks/character_alignment/cohorts.json` (50 traits × 100 characters = 5,000 ratings)
  - `data/results/character_alignment/alignment_results.npz` (contains `qwen_human_ratings`, reproducing the same 5,000 human trait means in float32 alongside derived Pearson correlations)
- **Upstream source:** Open-Source Psychometrics Project, Statistical "Which Character" Personality Quiz Dataset (January 2025 aggregate snapshot), <https://openpsychometrics.org/tests/characters/data/>
- **License:** **Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International (CC BY-NC-SA 4.0)** — <https://creativecommons.org/licenses/by-nc-sa/4.0/>
- **Terms & restrictions:** Both files above (to the extent they contain or derive from Open-Source Psychometrics human character ratings) are governed by **CC BY-NC-SA 4.0**, **not** MIT: attribution is required, use is restricted to noncommercial purposes, and adapted material must be shared under CC BY-NC-SA 4.0.
- **Modifications made:** Filtered from the upstream January 2025 character-item averages to 50 traits mapped onto the 170-trait ORepE taxonomy and the top-100 highest-rater characters per trait from works released prior to 2023-01-01 (minimum 520 raters per character-item; 141 unique characters, 5,000 ratings total), normalized JSON field names (`id`, `name`, `work`, `human_rating`, `raters`), attached grammatical subject pronouns (`he`/`she`/`they`), and stored the float32 rating matrix `qwen_human_ratings` in `alignment_results.npz` for Figure 2a scatter reproduction.

---

## 2. SWE-bench Lite — Derived Python Code-Auditing Benchmark

- **Repository file:** `data/benchmarks/code_auditing/patches_120.jsonl` (120 Python patches)
- **Upstream benchmark source:** SWE-bench Lite (Jimenez et al., 2024), <https://www.swebench.com/> and <https://huggingface.co/datasets/princeton-nlp/SWE-bench_Lite> — benchmark harness and metadata licensed under the **MIT License** (bundled verbatim at [`third_party_licenses/SWE-bench_MIT.txt`](third_party_licenses/SWE-bench_MIT.txt)).
- **Bundled verbatim upstream license texts:** Full verbatim license texts fetched at every one of the **82 distinct `(repo, base_commit)` revisions** represented by `patches_120.jsonl` (deduplicated per repository into 27 exact license files) are preserved in [`third_party_licenses/`](third_party_licenses/) and indexed by commit SHA and file SHA-256 in [`third_party_licenses/MANIFEST.json`](third_party_licenses/MANIFEST.json).
- **Complete inventory of all 10 upstream source repositories:** Every record in `patches_120.jsonl` preserves its exact `repo` and `base_commit` SHA. Issue descriptions, code context snippets, and unified diffs derive from the following 10 open-source Python projects (120 records total) and remain subject to each repository's bundled upstream license, copyright attribution, warranty disclaimer, non-endorsement, and modification-notice conditions:

| Upstream Repository | Records | SPDX License | Copyright / Attribution Notice | Upstream License Reference |
| :--- | :---: | :--- | :--- | :--- |
| `sympy/sympy` | 40 | `BSD-3-Clause` | Copyright (c) 2006– SymPy Development Team | <https://github.com/sympy/sympy/blob/master/LICENSE> |
| `django/django` | 31 | `BSD-3-Clause` | Copyright (c) Django Software Foundation and individual contributors | <https://github.com/django/django/blob/main/LICENSE> |
| `matplotlib/matplotlib` | 15 | `Matplotlib` (PSF-based) | Copyright (c) 2012– Matplotlib Development Team; Copyright (c) 2002–2011 John D. Hunter | <https://github.com/matplotlib/matplotlib/blob/main/LICENSE/LICENSE> |
| `sphinx-doc/sphinx` | 12 | `BSD-2-Clause` | Copyright (c) 2007– by the Sphinx team (Georg Brandl et al.) | <https://github.com/sphinx-doc/sphinx/blob/master/LICENSE.rst> |
| `scikit-learn/scikit-learn` | 10 | `BSD-3-Clause` | Copyright (c) 2007– The scikit-learn developers | <https://github.com/scikit-learn/scikit-learn/blob/main/COPYING> |
| `pytest-dev/pytest` | 6 | `MIT` | Copyright (c) 2004– Holger Krekel and others | <https://github.com/pytest-dev/pytest/blob/main/LICENSE> |
| `pallets/flask` | 2 | `BSD-3-Clause` | Copyright (c) 2010– Pallets | <https://github.com/pallets/flask/blob/main/LICENSE.txt> |
| `psf/requests` | 2 | `Apache-2.0` | Copyright (c) Kenneth Reitz / Python Software Foundation | <https://github.com/psf/requests/blob/main/LICENSE> |
| `pydata/xarray` | 1 | `Apache-2.0` | Copyright (c) xarray Developers | <https://github.com/pydata/xarray/blob/main/LICENSE> |
| `astropy/astropy` | 1 | `BSD-3-Clause` | Copyright (c) 2011– Astropy Developers | <https://github.com/astropy/astropy/blob/main/LICENSE.rst> |

- **Summary of modifications & notice compliance:**
  - Selected 120 balanced Python pull-request auditing tasks across the 10 repositories above: 60 official `CORRECT` fixes preserved from SWE-bench Lite and 60 modified `FLAWED` variants intentionally injecting a single concrete logic/edge-case defect (documented in each record's `ground_truth_defect` field), stratified equally into 60 `"clear"` (Unambiguous) and 60 `"borderline"` (Ambiguous) items.
  - Formatted clean unified diffs (`rendered_diff`) and stripped extraneous harness fields while preserving `instance_id`, `repo`, and `base_commit` so users can inspect the exact commit-level license file in each upstream repository.
  - Twelve upstream issue descriptions retain original user-reported local traceback paths (e.g., `/home/...` or `/Users/...`) verbatim from the public GitHub issues.
  - In accordance with BSD-3-Clause, BSD-2-Clause, MIT, Apache-2.0, and Matplotlib license terms: the names of the upstream projects and their contributors are **not** used to endorse or promote this research repository; all upstream excerpts are provided "as is" without warranty of any kind; and all modifications in the 60 `FLAWED` evaluation patches are explicitly labeled (`label: "FLAWED"`, `ground_truth_defect`).

---

## 3. MMLU-Pro — 100-Item Multi-Agent Debate Panel

- **Repository file:** `data/benchmarks/opinion_dynamics/mmlu_pro_panel_100.jsonl`
- **Upstream source:** TIGER-Lab MMLU-Pro (Wang et al., 2024), <https://huggingface.co/datasets/TIGER-Lab/MMLU-Pro> and <https://github.com/TIGER-AI-Lab/MMLU-Pro>
- **License:** **MIT License** (HuggingFace dataset card) / **Apache-2.0** (upstream repository license bundled verbatim at [`third_party_licenses/MMLU-Pro_Apache-2.0.txt`](third_party_licenses/MMLU-Pro_Apache-2.0.txt))
- **Modifications made:** Selected a frozen 100-item 10-option multiple-choice panel (`panel_idx` 0–99) and augmented each item with precomputed Round-0 initial rationales (`correct_rationales`, `wrong_rationales`), `modal_wrong`, and counterbalanced random-control axis assignments (`rand_axis`) used in Appendix L.2.

---

## 4. NRC Valence, Arousal, and Dominance (VAD) Lexicon v2.1 (Not Redistributed)

- **Related code & aggregate output:** `experiments/social_geometry/prepare_nrc_vad.py`, `experiments/social_geometry/run_pca.py`, `data/results/social_geometry/nrc_vad_summary.json`
- **Upstream source:** Saif M. Mohammad (2018), *Obtaining Reliable Human Ratings of Valence, Arousal, and Dominance for 20,000 English Words*, ACL 2018 — <https://saifmohammad.com/WebPages/nrc-vad.html>
- **Redistribution policy:** Per the NRC VAD Lexicon terms of use, per-word lexicon entries are **not redistributed** in this repository. Only aggregate Spearman rank correlations and 95% bootstrap confidence intervals across the 164 matched traits are bundled in `data/results/social_geometry/nrc_vad_summary.json`. Users who independently obtain `NRC-VAD-Lexicon-v2.1.tsv` under its official terms may run:
  ```bash
  python -m experiments.social_geometry.prepare_nrc_vad --nrc-tsv /path/to/NRC-VAD-Lexicon-v2.1.tsv
  ```
  to reproduce word-level correlations and populate the human scatter panel in Figure 3b locally.

---

## 5. Pre-Trained Open-Weight Models (Not Bundled)

Model checkpoints are downloaded separately by the user and remain subject to their respective upstream model licenses:
- **Qwen 3.5 27B:** `Qwen/Qwen3.5-27B`
- **Mistral Small 3.2 24B:** `mistralai/Mistral-Small-3.2-24B-Instruct-2506`
- **Llama 3.3 70B:** `meta-llama/Llama-3.3-70B-Instruct`
