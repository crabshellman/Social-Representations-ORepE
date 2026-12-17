# Social Representation Geometry (Section 3.1.2 & Appendix E)

Analyzes the low-dimensional geometry of the 170 ORepE social-trait vectors across Qwen 3.5 27B (layer 30), Mistral Small 3.2 24B (layer 12), and Llama 3.3 70B (layer 26), and validates PC1 and PC2 against human NRC VAD Lexicon v2.1 ratings (164 matched trait words).

## Methodology Note
Following the paper's archived PCA pipeline, `run_pca.py` reconstructs each layer's unnormalized aggregated gradient matrix via `bank.layer_matrix(layer, unnormalized=True)` (using the `norms` stored in `orepe.npz`), centers across the 170 traits, computes SVD explained variance ratios $s_k^2 / \sum_j s_j^2$, and computes per-trait cosines between the unit-normalized centered trait vectors and the principal axes. Pass `--unit-vectors` to run a sensitivity check on unit-normalized directions directly.

## Local NRC VAD Lexicon Setup
Per-word NRC VAD Lexicon v2.1 ratings are not redistributed with this repository. CPU reproduction uses precomputed aggregate correlations in `data/results/social_geometry/nrc_vad_summary.json`. To recompute from raw ratings and render the 164-word human scatter in Figure 3b, obtain `NRC-VAD-Lexicon-v2.1.tsv` from <https://saifmohammad.com/WebPages/nrc-vad.html> (Mohammad, 2018) and run:

```bash
python -m experiments.social_geometry.prepare_nrc_vad \
    --nrc-tsv /path/to/NRC-VAD-Lexicon-v2.1.tsv
```

## Commands

```bash
# Reproduce Figure 3, Table 2, Figure 9 (scree), and Figure 10 (PC histograms) on CPU
python -m experiments.social_geometry.analyze

# Recompute PCA from scratch using release_assets/ direction banks
python -m experiments.social_geometry.run_pca --output outputs/geometry_pca.npz
```
