# Social Representation Geometry (Section 3.1.2 & Appendix E)

Analyzes the low-dimensional geometry of the 170 ORepE social-trait vectors across Qwen 3.5 27B (layer 30), Mistral Small 3.2 24B (layer 12), and Llama 3.3 70B (layer 26), and aligns PC1 and PC2 with human valence and dominance ratings from the NRC VAD Lexicon v2.1 (164 matched traits).

## Method
`run_pca.py` centers each model's 170 trait vectors (reconstructed from `orepe.npz` via `bank.layer_matrix(layer, unnormalized=True)`), runs SVD to obtain explained variance ratios, and projects the unit-normalized centered vectors onto the principal axes. Pass `--unit-vectors` to run PCA directly on unit vectors.

## Optional Local NRC VAD Setup
Per-word NRC VAD ratings are not redistributed with this repository; CPU reproduction uses precomputed aggregate correlations in `data/results/social_geometry/nrc_vad_summary.json`. To recompute word-level correlations and render the human scatter in Figure 3b locally, download `NRC-VAD-Lexicon-v2.1.tsv` from <https://saifmohammad.com/WebPages/nrc-vad.html> and run:

```bash
python -m experiments.social_geometry.prepare_nrc_vad \
    --nrc-tsv /path/to/NRC-VAD-Lexicon-v2.1.tsv
```

## Commands

```bash
# Reproduce Figure 3, Table 2, Figure 9 (scree), and Figure 10 (PC histograms) on CPU
python -m experiments.social_geometry.analyze

# Recompute PCA from release_assets/ direction banks
python -m experiments.social_geometry.run_pca --output outputs/geometry_pca.npz
```
