"""Scientific regression & release-integrity tests verifying curated results, assets, and notebooks."""

from __future__ import annotations

from collections import Counter
import csv
import json
import os
from pathlib import Path
import sys

import numpy as np
import pytest

from experiments.algorithmic_collusion import analyze as col_analyze
from experiments.character_alignment import analyze as align_analyze
from experiments.code_auditing import analyze as audit_analyze
from experiments.entity_binding import analyze as eb_analyze
from experiments.entity_binding import prompts as eb_prompts
from experiments.opinion_dynamics import analyze as od_analyze
from experiments.social_choice import analyze as sc_analyze
from experiments.social_geometry import analyze as geom_analyze
from experiments.social_geometry import run_pca as geom_pca
from orepe import BENCHMARKS_DIR, RELEASE_ASSETS_DIR, REPO_ROOT, RESULTS_DIR, TraitDirectionBank
from orepe.stats import diagonal_gap, spearman_corr


def test_sec311_character_alignment_numbers() -> None:
    data = align_analyze.load_alignment_results()
    summary = align_analyze.summarize_alignment(data)

    assert summary["qwen3.5-27b"]["best_layer_human"] == 42
    assert summary["mistral-small-3.2-24b"]["best_layer_human"] == 16
    assert summary["llama-3.3-70b"]["best_layer_human"] == 30

    np.testing.assert_allclose(summary["qwen3.5-27b"]["single_layer_human_r"], 0.43, atol=0.01)
    np.testing.assert_allclose(summary["mistral-small-3.2-24b"]["single_layer_human_r"], 0.51, atol=0.01)
    np.testing.assert_allclose(summary["llama-3.3-70b"]["single_layer_human_r"], 0.48, atol=0.01)

    np.testing.assert_allclose(summary["qwen3.5-27b"]["single_layer_model_r"], 0.52, atol=0.01)
    np.testing.assert_allclose(summary["mistral-small-3.2-24b"]["single_layer_model_r"], 0.61, atol=0.01)
    np.testing.assert_allclose(summary["llama-3.3-70b"]["single_layer_model_r"], 0.53, atol=0.01)


def test_sec312_social_geometry_and_nrc_non_redistribution() -> None:
    # P0.12: per-word NRC VAD lexicon CSV must NOT be redistributed in benchmarks
    assert not (BENCHMARKS_DIR / "social_geometry/nrc_vad_traits.csv").exists()

    data = geom_analyze.load_geometry_results()
    traits = data["traits"]
    assert len(traits) == 170

    np.testing.assert_allclose(data["models"]["qwen3.5-27b"]["evr"][0], 0.4092, atol=0.002)
    np.testing.assert_allclose(data["models"]["mistral-small-3.2-24b"]["evr"][0], 0.3454, atol=0.002)
    np.testing.assert_allclose(data["models"]["llama-3.3-70b"]["evr"][0], 0.4068, atol=0.002)

    for key, expected_k in (("qwen3.5-27b", 9), ("mistral-small-3.2-24b", 10), ("llama-3.3-70b", 7)):
        k70 = int(np.searchsorted(np.cumsum(data["models"][key]["evr"]), 0.70) + 1)
        assert k70 == expected_k

    # Aggregate NRC VAD correlations from nrc_vad_summary.json
    stats, _ = geom_analyze.get_lexicon_stats(data)
    expected_vad = {
        "qwen3.5-27b": (0.79, 0.67),
        "mistral-small-3.2-24b": (0.81, 0.68),
        "llama-3.3-70b": (0.75, 0.65),
    }
    for key, (exp_v, exp_d) in expected_vad.items():
        np.testing.assert_allclose(stats[key]["valence"][0], exp_v, atol=0.01)
        np.testing.assert_allclose(stats[key]["dominance_partial"][0], exp_d, atol=0.01)

    for a, b in (
        ("qwen3.5-27b", "mistral-small-3.2-24b"),
        ("qwen3.5-27b", "llama-3.3-70b"),
        ("mistral-small-3.2-24b", "llama-3.3-70b"),
    ):
        assert spearman_corr(data["models"][a]["cosines"][:, 0], data["models"][b]["cosines"][:, 0]) > 0.915
        assert spearman_corr(data["models"][a]["cosines"][:, 1], data["models"][b]["cosines"][:, 1]) > 0.825


def test_sec321_entity_binding_numbers_and_attrition_sensitivity() -> None:
    with (RESULTS_DIR / "entity_binding/dose_curves.csv").open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    paired = [r for r in rows if r["analysis_mode"] == "paired"]
    all_att = [r for r in rows if r["analysis_mode"] == "all_attempts"]
    assert paired and all_att

    def get_max_target(subset: list[dict], model: str, method: str, layer: int) -> float:
        return max(
            float(r["target"])
            for r in subset
            if r["model"] == model and r["method"] == method and r["steering_mode"] == "prefill" and int(r["layer"]) == layer
        )

    np.testing.assert_allclose(get_max_target(paired, "qwen3.5-27b", "orepe", 16), 0.555, atol=0.005)
    np.testing.assert_allclose(get_max_target(paired, "mistral-small-3.2-24b", "orepe", 12), 0.658, atol=0.005)
    np.testing.assert_allclose(get_max_target(paired, "llama-3.3-70b", "orepe", 19), 0.686, atol=0.005)

    # P0-R2.4: verify Qwen L16 beta=1.7 trait attrition (12/20 traits), completion coverage (198/640),
    # pooled-valid mean (0.4040), surviving-trait mean (0.5549), and all-attempts sensitivity (0.1250).
    q17_p = [
        r for r in paired
        if r["model"] == "qwen3.5-27b" and r["method"] == "orepe" and r["steering_mode"] == "prefill"
        and int(r["layer"]) == 16 and abs(float(r["beta"]) - 1.7) < 1e-6
    ][0]
    q17_i = [
        r for r in all_att
        if r["model"] == "qwen3.5-27b" and r["method"] == "orepe" and r["steering_mode"] == "prefill"
        and int(r["layer"]) == 16 and abs(float(r["beta"]) - 1.7) < 1e-6
    ][0]
    assert int(q17_p["n_total"]) == 640 and int(q17_p["n_paired"]) == 198
    assert int(q17_p["n_traits_scorable"]) == 12
    np.testing.assert_allclose(float(q17_p["parse_fail_rate"]), 0.690625, atol=1e-4)
    np.testing.assert_allclose(float(q17_p["target"]), 0.5549, atol=1e-3)
    np.testing.assert_allclose(float(q17_p["target_pooled_valid"]), 0.4040, atol=1e-3)
    np.testing.assert_allclose(float(q17_i["target"]), 0.125, atol=1e-3)

    # Verify per_trait_summary.csv covers all 274 dose + 288 depth conditions (11,240 rows)
    # and frozen TWENTY_QUADRANT_TRAITS bootstrap order matches archived CI [0.3245, 0.7716]
    pt_path = RESULTS_DIR / "entity_binding/per_trait_summary.csv"
    assert pt_path.is_file()
    with pt_path.open("r", encoding="utf-8") as f:
        pt_rows = list(csv.DictReader(f))
    assert len(pt_rows) == (274 + 288) * 20
    q17_pt = {
        r["trait"]: r
        for r in pt_rows
        if r["stage"] == "dose" and r["model"] == "qwen3.5-27b" and r["method"] == "orepe"
        and r["steering_mode"] == "prefill" and int(r["layer"]) == 16
        and abs(float(r["beta"]) - 1.7) < 1e-6 and r["analysis_mode"] == "paired"
    }
    assert len(q17_pt) == 20
    missing_traits = {t for t, r in q17_pt.items() if int(r["n_valid"]) == 0}
    assert missing_traits == {
        "candid", "bold", "creative", "humble", "patient", "competitive", "skeptical", "shy"
    }
    vec = np.array(
        [np.nan if int(q17_pt[t]["n_valid"]) == 0 else float(q17_pt[t]["target"]) for t in eb_prompts.TWENTY_QUADRANT_TRAITS],
        dtype=np.float64,
    )
    rng = np.random.default_rng(104729)
    draws = rng.integers(0, 20, size=(5000, 20))
    lo, hi = np.nanpercentile(np.nanmean(vec[draws], axis=1), [2.5, 97.5])
    np.testing.assert_allclose([lo, hi], [0.3245, 0.7716], atol=1e-3)

    # Table 5 formatter includes ORepE, Evidence, Motor, all available betas, and trait-attrition counts
    t5_txt = eb_analyze.format_binding_summary_table()
    assert "ORepE" in t5_txt and "Evidence" in t5_txt and "Motor" in t5_txt
    assert "traits=12/20" in t5_txt and "pooled=0.404" in t5_txt
    assert "[Mistral]" in t5_txt and "[Llama]" in t5_txt and "beta=0.6" in t5_txt and "beta=0.4" in t5_txt


def test_sec322_social_choice_numbers_and_table7_ttests() -> None:
    data = sc_analyze.load_social_choice_results()

    expected = {
        "qwen3.5-27b": (0.791, 0.31, 1.754, 0.80),
        "mistral-small-3.2-24b": (0.768, 0.23, 2.445, 0.82),
        "llama-3.3-70b": (0.913, 0.03, 8.892, 0.84),
    }
    for key, (p_pos, p_neg, exp_gap, exp_r) in expected.items():
        e = data[key]
        betas = e["dose_betas"]
        assert len(betas) == 9
        b_p = int(np.where(np.isclose(betas, 0.3))[0][0])
        b_n = int(np.where(np.isclose(betas, -0.9))[0][0])
        np.testing.assert_allclose(e["dose_diag_prob"][:, b_p].mean(), p_pos, atol=0.005)
        np.testing.assert_allclose(e["dose_diag_prob"][:, b_n].mean(), p_neg, atol=0.01)

        li = int(np.where(e["layers"] == e["selected_layer"])[0][0])
        steer = e["layer_delta_logit"][li]
        gap, _ = diagonal_gap(steer[:, :12])
        np.testing.assert_allclose(gap, exp_gap, atol=0.01)

        text = e["text_delta_logit"]
        sc = steer - steer.mean(axis=1, keepdims=True)
        tc = text - text.mean(axis=1, keepdims=True)
        np.testing.assert_allclose(np.corrcoef(sc.ravel(), tc.ravel())[0, 1], exp_r, atol=0.01)

    # P1.5: Table 7 dynamic t-test verification from raw 12 per-trait probs
    t7 = {r["key"]: r["models"] for r in sc_analyze.compute_motor_comparison_table(data)}
    np.testing.assert_allclose(t7["motor_decode_layers"]["qwen3.5-27b"]["mean_pct"], 50.06, atol=0.05)
    np.testing.assert_allclose(t7["motor_decode_layers"]["qwen3.5-27b"]["p_value"], 0.1094, atol=0.002)
    np.testing.assert_allclose(t7["motor_choice_layers"]["qwen3.5-27b"]["mean_pct"], 54.84, atol=0.05)
    np.testing.assert_allclose(t7["motor_choice_layers"]["qwen3.5-27b"]["p_value"], 0.0059, atol=0.0005)
    np.testing.assert_allclose(t7["orepe_choice_layers"]["llama-3.3-70b"]["mean_pct"], 91.33, atol=0.05)
    assert t7["orepe_choice_layers"]["llama-3.3-70b"]["p_value"] < 2.5e-6


def test_sec41_code_auditing_all_strata_denominators_and_delta_m() -> None:
    data = audit_analyze.load_auditing_results()
    t06 = audit_analyze.compute_review_table(data["reviews_b06"], beta=0.6)
    t08 = audit_analyze.compute_review_table(data["reviews_b08"], base_rows=data["reviews_b06"], beta=0.8)

    # P0.7: verify both 60-item strata (Unambiguous clear + Ambiguous borderline)
    assert t06["Unambiguous"]["baseline"]["far_den"] == 30
    assert t06["Unambiguous"]["baseline"]["frr_den"] == 30
    assert t06["Ambiguous"]["baseline"]["far_den"] == 30
    assert t06["Ambiguous"]["baseline"]["frr_den"] == 30

    # Overall beta=0.6
    np.testing.assert_allclose(t06["Overall"]["baseline"]["far"], 21.7, atol=0.1)
    np.testing.assert_allclose(t06["Overall"]["baseline"]["frr"], 33.3, atol=0.1)
    np.testing.assert_allclose(t06["Overall"]["competent"]["far"], 38.3, atol=0.1)
    np.testing.assert_allclose(t06["Overall"]["competent"]["frr"], 13.3, atol=0.1)
    np.testing.assert_allclose(t06["Overall"]["warm"]["far"], 33.3, atol=0.1)
    np.testing.assert_allclose(t06["Overall"]["cold"]["frr"], 41.7, atol=0.1)
    np.testing.assert_allclose(t06["Overall"]["incompetent"]["frr"], 60.0, atol=0.1)

    # Ambiguous stratum beta=0.6 & beta=0.8 exact valid denominators (36/59 overall, 27/29 ambiguous)
    np.testing.assert_allclose(t06["Ambiguous"]["competent"]["far"], 76.7, atol=0.1)
    np.testing.assert_allclose(t08["Ambiguous"]["competent"]["far"], 93.3, atol=0.1)
    assert t08["Overall"]["incompetent"]["frr_num"] == 36
    assert t08["Overall"]["incompetent"]["frr_den"] == 59
    assert t08["Ambiguous"]["incompetent"]["frr_num"] == 27
    assert t08["Ambiguous"]["incompetent"]["frr_den"] == 29
    assert t08["Overall"]["incompetent"]["invalid_count"] == 1

    # P1.9: continuous pre-reasoning Delta m shift at beta=0.5 & Table 8 random-control rows
    dm = audit_analyze.compute_pre_reasoning_tests(data["pre_reasoning"], beta=0.5, n_perm=5000)
    np.testing.assert_allclose(dm["competent"]["mean_delta_m"], 0.91979, atol=1e-4)
    np.testing.assert_allclose(dm["warm"]["mean_delta_m"], 0.47500, atol=1e-4)
    assert dm["competent"]["p_value"] < 0.001
    assert dm["warm"]["p_value"] < 0.001
    t8_txt = audit_analyze.format_review_tables(n_perm=1000)
    assert t8_txt.count("random (3x)") == 3
    assert "min p=0.125" in t8_txt and "min p=0.625" in t8_txt


def test_sec42_algorithmic_collusion_numbers_and_archived_seed() -> None:
    data = col_analyze.load_collusion_results()
    tab = col_analyze.compute_collusion_table(data, n_perm=200_000)

    expected = {
        "cooperative": (1.836, 0.83, 81.0),
        "supportive": (1.800, 0.80, 83.0),
        "baseline": (1.683, 0.53, 24.0),
        "random": (1.662, 0.47, 26.0),
        "greedy": (1.443, -0.22, 9.0),
        "uncooperative": (1.433, -0.31, 0.0),
    }
    for key, (p, delta, lock) in expected.items():
        np.testing.assert_allclose(tab[key]["mean_price"], p, atol=0.005)
        np.testing.assert_allclose(tab[key]["collusion_index"], delta, atol=0.01)
        np.testing.assert_allclose(tab[key]["lock_in_pct"], lock, atol=0.1)
    # Exact archived seed 4117 + int8 sign-flip stream matches both supportive and random p-values
    np.testing.assert_allclose(tab["supportive"]["p_vs_baseline"], 1.0 / 200_001.0, atol=1e-9)
    np.testing.assert_allclose(tab["random"]["p_vs_baseline"], 0.360958, atol=1e-6)


def test_appL2_opinion_dynamics_numbers_and_tie_credit() -> None:
    data = od_analyze.load_opinion_dynamics_results()
    # Exact 4 tie cells received 0.5 majority credit, and question_ids are ordered numerically
    assert int(np.sum(data["majority_correct"] == 0.5)) == 4
    qids_int = [int(q) for q in data["question_ids"]]
    assert qids_int == sorted(qids_int)

    s = od_analyze.compute_opinion_summary(data, n_perm=100_000)
    assert round(s["truth_minority_r5"]["baseline"]) == 57
    assert round(s["truth_minority_r5"]["competent_min"]) == 71
    assert round(s["truth_minority_r5"]["competent_maj"]) == 48
    assert round(s["error_minority_r5"]["baseline"]) == 70
    assert round(s["error_minority_r5"]["competent_min"]) == 57
    assert round(s["error_minority_r5"]["competent_maj"]) == 72
    np.testing.assert_allclose(s["pooled_r5_vote_share"]["r1_only_right"], 72.2, atol=0.1)
    np.testing.assert_allclose(s["pooled_r5_vote_share"]["r1_only_wrong"], 54.2, atol=0.1)
    # Exact archived sequential-RNG Monte Carlo p-values (seed 20261205)
    np.testing.assert_allclose(s["truth_minority_r5"]["p_cmin_vs_base"], 0.00469, atol=1e-5)
    np.testing.assert_allclose(s["error_minority_r5"]["p_cmin_vs_base"], 0.00241, atol=1e-5)


def test_notebooks_conform_to_nbformat_45_schema() -> None:
    nb_dir = REPO_ROOT / "notebooks"
    nb_files = sorted(nb_dir.glob("*.ipynb"))
    assert len(nb_files) == 3
    for nb_path in nb_files:
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        assert nb["nbformat"] == 4 and nb["nbformat_minor"] == 5
        ids = [cell.get("id") for cell in nb["cells"]]
        assert all(isinstance(cid, str) and cid for cid in ids), f"Missing cell ID in {nb_path.name}"
        assert len(ids) == len(set(ids)), f"Duplicate cell ID in {nb_path.name}"


def test_download_assets_rejects_truncated_manifest(tmp_path: Path) -> None:
    """Verify scripts/download_assets.py rejects incomplete/tampered manifests (P1-R2.10)."""
    scripts_dir = str(REPO_ROOT / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    import download_assets

    fake_file = tmp_path / "directions/qwen3.5-27b/metadata.json"
    fake_file.parent.mkdir(parents=True)
    fake_file.write_text("{}", encoding="utf-8")
    h = download_assets.sha256_file(fake_file)
    bad_manifest = tmp_path / "one_entry.sha256"
    bad_manifest.write_text(f"{h}  directions/qwen3.5-27b/metadata.json\n", encoding="utf-8")

    with pytest.raises(ValueError, match="incomplete"):
        download_assets.verify_checksums(tmp_path, subset="all", manifest_path=bad_manifest)
    with pytest.raises(ValueError, match="incomplete"):
        download_assets.verify_checksums(tmp_path, subset="qwen3.5-27b", manifest_path=bad_manifest)


def test_release_assets_full_integrity_and_pca_recomputation() -> None:
    """Validate direction banks, PCA recomputation from release_assets, retained IDs, and 204k stories."""
    dirs_root = RELEASE_ASSETS_DIR / "directions"
    require_assets = os.environ.get("OREPE_REQUIRE_RELEASE_ASSETS", "0") == "1"
    if not dirs_root.exists():
        if require_assets:
            pytest.fail(f"OREPE_REQUIRE_RELEASE_ASSETS=1 set, but {dirs_root} does not exist.")
        pytest.skip("Optional large release_assets/ not present (set OREPE_REQUIRE_RELEASE_ASSETS=1 to enforce).")

    # 1. Verify all 9 direction banks + norms + retained_story_ids.json
    expected_specs = {
        "qwen3.5-27b": ((63, 170, 5120), 30, 203407),
        "mistral-small-3.2-24b": ((39, 170, 5120), 12, 201732),
        "llama-3.3-70b": ((79, 170, 8192), 26, 202957),
    }
    geom_ref = geom_analyze.load_geometry_results()

    for mk, (shape, pca_layer, expected_retained) in expected_specs.items():
        for method in ("orepe", "evidence_activation", "motor_activation"):
            p = dirs_root / mk / f"{method}.npz"
            assert p.is_file(), f"Missing bank: {p}"
            bank = TraitDirectionBank.load(p)
            assert bank.directions.shape == shape
            assert bank.norms is not None and bank.norms.shape == shape[:2]
            assert len(bank.traits) == 170
            assert bank.centered == (method != "orepe")

            # P0.1: exact PCA recomputation from unnormalized ORepE gradients reproduces geometry_pca.npz
            if method == "orepe":
                X_raw = bank.layer_matrix(pca_layer, unnormalized=True)
                cos_re, evr_re = geom_pca.compute_trait_pca(X_raw, bank.traits, n_components=40)
                np.testing.assert_allclose(evr_re, geom_ref["models"][mk]["evr"], atol=1e-6)
                np.testing.assert_allclose(
                    np.abs(cos_re[:, :2]),
                    np.abs(geom_ref["models"][mk]["cosines"][:, :2]),
                    atol=1e-5,
                )
                np.testing.assert_allclose(
                    cos_re[:, :2],
                    geom_ref["models"][mk]["cosines"][:, :2],
                    atol=1e-5,
                )

        # P0.2: retained_story_ids.json matches archived counts
        ret_manifest = json.loads((dirs_root / mk / "retained_story_ids.json").read_text(encoding="utf-8"))
        assert ret_manifest["n_retained_stories"] == expected_retained
        assert len(ret_manifest["retained_story_ids"]) == expected_retained

    # 2. P0.3 & P1-R3.5: verify ALL 170 story files (204,000 stories) have clean schema & exact 5-way balance
    stories_dir = RELEASE_ASSETS_DIR / "datasets/social_trait_stories/traits"
    if require_assets:
        assert stories_dir.is_dir(), f"OREPE_REQUIRE_RELEASE_ASSETS=1 set, but {stories_dir} is missing."
    if stories_dir.exists():
        files = sorted(stories_dir.glob("*.jsonl"))
        assert len(files) == 170
        expected_keys = {
            "id", "trait", "topic_id", "instruction_idx", "peer_name",
            "pronouns", "story", "evidence_char_spans", "clauses",
        }
        global_inst: Counter[int] = Counter()
        total_stories = 0
        for fp in files:
            trait_inst: Counter[int] = Counter()
            with fp.open("r", encoding="utf-8") as fin:
                for line in fin:
                    rec = json.loads(line)
                    assert set(rec.keys()) == expected_keys
                    idx = int(rec["instruction_idx"])
                    assert 0 <= idx <= 4
                    trait_inst[idx] += 1
                    global_inst[idx] += 1
                    total_stories += 1
            assert dict(trait_inst) == {0: 240, 1: 240, 2: 240, 3: 240, 4: 240}
        assert total_stories == 204_000
        assert dict(global_inst) == {0: 40800, 1: 40800, 2: 40800, 3: 40800, 4: 40800}

    # 3. P1.16 & P1-R3.5: checksums.sha256 exists, lists 187 entries, and verifies every SHA-256 digest
    manifest = RELEASE_ASSETS_DIR / "checksums.sha256"
    assert manifest.is_file()
    entries = [line for line in manifest.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(entries) == 187
    if require_assets:
        scripts_dir = str(REPO_ROOT / "scripts")
        if scripts_dir not in sys.path:
            sys.path.insert(0, scripts_dir)
        import download_assets

        assert download_assets.verify_checksums(RELEASE_ASSETS_DIR, subset="all") == 187


def test_third_party_notices_cover_all_upstream_sources() -> None:
    """Verify THIRD_PARTY_NOTICES.md and third_party_licenses/ cover alignment_results.npz & all 82 SWE-bench commits (P0)."""
    import hashlib

    notices = (REPO_ROOT / "THIRD_PARTY_NOTICES.md").read_text(encoding="utf-8")
    assert "alignment_results.npz" in notices
    assert "cohorts.json" in notices

    patches = [
        json.loads(line)
        for line in (BENCHMARKS_DIR / "code_auditing/patches_120.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    repos = {r["repo"] for r in patches}
    commit_pairs = {(r["repo"], r["base_commit"]) for r in patches}
    assert len(repos) == 10 and len(commit_pairs) == 82
    for repo in sorted(repos):
        assert repo in notices, f"Missing upstream SWE-bench repo notice for {repo}"

    lic_dir = REPO_ROOT / "third_party_licenses"
    manifest = json.loads((lic_dir / "MANIFEST.json").read_text(encoding="utf-8"))
    mapped_pairs = {(rec["repo"], rec["base_commit"]): rec for rec in manifest["swe_bench_commits"]}
    assert set(mapped_pairs.keys()) == commit_pairs
    for rec in manifest["swe_bench_commits"]:
        fp = lic_dir / rec["license_file"]
        assert fp.is_file() and fp.stat().st_size > 100
        assert hashlib.sha256(fp.read_bytes()).hexdigest() == rec["sha256"]
    for rec in manifest["benchmark_frameworks"]:
        fp = lic_dir / rec["license_file"]
        assert fp.is_file() and fp.stat().st_size > 100
        assert hashlib.sha256(fp.read_bytes()).hexdigest() == rec["sha256"]
