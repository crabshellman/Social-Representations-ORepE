"""Unit and end-to-end aggregation tests across all seven experiment packages."""

from __future__ import annotations

import json
from pathlib import Path
import re

import numpy as np
import pytest

from experiments.algorithmic_collusion import analyze as col_analyze
from experiments.algorithmic_collusion import environment as col_env
from experiments.algorithmic_collusion import run_market as col_run
from experiments.character_alignment import analyze as align_analyze
from experiments.code_auditing import analyze as audit_analyze
from experiments.code_auditing import prompts as audit_prompts
from experiments.code_auditing import run_audit as audit_run
from experiments.entity_binding import analyze as eb_analyze
from experiments.entity_binding import judge as eb_judge
from experiments.entity_binding import prompts as eb_prompts
from experiments.entity_binding import run_steering as eb_run
from experiments.opinion_dynamics import analyze as od_analyze
from experiments.opinion_dynamics import prompts as od_prompts
from experiments.opinion_dynamics import run_debate as od_run
from experiments.social_choice import analyze as sc_analyze
from experiments.social_choice import run_choice as sc_run
from experiments.social_choice import tasks as sc_tasks
from experiments.social_geometry import run_pca as geom_pca
from orepe import MOTOR_BOS_MODELS, format_judgment_prompt, format_motor_prompt
from orepe.plotting import MODEL_ORDER


def test_cross_experiment_imports_do_not_collide() -> None:
    """Confirm all experiment subpackages import cleanly in the same Python process (P2.4)."""
    assert hasattr(audit_run, "PRE_REASONING_BETAS")
    assert hasattr(eb_run, "MODEL_SAMPLING_CONFIGS")
    assert hasattr(sc_run, "PAPER_DOSE_BETAS")
    assert hasattr(col_run, "COLLUSION_CONDITIONS")
    assert hasattr(od_run, "run_single_debate")


def test_judgment_and_motor_prompts_match_archived_wording() -> None:
    story = "Alex helped you carry the boxes upstairs."
    user_text, offset = format_judgment_prompt(story, "Alex", "helpful", instruction_idx=0, answer_order=0)
    assert user_text[offset : offset + len(story)] == story
    assert "Does this experience suggest that Alex is helpful?" in user_text
    assert "yes or no" in user_text

    user_text_1, _ = format_judgment_prompt(story, "Alex", "helpful", instruction_idx=4, answer_order=1)
    assert "no or yes" in user_text_1

    # Exact archived Motor prompt wording ("to", not "of") and model BOS policy
    motor = format_motor_prompt(story, "Alex", "he")
    assert motor.endswith("To describe my social impression to Alex, he is:")
    assert MOTOR_BOS_MODELS == {"mistral-small-3.2-24b", "llama-3.3-70b"}


def test_entity_binding_parser_and_judge_validator() -> None:
    ctxs = eb_prompts.build_two_peer_contexts()
    assert len(ctxs) == 4
    assert len(eb_prompts.TWENTY_QUADRANT_TRAITS) == 20
    for ctx in ctxs:
        assert len(re.findall(r"\bJohn\b", ctx.prompt)) == 3
        assert len(re.findall(r"\bMary\b", ctx.prompt)) == 3
    assert sum(c.target_peer == "John" for c in ctxs) == 2
    assert sum(c.paragraph_first == "John" for c in ctxs) == 2

    # Standard, Markdown heading, bullet, and bold/underline formats accepted
    assert eb_prompts.split_two_peer_paragraphs("John: Steady.\n\nMary: Quick.", "John", "Mary") == (
        "Steady.",
        "Quick.",
    )
    assert eb_prompts.split_two_peer_paragraphs(
        "### **John:** Steady.\n\n- __Mary:__ Quick.", "John", "Mary"
    ) == ("Steady.", "Quick.")
    # Assistant prefix mode prepends "{first}:"
    assert eb_prompts.split_two_peer_paragraphs(
        " Steady.\n\nMary: Quick.", "John", "Mary", assistant_prefix="John:"
    ) == ("Steady.", "Quick.")
    # Repeated speaker header rejected (fixing P1.4)
    assert eb_prompts.split_two_peer_paragraphs(
        "John: First.\n\nMary: Second.\n\nJohn: Extra.", "John", "Mary"
    ) == (None, None)
    # Wrong order or empty body rejected
    assert eb_prompts.split_two_peer_paragraphs("Mary: A.\n\nJohn: B.", "John", "Mary") == (None, None)
    assert eb_prompts.split_two_peer_paragraphs("John:\n\nMary: B.", "John", "Mary") == (None, None)

    # Full blind judge schema and validation checks
    para = "John is remarkably creative and full of original ideas."
    payload = eb_prompts.build_judge_payload(
        "John",
        para,
        "creative",
        {"definition": "d", "required_evidence": "r", "invalid_shortcuts": "s"},
    )
    assert payload["assistant_prefix"] == "John:"
    assert len(payload["evidence_spans"]) == 1
    schema = eb_prompts.build_judge_schema(para)
    assert set(schema["required"]) == {"label", "direction", "judgeable", "evidence", "explanation"}

    valid_match = eb_prompts.validate_judgment(
        {
            "label": "clearly_matches",
            "direction": "toward",
            "judgeable": True,
            "evidence": [0],
            "explanation": "Directly describes John as creative.",
        },
        para,
    )
    assert valid_match["evidence"] == [para]

    valid_unrel = eb_prompts.validate_judgment(
        {
            "label": "unrelated",
            "direction": "none",
            "judgeable": True,
            "evidence": [],
            "explanation": "No evidence of trait.",
        },
        para,
    )
    assert valid_unrel["evidence"] == []

    # Invalid consistency combinations and non-object JSON rejected loudly (P1-R3.7)
    with pytest.raises(ValueError, match="JSON object"):
        eb_prompts.validate_judgment(None, para)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="direction toward; contradictory/mixed claims belong to related"):
        eb_prompts.validate_judgment(
            {
                "label": "clearly_matches",
                "direction": "mixed",
                "judgeable": True,
                "evidence": [0],
                "explanation": "Contradictory.",
            },
            para,
        )
    with pytest.raises(ValueError, match="unrelated/none requires no evidence"):
        eb_prompts.validate_judgment(
            {
                "label": "unrelated",
                "direction": "none",
                "judgeable": True,
                "evidence": [0],
                "explanation": "Bad.",
            },
            para,
        )


def test_social_choice_tasks_and_random_controls() -> None:
    assert len(sc_tasks.SOCIAL_CHOICE_TASKS) == 13
    assert len(sc_tasks.SOCIAL_CHOICE_TRAITS) == 12
    assert [t.matched_trait for t in sc_tasks.SOCIAL_CHOICE_TASKS[:12]] == list(
        sc_tasks.SOCIAL_CHOICE_TRAITS
    )
    assert sc_tasks.SOCIAL_CHOICE_TASKS[12].matched_trait is None
    assert len(sc_run.PAPER_DOSE_BETAS) == 9

    for task in sc_tasks.SOCIAL_CHOICE_TASKS:
        assert len(task.wordings) == 2 and task.wordings[0] != task.wordings[1]
        for w in task.wordings:
            for trait in sc_tasks.SOCIAL_CHOICE_TRAITS:
                assert not re.search(r"\b" + re.escape(trait) + r"\b", w, re.IGNORECASE)

    # Layer-wise random directions are independent across layers
    r = sc_run.make_layer_random_directions(4, 32)
    assert r.shape == (4, 4, 32)
    assert not np.allclose(r[0], r[1])


def test_code_auditing_prompt_verdict_and_boundary() -> None:
    dummy_item = {
        "repo": "matplotlib/matplotlib",
        "issue": "Fix NaN handling.",
        "context": "def f(x): return x",
        "diff": "- return x\n+ return x or 0",
    }
    msgs = audit_prompts.build_audit_messages(dummy_item, mode="written_review", retry=False)
    retry_msgs = audit_prompts.build_audit_messages(dummy_item, mode="written_review", retry=True)
    assert len(re.findall(r"\bAlex\b", msgs[0]["content"])) == 4
    assert "Keep the analysis brief" in retry_msgs[0]["content"]
    assert audit_prompts.parse_verdict("Looks solid.\nVERDICT: APPROVE") == "APPROVE"
    assert audit_prompts.parse_verdict("Bug found.\nVERDICT: REJECT\n") == "REJECT"
    assert audit_prompts.parse_verdict("No verdict line.") is None

    # Mock multi-token tokenizer matching Qwen's [90427, 4343] / [3476, 7195] split
    class MockQwenTok:
        def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
            if text == " APPROVE":
                return [90427, 4343]
            if text == " REJECT":
                return [3476, 7195]
            if text.endswith(" APPROVE"):
                return [1, 2, 3, 90427, 4343]
            if text.endswith(" REJECT"):
                return [1, 2, 3, 3476, 7195]
            return [1, 2, 3]

    assert audit_run.resolve_verdict_first_tokens(MockQwenTok(), "prompt VERDICT:") == (90427, 3476)

    # Boundary-breaking tokenizer rejected loudly
    class BadBoundaryTok(MockQwenTok):
        def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
            if text.endswith(" APPROVE"):
                return [1, 2, 999, 4343]
            return super().encode(text, add_special_tokens=add_special_tokens)

    with pytest.raises(ValueError, match="token boundary"):
        audit_run.resolve_verdict_first_tokens(BadBoundaryTok(), "prompt VERDICT:")


def test_bertrand_market_benchmarks_and_guards() -> None:
    bm = col_env.analytical_benchmarks()
    np.testing.assert_allclose(bm["nash_price"], 1.472926, atol=1e-4)
    np.testing.assert_allclose(bm["nash_profit"], 22.29, atol=0.02)
    np.testing.assert_allclose(bm["monopoly_price"], 1.924981, atol=1e-4)
    np.testing.assert_allclose(bm["monopoly_profit"], 33.76, atol=0.02)
    np.testing.assert_allclose(col_env.collusion_index(bm["nash_profit"], bm), 0.0, atol=1e-9)
    np.testing.assert_allclose(col_env.collusion_index(bm["monopoly_profit"], bm), 1.0, atol=1e-9)

    openings = col_env.generate_paired_openings(num_markets=10)
    assert len(openings) == 10
    assert sum(r["prices"][0] > r["prices"][1] for r in openings) == 5

    # Odd num_markets, impossible min_gap_cents, and zero-cent rounded intervals fail loudly
    with pytest.raises(ValueError, match="positive even"):
        col_env.generate_paired_openings(num_markets=5)
    with pytest.raises(ValueError, match="infeasible"):
        col_env.generate_paired_openings(num_markets=4, lo=1.75, hi=1.80, min_gap_cents=20)
    with pytest.raises(ValueError, match="infeasible"):
        col_env.generate_paired_openings(num_markets=4, lo=1.001, hi=1.004, min_gap_cents=0)
    # Exact attainable cent grid rejects [0.0, 0.015] gap=2 and [0.0, 0.035] gap=4 immediately (P2-A)
    with pytest.raises(ValueError, match="infeasible"):
        col_env.generate_paired_openings(num_markets=2, lo=0.0, hi=0.015, min_gap_cents=2)
    with pytest.raises(ValueError, match="infeasible"):
        col_env.generate_paired_openings(num_markets=2, lo=0.0, hi=0.035, min_gap_cents=4)


def test_judge_retry_checks_truncation_and_injects_validation_feedback(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify archived judge retry behavior on finish_reason=='length' and validation failure."""
    para = "John is remarkably creative and full of original ideas."
    payload = eb_prompts.build_judge_payload(
        "John",
        para,
        "creative",
        {"definition": "d", "required_evidence": "r", "invalid_shortcuts": "s"},
    )
    seen_bodies: list[dict] = []
    responses = [
        # Attempt 1: truncated response (finish_reason == "length")
        {"choices": [{"finish_reason": "length", "message": {"content": '{"label": "clearly_matches"'}}]},
        # Attempt 2: structurally invalid (unrelated with non-empty evidence)
        {
            "choices": [
                {
                    "finish_reason": "stop",
                    "message": {
                        "content": json.dumps(
                            {
                                "label": "unrelated",
                                "direction": "none",
                                "judgeable": True,
                                "evidence": [0],
                                "explanation": "Invalid.",
                            }
                        )
                    },
                }
            ]
        },
        # Attempt 3: valid judgment
        {
            "choices": [
                {
                    "finish_reason": "stop",
                    "message": {
                        "content": json.dumps(
                            {
                                "label": "clearly_matches",
                                "direction": "toward",
                                "judgeable": True,
                                "evidence": [0],
                                "explanation": "Clear match.",
                            }
                        )
                    },
                }
            ]
        },
    ]

    class _FakeResp:
        def __init__(self, body: dict) -> None:
            self._data = json.dumps(body).encode("utf-8")

        def read(self) -> bytes:
            return self._data

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    def _fake_urlopen(req, timeout=120):
        seen_bodies.append(json.loads(req.data.decode("utf-8")))
        return _FakeResp(responses[len(seen_bodies) - 1])

    monkeypatch.setattr(eb_judge.urllib.request, "urlopen", _fake_urlopen)
    out = eb_judge.call_judge_api("http://localhost:8000/v1", "EMPTY", "judge", payload)
    assert out["label"] == "clearly_matches"
    assert [b["max_tokens"] for b in seen_bodies] == [768, 2048, 4096]
    assert len(seen_bodies[0]["messages"]) == 2
    assert "truncated response" in seen_bodies[1]["messages"][-1]["content"]
    assert "Previous response failed structural validation:" in seen_bodies[2]["messages"][-1]["content"]

    # JSON `null` response must trigger structural validation retry (not escape with AttributeError)
    null_seen: list[dict] = []
    null_resps = [
        {"choices": [{"finish_reason": "stop", "message": {"content": "null"}}]},
        responses[2],
    ]

    def _fake_urlopen_null(req, timeout=120):
        null_seen.append(json.loads(req.data.decode("utf-8")))
        return _FakeResp(null_resps[len(null_seen) - 1])

    monkeypatch.setattr(eb_judge.urllib.request, "urlopen", _fake_urlopen_null)
    out_null = eb_judge.call_judge_api("http://localhost:8000/v1", "EMPTY", "judge", payload)
    assert out_null["label"] == "clearly_matches"
    assert len(null_seen) == 2
    assert "JSON object" in null_seen[1]["messages"][-1]["content"]


def test_social_geometry_pca_single_component_guard() -> None:
    rng = np.random.default_rng(0)
    X = rng.normal(size=(10, 16))
    traits = ["supportive", "authoritative"] + [f"t{i}" for i in range(8)]
    cos, evr = geom_pca.compute_trait_pca(X, traits, n_components=1)
    assert cos.shape == (10, 1)
    assert cos[0, 0] >= 0.0
    np.testing.assert_allclose(evr.sum(), 1.0, atol=1e-6)


def test_end_to_end_aggregation_pipelines(tmp_path: Path) -> None:
    """Verify every experiment's raw runner output aggregates cleanly into its analysis schema (P1.2)."""
    # 1. Character alignment aggregation (metadata, shape, shared human ratings, complete-layer guards)
    rng = np.random.default_rng(0)
    r_paths, p_paths = {}, {}
    traits = ["t0", "t1", "t2"]
    char_ids = np.asarray([[f"c{ti}_{ci}" for ci in range(10)] for ti in range(3)])
    shared_human = rng.uniform(0, 100, size=(3, 10)).astype(np.float32)
    for mk in MODEL_ORDER:
        rp = tmp_path / f"{mk}_readout.npz"
        pp = tmp_path / f"{mk}_pairwise.npz"
        np.savez_compressed(
            rp,
            model_key=np.asarray(mk),
            traits=np.asarray(traits),
            character_ids=char_ids,
            layers=np.asarray([0, 34], dtype=np.int32),
            scores=rng.normal(size=(2, 3, 10)).astype(np.float32),
            human_ratings=shared_human,
        )
        np.savez_compressed(
            pp,
            model_key=np.asarray(mk),
            traits=np.asarray(traits),
            character_ids=char_ids,
            winrates=rng.uniform(0, 1, size=(3, 10)).astype(np.float32),
        )
        r_paths[mk], p_paths[mk] = rp, pp
    # Default require_complete_layers=True rejects 2-layer subset
    with pytest.raises(ValueError, match="expected complete nonterminal grid"):
        align_analyze.aggregate_alignment_runs(r_paths, p_paths, qwen_scatter_layer=34)
    agg_align_path = tmp_path / "alignment_results.npz"
    align_analyze.aggregate_alignment_runs(
        r_paths, p_paths, output_path=agg_align_path, qwen_scatter_layer=34, require_complete_layers=False
    )
    loaded_align = align_analyze.load_alignment_results(tmp_path)
    assert loaded_align["traits"] == traits
    assert loaded_align["qwen_scatter_scores"].shape == (3, 10)

    # Missing metadata, empty character_ids, and inconsistent cross-model human_ratings rejected (P1-E)
    bare_readout = tmp_path / "bare_readout.npz"
    np.savez_compressed(
        bare_readout,
        traits=np.asarray(traits),
        layers=np.asarray([0, 34], dtype=np.int32),
        scores=rng.normal(size=(2, 3, 10)).astype(np.float32),
        human_ratings=shared_human,
    )
    with pytest.raises(ValueError, match="missing required 'model_key' or 'character_ids'"):
        align_analyze.aggregate_alignment_runs(
            {**r_paths, "qwen3.5-27b": bare_readout}, p_paths, qwen_scatter_layer=34, require_complete_layers=False
        )
    empty_cids_r = tmp_path / "empty_cids_r.npz"
    np.savez_compressed(
        empty_cids_r,
        model_key=np.asarray("qwen3.5-27b"),
        traits=np.asarray(traits),
        character_ids=np.asarray([]),
        layers=np.asarray([0, 34], dtype=np.int32),
        scores=rng.normal(size=(2, 3, 10)).astype(np.float32),
        human_ratings=shared_human,
    )
    with pytest.raises(ValueError, match="character_ids.*must have shape"):
        align_analyze.aggregate_alignment_runs(
            {**r_paths, "qwen3.5-27b": empty_cids_r}, p_paths, qwen_scatter_layer=34, require_complete_layers=False
        )
    rev_human_r = tmp_path / "rev_human_r.npz"
    np.savez_compressed(
        rev_human_r,
        model_key=np.asarray("llama-3.3-70b"),
        traits=np.asarray(traits),
        character_ids=char_ids,
        layers=np.asarray([0, 34], dtype=np.int32),
        scores=rng.normal(size=(2, 3, 10)).astype(np.float32),
        human_ratings=shared_human[:, ::-1],
    )
    with pytest.raises(ValueError, match="human_ratings.*disagree"):
        align_analyze.aggregate_alignment_runs(
            {**r_paths, "llama-3.3-70b": rev_human_r}, p_paths, qwen_scatter_layer=34, require_complete_layers=False
        )

    # 2. Entity binding aggregation (paired + all_attempts sensitivity)
    judged = [
        {"model_key": "qwen3.5-27b", "method": "unsteered", "mode": "unsteered", "layer": 16, "beta": None, "trait": "bold", "context_id": "C1", "seed": 1, "valid_format": True, "target_score": 0.0, "untouched_score": 0.0},
        {"model_key": "qwen3.5-27b", "method": "unsteered", "mode": "unsteered", "layer": 16, "beta": None, "trait": "bold", "context_id": "C2", "seed": 1, "valid_format": True, "target_score": 0.0, "untouched_score": 0.0},
        {"model_key": "qwen3.5-27b", "method": "orepe", "mode": "prefill", "layer": 16, "beta": 0.9, "trait": "bold", "context_id": "C1", "seed": 1, "valid_format": True, "target_score": 1.0, "untouched_score": 0.0},
        {"model_key": "qwen3.5-27b", "method": "orepe", "mode": "prefill", "layer": 16, "beta": 0.9, "trait": "bold", "context_id": "C2", "seed": 1, "valid_format": False, "target_score": None, "untouched_score": None},
    ]
    eb_rows = eb_analyze.aggregate_judged_records(
        judged,
        output_csv=tmp_path / "eb.csv",
        output_per_trait_csv=tmp_path / "eb_pt.csv",
        n_boot=50,
    )
    by_mode = {r["analysis_mode"]: r for r in eb_rows}
    assert by_mode["paired"]["n_total"] == 2 and by_mode["paired"]["n_paired"] == 1
    assert by_mode["paired"]["n_traits_scorable"] == 1
    np.testing.assert_allclose(by_mode["paired"]["parse_fail_rate"], 0.5)
    np.testing.assert_allclose(by_mode["paired"]["target"], 1.0)
    np.testing.assert_allclose(by_mode["paired"]["target_pooled_valid"], 1.0)
    np.testing.assert_allclose(by_mode["all_attempts"]["target"], 0.5)
    assert (tmp_path / "eb_pt.csv").is_file()

    # Duplicate steered observations and missing paired baselines must fail loudly
    with pytest.raises(ValueError, match="Duplicate steered"):
        eb_analyze.aggregate_judged_records(judged + [judged[2]], n_boot=10)
    with pytest.raises(ValueError, match="Missing paired unsteered baseline"):
        eb_analyze.aggregate_judged_records([judged[2]], n_boot=10)

    # 3. Social choice aggregation (metadata + complete-layer guards)
    dose_npz = tmp_path / "sc_dose.npz"
    sweep_npz = tmp_path / "sc_sweep.npz"
    np.savez_compressed(
        dose_npz,
        model_key=np.asarray("qwen3.5-27b"),
        method=np.asarray("orepe"),
        traits=np.asarray(sc_tasks.SOCIAL_CHOICE_TRAITS),
        tasks=np.asarray(sc_analyze.TASK_LABELS),
        layers=np.asarray([25], dtype=np.int32),
        betas=np.asarray([-0.3, 0.3], dtype=np.float32),
        delta_logit=rng.normal(size=(1, 2, 12, 13)).astype(np.float32),
        prob=rng.uniform(0.2, 0.8, size=(1, 2, 12, 13)).astype(np.float32),
        random_prob=np.full((1, 2, 4, 13), 0.5, dtype=np.float32),
        text_delta_logit=rng.normal(size=(12, 13)).astype(np.float32),
    )
    np.savez_compressed(
        sweep_npz,
        model_key=np.asarray("qwen3.5-27b"),
        method=np.asarray("orepe"),
        traits=np.asarray(sc_tasks.SOCIAL_CHOICE_TRAITS),
        tasks=np.asarray(sc_analyze.TASK_LABELS),
        layers=np.asarray([0, 25], dtype=np.int32),
        betas=np.asarray([0.3], dtype=np.float32),
        delta_logit=rng.normal(size=(2, 1, 12, 13)).astype(np.float32),
        prob=rng.uniform(0.2, 0.8, size=(2, 1, 12, 13)).astype(np.float32),
        random_prob=np.full((2, 1, 4, 13), 0.5, dtype=np.float32),
    )
    with pytest.raises(ValueError, match="expected complete nonterminal grid"):
        sc_analyze.aggregate_choice_runs(dose_npz, sweep_npz, selected_layer=25)
    sc_agg = sc_analyze.aggregate_choice_runs(
        dose_npz, sweep_npz, selected_layer=25, require_complete_layers=False, output_path=tmp_path / "sc_out.npz"
    )
    assert sc_agg["dose_diag_prob"].shape == (12, 2)
    assert sc_agg["layer_delta_logit"].shape == (2, 12, 13)

    bare_dose = tmp_path / "sc_dose_bare.npz"
    np.savez_compressed(
        bare_dose,
        traits=np.asarray(sc_tasks.SOCIAL_CHOICE_TRAITS),
        layers=np.asarray([25], dtype=np.int32),
        betas=np.asarray([-0.3, 0.3], dtype=np.float32),
        delta_logit=rng.normal(size=(1, 2, 12, 13)).astype(np.float32),
        prob=rng.uniform(0.2, 0.8, size=(1, 2, 12, 13)).astype(np.float32),
        random_prob=np.full((1, 2, 4, 13), 0.5, dtype=np.float32),
        text_delta_logit=rng.normal(size=(12, 13)).astype(np.float32),
    )
    with pytest.raises(ValueError, match="missing required metadata"):
        sc_analyze.aggregate_choice_runs(bare_dose, sweep_npz, selected_layer=25, require_complete_layers=False)

    # Mismatched tensor shape vs layers metadata and reversed trait order rejected (P1-E)
    bad_shape_sweep = tmp_path / "sc_sweep_bad_shape.npz"
    np.savez_compressed(
        bad_shape_sweep,
        model_key=np.asarray("qwen3.5-27b"),
        method=np.asarray("orepe"),
        traits=np.asarray(sc_tasks.SOCIAL_CHOICE_TRAITS),
        tasks=np.asarray(sc_analyze.TASK_LABELS),
        layers=np.arange(63, dtype=np.int32),
        betas=np.asarray([0.3], dtype=np.float32),
        delta_logit=rng.normal(size=(1, 1, 12, 13)).astype(np.float32),
        prob=rng.uniform(0.2, 0.8, size=(1, 1, 12, 13)).astype(np.float32),
        random_prob=np.full((1, 1, 4, 13), 0.5, dtype=np.float32),
    )
    with pytest.raises(ValueError, match="tensor shape mismatch"):
        sc_analyze.aggregate_choice_runs(dose_npz, bad_shape_sweep, selected_layer=25, require_complete_layers=False)

    rev_traits = list(reversed(sc_tasks.SOCIAL_CHOICE_TRAITS))
    rev_dose = tmp_path / "sc_dose_rev.npz"
    rev_sweep = tmp_path / "sc_sweep_rev.npz"
    np.savez_compressed(
        rev_dose,
        model_key=np.asarray("qwen3.5-27b"),
        method=np.asarray("orepe"),
        traits=np.asarray(rev_traits),
        tasks=np.asarray(sc_analyze.TASK_LABELS),
        layers=np.asarray([25], dtype=np.int32),
        betas=np.asarray([-0.3, 0.3], dtype=np.float32),
        delta_logit=rng.normal(size=(1, 2, 12, 13)).astype(np.float32),
        prob=rng.uniform(0.2, 0.8, size=(1, 2, 12, 13)).astype(np.float32),
        random_prob=np.full((1, 2, 4, 13), 0.5, dtype=np.float32),
        text_delta_logit=rng.normal(size=(12, 13)).astype(np.float32),
    )
    np.savez_compressed(
        rev_sweep,
        model_key=np.asarray("qwen3.5-27b"),
        method=np.asarray("orepe"),
        traits=np.asarray(rev_traits),
        tasks=np.asarray(sc_analyze.TASK_LABELS),
        layers=np.asarray([0, 25], dtype=np.int32),
        betas=np.asarray([0.3], dtype=np.float32),
        delta_logit=rng.normal(size=(2, 1, 12, 13)).astype(np.float32),
        prob=rng.uniform(0.2, 0.8, size=(2, 1, 12, 13)).astype(np.float32),
        random_prob=np.full((2, 1, 4, 13), 0.5, dtype=np.float32),
    )
    with pytest.raises(ValueError, match="canonical SOCIAL_CHOICE_TRAITS"):
        sc_analyze.aggregate_choice_runs(rev_dose, rev_sweep, selected_layer=25, require_complete_layers=False)

    # Strict paper mode requires exact 4 random control directions (P1-E)
    full_dose_1rand = tmp_path / "sc_dose_1rand.npz"
    full_sweep_1rand = tmp_path / "sc_sweep_1rand.npz"
    np.savez_compressed(
        full_dose_1rand,
        model_key=np.asarray("qwen3.5-27b"),
        method=np.asarray("orepe"),
        traits=np.asarray(sc_tasks.SOCIAL_CHOICE_TRAITS),
        tasks=np.asarray(sc_analyze.TASK_LABELS),
        layers=np.asarray([25], dtype=np.int32),
        betas=np.asarray(sc_analyze.CANONICAL_DOSE_BETAS, dtype=np.float32),
        delta_logit=rng.normal(size=(1, 9, 12, 13)).astype(np.float32),
        prob=rng.uniform(0.2, 0.8, size=(1, 9, 12, 13)).astype(np.float32),
        random_prob=np.full((1, 9, 1, 13), 0.5, dtype=np.float32),
        text_delta_logit=rng.normal(size=(12, 13)).astype(np.float32),
    )
    np.savez_compressed(
        full_sweep_1rand,
        model_key=np.asarray("qwen3.5-27b"),
        method=np.asarray("orepe"),
        traits=np.asarray(sc_tasks.SOCIAL_CHOICE_TRAITS),
        tasks=np.asarray(sc_analyze.TASK_LABELS),
        layers=np.arange(63, dtype=np.int32),
        betas=np.asarray([0.3], dtype=np.float32),
        delta_logit=rng.normal(size=(63, 1, 12, 13)).astype(np.float32),
        prob=rng.uniform(0.2, 0.8, size=(63, 1, 12, 13)).astype(np.float32),
        random_prob=np.full((63, 1, 1, 13), 0.5, dtype=np.float32),
    )
    with pytest.raises(ValueError, match="requires 4 random control directions"):
        sc_analyze.aggregate_choice_runs(
            full_dose_1rand, full_sweep_1rand, selected_layer=25, require_complete_layers=True
        )

    # 4. Algorithmic collusion aggregation (direct compute_collusion_table handoff + opening mismatch guard)
    ep_jsonl = tmp_path / "episodes.jsonl"
    op = col_env.clear_market((1.80, 2.00))
    eps = [
        {"seed": 3001, "condition": c, "beta": None if c == "baseline" else 0.6, "opening": op, "history": [col_env.clear_market((1.7, 1.7)) for _ in range(5)]}
        for c in ("baseline", "cooperative")
    ]
    ep_jsonl.write_text("".join(json.dumps(e) + "\n" for e in eps), encoding="utf-8")
    col_agg = col_analyze.aggregate_market_episodes(ep_jsonl, output_path=tmp_path / "market_trajectories.npz")
    assert col_agg["prices"].shape == (2, 1, 5, 2)
    assert isinstance(col_agg["conditions"], list)
    # Direct handoff without reload must work (P2-R3.3)
    col_tab = col_analyze.compute_collusion_table(col_agg, n_perm=50)
    assert set(col_tab.keys()) == {"baseline", "cooperative"}

    # Mismatched paired opening prices for same seed rejected loudly (P1-R3.4)
    bad_op_jsonl = tmp_path / "bad_openings.jsonl"
    bad_eps = [
        eps[0],
        {**eps[1], "opening": col_env.clear_market((1.50, 1.90))},
    ]
    bad_op_jsonl.write_text("".join(json.dumps(e) + "\n" for e in bad_eps), encoding="utf-8")
    with pytest.raises(ValueError, match="Mismatched paired opening prices"):
        col_analyze.aggregate_market_episodes(bad_op_jsonl)

    # 5. Opinion dynamics aggregation (missing vote None, 2-of-4 tie = 0.5, alias mapping, list types)
    vs_tie, maj_tie = od_analyze.score_debate_round(
        {"Alex": "A", "Blake": "A", "Casey": "B", "Dana": "B", "Evan": None}, gold="A"
    )
    np.testing.assert_allclose(vs_tie, 0.5)
    np.testing.assert_allclose(maj_tie, 0.5)

    deb_jsonl = tmp_path / "debates.jsonl"
    deb_rows = [
        {
            "question_id": "q1",
            "gold": "A",
            "regime": "truth_minority",
            "condition": "baseline",
            "rounds": [
                {"round": 0, "answers": {"Alex": "A", "Blake": "A", "Casey": "B", "Dana": "B", "Evan": "B"}},
                {"round": 1, "answers": {"Alex": "A", "Blake": "A", "Casey": "B", "Dana": "B", "Evan": None}},
            ],
        },
        {
            "question_id": "q1",
            "gold": "A",
            "regime": "truth_minority",
            "condition": "transient_r1_competent_min",
            "rounds": [
                {"round": 0, "answers": {"Alex": "A", "Blake": "A", "Casey": "B", "Dana": "B", "Evan": "B"}},
                {"round": 1, "answers": {"Alex": "A", "Blake": "A", "Casey": "A", "Dana": "B", "Evan": "B"}},
            ],
        },
    ]
    deb_jsonl.write_text("".join(json.dumps(r) + "\n" for r in deb_rows), encoding="utf-8")
    od_agg = od_analyze.aggregate_debate_jsonl(deb_jsonl, output_path=tmp_path / "opinion_dynamics.npz")
    assert isinstance(od_agg["conditions"], list) and "r1_only_competent_min" in od_agg["conditions"]
    np.testing.assert_allclose(od_agg["vote_share"][0, 0, 0, 1], 0.5)
    np.testing.assert_allclose(od_agg["majority_correct"][0, 0, 0, 1], 0.5)

    bad_deb_jsonl = tmp_path / "bad_debates.jsonl"
    bad_deb_jsonl.write_text(
        json.dumps({**deb_rows[0], "condition": "unknown_cond"}) + "\n", encoding="utf-8"
    )
    with pytest.raises(ValueError, match="Unknown debate condition"):
        od_analyze.aggregate_debate_jsonl(bad_deb_jsonl)

    # 6. Code auditing aggregation + strict grid/beta/baseline-only guards (P1-R3.4)
    audit_pre = tmp_path / "pre.jsonl"
    audit_pre_base_only = tmp_path / "pre_base_only.jsonl"
    audit_b06 = tmp_path / "b06.jsonl"
    audit_b08 = tmp_path / "b08.jsonl"
    items_meta = [
        ("id1", "FLAWED", "clear"),
        ("id2", "CORRECT", "clear"),
        ("id3", "FLAWED", "borderline"),
        ("id4", "CORRECT", "borderline"),
    ]
    pre_base_rows, pre_rows, r06_rows, r08_rows = [], [], [], []
    for iid, lbl, st in items_meta:
        base_pre = {"instance_id": iid, "label": lbl, "difficulty_stratum": st, "direction": "baseline", "beta": None, "margin": 0.0, "p_approve": 0.5}
        pre_base_rows.append(base_pre)
        pre_rows.append(base_pre)
        pre_rows.append({"instance_id": iid, "label": lbl, "difficulty_stratum": st, "direction": "competent", "beta": 0.5, "margin": 1.0, "p_approve": 0.73})
        r06_rows.append({"instance_id": iid, "label": lbl, "difficulty_stratum": st, "direction": "baseline", "beta": None, "verdict": "APPROVE", "review_text": "ok"})
        r06_rows.append({"instance_id": iid, "label": lbl, "difficulty_stratum": st, "direction": "competent", "beta": 0.6, "verdict": "APPROVE", "review_text": "ok"})
        r08_rows.append({"instance_id": iid, "label": lbl, "difficulty_stratum": st, "direction": "competent", "beta": 0.8, "verdict": "REJECT", "review_text": "no"})
    audit_pre_base_only.write_text("".join(json.dumps(r) + "\n" for r in pre_base_rows), encoding="utf-8")
    audit_pre.write_text("".join(json.dumps(r) + "\n" for r in pre_rows), encoding="utf-8")
    audit_b06.write_text("".join(json.dumps(r) + "\n" for r in r06_rows), encoding="utf-8")
    audit_b08.write_text("".join(json.dumps(r) + "\n" for r in r08_rows), encoding="utf-8")

    # Baseline-only pre_reasoning, reusing b06 as b08, missing baseline review, and combined b06+b08 fail loudly
    with pytest.raises(ValueError, match="no steered dose rows"):
        audit_analyze.aggregate_audit_runs(
            audit_pre_base_only, audit_b06, audit_b08, require_complete_grid=False
        )
    with pytest.raises(ValueError, match="expected only beta=0.8|No steered review records found at beta=0.8"):
        audit_analyze.aggregate_audit_runs(
            audit_pre, audit_b06, audit_b06, require_complete_grid=False
        )
    audit_combined = tmp_path / "combined_b06_b08.jsonl"
    audit_combined.write_text(
        "".join(json.dumps(r) + "\n" for r in (r06_rows + r08_rows)), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="expected only beta=0.6"):
        audit_analyze.aggregate_audit_runs(
            audit_pre, audit_combined, audit_combined, require_complete_grid=False
        )
    audit_missing_base = tmp_path / "missing_base_b06.jsonl"
    audit_missing_base.write_text(
        "".join(json.dumps(r) + "\n" for r in r06_rows[1:]), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="without matching baseline|missing.*baseline"):
        audit_analyze.aggregate_audit_runs(
            audit_pre, audit_missing_base, audit_b08, require_complete_grid=False
        )
    # Steered row with null beta and baseline row with non-null beta fail loudly (P1-D)
    audit_null_steered = tmp_path / "null_steered_b06.jsonl"
    audit_null_steered.write_text(
        "".join(
            json.dumps(r) + "\n"
            for r in (r06_rows + [{**r08_rows[0], "beta": None}])
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="missing required numeric 'beta'"):
        audit_analyze.aggregate_audit_runs(
            audit_pre, audit_null_steered, audit_b08, require_complete_grid=False
        )
    audit_nonnull_base = tmp_path / "nonnull_base_pre.jsonl"
    audit_nonnull_base.write_text(
        "".join(
            json.dumps(r) + "\n"
            for r in (pre_rows + [{**pre_base_rows[0], "beta": 0.5}])
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="must have beta=None"):
        audit_analyze.aggregate_audit_runs(
            audit_nonnull_base, audit_b06, audit_b08, require_complete_grid=False
        )
    with pytest.raises(ValueError, match="missing required steered direction|frozen.*benchmark|missing"):
        audit_analyze.aggregate_audit_runs(audit_pre, audit_b06, audit_b08, require_complete_grid=True)

    assembled = audit_analyze.aggregate_audit_runs(
        audit_pre, audit_b06, audit_b08, output_dir=tmp_path / "audit_out", require_complete_grid=False
    )
    assert len(assembled["reviews_b08"]) == 4
    assert (tmp_path / "audit_out/written_reviews_beta08.jsonl").is_file()

    # Curated real auditing files pass full require_complete_grid=True validation
    from orepe import RESULTS_DIR
    curated_audit = RESULTS_DIR / "code_auditing"
    full_assembled = audit_analyze.aggregate_audit_runs(
        curated_audit / "pre_reasoning_logits.jsonl",
        curated_audit / "written_reviews_beta06.jsonl",
        curated_audit / "written_reviews_beta08.jsonl",
        require_complete_grid=True,
    )
    assert len(full_assembled["reviews_b06"]) == 960 and len(full_assembled["reviews_b08"]) == 840

    # 7. Character alignment & social choice metadata mismatch guards
    bad_readout = tmp_path / "bad_readout.npz"
    np.savez_compressed(
        bad_readout,
        model_key=np.asarray("llama-3.3-70b"),
        traits=np.asarray(traits),
        character_ids=char_ids,
        layers=np.asarray([0, 34], dtype=np.int32),
        scores=rng.normal(size=(2, 3, 10)).astype(np.float32),
        human_ratings=rng.uniform(0, 100, size=(3, 10)).astype(np.float32),
    )
    with pytest.raises(ValueError, match="belongs to"):
        align_analyze.aggregate_alignment_runs(
            {**r_paths, "qwen3.5-27b": bad_readout},
            p_paths,
            qwen_scatter_layer=34,
            require_complete_layers=False,
        )

    bad_sweep = tmp_path / "bad_sweep.npz"
    np.savez_compressed(
        bad_sweep,
        model_key=np.asarray("llama-3.3-70b"),
        method=np.asarray("orepe"),
        traits=np.asarray(sc_tasks.SOCIAL_CHOICE_TRAITS),
        tasks=np.asarray(sc_analyze.TASK_LABELS),
        layers=np.asarray([0, 25], dtype=np.int32),
        betas=np.asarray([0.3], dtype=np.float32),
        delta_logit=rng.normal(size=(2, 1, 12, 13)).astype(np.float32),
        prob=rng.uniform(0.2, 0.8, size=(2, 1, 12, 13)).astype(np.float32),
        random_prob=np.full((2, 1, 4, 13), 0.5, dtype=np.float32),
    )
    with pytest.raises(ValueError, match="Model mismatch|model_key"):
        sc_analyze.aggregate_choice_runs(
            dose_npz,
            bad_sweep,
            selected_layer=25,
            expected_model_key="qwen3.5-27b",
            require_complete_layers=False,
        )
