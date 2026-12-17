"""Unit tests for core orepe primitives (clamping, readout, span mapping, streaming extraction, bank IO, hooks)."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest

import orepe
from orepe.bank import TraitDirectionBank, make_paper_random_directions
from orepe.config import infer_model_key
from orepe.extract import (
    StreamingTraitAggregator,
    aggregate_trait_directions,
    passes_consistency_filter,
)
from orepe.model import (
    find_entity_char_spans,
    find_entity_char_spans_in_messages,
    find_span_token_positions_from_offsets,
)
from orepe.stats import (
    bootstrap_ci,
    diagonal_gap,
    exact_mcnemar_test,
    matrix_diagonal_permutation_test,
    one_sample_t_test_pvalue,
    paired_sign_flip_permutation_test,
    rankdata_avg,
    spearman_corr,
)
from orepe.steer import (
    EntityClampSpec,
    EntitySteeringHook,
    clamp_along_direction,
    clamp_along_subspace,
)


def test_clamp_along_direction_exact_zero_and_errors() -> None:
    rng = np.random.default_rng(0)
    u = rng.normal(size=128)
    u /= np.linalg.norm(u)
    h = rng.normal(size=(5, 128))
    tau = 17.5

    h_new = clamp_along_direction(h, u, tau)
    np.testing.assert_allclose(h_new @ u, tau, atol=1e-10)

    # Components orthogonal to u must remain strictly unchanged
    h_orth = h - np.outer(h @ u, u)
    h_new_orth = h_new - np.outer(h_new @ u, u)
    np.testing.assert_allclose(h_new_orth, h_orth, atol=1e-10)

    # Zero clamp (tau=0.0) projects onto orthogonal complement, distinct from identity h
    h_zero = clamp_along_direction(h, u, 0.0)
    np.testing.assert_allclose(h_zero @ u, 0.0, atol=1e-12)
    assert not np.allclose(h_zero, h)

    # Zero or non-finite directions must raise loudly
    with pytest.raises(ValueError, match="positive L2 norm"):
        clamp_along_direction(h, np.zeros(128), 1.0)
    bad = u.copy()
    bad[0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        clamp_along_direction(h, bad, 1.0)


def test_clamp_along_subspace_2d_and_3d_shapes() -> None:
    rng = np.random.default_rng(1)
    u1 = rng.normal(size=64)
    u1 /= np.linalg.norm(u1)
    u2 = 0.6 * u1 + 0.8 * rng.normal(size=64)
    u2 /= np.linalg.norm(u2)
    U = np.stack([u1, u2], axis=0)
    taus = [5.0, -3.0]

    # 2D input
    h2 = rng.normal(size=(4, 64))
    h2_new = clamp_along_subspace(h2, U, taus)
    np.testing.assert_allclose(h2_new @ U.T, np.tile(taus, (4, 1)), atol=1e-10)

    # 3D batched input (B, T, D)
    h3 = rng.normal(size=(2, 3, 64))
    h3_new = clamp_along_subspace(h3, U, taus)
    assert h3_new.shape == h3.shape
    np.testing.assert_allclose(h3_new @ U.T, np.broadcast_to(taus, (2, 3, 2)), atol=1e-10)

    # Orthogonal vector preserved
    v_orth = rng.normal(size=64)
    v_orth = v_orth - U.T @ np.linalg.solve(U @ U.T, U @ v_orth)
    np.testing.assert_allclose(h3_new @ v_orth, h3 @ v_orth, atol=1e-10)

    # Rank-deficient / duplicate directions rejected
    with pytest.raises(ValueError, match="collinear|condition"):
        clamp_along_subspace(h2, np.stack([u1, u1], axis=0), [1.0, 2.0])


def test_trait_projection_score_shapes() -> None:
    h = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    u = np.array([1.0, 0.0, -1.0])
    np.testing.assert_allclose(orepe.trait_projection_score(h, u), [-2.0, -2.0])
    U = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    np.testing.assert_allclose(orepe.trait_projection_score(h, U), [[1.0, 2.0], [4.0, 5.0]])


def test_consistency_filter_rules() -> None:
    assert passes_consistency_filter(1.2, 0.95, 0.8, 0.85)
    assert passes_consistency_filter(-2.1, 0.90, -0.4, 0.80)
    assert not passes_consistency_filter(1.2, 0.95, -0.3, 0.95)
    assert not passes_consistency_filter(1.2, 0.79, 1.1, 0.95)
    assert not passes_consistency_filter(1.2, 0.95, 1.1, 0.79)
    assert not passes_consistency_filter(0.0, 0.95, 0.5, 0.95)
    # Disabling sign agreement allows flips when candidate mass passes
    assert passes_consistency_filter(-0.12, 0.98, 0.30, 0.98, require_sign_agreement=False)


def test_streaming_aggregator_matches_in_memory_and_guards_single_trait() -> None:
    v1 = np.array([[1.0, 0.0, 0.0]])
    v2 = np.array([[0.0, 1.0, 0.0]])
    data = {
        "warm": {"T001": [v1], "T002": [v2, v2, v2]},
        "cold": {"T001": [-v1], "T002": [-v2]},
    }
    traits_mem, unit_mem = aggregate_trait_directions(data, center_across_traits=False)

    agg = StreamingTraitAggregator(num_layers=1, hidden_size=3)
    for trait, topics in data.items():
        for topic_id, vecs in topics.items():
            for v in vecs:
                agg.update(trait, topic_id, v)
    traits_s, unit_s, norms_s = agg.finalize(center_across_traits=False)

    assert traits_s == traits_mem == ["cold", "warm"]
    np.testing.assert_allclose(unit_s, unit_mem, atol=1e-7)
    assert norms_s.shape == (1, 2) and np.all(norms_s > 0)

    # Centering removes shared cross-trait offset
    offset = np.array([[0.0, 0.0, 10.0]])
    agg_c = StreamingTraitAggregator(num_layers=1, hidden_size=3)
    agg_c.update("warm", "T001", v1 + offset)
    agg_c.update("cold", "T001", -v1 + offset)
    _, centered, _ = agg_c.finalize(center_across_traits=True)
    np.testing.assert_allclose(centered[0, 1], [1.0, 0.0, 0.0], atol=1e-6)
    np.testing.assert_allclose(centered[0, 0], [-1.0, 0.0, 0.0], atol=1e-6)

    # Single-trait cross-trait centering must fail loudly instead of yielding zero vectors
    agg_one = StreamingTraitAggregator(num_layers=1, hidden_size=3)
    agg_one.update("warm", "T001", v1)
    with pytest.raises(ValueError, match="at least 2 traits"):
        agg_one.finalize(center_across_traits=True)


def test_streaming_aggregator_per_trait_finalize_frees_ram_and_checkpoints(tmp_path: Path) -> None:
    v1 = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    v2 = np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0]])
    ckpt = tmp_path / "ckpts"

    agg = StreamingTraitAggregator(
        num_layers=2, hidden_size=3, checkpoint_dir=ckpt, method="orepe", model_key="demo"
    )
    agg.update("warm", "T001", v1, story_id="s1")
    agg.update("warm", "T002", v2, story_id="s2")
    # Duplicate story_id must fail loudly
    with pytest.raises(ValueError, match="Duplicate story_id"):
        agg.update("warm", "T001", v1, story_id="s1")

    agg.finalize_trait(
        "warm",
        expected_topics=["T001", "T002"],
        protocol_fingerprint="proto_v1",
        source_fingerprint="src_v1",
    )
    # Per-topic buffers for 'warm' must be freed immediately after finalize_trait
    assert "warm" not in agg._sums and "warm" not in agg._counts
    assert (ckpt / "warm.npz").is_file()
    with pytest.raises(ValueError, match="already been finalized"):
        agg.update("warm", "T001", v1, story_id="s3")

    # Resuming in a fresh aggregator reloads the checkpoint identically and rejects mismatches
    agg2 = StreamingTraitAggregator(
        num_layers=2, hidden_size=3, checkpoint_dir=ckpt, method="orepe", model_key="demo"
    )
    assert agg2.has_checkpoint("warm")
    with pytest.raises(ValueError, match="protocol fingerprint mismatch"):
        agg2.load_trait_checkpoint("warm", expected_protocol_fingerprint="proto_v2")
    with pytest.raises(ValueError, match="source-story/retention fingerprint mismatch"):
        agg2.load_trait_checkpoint("warm", expected_source_fingerprint="src_v2")
    with pytest.raises(ValueError, match="was built from"):
        agg2.load_trait_checkpoint("warm", expected_n_stories=99)
    with pytest.raises(ValueError, match="exceeding input story count"):
        agg2.load_trait_checkpoint("warm", max_n_stories=1)

    # Tampered n_stories inconsistent with topic_counts fails loudly (P1-A)
    tampered_path = ckpt / "tampered.npz"
    with np.load(ckpt / "warm.npz", allow_pickle=False) as z:
        payload = {k: z[k] for k in z.files}
    payload["trait"] = np.asarray("tampered")
    payload["n_stories"] = np.asarray(1100, dtype=np.int32)
    np.savez_compressed(tampered_path, **payload)
    with pytest.raises(ValueError, match="inconsistent topic_counts"):
        agg2.load_trait_checkpoint("tampered")

    agg2.load_trait_checkpoint(
        "warm",
        expected_topics=["T001", "T002"],
        expected_protocol_fingerprint="proto_v1",
        expected_source_fingerprint="src_v1",
        expected_n_stories=2,
        max_n_stories=2,
    )
    agg2.update("cold", "T001", -v1, story_id="s4")
    agg2.update("cold", "T002", -v2, story_id="s5")
    traits, unit, norms = agg2.finalize(expected_traits=["warm", "cold"], expected_topics=["T001", "T002"])
    assert traits == ["cold", "warm"]
    assert unit.shape == (2, 2, 3) and norms.shape == (2, 2)


def test_entity_span_messages_and_offset_mapping() -> None:
    text = "System: John met Johnson and John."
    spans = find_entity_char_spans(text, "John")
    assert [text[a:b] for a, b in spans] == ["John", "John"]

    # Sequential message scanner skips assistant turns and tolerates identical user turns
    messages = [
        {"role": "user", "content": "John is here."},
        {"role": "assistant", "content": "John is also mentioned by assistant."},
        {"role": "user", "content": "John is here."},
    ]
    rendered = "<U>John is here.</U><A>John is also mentioned by assistant.</A><U>John is here.</U>"
    msg_spans = find_entity_char_spans_in_messages(rendered, messages, "John", roles=("system", "user"))
    assert len(msg_spans) == 2
    assert [rendered[a:b] for a, b in msg_spans] == ["John", "John"]
    assert msg_spans[0][0] < 10 and msg_spans[1][0] > 55

    offsets = [(0, 7), (7, 8), (8, 12), (12, 16), (16, 24), (24, 29), (29, 33), (33, 34)]
    input_ids = [101, 10, 11, 12, 13, 14, 15, 102]
    positions = find_span_token_positions_from_offsets(
        offsets, input_ids, spans, special_token_ids={101, 102}
    )
    assert positions == [2, 6]

    # Length mismatch must fail loudly
    with pytest.raises(ValueError, match="offsets length"):
        find_span_token_positions_from_offsets(offsets[:-1], input_ids, spans)


def test_trait_direction_bank_validation_norms_and_roundtrip(tmp_path: Path) -> None:
    rng = np.random.default_rng(7)
    raw = rng.normal(size=(3, 5, 16))
    norms = np.linalg.norm(raw, axis=-1).astype(np.float32)
    unit = (raw / norms[..., None]).astype(np.float32)
    bank = TraitDirectionBank(
        traits=["a", "b", "c", "d", "e"],
        layers=[0, 1, 2],
        directions=unit,
        norms=norms,
        method="orepe",
        model_key="demo",
        centered=False,
    )
    # Saving without .npz suffix returns normalized .npz path
    dest = bank.save(tmp_path / "bank_no_ext")
    assert dest.suffix == ".npz" and dest.is_file()
    loaded = TraitDirectionBank.load(dest)
    assert loaded.traits == bank.traits
    assert loaded.layers == bank.layers
    assert loaded.norms is not None
    np.testing.assert_allclose(loaded.layer_matrix(1, unnormalized=True), raw[1], atol=1e-5)

    # Validation checks
    with pytest.raises(ValueError, match="unit-normalized"):
        TraitDirectionBank(traits=["a"], layers=[0], directions=np.ones((1, 1, 4)) * 5.0)
    with pytest.raises(ValueError, match="Duplicate trait"):
        TraitDirectionBank(traits=["a", "a"], layers=[0], directions=unit[:1, :2, :])
    with pytest.raises(ValueError, match="centered=False"):
        TraitDirectionBank(
            traits=["a", "b"], layers=[0], directions=unit[:1, :2, :], method="orepe", centered=True
        )
    with pytest.raises(ValueError, match="centered=True"):
        TraitDirectionBank(
            traits=["a", "b"],
            layers=[0],
            directions=unit[:1, :2, :],
            method="evidence_activation",
            centered=False,
        )


    # Bank compatibility checks (wrapper positional argument, model identity, complete layers, norms)
    class _MiniWrapper:
        hidden_size = 16
        num_layers = 4

    loaded.validate_compatibility(_MiniWrapper(), expected_model_key="demo", expected_method="orepe", require_complete_layers=True, require_norms=True)
    with pytest.raises(ValueError, match="complete nonterminal grid"):
        loaded.validate_compatibility(num_layers=6, require_complete_layers=True)

    no_model_bank = TraitDirectionBank(
        traits=["a"], layers=[0], directions=unit[:1, :1, :], method="orepe", model_key="", centered=False
    )
    with pytest.raises(ValueError, match="missing model_key"):
        no_model_bank.validate_compatibility(expected_model_key="qwen3.5-27b")
    with pytest.raises(ValueError, match="missing required pre-normalization"):
        no_model_bank.validate_compatibility(require_norms=True)


def test_paper_random_directions_and_model_key_inference(tmp_path: Path) -> None:
    r = make_paper_random_directions(5120)
    assert set(r.keys()) == {"rand_0", "rand_1", "rand_2"}
    for v in r.values():
        assert v.shape == (5120,)
        np.testing.assert_allclose(np.linalg.norm(v), 1.0, atol=1e-6)
    # Deterministic across calls and approximately orthogonal
    r2 = make_paper_random_directions(5120)
    for k in r:
        np.testing.assert_array_equal(r[k], r2[k])
    assert abs(float(r["rand_0"] @ r["rand_1"])) < 0.05

    assert infer_model_key("Qwen/Qwen3.5-27B") == "qwen3.5-27b"
    assert infer_model_key("/local/weights/Mistral-Small-3.2-24B-Instruct") == "mistral-small-3.2-24b"
    assert infer_model_key("meta-llama/Llama-3.3-70B-Instruct") == "llama-3.3-70b"
    assert infer_model_key("/some/custom/model", allow_unknown=True) == "/some/custom/model"
    with pytest.raises(ValueError, match="Cannot unambiguously infer"):
        infer_model_key("/some/custom/model")

    # Conflicting explicit model key must fail loudly (e.g., Mistral labeled as Qwen)
    with pytest.raises(ValueError, match="conflicts"):
        infer_model_key("mistralai/Mistral-Small-3.2-24B-Instruct-2506", explicit="qwen3.5-27b")

    # Opaque renamed dir without versioned name refuses geometry-only auto-inference (P1-B),
    # while explicit --model-key validates geometry & rejects wrong family/architecture
    fake_mistral_dir = tmp_path / "renamed_ckpt"
    fake_mistral_dir.mkdir()
    (fake_mistral_dir / "config.json").write_text(
        '{"model_type": "mistral3", "text_config": {"num_hidden_layers": 40, "hidden_size": 5120}}',
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Cannot unambiguously infer"):
        infer_model_key(str(fake_mistral_dir))
    assert infer_model_key(str(fake_mistral_dir), explicit="mistral-small-3.2-24b") == "mistral-small-3.2-24b"
    with pytest.raises(ValueError, match="conflicts|expects"):
        infer_model_key(str(fake_mistral_dir), explicit="qwen3.5-27b")

    # Opaque dir containing same-geometry Qwen3.8 config.json is NEVER auto-inferred as Qwen3.5
    opaque_qwen = tmp_path / "opaque_qwen_dir"
    opaque_qwen.mkdir()
    (opaque_qwen / "config.json").write_text(
        '{"model_type": "qwen3_5", "text_config": {"num_hidden_layers": 64, "hidden_size": 5120}}',
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Cannot unambiguously infer"):
        infer_model_key(str(opaque_qwen))

    # Same-geometry sibling versions (e.g. Qwen3.6-27B / Qwen3.8-27B) must be rejected (P1-R3.2)
    for sibling in (
        "Qwen/Qwen3.6-27B",
        "Qwen/Qwen3.8-27B",
        "mistralai/Mistral-Small-3.1-24B-Instruct-2503",
        "meta-llama/Llama-3.1-70B-Instruct",
    ):
        with pytest.raises(ValueError, match="Cannot unambiguously infer|conflicts"):
            infer_model_key(sibling)

    with pytest.raises(ValueError, match="conflicts"):
        infer_model_key("Qwen/Qwen3.8-27B", explicit="qwen3.5-27b")

    # Even a local directory with identical Qwen 3.5 geometry (64, 5120) named Qwen3.8-27B is rejected
    fake_qwen38 = tmp_path / "Qwen3.8-27B"
    fake_qwen38.mkdir()
    (fake_qwen38 / "config.json").write_text(
        '{"model_type": "qwen3_5", "num_hidden_layers": 64, "hidden_size": 5120}',
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Cannot unambiguously infer|conflicts"):
        infer_model_key(str(fake_qwen38))
    assert infer_model_key(str(fake_qwen38), allow_unknown=True) == str(fake_qwen38)
    with pytest.raises(ValueError, match="conflicts"):
        infer_model_key(str(fake_qwen38), explicit="qwen3.5-27b")

    # And a renamed directory whose config.json records _name_or_path for another version is rejected
    renamed_qwen36 = tmp_path / "opaque_model_dir"
    renamed_qwen36.mkdir()
    (renamed_qwen36 / "config.json").write_text(
        '{"_name_or_path": "Qwen/Qwen3.6-27B", "model_type": "qwen3_5", "num_hidden_layers": 64, "hidden_size": 5120}',
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Cannot unambiguously infer|conflicts"):
        infer_model_key(str(renamed_qwen36))
    with pytest.raises(ValueError, match="conflicts"):
        infer_model_key(str(renamed_qwen36), explicit="qwen3.5-27b")


def test_entity_steering_hook_prefill_and_multistep_decode() -> None:
    if os.environ.get("OREPE_REQUIRE_RELEASE_ASSETS", "0") == "1":
        import torch
    else:
        torch = pytest.importorskip("torch")

    class DummyBlock(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.scale = torch.nn.Parameter(torch.ones(1))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x * self.scale

    class DummyWrapper:
        def __init__(self) -> None:
            self.blocks = [DummyBlock(), DummyBlock()]
            self.hidden_size = 32
            self.num_layers = 2

    wrapper = DummyWrapper()
    rng = np.random.default_rng(123)
    u = rng.normal(size=32).astype(np.float32)
    u /= np.linalg.norm(u)
    u_t = torch.from_numpy(u)
    tau = 4.25

    # 1. Prefill mode: modifies ONLY positions [1, 3] on prefill, leaves pos [0, 2, 4] & decode untouched
    spec = EntityClampSpec(positions=(1, 3), direction=u, tau=tau, label="John")
    x_pre = torch.randn(1, 5, 32)
    x_dec1 = torch.randn(1, 1, 32)
    x_dec2 = torch.randn(1, 1, 32)
    with EntitySteeringHook(wrapper, layer=0, specs=[spec], mode="prefill", prefill_length=5) as hook:
        y_pre = wrapper.blocks[0](x_pre)
        y_dec1 = wrapper.blocks[0](x_dec1)
        y_dec2 = wrapper.blocks[0](x_dec2)

    assert len(hook.diagnostics) == 1
    torch.testing.assert_close(y_pre[0, [1, 3]] @ u_t, torch.tensor([tau, tau]), atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(y_pre[0, [0, 2, 4]], x_pre[0, [0, 2, 4]])
    torch.testing.assert_close(y_dec1, x_dec1)
    torch.testing.assert_close(y_dec2, x_dec2)

    # 2. Decode mode (skip_prefill=False, paper archived behavior): clamps final token on prefill AND decode
    with EntitySteeringHook(wrapper, layer=0, specs=[spec], mode="decode", skip_prefill=False):
        y_p = wrapper.blocks[0](x_pre)
        y_d1 = wrapper.blocks[0](x_dec1)
        y_d2 = wrapper.blocks[0](x_dec2)
    torch.testing.assert_close(y_p[0, -1] @ u_t, torch.tensor(tau), atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(y_p[0, :-1], x_pre[0, :-1])
    torch.testing.assert_close(y_d1[0, -1] @ u_t, torch.tensor(tau), atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(y_d2[0, -1] @ u_t, torch.tensor(tau), atol=1e-5, rtol=1e-5)

    # 3. Decode mode (skip_prefill=True): leaves entire prefill untouched, clamps cached decode steps
    with EntitySteeringHook(wrapper, layer=0, specs=[spec], mode="decode", skip_prefill=True):
        y_p2 = wrapper.blocks[0](x_pre)
        y_d1_2 = wrapper.blocks[0](x_dec1)
    torch.testing.assert_close(y_p2, x_pre)
    torch.testing.assert_close(y_d1_2[0, -1] @ u_t, torch.tensor(tau), atol=1e-5, rtol=1e-5)

    # 4. Validation guards: overlap, empty prefill positions, non-finite tau, dim mismatch, collinear decode, missed fire
    spec_overlap = EntityClampSpec(positions=(3, 4), direction=u, tau=-1.0, label="Mary")
    with pytest.raises(ValueError, match="Overlapping"):
        EntitySteeringHook(wrapper, layer=0, specs=[spec, spec_overlap], mode="prefill", prefill_length=5)
    with pytest.raises(ValueError, match="empty token positions"):
        EntitySteeringHook(
            wrapper, layer=0, specs=[EntityClampSpec(positions=(), direction=u, tau=1.0)], mode="prefill"
        )
    with pytest.raises(ValueError, match="finite tau"):
        EntityClampSpec(positions=(1,), direction=u, tau=float("nan"))
    with pytest.raises(ValueError, match="hidden_size"):
        EntitySteeringHook(
            wrapper,
            layer=0,
            specs=[EntityClampSpec(positions=(1,), direction=np.ones(8, dtype=np.float32), tau=1.0)],
            mode="prefill",
        )
    with pytest.raises(ValueError, match="collinear"):
        EntitySteeringHook(
            wrapper,
            layer=0,
            specs=[
                EntityClampSpec(positions=(), direction=u, tau=1.0),
                EntityClampSpec(positions=(), direction=u, tau=2.0),
            ],
            mode="decode",
        )
    with pytest.raises(RuntimeError, match="without applying"):
        with EntitySteeringHook(
            wrapper, layer=0, specs=[spec], mode="prefill", prefill_length=5, verify_applied=True
        ):
            _ = wrapper.blocks[0](x_dec1)
    with pytest.raises(RuntimeError, match="without applying"):
        with EntitySteeringHook(
            wrapper, layer=0, specs=[spec], mode="decode", skip_prefill=True, verify_applied=True
        ):
            _ = wrapper.blocks[0](x_pre)


def test_stats_utilities_and_validations() -> None:
    np.testing.assert_allclose(rankdata_avg(np.array([10, 20, 20, 40])), [1.0, 2.5, 2.5, 4.0])
    x = np.arange(20, dtype=float)
    np.testing.assert_allclose(spearman_corr(x, 2 * x + 1), 1.0, atol=1e-12)
    with pytest.raises(ValueError, match="zero variance"):
        spearman_corr(np.ones(10), np.arange(10, dtype=float))
    # Collinear control must fail loudly rather than returning spurious 1.0 from rounding dust
    with pytest.raises(ValueError, match="zero variance"):
        spearman_corr(x, 3 * x + 5, control=x)

    np.testing.assert_allclose(exact_mcnemar_test(10, 0), 2.0 / 1024.0, atol=1e-12)
    assert exact_mcnemar_test(0, 0) == 1.0

    gap, _ = diagonal_gap(np.eye(4))
    np.testing.assert_allclose(gap, 1.0, atol=1e-12)
    with pytest.raises(ValueError, match="size >= 2"):
        diagonal_gap(np.ones((1, 1)))
    with pytest.raises(ValueError, match="non-finite"):
        matrix_diagonal_permutation_test(np.full((3, 3), np.nan), n_perm=100)

    # Chunked bootstrap and sign-flip permutation
    m, lo, hi = bootstrap_ci(np.arange(50, dtype=float), n_boot=2000, seed=0)
    assert lo < m < hi
    with pytest.raises(ValueError, match="chunk_size"):
        bootstrap_ci(np.arange(10, dtype=float), chunk_size=0)
    with pytest.raises(ValueError, match="n_boot"):
        bootstrap_ci(np.arange(10, dtype=float), n_boot=0)
    p = paired_sign_flip_permutation_test(np.ones(20), n_perm=1000, seed=0)
    assert p < 0.005

    # One-sample two-sided t-test: df=11, t=2.201 -> p ~= 0.05
    sample = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0])
    t_val, p_val = one_sample_t_test_pvalue(sample, popmean=6.5)
    np.testing.assert_allclose(t_val, 0.0, atol=1e-12)
    np.testing.assert_allclose(p_val, 1.0, atol=1e-12)
    t2, p2 = one_sample_t_test_pvalue(sample, popmean=4.0)
    assert t2 > 2.0 and 0.02 < p2 < 0.05
