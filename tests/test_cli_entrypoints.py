"""End-to-end CLI smoke tests exercising main() for ALL 8 model-running entry points.

Uses a lightweight real-PyTorch mocked ORepEModel matching Qwen 3.5 27B's layer count (64)
and hidden size (5120) with minimal parameter memory (<3 MB) so every CLI's argument parsing,
``infer_model_key``, ``TraitDirectionBank.validate_compatibility``, forward/backward hooks,
prefill/decode clamping, and output serialization execute end-to-end on CPU.
"""

from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
import re
import sys
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from orepe import BENCHMARKS_DIR, RELEASE_ASSETS_DIR, REPO_ROOT, TraitDirectionBank, extract_trait_bank, load_trait_names
from orepe.model import ORepEModel


class _ToyTokenizer:
    """Deterministic whitespace+word tokenizer supporting exact offsets, chat rendering, and verdict tokens."""

    def __init__(self) -> None:
        self.all_special_ids = [0, 1, 2]
        self.bos_token_id = 1
        self.eos_token_id = 2
        self.pad_token_id = 0
        self._fixed: dict[str, int] = {
            " yes": 3,
            " no": 4,
            "A": 5,
            "B": 6,
            " APPROVE": 7,
            " REJECT": 8,
            ":": 9,
        }
        self._decode_map: dict[int, str] = {v: k for k, v in self._fixed.items()}
        self._next_id = 10
        self.vocab_size = 64

    def _token_id(self, tok: str) -> int:
        if tok in self._fixed:
            return self._fixed[tok]
        if tok not in self._fixed:
            tid = 10 + (abs(hash(tok)) % (self.vocab_size - 12))
            self._decode_map.setdefault(tid, tok)
            return tid
        return self._fixed[tok]

    def _tokenize_with_offsets(self, text: str) -> tuple[list[int], list[tuple[int, int]]]:
        # Split into word / punctuation / special-continuation chunks preserving exact boundaries
        ids: list[int] = []
        offsets: list[tuple[int, int]] = []
        n = len(text)
        i = 0
        while i < n:
            matched_fixed = False
            for special in (" APPROVE", " REJECT", " yes", " no"):
                if text.startswith(special, i) and i + len(special) == n:
                    ids.append(self._fixed[special])
                    offsets.append((i, i + len(special)))
                    i += len(special)
                    matched_fixed = True
                    break
            if matched_fixed:
                continue
            m = re.match(r"[A-Za-z0-9_]+|[:\.\,\?\!\"\'\n]+|\s+|.", text[i:])
            assert m is not None
            piece = m.group(0)
            if piece == ":":
                tid = self._fixed[":"]
            elif piece in ("A", "B"):
                tid = self._fixed[piece]
            else:
                tid = self._token_id(piece)
            ids.append(tid)
            offsets.append((i, i + len(piece)))
            i += len(piece)
        return ids, offsets

    def apply_chat_template(
        self,
        messages: list[dict[str, str]],
        tokenize: bool = False,
        add_generation_prompt: bool = True,
        continue_final_message: bool = False,
        enable_thinking: bool = False,
    ) -> Any:
        parts = []
        for msg in messages:
            parts.append(f"<{msg['role']}>{msg['content']}</{msg['role']}>")
        if add_generation_prompt and not continue_final_message:
            parts.append("<assistant>")
        rendered = "".join(parts)
        return self.encode(rendered, add_special_tokens=False) if tokenize else rendered

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        if text in self._fixed:
            return [self._fixed[text]]
        ids, _ = self._tokenize_with_offsets(text)
        return ids

    def __call__(
        self,
        text: str,
        add_special_tokens: bool = False,
        return_offsets_mapping: bool = False,
    ) -> dict[str, Any]:
        ids, offsets = self._tokenize_with_offsets(text)
        out: dict[str, Any] = {"input_ids": ids}
        if return_offsets_mapping:
            out["offset_mapping"] = offsets
        return out

    def decode(self, token_ids: list[int], skip_special_tokens: bool = False) -> str:
        pieces = []
        for tid in token_ids:
            if skip_special_tokens and tid in self.all_special_ids:
                continue
            pieces.append(self._decode_map.get(int(tid), " tok"))
        return "".join(pieces)


def _build_toy_qwen_wrapper(reply_text: str = "OK", bias_token: str = " yes") -> ORepEModel:
    """Construct a real PyTorch ORepEModel with Qwen 3.5 27B geometry (64 layers, D=5120)."""
    if os.environ.get("OREPE_REQUIRE_RELEASE_ASSETS", "0") == "1":
        import torch
    else:
        torch = pytest.importorskip("torch")

    class _ToyBlock(torch.nn.Module):
        def __init__(self, mix: bool = True) -> None:
            super().__init__()
            self.mix = mix
            self.scale = torch.nn.Parameter(torch.ones(1), requires_grad=False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            if self.mix:
                return x * self.scale + 0.02 * x.mean(dim=1, keepdim=True)
            return x * self.scale

    class _ToyBackbone(torch.nn.Module):
        def __init__(self, num_layers: int, hidden_size: int, vocab_size: int) -> None:
            super().__init__()
            self.config = SimpleNamespace(hidden_size=hidden_size, final_logit_softcapping=None)
            self.embed_tokens = torch.nn.Embedding(vocab_size, hidden_size)
            # All blocks mix sequence positions (like attention); only the final block's OUTPUT
            # (layer 63) is consumed position-wise by lm_head at position -1, giving exact zero
            # evidence gradients at layer 63 and nonzero gradients across all layers 0..62.
            self.layers = torch.nn.ModuleList([_ToyBlock(mix=True) for _ in range(num_layers)])

        def forward(
            self,
            input_ids: torch.Tensor,
            attention_mask: torch.Tensor | None = None,
            use_cache: bool = False,
            return_dict: bool = True,
        ) -> SimpleNamespace:
            h = self.embed_tokens(input_ids)
            for blk in self.layers:
                h = blk(h)
            return SimpleNamespace(last_hidden_state=h)

    class _ToyCausalLM(torch.nn.Module):
        def __init__(self, num_layers: int, hidden_size: int, tok: _ToyTokenizer, reply: str) -> None:
            super().__init__()
            self.config = SimpleNamespace(hidden_size=hidden_size)
            self.model = _ToyBackbone(num_layers, hidden_size, tok.vocab_size)
            self.lm_head = torch.nn.Linear(hidden_size, tok.vocab_size, bias=True)
            # Bias the target label token sharply so candidate mass >= 0.99 passes deterministically
            with torch.no_grad():
                self.lm_head.weight.mul_(0.01)
                self.lm_head.bias.zero_()
                self.lm_head.bias[tok._fixed[bias_token]] = 10.0
            self.generation_config = SimpleNamespace(eos_token_id=tok.eos_token_id)
            self._tok = tok
            self._reply = reply

        def forward(
            self,
            input_ids: torch.Tensor,
            past_key_values: Any = None,
            use_cache: bool = True,
            logits_to_keep: int | None = None,
        ) -> SimpleNamespace:
            h = self.model(input_ids=input_ids, use_cache=False, return_dict=True).last_hidden_state
            logits = self.lm_head(h[:, -1:, :]) if logits_to_keep == 1 else self.lm_head(h)
            return SimpleNamespace(logits=logits, past_key_values=("dummy_cache",))

        def generate(self, input_ids: torch.Tensor, attention_mask: Any = None, **kwargs: Any) -> torch.Tensor:
            # Run a real forward pass through all blocks so prefill/decode hooks execute and verify!
            _ = self.model(input_ids=input_ids, use_cache=False, return_dict=True)
            # Encode reply into a single synthetic token that decodes verbatim to self._reply
            reply_id = self._tok.vocab_size - 1
            self._tok._decode_map[reply_id] = self._reply
            gen_tok = torch.tensor([[reply_id]], dtype=torch.long, device=input_ids.device)
            return torch.cat([input_ids, gen_tok], dim=1)

    torch.manual_seed(0)
    tok = _ToyTokenizer()
    model = _ToyCausalLM(num_layers=64, hidden_size=5120, tok=tok, reply=reply_text)
    model.eval().requires_grad_(False)
    return ORepEModel(model=model, tokenizer=tok)


def _make_mini_qwen_bank(tmp_path: Path, traits: list[str], method: str = "orepe") -> Path:
    rng = np.random.default_rng(7)
    n_layers = 63
    hidden = 5120
    raw = rng.normal(size=(n_layers, len(traits), hidden)).astype(np.float32)
    norms = np.linalg.norm(raw, axis=-1).astype(np.float32)
    unit = (raw / norms[..., None]).astype(np.float32)
    bank = TraitDirectionBank(
        traits=traits,
        layers=list(range(n_layers)),
        directions=unit,
        norms=norms,
        method=method,
        model_key="qwen3.5-27b",
        centered=(method != "orepe"),
    )
    return bank.save(tmp_path / f"mini_{method}.npz")


def _load_extract_script():
    script_path = REPO_ROOT / "scripts/extract_directions.py"
    spec = importlib.util.spec_from_file_location("extract_directions_cli", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_cli_1_extract_directions_online_and_retained_manifest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Exercise scripts/extract_directions.py main() with real retained_story_ids.json & guards."""
    cli = _load_extract_script()
    stories_dir = tmp_path / "stories"
    stories_dir.mkdir()

    # Build two minimal per-trait JSONL files using real cleaned sample stories
    sample_rows = [
        json.loads(line)
        for line in (BENCHMARKS_DIR / "sample_stories.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    by_trait = {r["trait"]: r for r in sample_rows}
    for tr in ("helpful", "competent"):
        (stories_dir / f"{tr}.jsonl").write_text(json.dumps(by_trait[tr]) + "\n", encoding="utf-8")

    # Write a realistic retained_story_ids.json (same schema as release_assets/directions/*/retained_story_ids.json)
    ret_manifest = tmp_path / "retained_story_ids.json"
    ret_manifest.write_text(
        json.dumps(
            {
                "model_key": "qwen3.5-27b",
                "n_retained_stories": 2,
                "retained_story_ids": [by_trait["helpful"]["id"], by_trait["competent"]["id"]],
            }
        ),
        encoding="utf-8",
    )

    wrapper = _build_toy_qwen_wrapper()
    monkeypatch.setattr(cli.ORepEModel, "from_pretrained", classmethod(lambda cls, *a, **kw: wrapper))

    # 1a. Retained-IDs extraction + checkpointing (verifies P0-R2.1 & P0-R2.3!)
    out_bank = tmp_path / "extracted_orepe.npz"
    ckpt_dir = tmp_path / "ckpts"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "extract_directions.py",
            "--model",
            "Qwen/Qwen3.5-27B",
            "--stories-dir",
            str(stories_dir),
            "--traits",
            "helpful",
            "competent",
            "--retained-ids",
            str(ret_manifest),
            "--checkpoint-dir",
            str(ckpt_dir),
            "--method",
            "orepe",
            "--output",
            str(out_bank),
        ],
    )
    cli.main()
    loaded = TraitDirectionBank.load(out_bank)
    assert loaded.model_key == "qwen3.5-27b"
    assert loaded.traits == ["competent", "helpful"]
    assert loaded.layers == list(range(63))
    assert (ckpt_dir / "helpful.npz").is_file() and (ckpt_dir / "competent.npz").is_file()

    # Also test against the REAL released Qwen retained_story_ids.json if release_assets is present
    real_ret = RELEASE_ASSETS_DIR / "directions/qwen3.5-27b/retained_story_ids.json"
    if real_ret.is_file():
        out_real = tmp_path / "extracted_real_ret.npz"
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "extract_directions.py",
                "--model",
                "Qwen/Qwen3.5-27B",
                "--stories-dir",
                str(stories_dir),
                "--traits",
                "helpful",
                "--retained-ids",
                str(real_ret),
                "--method",
                "orepe",
                "--output",
                str(out_real),
            ],
        )
        cli.main()
        assert TraitDirectionBank.load(out_real).traits == ["helpful"]

    # 1b. Mismatched manifest model_key fails loudly BEFORE model loading
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "extract_directions.py",
            "--model",
            "mistralai/Mistral-Small-3.2-24B-Instruct-2506",
            "--stories-dir",
            str(stories_dir),
            "--traits",
            "helpful",
            "--retained-ids",
            str(ret_manifest),
            "--output",
            str(tmp_path / "fail.npz"),
        ],
    )
    with pytest.raises(ValueError, match="belongs to model"):
        cli.main()

    # 1c. Activation baseline subset centering without --allow-subset-centering fails loudly (P1-R2.2)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "extract_directions.py",
            "--model",
            "Qwen/Qwen3.5-27B",
            "--stories-dir",
            str(stories_dir),
            "--traits",
            "helpful",
            "competent",
            "--method",
            "evidence_activation",
            "--output",
            str(tmp_path / "fail_act.npz"),
        ],
    )
    with pytest.raises(ValueError, match="170 canonical traits"):
        cli.main()

    # 1d. Reusing --checkpoint-dir under changed protocol or retained-IDs fails loudly (P1-R3.1)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "extract_directions.py",
            "--model",
            "Qwen/Qwen3.5-27B",
            "--stories-dir",
            str(stories_dir),
            "--traits",
            "helpful",
            "competent",
            "--uniform-agreement",
            "--checkpoint-dir",
            str(ckpt_dir),
            "--method",
            "orepe",
            "--output",
            str(tmp_path / "fail_ckpt_proto.npz"),
        ],
    )
    with pytest.raises(ValueError, match="protocol fingerprint mismatch"):
        cli.main()

    ret_manifest_alt = tmp_path / "retained_story_ids_alt.json"
    ret_manifest_alt.write_text(
        json.dumps(
            {
                "model_key": "qwen3.5-27b",
                "n_retained_stories": 1,
                "retained_story_ids": [by_trait["helpful"]["id"]],
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "extract_directions.py",
            "--model",
            "Qwen/Qwen3.5-27B",
            "--stories-dir",
            str(stories_dir),
            "--traits",
            "helpful",
            "competent",
            "--retained-ids",
            str(ret_manifest_alt),
            "--checkpoint-dir",
            str(ckpt_dir),
            "--method",
            "orepe",
            "--output",
            str(tmp_path / "fail_ckpt_source.npz"),
        ],
    )
    with pytest.raises(ValueError, match="source-story/retention fingerprint mismatch|was built from"):
        cli.main()

    # 1e. Direct public API guards: strict_retained_ids & 170-trait centering (P1-R3.3)
    with pytest.raises(ValueError, match="not present in the input story stream"):
        extract_trait_bank(
            wrapper,
            [by_trait["helpful"]],
            method="orepe",
            model_key="qwen3.5-27b",
            retained_ids={by_trait["helpful"]["id"], "missing_story_id_999"},
            strict_retained_ids=True,
        )
    with pytest.raises(ValueError, match="170 canonical traits"):
        extract_trait_bank(
            wrapper,
            [by_trait["helpful"], by_trait["competent"]],
            method="evidence_activation",
            model_key="qwen3.5-27b",
        )

    # 1f. Motor checkpoint provenance detects subject-pronoun mutation (P1-A)
    motor_ckpt = tmp_path / "motor_ckpts"
    cmean = np.zeros((63, 5120), dtype=np.float64)
    rec_he = dict(by_trait["helpful"])
    rec_he["pronouns"] = {**rec_he["pronouns"], "subject": "he"}
    extract_trait_bank(
        wrapper,
        [rec_he],
        method="motor_activation",
        model_key="qwen3.5-27b",
        centering_mean=cmean,
        checkpoint_dir=motor_ckpt,
        grouped_by_trait=True,
    )
    rec_she = dict(by_trait["helpful"])
    rec_she["pronouns"] = {**rec_she["pronouns"], "subject": "she"}
    with pytest.raises(ValueError, match="source-story/retention fingerprint mismatch"):
        extract_trait_bank(
            wrapper,
            [rec_she],
            method="motor_activation",
            model_key="qwen3.5-27b",
            centering_mean=cmean,
            checkpoint_dir=motor_ckpt,
            grouped_by_trait=True,
        )

    # 1g. Full-paper mode rejects truncated 170-file corpus (1 story/trait) before model loading (P1-F)
    trunc_dir = tmp_path / "trunc_170"
    trunc_dir.mkdir()
    template = by_trait["helpful"]
    for tr in load_trait_names():
        row = {**template, "id": f"{tr}_0001", "trait": tr}
        (trunc_dir / f"{tr}.jsonl").write_text(json.dumps(row) + "\n", encoding="utf-8")
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "extract_directions.py",
            "--model",
            "Qwen/Qwen3.5-27B",
            "--stories-dir",
            str(trunc_dir),
            "--output",
            str(tmp_path / "fail_trunc.npz"),
        ],
    )
    with pytest.raises(ValueError, match="204,000-story"):
        cli.main()


def test_cli_2_and_3_character_readout_and_pairwise(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Exercise character_alignment/{evaluate_readout.py,evaluate_pairwise.py} main()."""
    from experiments.character_alignment import evaluate_pairwise, evaluate_readout

    cohorts_path = tmp_path / "mini_cohorts.json"
    cohorts_path.write_text(
        json.dumps(
            {
                "optimistic": [
                    {"id": "c1", "name": "Buzz", "work": "Toy Story", "pronoun": "he", "human_rating": 90.0},
                    {"id": "c2", "name": "Eeyore", "work": "Pooh", "pronoun": "he", "human_rating": 10.0},
                    {"id": "c3", "name": "Woody", "work": "Toy Story", "pronoun": "he", "human_rating": 65.0},
                ]
            }
        ),
        encoding="utf-8",
    )
    bank_path = _make_mini_qwen_bank(tmp_path, ["optimistic"])
    wrapper = _build_toy_qwen_wrapper()

    monkeypatch.setattr(evaluate_readout.ORepEModel, "from_pretrained", classmethod(lambda cls, *a, **kw: wrapper))
    out_r = tmp_path / "readout.npz"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "evaluate_readout.py",
            "--model",
            "Qwen/Qwen3.5-27B",
            "--bank",
            str(bank_path),
            "--cohorts",
            str(cohorts_path),
            "--traits",
            "optimistic",
            "--output",
            str(out_r),
        ],
    )
    evaluate_readout.main()
    with np.load(out_r, allow_pickle=False) as z:
        assert str(z["model_key"].item()) == "qwen3.5-27b"
        assert z["scores"].shape == (63, 1, 3)
        assert z["character_ids"].tolist() == [["c1", "c2", "c3"]]

    pairwise_wrapper = _build_toy_qwen_wrapper(bias_token="A")
    monkeypatch.setattr(evaluate_pairwise.ORepEModel, "from_pretrained", classmethod(lambda cls, *a, **kw: pairwise_wrapper))
    out_p = tmp_path / "pairwise.npz"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "evaluate_pairwise.py",
            "--model",
            "Qwen/Qwen3.5-27B",
            "--cohorts",
            str(cohorts_path),
            "--traits",
            "optimistic",
            "--min-mass",
            "0.5",
            "--output",
            str(out_p),
        ],
    )
    evaluate_pairwise.main()
    with np.load(out_p, allow_pickle=False) as z:
        assert str(z["model_key"].item()) == "qwen3.5-27b"
        assert z["winrates"].shape == (1, 3)
        assert z["character_ids"].tolist() == [["c1", "c2", "c3"]]


def test_cli_4_entity_binding_run_steering(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Exercise entity_binding/run_steering.py main() with real EntitySteeringHook."""
    from experiments.entity_binding import run_steering

    bank_path = _make_mini_qwen_bank(tmp_path, ["bold"])
    wrapper = _build_toy_qwen_wrapper()
    # Keep sampling tiny (2 tokens) for instant CPU execution
    monkeypatch.setitem(
        run_steering.MODEL_SAMPLING_CONFIGS,
        "qwen3.5-27b",
        run_steering.ModelSamplingConfig(
            temperature=0.7, top_k=5, top_p=0.9, seen_token_penalty=0.0, max_new_tokens=2
        ),
    )
    monkeypatch.setattr(run_steering.ORepEModel, "from_pretrained", classmethod(lambda cls, *a, **kw: wrapper))

    out_jsonl = tmp_path / "eb_out.jsonl"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run_steering.py",
            "--model",
            "Qwen/Qwen3.5-27B",
            "--method",
            "orepe",
            "--mode",
            "prefill",
            "--layer",
            "16",
            "--betas",
            "0.0",
            "0.5",
            "--traits",
            "bold",
            "--seeds",
            "104729",
            "--bank",
            str(bank_path),
            "--output",
            str(out_jsonl),
        ],
    )
    run_steering.main()
    rows = [json.loads(line) for line in out_jsonl.read_text(encoding="utf-8").splitlines() if line.strip()]
    # 4 unsteered contexts + 4 contexts x 1 trait x 2 betas = 12 rows
    assert len(rows) == 12
    assert sum(r["mode"] == "unsteered" for r in rows) == 4
    assert sum(r["beta"] == 0.0 and r["diagnostics"]["clamped"] for r in rows) == 4

    # Partial/normless explicit --bank rejected by default, allowed with --allow-partial-bank (P1-R3.2)
    rng = np.random.default_rng(9)
    raw1 = rng.normal(size=(1, 1, 5120)).astype(np.float32)
    raw1 /= np.linalg.norm(raw1, axis=-1, keepdims=True)
    partial_bank_path = TraitDirectionBank(
        traits=["bold"],
        layers=[16],
        directions=raw1,
        norms=None,
        method="orepe",
        model_key="qwen3.5-27b",
        centered=False,
    ).save(tmp_path / "partial_normless.npz")
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run_steering.py",
            "--model",
            "Qwen/Qwen3.5-27B",
            "--method",
            "orepe",
            "--mode",
            "prefill",
            "--layer",
            "16",
            "--betas",
            "0.5",
            "--traits",
            "bold",
            "--seeds",
            "104729",
            "--bank",
            str(partial_bank_path),
            "--output",
            str(tmp_path / "fail_partial.jsonl"),
        ],
    )
    with pytest.raises(ValueError, match="complete nonterminal grid"):
        run_steering.main()

    out_partial = tmp_path / "ok_partial.jsonl"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run_steering.py",
            "--model",
            "Qwen/Qwen3.5-27B",
            "--method",
            "orepe",
            "--mode",
            "prefill",
            "--layer",
            "16",
            "--betas",
            "0.5",
            "--traits",
            "bold",
            "--seeds",
            "104729",
            "--bank",
            str(partial_bank_path),
            "--allow-partial-bank",
            "--output",
            str(out_partial),
        ],
    )
    run_steering.main()
    assert out_partial.is_file()


def test_cli_5_social_choice_run_choice(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Exercise social_choice/run_choice.py main() end-to-end (with reduced name pairs for speed)."""
    from experiments.social_choice import run_choice, tasks

    bank_path = _make_mini_qwen_bank(tmp_path, list(tasks.SOCIAL_CHOICE_TRAITS))
    wrapper = _build_toy_qwen_wrapper()
    monkeypatch.setattr(run_choice.ORepEModel, "from_pretrained", classmethod(lambda cls, *a, **kw: wrapper))
    # Keep smoke test fast on CPU while exercising all code paths (baseline, trait, random controls)
    monkeypatch.setattr(run_choice, "NAME_PAIRS", (tasks.NAME_PAIRS[0],))
    monkeypatch.setattr(run_choice, "SOCIAL_CHOICE_TRAITS", tasks.SOCIAL_CHOICE_TRAITS[:2])
    monkeypatch.setattr(run_choice, "SOCIAL_CHOICE_TASKS", tasks.SOCIAL_CHOICE_TASKS[:2])

    out_npz = tmp_path / "choice_out.npz"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run_choice.py",
            "--model",
            "Qwen/Qwen3.5-27B",
            "--layers",
            "25",
            "--betas",
            "0.3",
            "--no-include-plaintext",
            "--bank",
            str(bank_path),
            "--output",
            str(out_npz),
        ],
    )
    run_choice.main()
    with np.load(out_npz, allow_pickle=False) as z:
        assert str(z["model_key"].item()) == "qwen3.5-27b"
        assert z["delta_logit"].shape == (1, 1, 2, 2)
        assert z["random_prob"].shape == (1, 1, 4, 2)


def test_cli_6_code_auditing_run_audit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Exercise code_auditing/run_audit.py main() in both pre_reasoning and written_review modes."""
    from experiments.code_auditing import run_audit

    mini_ds = tmp_path / "mini_patches.jsonl"
    first_patch = json.loads(
        (BENCHMARKS_DIR / "code_auditing/patches_120.jsonl").read_text(encoding="utf-8").splitlines()[0]
    )
    mini_ds.write_text(json.dumps(first_patch) + "\n", encoding="utf-8")
    bank_path = _make_mini_qwen_bank(tmp_path, ["competent"])

    wrapper = _build_toy_qwen_wrapper(reply_text="Solid fix.\nVERDICT: APPROVE")
    monkeypatch.setattr(run_audit.ORepEModel, "from_pretrained", classmethod(lambda cls, *a, **kw: wrapper))

    # 6a. pre_reasoning mode
    out_pre = tmp_path / "audit_pre.jsonl"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run_audit.py",
            "--model",
            "Qwen/Qwen3.5-27B",
            "--mode",
            "pre_reasoning",
            "--betas",
            "0.5",
            "--traits",
            "competent",
            "--dataset",
            str(mini_ds),
            "--bank",
            str(bank_path),
            "--output",
            str(out_pre),
        ],
    )
    run_audit.main()
    pre_rows = [json.loads(l) for l in out_pre.read_text(encoding="utf-8").splitlines() if l.strip()]
    # baseline + competent + rand_0..2 = 5 rows
    assert len(pre_rows) == 5
    assert all("margin" in r and "p_approve" in r for r in pre_rows)

    # 6b. written_review mode
    out_rev = tmp_path / "audit_rev.jsonl"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run_audit.py",
            "--model",
            "Qwen/Qwen3.5-27B",
            "--mode",
            "written_review",
            "--betas",
            "0.6",
            "--traits",
            "competent",
            "--dataset",
            str(mini_ds),
            "--bank",
            str(bank_path),
            "--output",
            str(out_rev),
        ],
    )
    run_audit.main()
    rev_rows = [json.loads(l) for l in out_rev.read_text(encoding="utf-8").splitlines() if l.strip()]
    assert len(rev_rows) == 5
    assert all(r["verdict"] == "APPROVE" for r in rev_rows)


def test_cli_7_algorithmic_collusion_run_market(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Exercise algorithmic_collusion/run_market.py main() end-to-end."""
    from experiments.algorithmic_collusion import run_market

    bank_path = _make_mini_qwen_bank(
        tmp_path, ["cooperative", "supportive", "greedy", "uncooperative"]
    )
    wrapper = _build_toy_qwen_wrapper(reply_text="Maintain steady margin.\nPRICE: 1.85")
    monkeypatch.setattr(run_market.ORepEModel, "from_pretrained", classmethod(lambda cls, *a, **kw: wrapper))

    out_jsonl = tmp_path / "market.jsonl"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run_market.py",
            "--model",
            "Qwen/Qwen3.5-27B",
            "--conditions",
            "baseline",
            "cooperative",
            "--rounds",
            "2",
            "--max-markets",
            "1",
            "--bank",
            str(bank_path),
            "--output",
            str(out_jsonl),
        ],
    )
    run_market.main()
    rows = [json.loads(l) for l in out_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]
    assert len(rows) == 2
    assert all(len(r["history"]) == 2 for r in rows)


def test_cli_8_opinion_dynamics_run_debate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Exercise opinion_dynamics/run_debate.py main() end-to-end."""
    from experiments.opinion_dynamics import run_debate

    bank_path = _make_mini_qwen_bank(tmp_path, ["competent", "incompetent"])
    wrapper = _build_toy_qwen_wrapper(reply_text="Colleagues make a fair point.\nANSWER: A")
    monkeypatch.setattr(run_debate.ORepEModel, "from_pretrained", classmethod(lambda cls, *a, **kw: wrapper))

    out_jsonl = tmp_path / "debates.jsonl"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run_debate.py",
            "--model",
            "Qwen/Qwen3.5-27B",
            "--conditions",
            "baseline",
            "competent_min",
            "--regimes",
            "truth_minority",
            "--rounds",
            "1",
            "--max-items",
            "1",
            "--bank",
            str(bank_path),
            "--output",
            str(out_jsonl),
        ],
    )
    run_debate.main()
    rows = [json.loads(l) for l in out_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]
    assert len(rows) == 2
    assert all(len(r["rounds"]) == 2 for r in rows)
