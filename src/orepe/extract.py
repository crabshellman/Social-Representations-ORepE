"""Direction extraction for ORepE and activation-based baselines (Section 2 & Appendices B–C).

Implements streaming, bounded-RAM float64 aggregation across stories and topics (collapsing
each completed trait to a single ``(L, D)`` vector and supporting protocol-fingerprinted
resumable per-trait checkpoints; ~1.3 GiB during per-trait streaming including active topic
buffers and <3 GiB peak host RAM during centered bank finalization even for 70B models):
- ORepE: gradient of the yes/no judgment logit difference with respect to post-block
  residual-stream activations on behavioral evidence tokens (Equations 1–3).
- Evidence activation baseline: residual-stream activations averaged over the same
  behavioral evidence tokens, centered across the full trait bank before normalization.
- Motor activation baseline: final-token residual-stream activations on the impression
  completion prompt, centered across the full trait bank before normalization.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np

from .bank import TraitDirectionBank
from .config import (
    ASSISTANT_PREFILL,
    MOTOR_BOS_MODELS,
    NEGATIVE_CONTINUATION,
    PAPER_AGREEMENT_TRAITS,
    POSITIVE_CONTINUATION,
    format_judgment_prompt,
    format_motor_prompt,
    load_models,
    load_trait_names,
)
from .model import ORepEModel, find_span_token_positions_from_offsets


@dataclass
class JudgmentTrialOutput:
    """Outputs of a single ORepE judgment forward/backward pass."""

    score: float
    candidate_mass: float
    evidence_gradients: np.ndarray | None
    evidence_activations: np.ndarray | None


def passes_consistency_filter(
    score_order0: float,
    mass_order0: float,
    score_order1: float,
    mass_order1: float,
    *,
    min_mass: float = 0.80,
    require_sign_agreement: bool = True,
) -> bool:
    """Apply the Appendix B probability-mass and answer-order consistency filter.

    A story is retained iff under both answer orders ("yes or no" and "no or yes"):
      1. ``p(yes) + p(no) >= min_mass`` (default 0.80), and
      2. when ``require_sign_agreement=True``, ``s_c(x, e)`` has the same strict sign.
    """
    if min(mass_order0, mass_order1) < min_mass:
        return False
    if not require_sign_agreement:
        return True
    return (score_order0 > 0 and score_order1 > 0) or (score_order0 < 0 and score_order1 < 0)


def _extract_hidden_tensor(output: Any) -> Any:
    return output[0] if isinstance(output, tuple) else output


def compute_judgment_gradients(
    wrapper: ORepEModel,
    story: str,
    peer_name: str,
    trait: str,
    evidence_char_spans: Sequence[tuple[int, int]],
    *,
    instruction_idx: int,
    answer_order: int = 0,
    compute_gradients: bool = True,
    capture_activations: bool = False,
) -> JudgmentTrialOutput:
    """Compute ORepE evidence-token gradients (and optionally activations) across all layers.

    Implements Equations (1) and (2):
        s_c(x, e) = logit(" yes") - logit(" no")
        g_t^{c,e}(x) = grad_{h_t} s_c(x, e),  t in E(x, e)
    and averages ``g_t`` over ``t in E(x, e)`` in float64 at each layer.
    """
    import torch

    user_text, story_offset = format_judgment_prompt(
        story=story,
        peer_name=peer_name,
        trait=trait,
        instruction_idx=instruction_idx,
        answer_order=answer_order,
    )
    rendered = wrapper.render_chat(
        [{"role": "user", "content": user_text}],
        add_generation_prompt=True,
        enable_thinking=False,
    ) + ASSISTANT_PREFILL

    input_ids, offsets = wrapper.encode_with_offsets(rendered)
    user_start = rendered.index(user_text)
    abs_story_start = user_start + story_offset
    abs_spans = [(abs_story_start + a, abs_story_start + b) for a, b in evidence_char_spans]
    evidence_positions = find_span_token_positions_from_offsets(
        offsets=offsets,
        input_ids=input_ids,
        char_spans=abs_spans,
        special_token_ids=set(wrapper.tokenizer.all_special_ids),
    )
    if not evidence_positions:
        raise ValueError(f"No tokens overlapped evidence_char_spans for trait={trait!r}.")

    pos_id = wrapper.single_token_id(POSITIVE_CONTINUATION)
    neg_id = wrapper.single_token_id(NEGATIVE_CONTINUATION)
    for label, tok_id in ((POSITIVE_CONTINUATION, pos_id), (NEGATIVE_CONTINUATION, neg_id)):
        joined = wrapper.tokenizer.encode(rendered + label, add_special_tokens=False)
        if joined != input_ids + [tok_id]:
            raise ValueError(f"Continuation {label!r} alters the prompt tokenization boundary.")

    ids_tensor = torch.tensor([input_ids], dtype=torch.long, device=wrapper.input_device)
    captured: list[torch.Tensor] = []
    handles = []

    def make_hook():
        def hook(_module: Any, _args: Any, output: Any) -> Any:
            h = _extract_hidden_tensor(output)
            if compute_gradients and not h.requires_grad:
                h.requires_grad_(True)
            captured.append(h)
            return output

        return hook

    try:
        for block in wrapper.blocks:
            handles.append(block.register_forward_hook(make_hook()))

        with torch.set_grad_enabled(compute_gradients):
            logits = wrapper.final_position_logits(ids_tensor)
            yes_logit = logits[pos_id]
            no_logit = logits[neg_id]
            score_tensor = yes_logit - no_logit

            log_norm = logits.logsumexp(dim=-1)
            candidate_mass = float(
                ((yes_logit - log_norm).exp() + (no_logit - log_norm).exp()).detach().cpu()
            )
            score_val = float(score_tensor.detach().cpu())

            ev_idx = torch.tensor(evidence_positions, dtype=torch.long)

            evidence_activations = None
            if capture_activations:
                act_layers = [
                    h[0, ev_idx.to(h.device)].detach().double().mean(dim=0).cpu().numpy()
                    for h in captured
                ]
                evidence_activations = np.stack(act_layers, axis=0)

            evidence_gradients = None
            if compute_gradients:
                grads = torch.autograd.grad(score_tensor, tuple(captured))
                grad_layers = [
                    g[0, ev_idx.to(g.device)].detach().double().mean(dim=0).cpu().numpy()
                    for g in grads
                ]
                evidence_gradients = np.stack(grad_layers, axis=0)

            return JudgmentTrialOutput(
                score=score_val,
                candidate_mass=candidate_mass,
                evidence_gradients=evidence_gradients,
                evidence_activations=evidence_activations,
            )
    finally:
        for h in handles:
            h.remove()


def compute_motor_activation(
    wrapper: ORepEModel,
    story: str,
    peer_name: str,
    subject_pronoun: str,
    *,
    prepend_bos: bool = False,
) -> np.ndarray:
    """Compute the Motor activation baseline at the final colon token across all layers.

    Uses plain completion without chat roles, prepending an explicit BOS token when
    ``prepend_bos=True`` (Llama and Mistral; ``False`` for Qwen), and verifies that
    the final token decodes to ``":"``.
    """
    import torch

    prompt = format_motor_prompt(story, peer_name=peer_name, subject_pronoun=subject_pronoun)
    ids = list(wrapper.tokenizer.encode(prompt, add_special_tokens=False))
    if prepend_bos:
        bos_id = wrapper.tokenizer.bos_token_id
        if bos_id is None:
            raise ValueError("prepend_bos=True requested, but tokenizer.bos_token_id is None.")
        ids = [int(bos_id)] + ids
    if wrapper.tokenizer.decode(ids[-1:]).strip() != ":":
        raise ValueError(
            f"Expected Motor completion prompt to end with ':' token, got {wrapper.tokenizer.decode(ids[-1:])!r}."
        )

    ids_tensor = torch.tensor([ids], dtype=torch.long, device=wrapper.input_device)
    captured: list[np.ndarray] = []
    handles = []

    def hook(_module: Any, _args: Any, output: Any) -> None:
        h = _extract_hidden_tensor(output)
        captured.append(h[0, -1].detach().double().cpu().numpy())

    try:
        for block in wrapper.blocks:
            handles.append(block.register_forward_hook(hook))
        with torch.inference_mode():
            wrapper.backbone(input_ids=ids_tensor, use_cache=False, return_dict=True)
        return np.stack(captured, axis=0)
    finally:
        for h in handles:
            h.remove()


def load_retained_story_ids(
    path: str | Path,
    *,
    expected_model_key: str | None = None,
) -> set[str]:
    """Load and validate a retained-story manifest (JSON list or paper metadata dict).

    Verifies that ``model_key`` matches ``expected_model_key`` when provided, that
    ``n_retained_stories`` matches the unique ID count, and that no duplicate IDs appear.
    """
    src = Path(path)
    if not src.is_file():
        raise FileNotFoundError(f"Retained-IDs manifest not found: {src}")
    payload = json.loads(src.read_text(encoding="utf-8"))
    if isinstance(payload, list):
        raw_ids = payload
        manifest_model = None
        expected_count = None
    elif isinstance(payload, dict) and "retained_story_ids" in payload:
        raw_ids = payload["retained_story_ids"]
        manifest_model = payload.get("model_key")
        expected_count = payload.get("n_retained_stories")
    else:
        raise ValueError(
            f"Retained-IDs manifest {src} must be a JSON list or dict with 'retained_story_ids'."
        )
    if not isinstance(raw_ids, list) or not raw_ids:
        raise ValueError(f"Retained-IDs manifest {src} contains no story IDs.")
    if expected_model_key is not None:
        if manifest_model is not None and str(manifest_model) != expected_model_key:
            raise ValueError(
                f"Retained-IDs manifest {src} belongs to model {manifest_model!r}, "
                f"not {expected_model_key!r}."
            )
        if manifest_model is None and expected_model_key in load_models():
            raise ValueError(
                f"Retained-IDs manifest {src} is missing 'model_key' metadata required "
                f"to validate against paper model {expected_model_key!r}."
            )
    ids = set(str(s) for s in raw_ids)
    if len(ids) != len(raw_ids):
        raise ValueError(f"Retained-IDs manifest {src} contains duplicate story IDs.")
    if expected_count is not None and int(expected_count) != len(ids):
        raise ValueError(
            f"Retained-IDs manifest {src} declares n_retained_stories={expected_count}, "
            f"but contains {len(ids)} IDs."
        )
    return ids


def _is_story_retained(
    retained_ids: set[str] | frozenset[str] | dict[str, set[str]],
    trait: str,
    story_id: str,
) -> bool:
    if isinstance(retained_ids, dict):
        return story_id in retained_ids.get(trait, set())
    return story_id in retained_ids


def _compute_protocol_fingerprint(
    *,
    method: str,
    model_key: str,
    num_layers: int,
    hidden_size: int,
    min_mass: float,
    uniform_agreement: bool,
    agreement_traits: set[str] | frozenset[str] | None,
    uses_retained_ids: bool,
    expected_topics: Sequence[str] | None,
    protocol_tag: str = "",
) -> str:
    """Compute a deterministic SHA-256 fingerprint binding extraction checkpoints to protocol."""
    payload = {
        "method": method,
        "model_key": model_key,
        "num_layers": int(num_layers),
        "hidden_size": int(hidden_size),
        "min_mass": float(min_mass),
        "uniform_agreement": bool(uniform_agreement),
        "agreement_traits": sorted(agreement_traits) if agreement_traits is not None else None,
        "uses_retained_ids": bool(uses_retained_ids),
        "expected_topics": sorted(expected_topics) if expected_topics is not None else None,
        "protocol_tag": str(protocol_tag),
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _compute_trait_source_fingerprint(
    records: Sequence[dict[str, Any]],
    retained_ids: set[str] | frozenset[str] | dict[str, set[str]] | None,
) -> str:
    """Compute a deterministic SHA-256 fingerprint of one trait's input stories and retention mask."""
    h = hashlib.sha256()
    for rec in records:
        sid = str(rec["id"])
        trait = str(rec["trait"])
        kept = (
            True
            if retained_ids is None
            else _is_story_retained(retained_ids, trait, sid)
        )
        pronouns = rec.get("pronouns")
        pronoun_fields = (
            [
                str(pronouns.get("subject", "")),
                str(pronouns.get("object", "")),
                str(pronouns.get("possessive", "")),
            ]
            if isinstance(pronouns, dict)
            else None
        )
        line = json.dumps(
            [
                sid,
                trait,
                str(rec["topic_id"]),
                int(rec["instruction_idx"]),
                str(rec["peer_name"]),
                pronoun_fields,
                str(rec["story"]),
                rec["evidence_char_spans"],
                bool(kept),
            ],
            separators=(",", ":"),
            ensure_ascii=False,
        )
        h.update(line.encode("utf-8"))
        h.update(b"\n")
    return h.hexdigest()


class StreamingTraitAggregator:
    """Bounded-memory streaming accumulator for Equation (3) topic-balanced aggregation.

    Maintains running float64 sums per ``(trait, topic_id)`` only for active traits. Calling
    ``finalize_trait(trait)`` collapses a completed trait's topic bins into a single ``(L, D)``
    float64 vector, frees all per-topic buffers immediately, and optionally writes a resumable,
    protocol-fingerprinted per-trait ``.npz`` checkpoint.
    """

    def __init__(
        self,
        num_layers: int,
        hidden_size: int,
        *,
        checkpoint_dir: str | Path | None = None,
        method: str = "",
        model_key: str = "",
    ) -> None:
        if num_layers <= 0 or hidden_size <= 0:
            raise ValueError("num_layers and hidden_size must be positive.")
        self.num_layers = int(num_layers)
        self.hidden_size = int(hidden_size)
        self.checkpoint_dir = Path(checkpoint_dir) if checkpoint_dir is not None else None
        self.method = str(method)
        self.model_key = str(model_key)
        self._sums: dict[str, dict[str, np.ndarray]] = defaultdict(dict)
        self._counts: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
        self._finalized_traits: dict[str, np.ndarray] = {}
        self._seen_story_ids: set[str] = set()

    @property
    def finalized_traits(self) -> set[str]:
        return set(self._finalized_traits.keys())

    def _checkpoint_path(self, trait: str) -> Path:
        assert self.checkpoint_dir is not None
        return self.checkpoint_dir / f"{trait}.npz"

    def has_checkpoint(self, trait: str) -> bool:
        return self.checkpoint_dir is not None and self._checkpoint_path(trait).is_file()

    def load_trait_checkpoint(
        self,
        trait: str,
        *,
        expected_topics: Sequence[str] | None = None,
        expected_protocol_fingerprint: str | None = None,
        expected_source_fingerprint: str | None = None,
        expected_n_stories: int | None = None,
        max_n_stories: int | None = None,
    ) -> np.ndarray:
        """Load and strictly validate a previously finalized per-trait checkpoint."""
        if self.checkpoint_dir is None:
            raise ValueError("checkpoint_dir is not configured.")
        path = self._checkpoint_path(trait)
        with np.load(path, allow_pickle=False) as z:
            if "trait" not in z.files or str(z["trait"].item()) != trait:
                raise ValueError(
                    f"Checkpoint {path} has trait={z['trait'].item() if 'trait' in z.files else None!r}, "
                    f"expected {trait!r}."
                )
            if self.method and ("method" not in z.files or str(z["method"].item()) != self.method):
                raise ValueError(
                    f"Checkpoint {path} has method={z['method'].item() if 'method' in z.files else None!r}, "
                    f"expected {self.method!r}."
                )
            if self.model_key and (
                "model_key" not in z.files or str(z["model_key"].item()) != self.model_key
            ):
                raise ValueError(
                    f"Checkpoint {path} has model_key={z['model_key'].item() if 'model_key' in z.files else None!r}, "
                    f"expected {self.model_key!r}."
                )
            if "n_stories" not in z.files or int(z["n_stories"].item()) <= 0:
                raise ValueError(f"Checkpoint {path} has invalid or missing n_stories.")
            n_stories = int(z["n_stories"].item())
            if expected_n_stories is not None and n_stories != int(expected_n_stories):
                raise ValueError(
                    f"Checkpoint {path} was built from {n_stories} stories, "
                    f"but current extraction expects {expected_n_stories}."
                )
            if max_n_stories is not None and n_stories > int(max_n_stories):
                raise ValueError(
                    f"Checkpoint {path} claims {n_stories} retained stories, exceeding "
                    f"input story count {max_n_stories}."
                )
            if "topic_ids" not in z.files or "topic_counts" not in z.files:
                raise ValueError(f"Checkpoint {path} is missing required 'topic_ids' or 'topic_counts'.")
            ckpt_topic_ids = [str(t) for t in z["topic_ids"].tolist()]
            ckpt_topic_counts = z["topic_counts"].astype(np.int64)
            if (
                ckpt_topic_counts.ndim != 1
                or len(ckpt_topic_counts) != len(ckpt_topic_ids)
                or np.any(ckpt_topic_counts <= 0)
                or int(ckpt_topic_counts.sum()) != n_stories
            ):
                raise ValueError(
                    f"Checkpoint {path} has inconsistent topic_counts (sum={int(ckpt_topic_counts.sum())}) "
                    f"vs n_stories={n_stories}."
                )
            if expected_protocol_fingerprint is not None:
                ckpt_pfp = str(z["protocol_fingerprint"].item()) if "protocol_fingerprint" in z.files else ""
                if ckpt_pfp != expected_protocol_fingerprint:
                    raise ValueError(
                        f"Checkpoint {path} protocol fingerprint mismatch (extraction settings such as "
                        "agreement policy, retained IDs, min_mass, model, or precision changed). "
                        "Use a fresh --checkpoint-dir."
                    )
            if expected_source_fingerprint is not None:
                ckpt_sfp = str(z["source_fingerprint"].item()) if "source_fingerprint" in z.files else ""
                if ckpt_sfp != expected_source_fingerprint:
                    raise ValueError(
                        f"Checkpoint {path} source-story/retention fingerprint mismatch (input stories "
                        "or retained-ID selection changed). Use a fresh --checkpoint-dir."
                    )
            mean = z["mean"].astype(np.float64)
            if mean.shape != (self.num_layers, self.hidden_size) or not np.isfinite(mean).all():
                raise ValueError(f"Checkpoint {path} has invalid mean array shape/values: {mean.shape}.")
            if expected_topics is not None:
                ckpt_topics = set(str(t) for t in z["topic_ids"].tolist())
                exp_set = set(expected_topics)
                if ckpt_topics != exp_set:
                    raise ValueError(
                        f"Checkpoint {path} topics ({len(ckpt_topics)}) do not match expected_topics ({len(exp_set)})."
                    )
        self._finalized_traits[trait] = mean
        return mean

    def update(
        self,
        trait: str,
        topic_id: str,
        vector: np.ndarray,
        *,
        story_id: str | None = None,
    ) -> None:
        """Accumulate one retained story's ``(L, D)`` vector into its ``(trait, topic_id)`` bin."""
        if trait in self._finalized_traits:
            raise ValueError(f"Trait {trait!r} has already been finalized and cannot receive updates.")
        if story_id is not None:
            if story_id in self._seen_story_ids:
                raise ValueError(f"Duplicate story_id encountered during aggregation: {story_id!r}.")
            self._seen_story_ids.add(story_id)
        arr = np.asarray(vector, dtype=np.float64)
        if arr.shape != (self.num_layers, self.hidden_size):
            raise ValueError(
                f"Expected vector shape {(self.num_layers, self.hidden_size)}, got {arr.shape}."
            )
        if not np.isfinite(arr).all():
            raise ValueError(f"Non-finite vector encountered for trait={trait!r}, topic={topic_id!r}.")
        if topic_id not in self._sums[trait]:
            self._sums[trait][topic_id] = arr.copy()
        else:
            self._sums[trait][topic_id] += arr
        self._counts[trait][topic_id] += 1

    def finalize_trait(
        self,
        trait: str,
        *,
        expected_topics: Sequence[str] | None = None,
        protocol_fingerprint: str = "",
        source_fingerprint: str = "",
    ) -> np.ndarray:
        """Collapse one trait's topic bins to a single ``(L, D)`` float64 vector and free RAM."""
        if trait in self._finalized_traits:
            return self._finalized_traits[trait]
        topic_sums = self._sums.pop(trait, None)
        topic_counts = self._counts.pop(trait, None)
        if not topic_sums or not topic_counts:
            raise ValueError(f"Trait {trait!r} has zero retained stories.")
        if expected_topics is not None:
            exp_set = set(expected_topics)
            obs_set = set(topic_sums.keys())
            missing = sorted(exp_set - obs_set)
            if missing:
                raise ValueError(
                    f"Trait {trait!r} is missing retained stories for {len(missing)} topics "
                    f"(e.g., {missing[:5]})."
                )
            extra = sorted(obs_set - exp_set)
            if extra:
                raise ValueError(
                    f"Trait {trait!r} contains {len(extra)} unexpected topic IDs (e.g., {extra[:5]})."
                )
        sorted_tids = sorted(topic_sums.keys())
        mean = np.zeros((self.num_layers, self.hidden_size), dtype=np.float64)
        for tid in sorted_tids:
            mean += topic_sums[tid] / float(topic_counts[tid])
        mean /= float(len(sorted_tids))
        self._finalized_traits[trait] = mean

        if self.checkpoint_dir is not None:
            self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
            dest = self._checkpoint_path(trait)
            tmp = dest.with_name(dest.stem + ".tmp.npz")
            np.savez_compressed(
                tmp,
                trait=np.asarray(trait),
                method=np.asarray(self.method),
                model_key=np.asarray(self.model_key),
                protocol_fingerprint=np.asarray(protocol_fingerprint),
                source_fingerprint=np.asarray(source_fingerprint),
                topic_ids=np.asarray(sorted_tids),
                topic_counts=np.asarray([topic_counts[tid] for tid in sorted_tids], dtype=np.int32),
                n_stories=np.asarray(sum(topic_counts.values()), dtype=np.int32),
                mean=mean,
            )
            tmp.replace(dest)
        return mean

    def finalize(
        self,
        *,
        center_across_traits: bool = False,
        expected_traits: Sequence[str] | None = None,
        expected_topics: Sequence[str] | None = None,
        centering_mean: np.ndarray | None = None,
    ) -> tuple[list[str], np.ndarray, np.ndarray]:
        """Compute equally weighted topic means, optional centering, and unit directions.

        Returns ``(traits, unit_directions, pre_norm_magnitudes)`` with shapes
        ``(T,)``, ``(L, T, D)`` float32, and ``(L, T)`` float32.
        """
        for pending_trait in list(self._sums.keys()):
            self.finalize_trait(pending_trait, expected_topics=expected_topics)

        all_observed = set(self._finalized_traits.keys())
        if expected_traits is not None:
            exp_set = set(expected_traits)
            missing_t = sorted(exp_set - all_observed)
            if missing_t:
                raise ValueError(
                    f"Missing {len(missing_t)} expected trait(s) (e.g., {missing_t[:5]})."
                )
            extra_t = sorted(all_observed - exp_set)
            if extra_t:
                raise ValueError(
                    f"Encountered {len(extra_t)} unexpected trait(s) (e.g., {extra_t[:5]})."
                )
            traits = sorted(exp_set)
        else:
            traits = sorted(all_observed)

        if not traits:
            raise ValueError("No traits accumulated.")
        if center_across_traits and centering_mean is None and len(traits) < 2:
            raise ValueError(
                "Cross-trait centering requires at least 2 traits (full trait bank) or an explicit centering_mean."
            )

        # Build (L, T, D) float64 in-place to minimize peak temporary allocation during finalization
        raw_bank = np.empty((self.num_layers, len(traits), self.hidden_size), dtype=np.float64)
        for ti, t in enumerate(traits):
            raw_bank[:, ti, :] = self._finalized_traits[t]
        if center_across_traits:
            if centering_mean is not None:
                cmean = np.asarray(centering_mean, dtype=np.float64)
                if cmean.shape != (self.num_layers, self.hidden_size) or not np.isfinite(cmean).all():
                    raise ValueError(
                        f"centering_mean must be finite with shape {(self.num_layers, self.hidden_size)}, "
                        f"got {cmean.shape}."
                    )
                raw_bank -= cmean[:, None, :]
            else:
                raw_bank -= raw_bank.mean(axis=1, keepdims=True)

        norms = np.linalg.norm(raw_bank, axis=-1)  # (L, T)
        if np.any(norms <= 0) or not np.isfinite(norms).all():
            bad_layers = np.unique(np.where((norms <= 0) | (~np.isfinite(norms)))[0]).tolist()
            raise ValueError(
                f"Zero or non-finite aggregate direction(s) encountered at layer indices {bad_layers}. "
                "Exclude terminal zero-gradient layers before finalization."
            )
        raw_bank /= norms[..., None]
        unit = raw_bank.astype(np.float32)
        return traits, unit, norms.astype(np.float32)


def aggregate_trait_directions(
    trait_topic_vectors: dict[str, dict[str, list[np.ndarray]]],
    *,
    center_across_traits: bool = False,
    expected_traits: Sequence[str] | None = None,
    expected_topics: Sequence[str] | None = None,
    centering_mean: np.ndarray | None = None,
) -> tuple[list[str], np.ndarray]:
    """Perform topic-balanced aggregation and unit normalization (Equation 3)."""
    if not trait_topic_vectors:
        raise ValueError("trait_topic_vectors cannot be empty.")
    sample_vec = next(
        vec
        for topics in trait_topic_vectors.values()
        for vecs in topics.values()
        for vec in vecs
    )
    arr = np.asarray(sample_vec, dtype=np.float64)
    agg = StreamingTraitAggregator(num_layers=arr.shape[0], hidden_size=arr.shape[1])
    for trait, topics in trait_topic_vectors.items():
        for topic_id, vecs in topics.items():
            for vec in vecs:
                agg.update(trait, topic_id, vec)
    traits, unit, _ = agg.finalize(
        center_across_traits=center_across_traits,
        expected_traits=expected_traits,
        expected_topics=expected_topics,
        centering_mean=centering_mean,
    )
    return traits, unit


def extract_trait_bank(
    wrapper: ORepEModel,
    stories: Iterable[dict[str, Any]],
    *,
    method: str = "orepe",
    model_key: str = "",
    min_mass: float = 0.80,
    expected_traits: Sequence[str] | None = None,
    expected_topics: Sequence[str] | None = None,
    agreement_traits: set[str] | frozenset[str] | None = None,
    uniform_agreement: bool = False,
    retained_ids: set[str] | frozenset[str] | dict[str, set[str]] | None = None,
    strict_retained_ids: bool = False,
    centering_mean: np.ndarray | None = None,
    allow_subset_centering: bool = False,
    grouped_by_trait: bool = False,
    checkpoint_dir: str | Path | None = None,
    protocol_tag: str = "",
) -> TraitDirectionBank:
    """Streaming end-to-end extraction of social-trait directions across layers ``0 .. L-2``.

    Each record in ``stories`` must contain:
      - ``"id"``, ``"trait"``, ``"topic_id"``, ``"peer_name"``, ``"pronouns"``
      - ``"story"``: full story string
      - ``"evidence_char_spans"``: list of ``[start, end]`` character offsets
      - ``"instruction_idx"``: explicit reflection instruction index in ``0..4``

    Safeguards:
      - When ``checkpoint_dir`` is set, every per-trait checkpoint binds both a
        protocol fingerprint (method, model key, dimensions, min_mass, agreement policy,
        retention mode, topics, ``protocol_tag``) and a per-trait source-story/retention
        fingerprint; resuming under changed settings fails loudly instead of reusing stale vectors.
      - When ``strict_retained_ids=True``, verifies that every ID in ``retained_ids`` was
        actually present and consumed in the input story stream.
      - For activation baselines on canonical paper models, enforces the complete 170-trait
        centering population (or explicit ``centering_mean``) unless ``allow_subset_centering=True``.
    """
    if method not in ("orepe", "evidence_activation", "motor_activation"):
        raise ValueError(f"Unknown method: {method!r}")
    if not (0.0 < min_mass <= 1.0):
        raise ValueError(f"min_mass must lie in (0, 1], got {min_mass}.")
    if agreement_traits is not None and uniform_agreement:
        raise ValueError("Cannot pass both agreement_traits and uniform_agreement=True.")
    if retained_ids is not None and not isinstance(retained_ids, (set, frozenset, dict)):
        raise TypeError(
            f"retained_ids must be a set[str], frozenset[str], or dict[str, set[str]], "
            f"got {type(retained_ids).__name__}."
        )
    if checkpoint_dir is not None and not grouped_by_trait:
        grouped_by_trait = True

    need_grad = method == "orepe"
    need_act = method == "evidence_activation"
    prepend_bos = model_key in MOTOR_BOS_MODELS

    # Use the canonical non-terminal residual layers 0 .. L-2 across all three methods
    # (post-final-block gradients on evidence tokens are identically zero).
    n_valid_layers = wrapper.num_layers - 1
    if n_valid_layers <= 0:
        raise ValueError(f"Model must have at least 2 layers, got {wrapper.num_layers}.")

    # API-level guard: enforce complete 170-trait centering population for canonical paper models
    canonical_models = load_models()
    canonical_traits = load_trait_names()
    if (
        method in ("evidence_activation", "motor_activation")
        and centering_mean is None
        and model_key in canonical_models
        and not allow_subset_centering
        and expected_traits is not None
        and set(expected_traits) != set(canonical_traits)
    ):
        raise ValueError(
            f"Method {method!r} for paper model {model_key!r} requires all 170 canonical traits "
            f"for cross-trait centering (got {len(expected_traits)} expected traits). "
            "Supply all 170 traits, pass centering_mean, or pass allow_subset_centering=True."
        )

    protocol_fp = _compute_protocol_fingerprint(
        method=method,
        model_key=model_key,
        num_layers=n_valid_layers,
        hidden_size=wrapper.hidden_size,
        min_mass=min_mass,
        uniform_agreement=uniform_agreement,
        agreement_traits=agreement_traits,
        uses_retained_ids=retained_ids is not None,
        expected_topics=expected_topics,
        protocol_tag=protocol_tag,
    )

    agg = StreamingTraitAggregator(
        num_layers=n_valid_layers,
        hidden_size=wrapper.hidden_size,
        checkpoint_dir=checkpoint_dir,
        method=method,
        model_key=model_key,
    )

    seen_input_ids: set[str] = set()
    consumed_retained_ids: set[str] = set()

    def _process_record(record: dict[str, Any]) -> None:
        story_id = str(record["id"])
        trait = str(record["trait"])
        topic_id = str(record["topic_id"])
        peer_name = record["peer_name"]
        story = record["story"]
        spans = [tuple(s) for s in record["evidence_char_spans"]]
        inst_idx = int(record["instruction_idx"])

        if retained_ids is not None:
            if not _is_story_retained(retained_ids, trait, story_id):
                return
            consumed_retained_ids.add(story_id)
            if method == "motor_activation":
                vec = compute_motor_activation(
                    wrapper,
                    story=story,
                    peer_name=peer_name,
                    subject_pronoun=record["pronouns"]["subject"],
                    prepend_bos=prepend_bos,
                )[:n_valid_layers]
                agg.update(trait, topic_id, vec, story_id=story_id)
                return

        out0 = compute_judgment_gradients(
            wrapper,
            story=story,
            peer_name=peer_name,
            trait=trait,
            evidence_char_spans=spans,
            instruction_idx=inst_idx,
            answer_order=0,
            compute_gradients=need_grad,
            capture_activations=need_act,
        )
        out1 = compute_judgment_gradients(
            wrapper,
            story=story,
            peer_name=peer_name,
            trait=trait,
            evidence_char_spans=spans,
            instruction_idx=inst_idx,
            answer_order=1,
            compute_gradients=need_grad,
            capture_activations=need_act,
        )
        if retained_ids is None:
            if agreement_traits is not None:
                req_agree = trait in agreement_traits
            elif not uniform_agreement and model_key in PAPER_AGREEMENT_TRAITS:
                req_agree = trait in PAPER_AGREEMENT_TRAITS[model_key]
            else:
                req_agree = True
            if not passes_consistency_filter(
                out0.score,
                out0.candidate_mass,
                out1.score,
                out1.candidate_mass,
                min_mass=min_mass,
                require_sign_agreement=req_agree,
            ):
                return

        if method == "orepe":
            assert out0.evidence_gradients is not None and out1.evidence_gradients is not None
            vec = 0.5 * (out0.evidence_gradients[:n_valid_layers] + out1.evidence_gradients[:n_valid_layers])
        elif method == "evidence_activation":
            assert out0.evidence_activations is not None and out1.evidence_activations is not None
            vec = 0.5 * (out0.evidence_activations[:n_valid_layers] + out1.evidence_activations[:n_valid_layers])
        else:
            vec = compute_motor_activation(
                wrapper,
                story=story,
                peer_name=peer_name,
                subject_pronoun=record["pronouns"]["subject"],
                prepend_bos=prepend_bos,
            )[:n_valid_layers]
        agg.update(trait, topic_id, vec, story_id=story_id)

    def _flush_trait_group(trait: str, group_records: list[dict[str, Any]]) -> None:
        source_fp = _compute_trait_source_fingerprint(group_records, retained_ids)
        expected_n: int | None = None
        if retained_ids is not None:
            matched_ids = [
                str(r["id"])
                for r in group_records
                if _is_story_retained(retained_ids, trait, str(r["id"]))
            ]
            expected_n = len(matched_ids)
        if agg.has_checkpoint(trait):
            agg.load_trait_checkpoint(
                trait,
                expected_topics=expected_topics,
                expected_protocol_fingerprint=protocol_fp,
                expected_source_fingerprint=source_fp,
                expected_n_stories=expected_n,
                max_n_stories=len(group_records),
            )
            if retained_ids is not None:
                consumed_retained_ids.update(matched_ids)
            return
        for rec in group_records:
            _process_record(rec)
        agg.finalize_trait(
            trait,
            expected_topics=expected_topics,
            protocol_fingerprint=protocol_fp,
            source_fingerprint=source_fp,
        )

    active_trait: str | None = None
    seen_traits: set[str] = set()
    trait_buffer: list[dict[str, Any]] = []

    for record in stories:
        if "instruction_idx" not in record:
            raise KeyError(
                f"Story record {record.get('id')!r} is missing required 'instruction_idx' (0..4)."
            )
        story_id = str(record["id"])
        trait = str(record["trait"])
        if story_id in seen_input_ids:
            raise ValueError(f"Duplicate story_id encountered in story stream: {story_id!r}.")
        seen_input_ids.add(story_id)

        if grouped_by_trait:
            if trait != active_trait:
                if active_trait is not None:
                    _flush_trait_group(active_trait, trait_buffer)
                    trait_buffer.clear()
                if trait in seen_traits:
                    raise ValueError(
                        f"grouped_by_trait=True requires contiguous trait records, but trait {trait!r} reappeared."
                    )
                seen_traits.add(trait)
                active_trait = trait
            trait_buffer.append(record)
        else:
            _process_record(record)

    if grouped_by_trait and active_trait is not None and trait_buffer:
        _flush_trait_group(active_trait, trait_buffer)
        trait_buffer.clear()

    if strict_retained_ids and retained_ids is not None:
        if isinstance(retained_ids, dict):
            all_expected_ids = {sid for sids in retained_ids.values() for sid in sids}
        else:
            all_expected_ids = set(retained_ids)
        unconsumed = sorted(all_expected_ids - consumed_retained_ids)
        if unconsumed:
            raise ValueError(
                f"Retained-IDs manifest contains {len(unconsumed)} story ID(s) not present in the "
                f"input story stream (e.g., {unconsumed[:5]})."
            )

    center = method in ("evidence_activation", "motor_activation")
    if (
        center
        and centering_mean is None
        and model_key in canonical_models
        and not allow_subset_centering
    ):
        observed_traits = set(agg._finalized_traits.keys()) | set(agg._sums.keys())
        if observed_traits != set(canonical_traits):
            raise ValueError(
                f"Method {method!r} for paper model {model_key!r} requires all 170 canonical traits "
                f"for cross-trait centering (accumulated {len(observed_traits)} traits). "
                "Supply all 170 traits, pass centering_mean, or pass allow_subset_centering=True."
            )

    traits, unit, norms = agg.finalize(
        center_across_traits=center,
        expected_traits=expected_traits,
        expected_topics=expected_topics,
        centering_mean=centering_mean,
    )
    return TraitDirectionBank(
        traits=traits,
        layers=list(range(n_valid_layers)),
        directions=unit,
        method=method,
        model_key=model_key,
        centered=center,
        norms=norms,
    )
