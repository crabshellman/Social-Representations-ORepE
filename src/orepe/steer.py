"""Entity-bound prefill steering (Section 2.4, Eq. 5) and subject-side decode steering (Appendix H)."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Sequence

import numpy as np

from .model import ORepEModel


def clamp_along_direction(
    hidden: np.ndarray,
    direction: np.ndarray,
    tau: float,
) -> np.ndarray:
    """Clamp activations along a single unit direction ``u`` to target score ``tau`` (Eq. 5).

    Computes ``h' = h + (tau - u^T h) * u``, leaving every component orthogonal to ``u``
    strictly unchanged.
    """
    h = np.asarray(hidden, dtype=np.float64)
    u = np.asarray(direction, dtype=np.float64)
    tau_f = float(tau)
    if not math.isfinite(tau_f):
        raise ValueError(f"tau must be finite, got {tau!r}.")
    if u.ndim != 1 or u.shape[0] == 0 or not np.isfinite(u).all():
        raise ValueError("direction must be a finite non-empty 1D vector.")
    if h.ndim < 1 or h.shape[-1] != u.shape[0]:
        raise ValueError(f"Hidden last dimension {h.shape[-1:]} does not match direction shape {u.shape}.")
    if not np.isfinite(h).all():
        raise ValueError("hidden contains non-finite values.")
    norm = float(np.linalg.norm(u))
    if norm <= 0.0:
        raise ValueError("direction must have strictly positive L2 norm.")
    u = u / norm
    proj = h @ u
    return h + (tau_f - proj)[..., None] * u


def clamp_along_subspace(
    hidden: np.ndarray,
    directions: np.ndarray,
    taus: Sequence[float],
    *,
    max_cond: float = 1e6,
) -> np.ndarray:
    """Simultaneously clamp activations along ``K`` unit directions ``U`` (shape ``(K, D)``).

    Supports arbitrary leading batch/sequence dimensions ``(..., D)``.
    """
    h = np.asarray(hidden, dtype=np.float64)
    U = np.asarray(directions, dtype=np.float64)
    if U.ndim != 2 or U.shape[0] == 0:
        raise ValueError(f"Expected directions of shape (K, D) with K >= 1, got {U.shape}.")
    if not np.isfinite(U).all():
        raise ValueError("directions must contain finite values.")
    tau_vec = np.asarray(taus, dtype=np.float64)
    if tau_vec.shape != (U.shape[0],) or not np.isfinite(tau_vec).all():
        raise ValueError(f"Expected finite taus of shape ({U.shape[0]},), got {tau_vec.shape}.")

    norms = np.linalg.norm(U, axis=-1, keepdims=True)
    if np.any(norms <= 0.0):
        raise ValueError("Every direction must have strictly positive L2 norm.")
    U = U / norms
    gram = U @ U.T
    cond = float(np.linalg.cond(gram))
    if not np.isfinite(cond) or cond > max_cond:
        raise ValueError(f"Directions are nearly collinear (Gram condition number {cond:.2e}).")

    delta = tau_vec - (h @ U.T)  # (..., K)
    flat = delta.reshape(-1, U.shape[0])
    coeffs = np.linalg.solve(gram, flat.T).T.reshape(delta.shape)
    return h + coeffs @ U


@dataclass(frozen=True)
class EntityClampSpec:
    """Specification for clamping a set of token positions along one unit direction."""

    positions: tuple[int, ...]
    direction: np.ndarray
    tau: float
    label: str = ""

    def __post_init__(self) -> None:
        if not math.isfinite(float(self.tau)):
            raise ValueError(f"EntityClampSpec {self.label!r} requires finite tau, got {self.tau!r}.")
        arr = np.asarray(self.direction, dtype=np.float64)
        if arr.ndim != 1 or arr.shape[0] == 0:
            raise ValueError(
                f"EntityClampSpec {self.label!r} requires a non-empty 1D direction, got shape {arr.shape}."
            )
        if not np.isfinite(arr).all() or float(np.linalg.norm(arr)) <= 0.0:
            raise ValueError(f"EntityClampSpec {self.label!r} has zero or non-finite direction.")


class EntitySteeringHook:
    """PyTorch forward-hook context manager for ORepE prefill or subject-side decode steering.

    Modes
    -----
    - ``mode="prefill"`` (ORepE, Section 2.4): intervenes ONLY during the initial prefill pass
      at each entity's specified token positions (disjoint and non-empty across specs), leaving
      co-present entities and generated tokens unmodified.
    - ``mode="decode"`` (Subject-side RepE baseline, Table 1 & Appendix H): clamps the final
      sequence position at every next-token prediction step. By default (``skip_prefill=False``),
      this includes the first next-token prediction made from the last token of the prompt,
      matching the paper's archived two-peer decode experiments; pass ``skip_prefill=True`` to
      restrict clamping strictly to post-prefill cached decode steps.
    """

    def __init__(
        self,
        wrapper: ORepEModel,
        layer: int,
        specs: Sequence[EntityClampSpec],
        *,
        mode: str = "prefill",
        prefill_length: int | None = None,
        skip_prefill: bool = False,
        verify_applied: bool = True,
        max_cond: float = 1e6,
    ) -> None:
        if mode not in ("prefill", "decode"):
            raise ValueError(f"mode must be 'prefill' or 'decode', got {mode!r}")
        if not math.isfinite(max_cond) or max_cond <= 0.0:
            raise ValueError(f"max_cond must be finite and positive, got {max_cond!r}.")
        layer_idx = int(layer)
        if layer_idx < 0 or layer_idx >= len(wrapper.blocks):
            raise IndexError(f"Layer index {layer_idx} out of range [0, {len(wrapper.blocks) - 1}].")

        expected_dim = int(wrapper.hidden_size)
        for spec in specs:
            arr = np.asarray(spec.direction, dtype=np.float64)
            if arr.shape != (expected_dim,):
                raise ValueError(
                    f"Spec {spec.label!r} direction shape {arr.shape} does not match "
                    f"model hidden_size={expected_dim}."
                )

        if mode == "prefill":
            seen_pos: set[int] = set()
            for spec in specs:
                if not spec.positions:
                    raise ValueError(
                        f"Prefill EntityClampSpec {spec.label!r} has empty token positions."
                    )
                for p in spec.positions:
                    if p < 0 or (prefill_length is not None and p >= prefill_length):
                        raise IndexError(
                            f"Invalid prefill token position {p} for length {prefill_length}."
                        )
                    if p in seen_pos:
                        raise ValueError(f"Overlapping prefill clamp position {p} across specs.")
                    seen_pos.add(p)
        elif len(specs) > 1:
            u_mat = np.stack([np.asarray(s.direction, dtype=np.float64) for s in specs], axis=0)
            u_mat = u_mat / np.linalg.norm(u_mat, axis=-1, keepdims=True)
            cond = float(np.linalg.cond(u_mat @ u_mat.T))
            if not math.isfinite(cond) or cond > max_cond:
                raise ValueError(
                    f"Decode steering directions are nearly collinear (Gram condition number {cond:.2e})."
                )

        self.wrapper = wrapper
        self.layer = layer_idx
        self.specs = list(specs)
        self.mode = mode
        self.prefill_length = prefill_length
        self.skip_prefill = bool(skip_prefill)
        self.verify_applied = bool(verify_applied)
        self.max_cond = float(max_cond)
        self._handle: Any = None
        self._step: int = 0
        self._prefill_applied: bool = False
        self._decode_steps_applied: int = 0
        self.diagnostics: list[dict[str, Any]] = []

    def __enter__(self) -> EntitySteeringHook:
        import torch

        block = self.wrapper.blocks[self.layer]
        # Keep normalized float32 directions on CPU and move lazily to hidden.device so
        # multi-GPU and offloaded device_maps never fail with device-mismatch errors.
        prepared: list[tuple[list[int], torch.Tensor, float, str]] = []
        for spec in self.specs:
            u = torch.as_tensor(spec.direction, dtype=torch.float32)
            u = torch.nn.functional.normalize(u, dim=0)
            prepared.append((list(spec.positions), u, float(spec.tau), spec.label))

        def hook(_module: Any, _args: Any, output: Any) -> Any:
            is_tuple = isinstance(output, tuple)
            hidden = output[0] if is_tuple else output
            if hidden.shape[-1] != self.wrapper.hidden_size:
                raise ValueError(
                    f"Hook hidden dim {hidden.shape[-1]} != wrapper.hidden_size {self.wrapper.hidden_size}."
                )
            seq_len = hidden.shape[1]
            step_idx = self._step
            self._step += 1

            if self.mode == "prefill":
                if self._prefill_applied:
                    return output
                if self.prefill_length is not None and seq_len != self.prefill_length:
                    return output
                if self.prefill_length is None and seq_len == 1 and step_idx > 0:
                    return output

                self._prefill_applied = True
                modified = hidden.clone()
                dev = hidden.device
                for positions, axis_cpu, tau, label in prepared:
                    axis = axis_cpu.to(dev)
                    orig = modified[:, positions].float()
                    proj = orig @ axis
                    updated = (orig + (tau - proj).unsqueeze(-1) * axis).to(hidden.dtype)
                    modified[:, positions] = updated
                    err = float((updated.float() @ axis - tau).abs().max().item())
                    self.diagnostics.append(
                        {
                            "label": label,
                            "natural_score_mean": float(proj.mean().item()),
                            "target_tau": tau,
                            "max_clamp_error": err,
                            "num_positions": len(positions),
                        }
                    )
                return (modified, *output[1:]) if is_tuple else modified

            # mode == "decode"
            if not prepared:
                return output
            if self.skip_prefill and step_idx == 0:
                return output

            modified = hidden.clone()
            dev = hidden.device
            orig = modified[:, -1:, :].float()
            if len(prepared) == 1:
                _, axis_cpu, tau, _ = prepared[0]
                axis = axis_cpu.to(dev)
                proj = orig @ axis
                updated = (orig + (tau - proj).unsqueeze(-1) * axis).to(hidden.dtype)
            else:
                U = torch.stack([p[1].to(dev) for p in prepared], dim=0)  # (K, D)
                taus = torch.tensor([p[2] for p in prepared], dtype=torch.float32, device=dev)
                gram = U @ U.T
                cond = float(torch.linalg.cond(gram).item())
                if not math.isfinite(cond) or cond > self.max_cond:
                    raise ValueError(
                        f"Multi-direction decode Gram matrix is ill-conditioned (cond={cond:.2e})."
                    )
                delta = taus - (orig @ U.T)  # (B, 1, K)
                coeffs = torch.linalg.solve(gram, delta.transpose(-1, -2)).transpose(-1, -2)
                updated = (orig + coeffs @ U).to(hidden.dtype)
            modified[:, -1:, :] = updated
            self._decode_steps_applied += 1
            return (modified, *output[1:]) if is_tuple else modified

        self._handle = block.register_forward_hook(hook)
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        if self._handle is not None:
            self._handle.remove()
            self._handle = None
        if exc_type is None and self.verify_applied and self.specs:
            if self.mode == "prefill":
                if not self._prefill_applied or len(self.diagnostics) != len(self.specs):
                    raise RuntimeError(
                        "EntitySteeringHook(mode='prefill') exited without applying all specs "
                        f"(applied={len(self.diagnostics)}/{len(self.specs)}, "
                        f"expected prefill_length={self.prefill_length})."
                    )
            elif self._decode_steps_applied == 0:
                raise RuntimeError(
                    "EntitySteeringHook(mode='decode') exited without applying to any decode step."
                )


def generate_with_entity_steering(
    wrapper: ORepEModel,
    messages: list[dict[str, str]],
    *,
    layer: int,
    entity_directions: dict[str, tuple[np.ndarray, float]],
    mode: str = "prefill",
    skip_prefill_in_decode: bool = False,
    assistant_prefix: str = "",
    max_new_tokens: int = 256,
    do_sample: bool = False,
    temperature: float = 0.7,
    top_p: float | None = 0.9,
    top_k: int | None = None,
    seed: int = 42,
) -> tuple[str, list[dict[str, Any]]]:
    """Generate a response while clamping one or more named entities."""
    import torch

    rendered = wrapper.render_chat(
        messages,
        add_generation_prompt=True,
        enable_thinking=False,
    ) + assistant_prefix
    input_ids, _ = wrapper.encode_with_offsets(rendered)

    specs: list[EntityClampSpec] = []
    if mode == "prefill":
        for entity_name, (direction, tau) in entity_directions.items():
            _, positions = wrapper.find_entity_positions_in_messages(
                rendered, messages, entity_name, roles=("system", "user")
            )
            if not positions:
                raise ValueError(f"Entity {entity_name!r} not found in system/user messages.")
            specs.append(
                EntityClampSpec(
                    positions=tuple(positions),
                    direction=direction,
                    tau=tau,
                    label=entity_name,
                )
            )
    else:
        for label, (direction, tau) in entity_directions.items():
            specs.append(EntityClampSpec(positions=(), direction=direction, tau=tau, label=label))

    ids_tensor = torch.tensor([input_ids], dtype=torch.long, device=wrapper.input_device)
    attn_mask = torch.ones_like(ids_tensor)

    pad_id = wrapper.tokenizer.pad_token_id
    if pad_id is None:
        pad_id = wrapper.tokenizer.eos_token_id
    gen_kwargs: dict[str, Any] = {
        "max_new_tokens": max_new_tokens,
        "do_sample": do_sample,
        "use_cache": True,
        "pad_token_id": pad_id,
    }
    if do_sample:
        gen_kwargs["temperature"] = temperature
        if top_p is not None:
            gen_kwargs["top_p"] = top_p
        if top_k is not None:
            gen_kwargs["top_k"] = top_k

    diagnostics: list[dict[str, Any]] = []
    with torch.inference_mode():
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        if specs:
            with EntitySteeringHook(
                wrapper,
                layer=layer,
                specs=specs,
                mode=mode,
                prefill_length=len(input_ids),
                skip_prefill=skip_prefill_in_decode,
            ) as hook:
                out = wrapper.model.generate(
                    input_ids=ids_tensor,
                    attention_mask=attn_mask,
                    **gen_kwargs,
                )
                diagnostics = hook.diagnostics
        else:
            out = wrapper.model.generate(
                input_ids=ids_tensor,
                attention_mask=attn_mask,
                **gen_kwargs,
            )

    generated_ids = out[0, len(input_ids) :].tolist()
    text = wrapper.tokenizer.decode(generated_ids, skip_special_tokens=True)
    return text, diagnostics


def next_token_logits_with_steering(
    wrapper: ORepEModel,
    rendered_prompt: str,
    *,
    layer: int,
    specs: Sequence[EntityClampSpec],
) -> np.ndarray:
    """Run a single prefill forward pass with optional clamping and return final-token logits."""
    import torch

    input_ids, _ = wrapper.encode_with_offsets(rendered_prompt)
    ids_tensor = torch.tensor([input_ids], dtype=torch.long, device=wrapper.input_device)

    with torch.inference_mode():
        if specs:
            with EntitySteeringHook(
                wrapper,
                layer=layer,
                specs=specs,
                mode="prefill",
                prefill_length=len(input_ids),
            ):
                logits = wrapper.final_position_logits(ids_tensor)
        else:
            logits = wrapper.final_position_logits(ids_tensor)
    return logits.float().cpu().numpy()
