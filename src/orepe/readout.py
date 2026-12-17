"""Reading entity-bound social representations (Section 2.4, Equation 4)."""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np

from .bank import TraitDirectionBank
from .model import ORepEModel


def trait_projection_score(activations: np.ndarray, direction: np.ndarray) -> np.ndarray:
    """Compute scalar trait projection score ``z_c(h_t) = u_c^T h_t`` (Equation 4)."""
    h = np.asarray(activations, dtype=np.float64)
    u = np.asarray(direction, dtype=np.float64)
    if u.ndim == 1:
        return h @ u
    return np.einsum("...d,td->...t", h, u)


def read_entity_scores(
    wrapper: ORepEModel,
    text: str,
    token_positions: Sequence[int],
    bank: TraitDirectionBank,
    *,
    layers: Sequence[int] | None = None,
    traits: Sequence[str] | None = None,
) -> dict[int, np.ndarray]:
    """Read trait projection scores ``z_c(h_t)`` for an entity across layers."""
    import torch

    bank.validate_compatibility(
        hidden_size=wrapper.hidden_size,
        num_layers=wrapper.num_layers,
        required_traits=traits,
    )
    target_layers = [int(l) for l in (layers if layers is not None else bank.layers)]
    target_traits = list(traits) if traits is not None else list(bank.traits)
    if any(l < 0 or l >= wrapper.num_layers for l in target_layers):
        raise IndexError(f"Layer index out of range [0, {wrapper.num_layers - 1}]: {target_layers}")

    input_ids, _ = wrapper.encode_with_offsets(text)
    pos_list = [int(p) for p in token_positions]
    if not pos_list:
        raise ValueError("token_positions must be non-empty.")
    if min(pos_list) < 0 or max(pos_list) >= len(input_ids):
        raise IndexError(
            f"token_positions {pos_list} out of bounds for sequence length {len(input_ids)}."
        )

    ids_tensor = torch.tensor([input_ids], dtype=torch.long, device=wrapper.input_device)
    attn_mask = torch.ones_like(ids_tensor)
    pos_idx = torch.tensor(pos_list, dtype=torch.long)

    captured: dict[int, np.ndarray] = {}
    handles = []

    def make_hook(layer_idx: int):
        def hook(_module: Any, _args: Any, output: Any) -> None:
            h = output[0] if isinstance(output, tuple) else output
            sel = h[0, pos_idx.to(h.device)].detach().double().mean(dim=0).cpu().numpy()
            captured[layer_idx] = sel

        return hook

    try:
        for layer_idx in sorted(set(target_layers)):
            handles.append(wrapper.blocks[layer_idx].register_forward_hook(make_hook(layer_idx)))
        with torch.inference_mode():
            wrapper.backbone(
                input_ids=ids_tensor,
                attention_mask=attn_mask,
                use_cache=False,
                return_dict=True,
            )
    finally:
        for h in handles:
            h.remove()

    scores: dict[int, np.ndarray] = {}
    for layer_idx in target_layers:
        mat = bank.layer_matrix(layer_idx, traits=target_traits)
        scores[layer_idx] = trait_projection_score(captured[layer_idx], mat)
    return scores
