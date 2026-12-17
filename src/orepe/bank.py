"""Storage, validation, and retrieval of extracted social-trait direction banks."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from .config import RELEASE_ASSETS_DIR, load_models, load_trait_names

VALID_METHODS = ("orepe", "evidence_activation", "motor_activation")
PAPER_RANDOM_SEEDS: tuple[int, int, int] = (101, 202, 303)


@dataclass
class TraitDirectionBank:
    """Container for unit-normalized trait directions across layers.

    Attributes
    ----------
    traits:
        Ordered list of unique trait names (length ``T``).
    layers:
        Ordered list of unique non-negative zero-indexed transformer layers (length ``L``).
    directions:
        Float32 array of shape ``(L, T, D)`` where every vector has unit L2 norm.
    method:
        Extraction method (``"orepe"``, ``"evidence_activation"``, or ``"motor_activation"``).
    model_key:
        Canonical model identifier (e.g., ``"qwen3.5-27b"``).
    centered:
        Whether the cross-trait mean was subtracted before unit normalization
        (``False`` for ORepE; ``True`` for activation baselines).
    norms:
        Optional float32 array of shape ``(L, T)`` storing pre-normalization aggregate vector
        magnitudes ``||g_bar_c||_2`` so unnormalized vectors can be reconstructed to float32
        precision (~1e-7 relative error) via ``directions * norms[..., None]``.
    """

    traits: list[str]
    layers: list[int]
    directions: np.ndarray
    method: str = "orepe"
    model_key: str = ""
    centered: bool = False
    norms: np.ndarray | None = None

    def __post_init__(self) -> None:
        if self.method not in VALID_METHODS:
            raise ValueError(f"Unknown method {self.method!r}; expected one of {VALID_METHODS}.")
        expected_centered = self.method != "orepe"
        if bool(self.centered) != expected_centered:
            raise ValueError(
                f"Inconsistent metadata: method={self.method!r} requires centered={expected_centered}, "
                f"got centered={self.centered}."
            )
        if not self.traits or not self.layers:
            raise ValueError("Direction bank must contain at least one trait and one layer.")
        if len(set(self.traits)) != len(self.traits):
            raise ValueError("Duplicate trait names found in direction bank.")
        self.layers = [int(l) for l in self.layers]
        if any(l < 0 for l in self.layers) or len(set(self.layers)) != len(self.layers):
            raise ValueError("Layer indices must be unique and non-negative.")

        self.directions = np.asarray(self.directions, dtype=np.float32)
        if self.directions.ndim != 3:
            raise ValueError(
                f"Expected directions with shape (L, T, D), got {self.directions.shape}"
            )
        if self.directions.shape[0] != len(self.layers):
            raise ValueError(
                f"Layer count mismatch: {self.directions.shape[0]} vs {len(self.layers)}"
            )
        if self.directions.shape[1] != len(self.traits):
            raise ValueError(
                f"Trait count mismatch: {self.directions.shape[1]} vs {len(self.traits)}"
            )
        if self.directions.shape[2] == 0:
            raise ValueError("Hidden dimension D must be positive.")
        if not np.isfinite(self.directions).all():
            raise ValueError("Direction bank contains non-finite values.")
        vec_norms = np.linalg.norm(self.directions, axis=-1)
        if not np.allclose(vec_norms, 1.0, atol=1e-3):
            raise ValueError(
                f"All trait directions must be unit-normalized; got norm range "
                f"[{vec_norms.min():.6f}, {vec_norms.max():.6f}]."
            )

        if self.norms is not None:
            self.norms = np.asarray(self.norms, dtype=np.float32)
            expected_shape = (len(self.layers), len(self.traits))
            if self.norms.shape != expected_shape:
                raise ValueError(
                    f"Expected norms of shape {expected_shape}, got {self.norms.shape}."
                )
            if not np.isfinite(self.norms).all() or np.any(self.norms <= 0):
                raise ValueError("Pre-normalization norms must be strictly positive and finite.")

        self._trait_to_idx = {t: i for i, t in enumerate(self.traits)}
        self._layer_to_idx = {int(l): i for i, l in enumerate(self.layers)}

    @property
    def hidden_size(self) -> int:
        return int(self.directions.shape[2])

    def validate_compatibility(
        self,
        wrapper: Any | None = None,
        *,
        hidden_size: int | None = None,
        num_layers: int | None = None,
        expected_method: str | None = None,
        expected_model_key: str | None = None,
        required_traits: Sequence[str] | None = None,
        require_complete_layers: bool = False,
        require_norms: bool = False,
    ) -> None:
        """Fail loudly if this bank does not match a target model or experiment protocol.

        Accepts either an ``ORepEModel`` wrapper as the optional first positional argument
        or explicit ``hidden_size`` / ``num_layers`` keyword arguments.
        """
        if wrapper is not None:
            w_hidden = int(wrapper.hidden_size)
            w_layers = int(wrapper.num_layers)
            if hidden_size is not None and hidden_size != w_hidden:
                raise ValueError(
                    f"Conflicting hidden_size={hidden_size} vs wrapper.hidden_size={w_hidden}."
                )
            if num_layers is not None and num_layers != w_layers:
                raise ValueError(
                    f"Conflicting num_layers={num_layers} vs wrapper.num_layers={w_layers}."
                )
            hidden_size = w_hidden
            num_layers = w_layers

        if hidden_size is not None and self.hidden_size != hidden_size:
            raise ValueError(
                f"Hidden size mismatch: bank has D={self.hidden_size}, model has D={hidden_size}."
            )
        if num_layers is not None and max(self.layers) >= num_layers:
            raise ValueError(
                f"Bank contains layer {max(self.layers)}, but model has only {num_layers} layers."
            )
        if expected_method is not None and self.method != expected_method:
            raise ValueError(
                f"Method mismatch: expected {expected_method!r}, got bank with method={self.method!r}."
            )
        if expected_model_key is not None:
            if not self.model_key:
                raise ValueError(
                    f"Bank is missing model_key metadata; expected {expected_model_key!r}."
                )
            if self.model_key != expected_model_key:
                raise ValueError(
                    f"Model identity mismatch: expected {expected_model_key!r}, "
                    f"got bank for {self.model_key!r}."
                )
            models = load_models()
            if expected_model_key in models:
                spec = models[expected_model_key]
                if self.hidden_size != spec.hidden_size:
                    raise ValueError(
                        f"Bank hidden_size={self.hidden_size} disagrees with {expected_model_key!r} "
                        f"spec hidden_size={spec.hidden_size}."
                    )
                if max(self.layers) >= spec.num_layers:
                    raise ValueError(
                        f"Bank layer {max(self.layers)} exceeds {expected_model_key!r} "
                        f"spec num_layers={spec.num_layers}."
                    )
                if hidden_size is not None and hidden_size != spec.hidden_size:
                    raise ValueError(
                        f"Loaded model hidden_size={hidden_size} disagrees with "
                        f"{expected_model_key!r} spec hidden_size={spec.hidden_size}."
                    )
                if num_layers is not None and num_layers != spec.num_layers:
                    raise ValueError(
                        f"Loaded model num_layers={num_layers} disagrees with "
                        f"{expected_model_key!r} spec num_layers={spec.num_layers}."
                    )
                if require_complete_layers:
                    expected_layers = list(range(spec.num_layers - 1))
                    if self.layers != expected_layers:
                        raise ValueError(
                            f"Bank layers {self.layers[:5]}..{self.layers[-1]} do not match "
                            f"complete nonterminal grid 0..{spec.num_layers - 2} for {expected_model_key!r}."
                        )
        if require_complete_layers and num_layers is not None:
            expected_layers = list(range(num_layers - 1))
            if self.layers != expected_layers:
                raise ValueError(
                    f"Bank layers do not match complete nonterminal grid 0..{num_layers - 2}."
                )
        if required_traits is not None:
            missing = [t for t in required_traits if t not in self._trait_to_idx]
            if missing:
                raise KeyError(f"Direction bank is missing required traits: {missing[:10]}")
        if require_norms and self.norms is None:
            raise ValueError("Direction bank is missing required pre-normalization 'norms' array.")

    def get(self, trait: str, layer: int) -> np.ndarray:
        """Return the unit direction ``u_c`` (shape ``(D,)``) for a trait and layer."""
        if trait not in self._trait_to_idx:
            raise KeyError(f"Trait {trait!r} not in bank.")
        if int(layer) not in self._layer_to_idx:
            raise KeyError(
                f"Layer {layer} not in bank (available: {self.layers[0]}..{self.layers[-1]})."
            )
        return self.directions[self._layer_to_idx[int(layer)], self._trait_to_idx[trait]]

    def layer_matrix(
        self,
        layer: int,
        traits: Sequence[str] | None = None,
        *,
        unnormalized: bool = False,
    ) -> np.ndarray:
        """Return trait directions of shape ``(len(traits), D)`` at ``layer``.

        When ``unnormalized=True``, rescales unit directions by ``self.norms`` to recover
        the pre-normalization aggregate vectors (required for exact PCA reproduction).
        """
        if int(layer) not in self._layer_to_idx:
            raise KeyError(f"Layer {layer} not in bank.")
        li = self._layer_to_idx[int(layer)]
        if traits is None:
            vecs = self.directions[li]
            scales = self.norms[li] if self.norms is not None else None
        else:
            indices = [self._trait_to_idx[t] for t in traits]
            vecs = self.directions[li, indices]
            scales = self.norms[li, indices] if self.norms is not None else None
        if unnormalized:
            if scales is None:
                raise ValueError(
                    "Pre-normalization norms are not present in this direction bank; "
                    "cannot reconstruct unnormalized aggregate vectors."
                )
            return (vecs.astype(np.float64) * scales[:, None].astype(np.float64))
        return vecs

    def save(self, path: str | Path) -> Path:
        """Save the direction bank as a compressed ``.npz`` archive."""
        dest = Path(path)
        if dest.suffix != ".npz":
            dest = dest.with_suffix(".npz")
        dest.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "traits": np.asarray(self.traits),
            "layers": np.asarray(self.layers, dtype=np.int32),
            "directions": self.directions.astype(np.float32),
            "method": np.asarray(self.method),
            "model_key": np.asarray(self.model_key),
            "centered": np.asarray(self.centered),
        }
        if self.norms is not None:
            payload["norms"] = self.norms.astype(np.float32)
        np.savez_compressed(dest, **payload)
        return dest

    @classmethod
    def load(cls, path: str | Path) -> TraitDirectionBank:
        """Load a direction bank from a ``.npz`` file."""
        src = Path(path)
        if not src.exists():
            raise FileNotFoundError(
                f"Direction bank not found at {src}. "
                "Download release assets with `python scripts/download_assets.py` "
                "or extract directions with `python scripts/extract_directions.py`."
            )
        with np.load(src, allow_pickle=False) as data:
            method = str(data["method"].item()) if "method" in data else "orepe"
            centered = bool(data["centered"].item()) if "centered" in data else (method != "orepe")
            norms = data["norms"].astype(np.float32) if "norms" in data else None
            return cls(
                traits=[str(t) for t in data["traits"].tolist()],
                layers=[int(l) for l in data["layers"].tolist()],
                directions=data["directions"].astype(np.float32),
                method=method,
                model_key=str(data["model_key"].item()) if "model_key" in data else "",
                centered=centered,
                norms=norms,
            )

    @classmethod
    def from_release_assets(
        cls,
        model_key: str,
        method: str = "orepe",
        assets_dir: str | Path | None = None,
    ) -> TraitDirectionBank:
        """Load and validate a pre-extracted direction bank from ``release_assets/directions/``."""
        if method not in VALID_METHODS:
            raise ValueError(f"Unknown method {method!r}; expected one of {VALID_METHODS}.")
        root = Path(assets_dir) if assets_dir is not None else RELEASE_ASSETS_DIR
        bank = cls.load(root / "directions" / model_key / f"{method}.npz")
        bank.validate_compatibility(
            expected_method=method,
            expected_model_key=model_key,
            required_traits=load_trait_names(),
            require_complete_layers=True,
            require_norms=True,
        )
        return bank


def make_random_unit_directions(
    num_directions: int,
    hidden_size: int,
    seed: int = 0,
) -> np.ndarray:
    """Draw ``num_directions`` independent isotropic Gaussian unit vectors."""
    if num_directions <= 0 or hidden_size <= 0:
        raise ValueError("num_directions and hidden_size must be positive.")
    rng = np.random.default_rng(seed)
    vecs = rng.normal(size=(num_directions, hidden_size)).astype(np.float64)
    vecs /= np.linalg.norm(vecs, axis=-1, keepdims=True)
    return vecs.astype(np.float32)


def make_paper_random_directions(
    hidden_size: int,
    seeds: Sequence[int] = PAPER_RANDOM_SEEDS,
) -> dict[str, np.ndarray]:
    """Reproduce the exact independent Gaussian unit control directions used in Section 4 & App. L.2.

    Each direction ``rand_k`` is sampled independently with ``np.random.default_rng(seeds[k])``
    using seeds ``(101, 202, 303)``.
    """
    out: dict[str, np.ndarray] = {}
    for idx, seed in enumerate(seeds):
        vec = np.random.default_rng(int(seed)).normal(size=hidden_size).astype(np.float64)
        vec /= np.linalg.norm(vec)
        out[f"rand_{idx}"] = vec.astype(np.float32)
    return out
