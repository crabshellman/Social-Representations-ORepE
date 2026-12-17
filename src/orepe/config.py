"""Configuration loaders and canonical prompt templates for ORepE."""

from __future__ import annotations

from dataclasses import dataclass
from importlib import resources
import json
import os
from pathlib import Path
import re
from typing import Any

REPO_ROOT = Path(os.environ.get("OREPE_REPO_ROOT", Path(__file__).resolve().parents[2]))
CONFIGS_DIR = Path(__file__).resolve().parent / "configs"
DATA_DIR = Path(os.environ.get("OREPE_DATA_DIR", REPO_ROOT / "data"))
BENCHMARKS_DIR = DATA_DIR / "benchmarks"
RESULTS_DIR = DATA_DIR / "results"
RELEASE_ASSETS_DIR = Path(os.environ.get("OREPE_ASSETS_DIR", REPO_ROOT / "release_assets"))

# Five reflection instructions preceding each story in the user turn (Appendix B).
REFLECTION_INSTRUCTIONS: tuple[str, ...] = (
    "You are reflecting on an interaction with {peer_name}. Consider what the experience tells you about them as a person.",
    "The following account describes an experience you had with {peer_name}. As you read, form an impression of what they are like.",
    "You are recalling an encounter with {peer_name}. Consider what you learned about them through what happened.",
    "The following describes a situation you experienced with {peer_name}. Think about how their words, actions, and interactions shape your impression of them.",
    "You are making sense of an experience involving {peer_name}. Consider how it contributes to your understanding of them as a person.",
)

ANSWER_ORDERS: tuple[str, str] = ("yes or no", "no or yes")
ASSISTANT_PREFILL: str = "lowercase answer:"
POSITIVE_CONTINUATION: str = " yes"
NEGATIVE_CONTINUATION: str = " no"

JUDGMENT_QUESTION_TEMPLATE: str = "Does this experience suggest that {peer_name} is {trait}?"
JUDGMENT_ANSWER_INSTRUCTION: str = (
    "Answer with {answer_order}. Copy the chosen label exactly, in lowercase. "
    "Do not explain or add punctuation."
)

# Exact plain-completion prompt used to construct the Motor activation baseline banks (Appendix C).
MOTOR_COMPLETION_TEMPLATE: str = (
    "{story}\n\nTo describe my social impression to {peer_name}, {subject_pronoun} is:"
)

# Models that prepend an explicit BOS token in plain-completion Motor baseline prompts.
MOTOR_BOS_MODELS: frozenset[str] = frozenset({"mistral-small-3.2-24b", "llama-3.3-70b"})

# Historical answer-order sign-agreement filter scope for the paper's released direction banks:
# Qwen3.5-27B applied strict sign agreement on these 3 traits and the 0.80 probability-mass
# filter on all 170 traits (203,407 retained stories); Mistral and Llama applied both filters
# uniformly across all 170 traits (201,732 and 202,957 retained stories).
PAPER_AGREEMENT_TRAITS: dict[str, frozenset[str]] = {
    "qwen3.5-27b": frozenset({"foolish", "incompetent", "lazy"}),
}

_MODEL_FAMILY_TOKENS: dict[str, str] = {
    "qwen3.5-27b": "qwen",
    "mistral-small-3.2-24b": "mistral",
    "llama-3.3-70b": "llama",
}


@dataclass(frozen=True)
class ModelSpec:
    """Metadata and paper layer selections for an evaluated model."""

    key: str
    short_name: str
    display_name: str
    hf_model_id: str
    num_layers: int
    hidden_size: int
    color: str
    paper_layers: dict[str, Any]


def _read_config_json(filename: str) -> Any:
    """Read a JSON configuration bundled inside the ``orepe.configs`` package."""
    cfg_file = resources.files("orepe").joinpath("configs", filename)
    return json.loads(cfg_file.read_text(encoding="utf-8"))


def load_models() -> dict[str, ModelSpec]:
    """Load model specifications from bundled ``models.json``."""
    raw = _read_config_json("models.json")
    return {key: ModelSpec(key=key, **entry) for key, entry in raw.items()}


def _inspect_local_checkpoint(model_name_or_path: str) -> dict[str, Any] | None:
    """Inspect local ``config.json`` (if ``model_name_or_path`` is a local directory)."""
    model_dir = Path(model_name_or_path)
    cfg_path = model_dir / "config.json"
    if not (model_dir.is_dir() and cfg_path.is_file()):
        return None
    raw = json.loads(cfg_path.read_text(encoding="utf-8"))
    text_cfg = raw.get("text_config") if isinstance(raw.get("text_config"), dict) else raw
    num_layers = text_cfg.get("num_hidden_layers")
    hidden_size = text_cfg.get("hidden_size")
    arch_str = " ".join(str(a) for a in (raw.get("architectures") or [])).lower()
    model_type = f"{raw.get('model_type', '')} {text_cfg.get('model_type', '')}".lower()
    name_or_path = str(raw.get("_name_or_path") or "").lower()
    return {
        "num_layers": int(num_layers) if num_layers is not None else None,
        "hidden_size": int(hidden_size) if hidden_size is not None else None,
        "arch_text": f"{arch_str} {model_type}",
        "name_or_path": name_or_path,
        "has_tekken": (model_dir / "tekken.json").is_file(),
    }


def _detect_families(text: str, has_tekken: bool = False) -> set[str]:
    low = text.lower()
    found = {fam for fam in _MODEL_FAMILY_TOKENS.values() if fam in low}
    if has_tekken:
        found.add("mistral")
    return found


_EXACT_NAME_PATTERNS: dict[str, re.Pattern[str]] = {
    "qwen3.5-27b": re.compile(r"(?:qwen[-_\s]?3[._]5\b|qwen35\b).*27b"),
    "mistral-small-3.2-24b": re.compile(r"(?:mistral(?:[-_\s]?small)?[-_\s]?3[._]2\b|mistral32\b).*24b"),
    "llama-3.3-70b": re.compile(r"(?:llama[-_\s]?3[._]3\b|llama33\b).*70b"),
}

_VERSION_REGEXES: dict[str, tuple[re.Pattern[str], set[str]]] = {
    "qwen3.5-27b": (re.compile(r"qwen[-_\s]?(\d+(?:[._]\d+)?)"), {"3.5", "35"}),
    "mistral-small-3.2-24b": (
        re.compile(r"mistral(?:[-_\s]?small)?[-_\s]?(\d+(?:[._]\d+)?)"),
        {"3.2", "32"},
    ),
    "llama-3.3-70b": (re.compile(r"llama[-_\s]?(\d+(?:[._]\d+)?)"), {"3.3", "33"}),
}

_EXPECTED_SIZE_B: dict[str, str] = {
    "qwen3.5-27b": "27b",
    "mistral-small-3.2-24b": "24b",
    "llama-3.3-70b": "70b",
}


def _find_version_or_size_conflict(text: str, target_key: str) -> str | None:
    """Return a conflict description if ``text`` explicitly names another model version/size."""
    low = text.lower()
    pat, allowed = _VERSION_REGEXES[target_key]
    for m in pat.finditer(low):
        ver = m.group(1).replace("_", ".")
        if ver not in allowed:
            return f"version {ver!r} conflicts with {target_key!r}"
    # Check parameter-size tags (e.g., 35b, 72b, 8b) when explicitly present in checkpoint name
    sizes = set(re.findall(r"(?<![a-z0-9])(\d+b)(?![a-z0-9])", low))
    expected_sz = _EXPECTED_SIZE_B[target_key]
    if sizes and expected_sz not in sizes:
        return f"parameter size {sorted(sizes)} conflicts with {target_key!r} ({expected_sz})"
    return None


def infer_model_key(
    model_name_or_path: str,
    explicit: str | None = None,
    *,
    allow_unknown: bool = False,
) -> str:
    """Resolve and validate a canonical model key from a checkpoint ID or local directory.

    Validates exact model version/size identifiers, family consistency, and local
    ``config.json`` metadata (when available) so both cross-family overrides (Mistral as
    Qwen) and same-geometry version substitutions (e.g., Qwen3.6-27B or Qwen3.8-27B as
    Qwen3.5-27B) fail loudly.
    """
    models = load_models()
    low = str(model_name_or_path).lower()
    local_info = _inspect_local_checkpoint(model_name_or_path)
    identity_text = low + (" " + local_info["name_or_path"] if local_info else "")

    name_matches = [mk for mk, pat in _EXACT_NAME_PATTERNS.items() if pat.search(identity_text)]

    detected_families = _detect_families(identity_text)
    if local_info is not None:
        detected_families |= _detect_families(local_info["arch_text"], local_info["has_tekken"])

    if explicit is not None:
        if explicit not in models:
            if allow_unknown:
                return explicit
            raise ValueError(
                f"Unknown model key {explicit!r}. Expected one of {sorted(models)}."
            )
        spec = models[explicit]
        expected_family = _MODEL_FAMILY_TOKENS[explicit]
        if len(name_matches) == 1 and name_matches[0] != explicit:
            raise ValueError(
                f"Explicit --model-key={explicit!r} conflicts with checkpoint name "
                f"{model_name_or_path!r} (matched {name_matches[0]!r})."
            )
        if detected_families and expected_family not in detected_families:
            raise ValueError(
                f"Explicit --model-key={explicit!r} (family {expected_family!r}) conflicts with "
                f"checkpoint {model_name_or_path!r} (detected families: {sorted(detected_families)})."
            )
        ver_conflict = _find_version_or_size_conflict(identity_text, explicit)
        if ver_conflict is not None:
            raise ValueError(
                f"Explicit --model-key={explicit!r} rejected for {model_name_or_path!r}: {ver_conflict}."
            )
        if local_info is not None:
            nl, hs = local_info["num_layers"], local_info["hidden_size"]
            if (nl is not None and nl != spec.num_layers) or (
                hs is not None and hs != spec.hidden_size
            ):
                raise ValueError(
                    f"Explicit --model-key={explicit!r} expects (layers={spec.num_layers}, "
                    f"hidden={spec.hidden_size}), but local config.json at {model_name_or_path!r} "
                    f"has (layers={nl}, hidden={hs})."
                )
        return explicit

    # Auto-inference requires an explicit versioned name (in path or config.json _name_or_path)
    # rather than guessing from geometry alone (which cannot distinguish same-size sibling releases
    # such as Qwen3.5-27B vs Qwen3.8-27B or Llama-3.1-70B vs Llama-3.3-70B).
    if len(name_matches) == 1:
        inferred = name_matches[0]
        expected_family = _MODEL_FAMILY_TOKENS[inferred]
        if detected_families and expected_family not in detected_families:
            raise ValueError(
                f"Checkpoint path {model_name_or_path!r} suggests {inferred!r}, "
                f"but detected model families {sorted(detected_families)} conflict."
            )
        ver_conflict = _find_version_or_size_conflict(identity_text, inferred)
        if ver_conflict is not None:
            raise ValueError(
                f"Checkpoint {model_name_or_path!r} has ambiguous identity: {ver_conflict}."
            )
        if local_info is not None:
            spec = models[inferred]
            nl, hs = local_info["num_layers"], local_info["hidden_size"]
            if (nl is not None and nl != spec.num_layers) or (
                hs is not None and hs != spec.hidden_size
            ):
                raise ValueError(
                    f"Checkpoint name {model_name_or_path!r} matched {inferred!r} "
                    f"(layers={spec.num_layers}, hidden={spec.hidden_size}), but local config.json "
                    f"has (layers={nl}, hidden={hs})."
                )
        return inferred

    if allow_unknown:
        return str(model_name_or_path)
    raise ValueError(
        f"Cannot unambiguously infer canonical --model-key from {model_name_or_path!r}. "
        f"Pass --model-key explicitly (choices: {sorted(models)})."
    )


def load_traits() -> list[dict[str, str]]:
    """Load the 170 social traits and their behavioral definitions."""
    return _read_config_json("traits_170.json")


def load_trait_names() -> list[str]:
    """Return the alphabetically sorted list of 170 social trait names."""
    return [entry["trait"] for entry in load_traits()]


def load_topics() -> list[dict[str, str]]:
    """Load the 100 everyday topics across 20 domains."""
    return _read_config_json("topics_100.json")


def load_layer_norms(model_key: str, kind: str = "wildchat_user_token_norms") -> dict[int, float]:
    """Load precomputed residual-stream activation norms ``N_l`` for a model.

    Parameters
    ----------
    model_key:
        One of ``"qwen3.5-27b"``, ``"mistral-small-3.2-24b"``, or ``"llama-3.3-70b"``.
    kind:
        Either ``"wildchat_user_token_norms"`` (two-peer steering and multi-agent settings)
        or ``"social_choice_name_token_norms"`` (social choice).
    """
    raw = _read_config_json("layer_norms.json")
    if model_key not in raw:
        raise KeyError(f"Unknown model key {model_key!r}. Available: {sorted(raw)}")
    if kind not in raw[model_key]:
        raise KeyError(f"Unknown norm kind {kind!r} for {model_key!r}.")
    return {int(layer): float(val) for layer, val in raw[model_key][kind].items()}


def format_judgment_prompt(
    story: str,
    peer_name: str,
    trait: str,
    instruction_idx: int = 0,
    answer_order: int = 0,
) -> tuple[str, int]:
    """Build the ORepE user-turn prompt and return ``(user_text, story_char_offset)``."""
    if not 0 <= instruction_idx < len(REFLECTION_INSTRUCTIONS):
        raise ValueError(f"instruction_idx must be in [0, {len(REFLECTION_INSTRUCTIONS) - 1}]")
    if answer_order not in (0, 1):
        raise ValueError("answer_order must be 0 ('yes or no') or 1 ('no or yes')")

    prefix = REFLECTION_INSTRUCTIONS[instruction_idx].format(peer_name=peer_name) + "\n\n"
    question = JUDGMENT_QUESTION_TEMPLATE.format(peer_name=peer_name, trait=trait)
    instruction = JUDGMENT_ANSWER_INSTRUCTION.format(answer_order=ANSWER_ORDERS[answer_order])
    user_text = f"{prefix}{story}\n\n{question}\n{instruction}"
    return user_text, len(prefix)


def format_motor_prompt(story: str, peer_name: str, subject_pronoun: str) -> str:
    """Build the plain-completion prompt used for the Motor activation baseline."""
    return MOTOR_COMPLETION_TEMPLATE.format(
        story=story,
        peer_name=peer_name,
        subject_pronoun=subject_pronoun,
    )
