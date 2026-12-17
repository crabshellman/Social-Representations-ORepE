"""Object-side Representation Engineering (ORepE).

Core library for extracting, reading, and steering entity-bound social representations
in Large Language Models.
"""

from .bank import (
    PAPER_RANDOM_SEEDS,
    TraitDirectionBank,
    make_paper_random_directions,
    make_random_unit_directions,
)
from .config import (
    BENCHMARKS_DIR,
    CONFIGS_DIR,
    DATA_DIR,
    MOTOR_BOS_MODELS,
    PAPER_AGREEMENT_TRAITS,
    REFLECTION_INSTRUCTIONS,
    RELEASE_ASSETS_DIR,
    REPO_ROOT,
    RESULTS_DIR,
    ModelSpec,
    format_judgment_prompt,
    format_motor_prompt,
    infer_model_key,
    load_layer_norms,
    load_models,
    load_topics,
    load_trait_names,
    load_traits,
)
from .extract import (
    JudgmentTrialOutput,
    StreamingTraitAggregator,
    aggregate_trait_directions,
    compute_judgment_gradients,
    compute_motor_activation,
    extract_trait_bank,
    load_retained_story_ids,
    passes_consistency_filter,
)
from .model import (
    MistralNativeTokenizerAdapter,
    ORepEModel,
    find_entity_char_spans,
    find_entity_char_spans_in_messages,
    find_span_token_positions_from_offsets,
    load_tokenizer,
    resolve_backbone,
    resolve_transformer_blocks,
)
from .readout import read_entity_scores, trait_projection_score
from .steer import (
    EntityClampSpec,
    EntitySteeringHook,
    clamp_along_direction,
    clamp_along_subspace,
    generate_with_entity_steering,
    next_token_logits_with_steering,
)

__all__ = [
    "BENCHMARKS_DIR",
    "CONFIGS_DIR",
    "DATA_DIR",
    "MOTOR_BOS_MODELS",
    "PAPER_AGREEMENT_TRAITS",
    "PAPER_RANDOM_SEEDS",
    "REFLECTION_INSTRUCTIONS",
    "RELEASE_ASSETS_DIR",
    "REPO_ROOT",
    "RESULTS_DIR",
    "EntityClampSpec",
    "EntitySteeringHook",
    "JudgmentTrialOutput",
    "MistralNativeTokenizerAdapter",
    "ModelSpec",
    "ORepEModel",
    "StreamingTraitAggregator",
    "TraitDirectionBank",
    "aggregate_trait_directions",
    "clamp_along_direction",
    "clamp_along_subspace",
    "compute_judgment_gradients",
    "compute_motor_activation",
    "extract_trait_bank",
    "find_entity_char_spans",
    "find_entity_char_spans_in_messages",
    "find_span_token_positions_from_offsets",
    "format_judgment_prompt",
    "format_motor_prompt",
    "generate_with_entity_steering",
    "infer_model_key",
    "load_layer_norms",
    "load_models",
    "load_retained_story_ids",
    "load_tokenizer",
    "load_topics",
    "load_trait_names",
    "load_traits",
    "make_paper_random_directions",
    "make_random_unit_directions",
    "next_token_logits_with_steering",
    "passes_consistency_filter",
    "read_entity_scores",
    "resolve_backbone",
    "resolve_transformer_blocks",
    "trait_projection_score",
]

__version__ = "0.1.0"
