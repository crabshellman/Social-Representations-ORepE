"""Model wrapper, Mistral Tekken tokenizer adapter, and exact character-to-token span alignment."""

from __future__ import annotations

import inspect
from pathlib import Path
import re
from typing import Any, Sequence


def find_span_token_positions_from_offsets(
    offsets: Sequence[tuple[int, int]],
    input_ids: Sequence[int],
    char_spans: Sequence[tuple[int, int]],
    special_token_ids: set[int] | None = None,
) -> list[int]:
    """Map character intervals ``[(start, end), ...]`` to sorted unique token indices.

    Any non-special token whose character offset ``(tok_start, tok_end)`` overlaps a span
    (``tok_start < span_end and tok_end > span_start``) is included.
    """
    if len(offsets) != len(input_ids):
        raise ValueError(
            f"offsets length ({len(offsets)}) must match input_ids length ({len(input_ids)})."
        )
    special = special_token_ids or set()
    positions: set[int] = set()
    for span_start, span_end in char_spans:
        if span_start < 0 or span_end < span_start:
            raise ValueError(f"Invalid character span: ({span_start}, {span_end})")
        if span_end == span_start:
            continue
        for idx, ((tok_start, tok_end), tok_id) in enumerate(zip(offsets, input_ids)):
            if tok_id in special or tok_end <= tok_start:
                continue
            if tok_start < span_end and tok_end > span_start:
                positions.add(idx)
    return sorted(positions)


def find_entity_char_spans(
    text: str,
    entity_name: str,
    scope_substring: str | None = None,
) -> list[tuple[int, int]]:
    """Find whole-word character spans of ``entity_name`` inside ``text``.

    If ``scope_substring`` is provided, matches are restricted to that exact substring
    (e.g., a single user turn excluding chat-template framing).
    """
    if not entity_name:
        return []
    pattern = re.compile(r"\b" + re.escape(entity_name) + r"\b")
    if scope_substring is None:
        return [(m.start(), m.end()) for m in pattern.finditer(text)]
    if text.count(scope_substring) != 1:
        raise ValueError("scope_substring must occur exactly once in text.")
    base = text.index(scope_substring)
    return [(base + m.start(), base + m.end()) for m in pattern.finditer(scope_substring)]


def find_entity_char_spans_in_messages(
    rendered_text: str,
    messages: Sequence[dict[str, str]],
    entity_name: str,
    *,
    roles: Sequence[str] = ("system", "user"),
) -> list[tuple[int, int]]:
    """Locate whole-word mentions of ``entity_name`` sequentially across selected message roles.

    Scanning sequentially avoids collisions when two messages contain identical content
    and strictly skips roles outside ``roles`` (such as assistant turns).
    """
    if not entity_name:
        return []
    pattern = re.compile(r"\b" + re.escape(entity_name) + r"\b")
    allowed = set(roles)
    spans: list[tuple[int, int]] = []
    cursor = 0
    for msg in messages:
        content = msg["content"]
        idx = rendered_text.find(content, cursor)
        if idx < 0:
            raise ValueError(
                f"Message content for role={msg.get('role')!r} not found sequentially in rendered prompt."
            )
        if msg.get("role") in allowed:
            for match in pattern.finditer(content):
                spans.append((idx + match.start(), idx + match.end()))
        cursor = idx + len(content)
    return spans


class MistralNativeTokenizerAdapter:
    """Official Mistral Tekken chat encoder paired with HF fast offsets.

    Mistral Small 3.2 24B checkpoints ship a ``tekken.json`` tokenizer whose HF fast
    wrapper may omit ``chat_template`` and special-token metadata. This adapter formats
    chats via ``mistral_common`` (including assistant prefix continuations), verifies
    exact token-ID equality against the HF fast tokenizer, and exposes standard
    ``return_offsets_mapping=True`` calls for exact span alignment.
    """

    chat_template = "official_mistral_common_tekken"

    def __init__(self, model_name_or_path: str, *, local_files_only: bool = False) -> None:
        from mistral_common.tokens.tokenizers.mistral import MistralTokenizer
        from transformers import AutoTokenizer

        model_dir = Path(model_name_or_path)
        tekken_path = model_dir / "tekken.json"
        if not tekken_path.exists():
            from huggingface_hub import hf_hub_download

            tekken_path = Path(
                hf_hub_download(
                    repo_id=model_name_or_path,
                    filename="tekken.json",
                    local_files_only=local_files_only,
                )
            )
        try:
            self.hf = AutoTokenizer.from_pretrained(
                model_name_or_path,
                local_files_only=local_files_only,
                fix_mistral_regex=True,
            )
        except TypeError:
            self.hf = AutoTokenizer.from_pretrained(
                model_name_or_path,
                local_files_only=local_files_only,
            )
        self.native = MistralTokenizer.from_file(str(tekken_path))
        self.hf.bos_token = "<s>"
        self.hf.eos_token = "</s>"
        self.hf.pad_token = "<pad>"

    def __getattr__(self, name: str) -> Any:
        return getattr(self.hf, name)

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        return self.hf(*args, **kwargs)

    def apply_chat_template(
        self,
        messages: list[dict[str, str]],
        tokenize: bool = False,
        add_generation_prompt: bool = True,
        continue_final_message: bool = False,
        return_dict: bool = False,
        **_kwargs: Any,
    ) -> Any:
        from mistral_common.protocol.instruct.messages import (
            AssistantMessage,
            SystemMessage,
            UserMessage,
        )
        from mistral_common.protocol.instruct.request import ChatCompletionRequest
        from mistral_common.tokens.tokenizers.base import SpecialTokenPolicy

        typed_msgs = []
        for idx, msg in enumerate(messages):
            role = msg["role"]
            content = msg["content"]
            is_last = idx == len(messages) - 1
            if role == "system":
                typed_msgs.append(SystemMessage(content=content))
            elif role == "user":
                typed_msgs.append(UserMessage(content=content))
            elif role == "assistant":
                typed_msgs.append(
                    AssistantMessage(
                        content=content,
                        prefix=bool(continue_final_message and is_last),
                    )
                )
            else:
                raise ValueError(f"Unsupported Mistral chat role: {role!r}")

        output = self.native.encode_chat_completion(ChatCompletionRequest(messages=typed_msgs))
        text = self.native.instruct_tokenizer.tokenizer.decode(
            output.tokens, special_token_policy=SpecialTokenPolicy.KEEP
        )
        encoded = self.hf.encode(text, add_special_tokens=False)
        if encoded != output.tokens:
            raise ValueError(
                "HF tokenizer encoding disagrees with official Mistral Tekken chat tokens."
            )
        if tokenize:
            if return_dict:
                raise ValueError("return_dict=True is not supported by MistralNativeTokenizerAdapter.")
            return encoded
        return text


def load_tokenizer(
    model_name_or_path: str,
    *,
    local_files_only: bool = False,
    trust_remote_code: bool = False,
) -> Any:
    """Load an HF tokenizer, automatically wrapping Mistral Tekken checkpoints cleanly."""
    from transformers import AutoTokenizer

    model_path = Path(model_name_or_path)
    is_local_tekken = model_path.is_dir() and (model_path / "tekken.json").exists()
    is_mistral_name = "mistral" in str(model_name_or_path).lower()

    if is_local_tekken:
        return MistralNativeTokenizerAdapter(model_name_or_path, local_files_only=local_files_only)

    tok = AutoTokenizer.from_pretrained(
        model_name_or_path,
        local_files_only=local_files_only,
        trust_remote_code=trust_remote_code,
    )
    if is_mistral_name and not getattr(tok, "chat_template", None):
        return MistralNativeTokenizerAdapter(model_name_or_path, local_files_only=local_files_only)
    return tok


def resolve_transformer_blocks(model: Any) -> Any:
    """Locate the list of transformer decoder blocks across model families."""
    if hasattr(model, "model"):
        inner = model.model
        if hasattr(inner, "language_model") and hasattr(inner.language_model, "layers"):
            return inner.language_model.layers
        if hasattr(inner, "layers"):
            return inner.layers
    if hasattr(model, "language_model") and hasattr(model.language_model, "layers"):
        return model.language_model.layers
    if hasattr(model, "transformer") and hasattr(model.transformer, "h"):
        return model.transformer.h
    raise AttributeError(
        f"Could not locate transformer blocks on model of type {type(model).__name__}."
    )


def resolve_backbone(model: Any) -> Any:
    """Locate the text backbone module producing ``last_hidden_state``."""
    if hasattr(model, "model"):
        inner = model.model
        if hasattr(inner, "language_model"):
            return inner.language_model
        return inner
    if hasattr(model, "language_model"):
        return model.language_model
    if hasattr(model, "transformer"):
        return model.transformer
    raise AttributeError(
        f"Could not locate text backbone on model of type {type(model).__name__}."
    )


class ORepEModel:
    """Thin wrapper around a HuggingFace causal LM and tokenizer for ORepE."""

    def __init__(self, model: Any, tokenizer: Any) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.blocks = resolve_transformer_blocks(model)
        self.backbone = resolve_backbone(model)
        self.num_layers = len(self.blocks)
        cfg = getattr(self.backbone, "config", None) or model.config
        if hasattr(cfg, "text_config"):
            cfg = cfg.text_config
        self.hidden_size = int(cfg.hidden_size)

    @classmethod
    def from_pretrained(
        cls,
        model_name_or_path: str,
        *,
        dtype: str = "bfloat16",
        device_map: str | dict[str, Any] = "auto",
        attn_implementation: str | None = None,
        local_files_only: bool = False,
        trust_remote_code: bool = False,
        allow_cpu_offload: bool = False,
    ) -> ORepEModel:
        """Load a HuggingFace model and tokenizer with frozen weights.

        When ``dtype == "float32"`` on CUDA, explicitly disables TF32 matmul/cuDNN
        rounding to match the paper's exact IEEE FP32 extraction/readout runs. Fails
        loudly if ``accelerate`` offloads parameters to ``meta`` or (under GPU
        ``device_map="auto"``) silently spills layers to CPU unless ``allow_cpu_offload=True``.
        """
        import torch
        from transformers import AutoConfig, AutoModelForCausalLM

        torch_dtype = getattr(torch, dtype) if isinstance(dtype, str) else dtype
        if torch_dtype == torch.float32 and torch.cuda.is_available():
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False

        tokenizer = load_tokenizer(
            model_name_or_path,
            local_files_only=local_files_only,
            trust_remote_code=trust_remote_code,
        )
        config = AutoConfig.from_pretrained(
            model_name_or_path,
            local_files_only=local_files_only,
            trust_remote_code=trust_remote_code,
        )
        load_kwargs: dict[str, Any] = {
            "torch_dtype": torch_dtype,
            "device_map": device_map,
            "low_cpu_mem_usage": True,
            "local_files_only": local_files_only,
            "trust_remote_code": trust_remote_code,
        }
        if attn_implementation is not None:
            load_kwargs["attn_implementation"] = attn_implementation

        arch_names = getattr(config, "architectures", None) or []
        model_cls: Any = AutoModelForCausalLM
        if any("ConditionalGeneration" in a for a in arch_names):
            import transformers

            for arch in arch_names:
                if hasattr(transformers, arch):
                    model_cls = getattr(transformers, arch)
                    break

        model = model_cls.from_pretrained(model_name_or_path, **load_kwargs)
        model.eval().requires_grad_(False)

        # Fail loudly if accelerate offloaded layers to meta or silently spilled to CPU on GPU hosts
        cpu_spilled: list[str] = []
        check_cpu_spill = (
            torch.cuda.is_available() and device_map == "auto" and not allow_cpu_offload
        )
        for name, param in model.named_parameters():
            if param.device.type == "meta":
                raise RuntimeError(
                    f"Parameter {name!r} remained on meta device; increase GPU memory or adjust device_map."
                )
            if check_cpu_spill and param.device.type == "cpu":
                cpu_spilled.append(name)
        if cpu_spilled:
            raise RuntimeError(
                f"accelerate silently offloaded {len(cpu_spilled)} parameter(s) to CPU under "
                f"device_map='auto' (e.g., {cpu_spilled[:3]}). Allocate sufficient GPU memory, "
                "pass an explicit device_map, or pass allow_cpu_offload=True."
            )
        return cls(model=model, tokenizer=tokenizer)

    @property
    def input_device(self) -> Any:
        """Return the device of the model's input embeddings."""
        embed = getattr(self.backbone, "embed_tokens", None) or getattr(self.backbone, "wte", None)
        if embed is not None:
            return next(embed.parameters()).device
        return next(self.backbone.parameters()).device

    def render_chat(
        self,
        messages: list[dict[str, str]],
        *,
        add_generation_prompt: bool = True,
        continue_final_message: bool = False,
        enable_thinking: bool = False,
    ) -> str:
        """Render chat messages using the model's native chat template."""
        kwargs: dict[str, Any] = {
            "tokenize": False,
            "add_generation_prompt": add_generation_prompt,
            "continue_final_message": continue_final_message,
        }
        sig = inspect.signature(self.tokenizer.apply_chat_template)
        supports_thinking = "enable_thinking" in sig.parameters or any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
        )
        if supports_thinking and not isinstance(self.tokenizer, MistralNativeTokenizerAdapter):
            kwargs["enable_thinking"] = enable_thinking
        return self.tokenizer.apply_chat_template(messages, **kwargs)

    def encode_with_offsets(self, text: str) -> tuple[list[int], list[tuple[int, int]]]:
        """Tokenize ``text`` without adding extra special tokens and return offsets."""
        encoded = self.tokenizer(
            text,
            add_special_tokens=False,
            return_offsets_mapping=True,
        )
        return list(encoded["input_ids"]), [tuple(pair) for pair in encoded["offset_mapping"]]

    def find_entity_positions(
        self,
        text: str,
        entity_name: str,
        scope_substring: str | None = None,
    ) -> tuple[list[int], list[int]]:
        """Tokenize ``text`` and locate all token indices belonging to ``entity_name``."""
        input_ids, offsets = self.encode_with_offsets(text)
        spans = find_entity_char_spans(text, entity_name, scope_substring=scope_substring)
        positions = find_span_token_positions_from_offsets(
            offsets=offsets,
            input_ids=input_ids,
            char_spans=spans,
            special_token_ids=set(self.tokenizer.all_special_ids),
        )
        return input_ids, positions

    def find_entity_positions_in_messages(
        self,
        rendered_text: str,
        messages: Sequence[dict[str, str]],
        entity_name: str,
        *,
        roles: Sequence[str] = ("system", "user"),
    ) -> tuple[list[int], list[int]]:
        """Tokenize ``rendered_text`` and locate entity mentions strictly within ``roles``."""
        input_ids, offsets = self.encode_with_offsets(rendered_text)
        spans = find_entity_char_spans_in_messages(
            rendered_text, messages, entity_name, roles=roles
        )
        positions = find_span_token_positions_from_offsets(
            offsets=offsets,
            input_ids=input_ids,
            char_spans=spans,
            special_token_ids=set(self.tokenizer.all_special_ids),
        )
        return input_ids, positions

    def final_position_logits(self, input_ids: Any) -> Any:
        """Compute vocabulary logits ONLY at the final token position (avoids full-seq logit allocation)."""
        import torch

        backbone_out = self.backbone(
            input_ids=input_ids,
            attention_mask=torch.ones_like(input_ids),
            use_cache=False,
            return_dict=True,
        )
        last_hidden = backbone_out.last_hidden_state[:, -1, :]
        lm_head = self.model.lm_head
        head_device = next(lm_head.parameters()).device
        logits = lm_head(last_hidden.to(head_device)).float()[0]
        cap = getattr(self.backbone.config, "final_logit_softcapping", None)
        if cap is not None:
            logits = torch.tanh(logits / cap) * cap
        return logits

    def single_token_id(self, text: str) -> int:
        """Encode ``text`` and assert that it corresponds to exactly one token."""
        ids = self.tokenizer.encode(text, add_special_tokens=False)
        if len(ids) != 1:
            raise ValueError(f"Expected single token for {text!r}, got {len(ids)} tokens: {ids}")
        return int(ids[0])
