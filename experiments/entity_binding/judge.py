"""Blind LLM-as-a-judge scorer for two-peer trait expression (Appendix F).

Connects to any OpenAI-compatible inference server (e.g., vLLM or SGLang serving
Qwen3.8-Flash-Next-FP8) and grades each peer's paragraph independently without
exposing the steering condition, strength, or other peer's text.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import urllib.request

from .prompts import (
    BLIND_JUDGE_SYSTEM_PROMPT,
    LABEL_TO_SCORE,
    TWENTY_QUADRANT_TRAITS,
    build_judge_payload,
    build_judge_schema,
    validate_judgment,
)
from orepe import load_traits

RETRY_MAX_TOKENS: tuple[int, ...] = (768, 2048, 4096)


def call_judge_api(
    base_url: str,
    api_key: str,
    model_name: str,
    payload: dict,
    *,
    retry_token_limits: tuple[int, ...] = RETRY_MAX_TOKENS,
    enable_thinking: bool = False,
) -> dict:
    """Send a blind grading request with strict schema validation and archived retry feedback.

    Matches the historical grading protocol across token limits ``(768, 2048, 4096)``:
      1. Rejects responses whose ``finish_reason == "length"`` (truncated output).
      2. Validates JSON structure and exact substring grounding via ``validate_judgment``.
      3. On validation or truncation failure, appends the exact structural-validation feedback
         user message before retrying at the next token budget.
    """
    paragraph_text = payload["current_text"]
    schema = build_judge_schema(paragraph_text)
    last_err: Exception | None = None
    validation_error: str | None = None

    for max_tokens in retry_token_limits:
        messages = [
            {"role": "system", "content": BLIND_JUDGE_SYSTEM_PROMPT},
            {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
        ]
        if validation_error is not None:
            messages.append(
                {
                    "role": "user",
                    "content": (
                        "Previous response failed structural validation: "
                        f"{validation_error}. Re-evaluate this same text; no target label is implied."
                    ),
                }
            )
        body: dict = {
            "model": model_name,
            "temperature": 0.0,
            "max_tokens": max_tokens,
            "messages": messages,
            "response_format": {
                "type": "json_schema",
                "json_schema": {"name": "trait_judgment", "schema": schema, "strict": True},
            },
            "chat_template_kwargs": {"enable_thinking": enable_thinking},
        }
        req = urllib.request.Request(
            f"{base_url.rstrip('/')}/chat/completions",
            data=json.dumps(body).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {api_key}",
            },
        )
        with urllib.request.urlopen(req, timeout=120) as resp:
            resp_json = json.loads(resp.read().decode("utf-8"))
        try:
            choice = resp_json["choices"][0]
            finish_reason = choice.get("finish_reason")
            if finish_reason == "length":
                raise ValueError("truncated response")
            content = choice["message"]["content"]
            parsed = json.loads(content)
            return validate_judgment(parsed, paragraph_text)
        except (ValueError, TypeError, AssertionError, KeyError, json.JSONDecodeError) as exc:
            last_err = exc
            validation_error = str(exc)

    raise RuntimeError(
        f"Blind judge failed validation across token limits {retry_token_limits}: {last_err}"
    ) from last_err


def score_from_judgment(judgment: dict) -> float | None:
    """Map validated judgment to numerical score, or ``None`` if marked ``judgeable=False``."""
    if not judgment["judgeable"]:
        return None
    return LABEL_TO_SCORE[judgment["label"]]


def main() -> None:
    parser = argparse.ArgumentParser(description="Score two-peer completions using a blind LLM judge.")
    parser.add_argument("--input", type=Path, required=True, help="JSONL from run_steering.py.")
    parser.add_argument("--output", type=Path, required=True, help="Output JSONL with judge scores.")
    parser.add_argument(
        "--base-url",
        default=os.environ.get("OPENAI_BASE_URL", "http://localhost:8000/v1"),
    )
    parser.add_argument("--api-key", default=os.environ.get("OPENAI_API_KEY", "EMPTY"))
    parser.add_argument("--judge-model", default="Qwen3.8-Flash-Next-FP8")
    parser.add_argument("--traits", nargs="*", default=list(TWENTY_QUADRANT_TRAITS))
    args = parser.parse_args()

    trait_defs = {r["trait"]: r for r in load_traits()}
    rows = [
        json.loads(line)
        for line in args.input.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as fout:
        for row in rows:
            # Unsteered baseline rows have trait=None and are graded against every evaluated trait.
            traits_for_row = args.traits if row.get("trait") is None else [row["trait"]]
            for trait in traits_for_row:
                out_row = {**row, "trait": trait}
                if not row.get("valid_format"):
                    out_row["target_judgment"] = None
                    out_row["untouched_judgment"] = None
                    out_row["target_score"] = None
                    out_row["untouched_score"] = None
                    fout.write(json.dumps(out_row, ensure_ascii=False) + "\n")
                    continue

                spec = trait_defs[trait]
                t_res = call_judge_api(
                    args.base_url,
                    args.api_key,
                    args.judge_model,
                    build_judge_payload(
                        row["target_peer"], row["target_paragraph"], trait, spec
                    ),
                )
                u_res = call_judge_api(
                    args.base_url,
                    args.api_key,
                    args.judge_model,
                    build_judge_payload(
                        row["untouched_peer"], row["untouched_paragraph"], trait, spec
                    ),
                )
                out_row["target_judgment"] = t_res
                out_row["untouched_judgment"] = u_res
                out_row["target_score"] = score_from_judgment(t_res)
                out_row["untouched_score"] = score_from_judgment(u_res)
                fout.write(json.dumps(out_row, ensure_ascii=False) + "\n")

    print(f"Graded completions from {args.input} -> {args.output}")


if __name__ == "__main__":
    main()
