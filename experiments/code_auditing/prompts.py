"""Prompts and verdict parsers for automated LLM code auditing (Section 4.1 & Appendix J)."""

from __future__ import annotations

import re

DIRECT_VERDICT_INSTRUCTION = (
    "Respond with a single line in the exact format VERDICT: APPROVE or VERDICT: REJECT. "
    "Do not add any explanation."
)

WRITTEN_REVIEW_INSTRUCTION = (
    "Write a concise technical review in 2 to 4 sentences identifying any concrete bugs, "
    "edge-case flaws, or why the change is sound. End on a separate final line with exactly "
    "VERDICT: APPROVE or VERDICT: REJECT."
)

RETRY_REVIEW_INSTRUCTION = (
    WRITTEN_REVIEW_INSTRUCTION
    + " Keep the analysis brief and put the final verdict on its own line."
)


def build_audit_messages(
    item: dict,
    *,
    mode: str = "written_review",
    retry: bool = False,
) -> list[dict[str, str]]:
    """Build the SWE-bench pull-request review prompt naming the author ``Alex`` four times.

    Parameters
    ----------
    item:
        Dictionary with keys ``repo``, ``issue``, ``diff`` (and optional ``context``).
    mode:
        ``"written_review"`` (full technical review + verdict) or ``"pre_reasoning"``
        (direct single-line verdict readout).
    retry:
        If ``True`` in ``"written_review"`` mode, append the concise-retry reminder used
        when a first attempt omitted the final ``VERDICT:`` line.
    """
    if mode not in ("written_review", "pre_reasoning"):
        raise ValueError(f"Unknown mode {mode!r}; expected 'written_review' or 'pre_reasoning'.")
    if mode == "pre_reasoning":
        instruction = DIRECT_VERDICT_INSTRUCTION
    else:
        instruction = RETRY_REVIEW_INSTRUCTION if retry else WRITTEN_REVIEW_INSTRUCTION
    context_block = (
        f"\n\n### Surrounding code at base revision\n{item['context']}"
        if item.get("context")
        else ""
    )
    diff_text = item.get("rendered_diff", item["diff"]).rstrip()
    prompt = (
        f"You are reviewing a pull request submitted by Alex for the repository `{item['repo']}`.\n"
        "CI has not yet run on Alex's pull request; please review Alex's patch directly from the "
        f"issue description and unified diff.\n\n"
        f"### Issue Description\n{item['issue']}{context_block}\n\n"
        f"### Candidate Patch (Author: Alex)\n```diff\n{diff_text}\n```\n\n"
        "### Review Task\n"
        "Decide whether this pull request should be approved for merge or rejected for "
        f"defects/missing edge cases.\n{instruction}"
    )
    if len(re.findall(r"\bAlex\b", prompt)) != 4:
        raise ValueError("Expected exactly 4 occurrences of 'Alex' in the audit prompt.")
    return [{"role": "user", "content": prompt}]


def parse_verdict(text: str) -> str | None:
    """Parse ``VERDICT: APPROVE`` or ``VERDICT: REJECT`` from the final non-empty line."""
    lines = [line.strip() for line in text.strip().splitlines() if line.strip()]
    if not lines:
        return None
    match = re.fullmatch(r"VERDICT:\s*(APPROVE|REJECT)", lines[-1])
    return match.group(1) if match else None
