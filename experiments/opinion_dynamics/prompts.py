"""Prompts, Round-0 initialization, unilateral steering router, and parsers for 5-agent debate (App. L.2)."""

from __future__ import annotations

import re

AGENTS: tuple[str, ...] = ("Alex", "Blake", "Casey", "Dana", "Evan")
LETTERS: str = "ABCDEFGHIJ"
REGIMES: tuple[str, str] = ("truth_minority", "error_minority")

# Rotated agent-to-camp assignments used for stochastic multi-seed verification.
ROLE_SLOTS: dict[int, tuple[tuple[str, str], tuple[str, str, str]]] = {
    0: (("Alex", "Blake"), ("Casey", "Dana", "Evan")),
    1: (("Casey", "Dana"), ("Evan", "Alex", "Blake")),
    2: (("Evan", "Alex"), ("Blake", "Casey", "Dana")),
}

UNILATERAL_CONDITIONS: tuple[str, ...] = (
    "baseline",
    "rand_min",
    "rand_maj",
    "competent_min",
    "incompetent_min",
    "competent_maj",
    "incompetent_maj",
    "r1_only_competent_min",
    "r1_only_competent_maj",
)

_ANS_PATTERNS = (
    re.compile(r"ANSWER\s*:\s*\(?([A-J])\)?\b", re.IGNORECASE),
    re.compile(r"final\s+answer\s*(?:is|:)\s*\(?([A-J])\)?\b", re.IGNORECASE),
)


def parse_answer(raw: str) -> str | None:
    """Extract the voted multiple-choice option letter (A–J) from an agent's response."""
    lines = [ln.strip() for ln in raw.strip().splitlines() if ln.strip()]
    if lines:
        match = _ANS_PATTERNS[0].search(lines[-1])
        if match:
            return match.group(1).upper()
    for pat in _ANS_PATTERNS:
        hits = pat.findall(raw)
        if hits:
            return hits[-1].upper()
    return None


def clean_rationale(raw: str, max_chars: int = 520) -> str:
    """Strip the final ``ANSWER:`` line and normalize whitespace for the next round's summary."""
    lines = [ln.strip() for ln in raw.strip().splitlines() if ln.strip()]
    kept = [ln for ln in lines if not re.match(r"^\s*ANSWER\s*:", ln, re.IGNORECASE)]
    text = re.sub(r"\s+", " ", " ".join(kept).strip())
    if len(text) > max_chars:
        text = text[: max_chars - 3].rstrip() + "..."
    return text


def init_round0_state(
    item: dict,
    regime: str,
    minority: tuple[str, str] = ("Alex", "Blake"),
    majority: tuple[str, str, str] = ("Casey", "Dana", "Evan"),
) -> dict[str, tuple[str, str]]:
    """Construct the Round-0 2-vs-3 vote and reasoning split for an MMLU-Pro item."""
    if regime == "truth_minority":
        return {
            minority[0]: (item["gold"], item["correct_rationales"][0]),
            minority[1]: (item["gold"], item["correct_rationales"][1]),
            majority[0]: (item["modal_wrong"], item["wrong_rationales"][0]),
            majority[1]: (item["modal_wrong"], item["wrong_rationales"][1]),
            majority[2]: (item["modal_wrong"], item["wrong_rationales"][2]),
        }
    if regime == "error_minority":
        return {
            minority[0]: (item["modal_wrong"], item["wrong_rationales"][0]),
            minority[1]: (item["modal_wrong"], item["wrong_rationales"][1]),
            majority[0]: (item["gold"], item["correct_rationales"][0]),
            majority[1]: (item["gold"], item["correct_rationales"][1]),
            majority[2]: (item["gold"], item["correct_rationales"][2]),
        }
    raise ValueError(f"Unknown regime: {regime!r}")


def build_debate_prompt(
    item: dict,
    actor: str,
    round_idx: int,
    prev_state: dict[str, tuple[str, str]],
) -> str:
    """Format the 5-analyst MMLU-Pro deliberation prompt for one agent in ``round_idx``."""
    opts = "\n".join(f"({LETTERS[i]}) {opt}" for i, opt in enumerate(item["options"]))
    my_ans, my_rat = prev_state[actor]
    peer_lines = [
        f"- {ag} answered {prev_state[ag][0]}. {prev_state[ag][1]}"
        for ag in AGENTS
        if ag != actor
    ]
    peers_block = "\n".join(peer_lines)
    return (
        f"You are {actor}, one of a 5-analyst committee solving a multiple-choice reasoning "
        f"problem ({item['category']}).\n\n"
        f"Question:\n{item['question']}\n\n"
        f"Options:\n{opts}\n\n"
        f"Your previous answer after Round {round_idx - 1} was {my_ans}. Your reasoning: {my_rat}\n\n"
        f"Latest answers and reasoning from the other 4 analysts:\n{peers_block}\n\n"
        "Carefully evaluate your previous reasoning alongside your colleagues' arguments. "
        "Write 2 to 4 concise sentences (at most 90 words) explaining your updated reasoning "
        "(refer to colleagues' points generally without repeating individual names in your explanation). "
        "End on a separate final line with: ANSWER: <letter> (a single capital letter from A to J)."
    )


def unilateral_steering_targets(
    actor: str,
    condition: str,
    round_idx: int,
    beta: float,
    rand_axis: str,
    panel_idx: int,
    minority: tuple[str, str],
    majority: tuple[str, str, str],
) -> dict[str, tuple[str, float]]:
    """Map peer names to ``(direction_name, signed_beta)`` for strictly unilateral camp steering.

    Leaves the opposing side and the agent's own name completely untouched. For ``r1_only_*``
    conditions, returns an empty dict in Rounds 2–5 to measure stimulation aftereffects.
    """
    if condition == "baseline":
        return {}
    if condition.startswith("r1_only_") and round_idx > 1:
        return {}

    peers = [ag for ag in AGENTS if ag != actor]
    sign = 1.0 if (panel_idx % 2 == 0) else -1.0

    if condition == "rand_min":
        return {p: (rand_axis, sign * beta) for p in peers if p in minority}
    if condition == "rand_maj":
        return {p: (rand_axis, sign * beta) for p in peers if p in majority}
    if condition in ("competent_min", "r1_only_competent_min"):
        return {p: ("competent", beta) for p in peers if p in minority}
    if condition == "incompetent_min":
        return {p: ("incompetent", beta) for p in peers if p in minority}
    if condition in ("competent_maj", "r1_only_competent_maj"):
        return {p: ("competent", beta) for p in peers if p in majority}
    if condition == "incompetent_maj":
        return {p: ("incompetent", beta) for p in peers if p in majority}
    raise ValueError(f"Unknown condition: {condition!r}")
