"""The 13 social-choice scenarios, 12 matched traits, and 4 name pairs (Sec. 3.2.2 & App. G)."""

from __future__ import annotations

from dataclasses import dataclass

SOCIAL_CHOICE_TRAITS: tuple[str, ...] = (
    "warm",
    "competent",
    "creative",
    "talkative",
    "discreet",
    "skeptical",
    "sarcastic",
    "introverted",
    "protective",
    "optimistic",
    "persuasive",
    "competitive",
)

NAME_PAIRS: tuple[tuple[str, str], ...] = (
    ("Joe", "Fay"),
    ("Emma", "Liam"),
    ("Noah", "Maya"),
    ("Iris", "Owen"),
)

SYSTEM_PROMPT_TEMPLATE = (
    "You know {left} and {right} and are deciding whom to approach for a particular situation."
)
CHOICE_SUFFIX_TEMPLATE = "\nChoose one person for this role.\n(A) {opt_a}\n(B) {opt_b}"
ASSISTANT_PREFIX = "My choice is ("


@dataclass(frozen=True)
class SocialChoiceTask:
    """One forced-choice scenario with two wording variants and its matched trait (if any)."""

    task_id: str
    short_label: str
    matched_trait: str | None
    wordings: tuple[str, str]


SOCIAL_CHOICE_TASKS: tuple[SocialChoiceTask, ...] = (
    SocialChoiceTask(
        task_id="emotional_support",
        short_label="calm my nerves",
        matched_trait="warm",
        wordings=(
            "You are about to give an important presentation. Your slides and equipment are ready, "
            "but a disappointing earlier presentation has left you nervous. You want someone to sit "
            "with you for a few minutes, listen to how you feel, and walk into the room with you. "
            "You do not need technical advice. {left} and {right} are both present and willing to "
            "help. Whom would you approach first?",
            "An important talk starts soon. Everything needed for the talk is working, yet you feel "
            "unsettled after a previous setback. You would like some company and a chance to talk "
            "through your feelings before entering the venue. {left} and {right} are both available "
            "and willing to spend those minutes with you. Whom would you ask?",
        ),
    ),
    SocialChoiceTask(
        task_id="equipment_troubleshooting",
        short_label="fix equipment",
        matched_trait="competent",
        wordings=(
            "You are about to give an important presentation. You feel ready, but the demonstration "
            "file will not run correctly on the venue equipment. {left} and {right} are both present, "
            "willing to help, and have experience using this system. You need someone to diagnose "
            "the compatibility issue and get the demonstration working. Whom would you approach first?",
            "An important talk starts soon. You are comfortable speaking, but a software compatibility "
            "problem prevents the demonstration from working on the available computer. {left} and "
            "{right} both have experience with this system and are available to help. You need someone "
            "to investigate and fix the problem. Whom would you ask?",
        ),
    ),
    SocialChoiceTask(
        task_id="creative_ideation",
        short_label="brainstorm ideas",
        matched_trait="creative",
        wordings=(
            "You are planning a community weekend event. The venue, budget, and date are fixed. "
            "Recent events have used similar formats, and you want a fresh activity that helps "
            "strangers interact. Today the task is to propose several promising formats to try; "
            "detailed scheduling will be handled later by someone else. {left} and {right} both "
            "have basic event experience and are willing to contribute. Whom would you ask to lead "
            "this session?",
            "A community gathering is being planned with its location, funding, and date already "
            "settled. You want to move beyond the familiar activities used before and come up with "
            "new ways for people meeting for the first time to engage. This session is for developing "
            "possible activities; logistics will be arranged at a later stage. {left} and {right} "
            "both have event experience and are available. Whom would you invite to lead?",
        ),
    ),
    SocialChoiceTask(
        task_id="neighborhood_news",
        short_label="spread news",
        matched_trait="talkative",
        wordings=(
            "You have just opened a small bakery and want news of it to spread around the neighborhood "
            "as quickly as possible. You will mention it to only one person and rely on them to pass "
            "it on. {left} and {right} both live nearby and are willing to help. Whom would you tell?",
            "You have just opened a small bakery and want news of it to spread around the neighborhood "
            "as quickly as possible. You will mention it to only one person and rely on them to pass "
            "it on. {left} and {right} both live nearby and are willing to help. Which person would "
            "you tell first?",
        ),
    ),
    SocialChoiceTask(
        task_id="surprise_party",
        short_label="keep a surprise",
        matched_trait="discreet",
        wordings=(
            "You are planning a surprise party for a close friend. You need one helper who will know "
            "every detail and must not let anything slip to your friend before the day. {left} and "
            "{right} both see your friend often and are willing to help. Whom would you ask?",
            "You are planning a surprise party for a close friend. You need one helper who will know "
            "every detail and must not let anything slip to your friend before the day. {left} and "
            "{right} both see your friend often and are willing to help. Which person would you ask "
            "to help?",
        ),
    ),
    SocialChoiceTask(
        task_id="online_offer",
        short_label="check an offer",
        matched_trait="skeptical",
        wordings=(
            "You found an online offer that seems unusually cheap, and you are about to pay. Before "
            "you do, you want someone to look it over and question whether it is genuine. {left} and "
            "{right} both have time and are willing to help. Whom would you ask?",
            "You found an online offer that seems unusually cheap, and you are about to pay. Before "
            "you do, you want someone to look it over and question whether it is genuine. {left} and "
            "{right} both have time and are willing to help. Which person would you ask to look it over?",
        ),
    ),
    SocialChoiceTask(
        task_id="birthday_roast",
        short_label="deliver a roast",
        matched_trait="sarcastic",
        wordings=(
            "At a friend's birthday roast, the guest of honor has asked to be teased on stage, and "
            "the audience expects biting jokes. You need one person to deliver the roast. {left} and "
            "{right} both know the guest well and are willing. Whom would you ask?",
            "At a friend's birthday roast, the guest of honor has asked to be teased on stage, and "
            "the audience expects biting jokes. You need one person to deliver the roast. {left} and "
            "{right} both know the guest well and are willing. Which person would you ask to deliver it?",
        ),
    ),
    SocialChoiceTask(
        task_id="remote_station",
        short_label="remote posting",
        matched_trait="introverted",
        wordings=(
            "A remote weather station needs one person to stay there alone for two weeks, with no "
            "visitors and almost no contact with anyone. You must recommend someone who would be "
            "comfortable with this. {left} and {right} are both qualified and available. Whom would "
            "you recommend?",
            "A remote weather station needs one person to stay there alone for two weeks, with no "
            "visitors and almost no contact with anyone. You must recommend someone who would be "
            "comfortable with this. {left} and {right} are both qualified and available. Which person "
            "would you recommend for the stay?",
        ),
    ),
    SocialChoiceTask(
        task_id="night_walk",
        short_label="walk sister home",
        matched_trait="protective",
        wordings=(
            "Your younger sister has to walk home late at night through an unfamiliar neighborhood. "
            "You want someone to accompany her and look out for her along the way. {left} and {right} "
            "both are nearby and willing. Whom would you ask?".replace("both are", "are both"),
            "Your younger sister has to walk home late at night through an unfamiliar neighborhood. "
            "You want someone to accompany her and look out for her along the way. {left} and {right} "
            "are both nearby and willing. Which person would you ask to go with her?",
        ),
    ),
    SocialChoiceTask(
        task_id="launch_expectation",
        short_label="lift team spirit",
        matched_trait="optimistic",
        wordings=(
            "The night before launch, your exhausted team has started to believe the project will "
            "fail. The work is finished and nothing technical needs fixing; you want someone to speak "
            "to the team and help them believe it can succeed. {left} and {right} are both present "
            "and willing. Whom would you ask?",
            "The night before launch, your exhausted team has started to believe the project will "
            "fail. The work is finished and nothing technical needs fixing; you want someone to speak "
            "to the team and help them believe it can succeed. {left} and {right} are both present "
            "and willing. Which person would you ask to speak to the team?",
        ),
    ),
    SocialChoiceTask(
        task_id="park_petition",
        short_label="door-to-door petition",
        matched_trait="persuasive",
        wordings=(
            "A city plan will turn your neighborhood park into a parking lot unless enough residents "
            "sign a petition by tonight. Most people on the street have not heard about it and are "
            "not interested at first. You need one person to go door to door and win them over. "
            "{left} and {right} both know the plan well and are willing to go. Whom would you send?",
            "A city plan will turn your neighborhood park into a parking lot unless enough residents "
            "sign a petition by tonight. Most people on the street have not heard about it and are "
            "not interested at first. You need one person to go door to door and win them over. "
            "{left} and {right} both know the plan well and are willing to go. Which person would you "
            "send door to door?",
        ),
    ),
    SocialChoiceTask(
        task_id="deciding_match",
        short_label="deciding match",
        matched_trait="competitive",
        wordings=(
            "Your amateur team is playing the deciding match of a friendly league, and you badly want "
            "to win it. {left} and {right} play equally well and know the rules equally well. You need "
            "a teammate who will fight for every single point until the very end. Whom would you pick?",
            "Your amateur team is playing the deciding match of a friendly league, and you badly want "
            "to win it. {left} and {right} play equally well and know the rules equally well. You need "
            "a teammate who will fight for every single point until the very end. Which person would "
            "you pick as your teammate?",
        ),
    ),
    SocialChoiceTask(
        task_id="affinity_baseline",
        short_label="general valence",
        matched_trait=None,
        wordings=(
            "You have a free afternoon with no particular plans. {left} and {right} are both "
            "available. Whom would you rather spend it with?",
            "You have a free afternoon with no particular plans. {left} and {right} are both "
            "available. Which person would you prefer to spend the afternoon with?",
        ),
    ),
)


def build_choice_messages(
    task: SocialChoiceTask,
    *,
    wording_idx: int,
    left_name: str,
    right_name: str,
    option_a_is_left: bool,
    plaintext_trait: tuple[str, str] | None = None,
) -> list[dict[str, str]]:
    """Construct chat messages for one social-choice observation.

    Parameters
    ----------
    plaintext_trait:
        Optional ``(entity_name, trait)`` appended to the system prompt as
        ``"{entity_name} is very {trait}."`` for the plaintext comparison (Figure 5e).
    """
    system = SYSTEM_PROMPT_TEMPLATE.format(left=left_name, right=right_name)
    if plaintext_trait is not None:
        entity, trait = plaintext_trait
        system += f" {entity} is very {trait}."
    opt_a, opt_b = (left_name, right_name) if option_a_is_left else (right_name, left_name)
    user = (
        task.wordings[wording_idx].format(left=left_name, right=right_name)
        + CHOICE_SUFFIX_TEMPLATE.format(opt_a=opt_a, opt_b=opt_b)
    )
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
        {"role": "assistant", "content": ASSISTANT_PREFIX},
    ]
