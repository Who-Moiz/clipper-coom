"""Community Guidelines pre-publish safety assessment for TikTok & Instagram Reels."""

from __future__ import annotations

import re
from collections.abc import Sequence
from typing import Any

# Severity tiering:
# - "blocked": severe hate speech/slurs, self-harm, or >= 3 triggered risk categories.
# - "needs_review": graphic violence/gunfights, drugs/illegal acts, mature NPC scenes, or heavy profanity.
# - "safe": zero risk triggers matched.
_RULE_SETS: tuple[tuple[str, str, re.Pattern[str]], ...] = (
    (
        "hate_speech",
        "blocked",
        re.compile(
            r"\b("
            r"nigg(?:er|ers|a|as)|fagg(?:ot|ots)|fag(?:s)?|retard(?:ed|s)?|tranny|trannies|"
            r"kike(?:s)?|spic(?:s)?|chink(?:s)?|wetback(?:s)?|dyke(?:s)?|cunt(?:s)?"
            r")\b",
            re.IGNORECASE,
        ),
    ),
    (
        "self_harm",
        "blocked",
        re.compile(r"\b(suicid(?:e|al)|self[-\s]?harm|kill\s+myself|kms)\b", re.IGNORECASE),
    ),
    (
        "violence",
        "needs_review",
        re.compile(
            r"\b("
            r"firefight(?:s)?|gunpoint|shoot(?:ing|s|out|outs)?|gunshot(?:s)?|gunfire|"
            r"kill(?:s|ed|ing|er|ers)?|blood(?:y|bath)?|gore|gory|"
            r"murder(?:s|ed|ing)?|behead(?:ed|ing)?|torture(?:d|s|ing)?"
            r")\b",
            re.IGNORECASE,
        ),
    ),
    (
        "drugs",
        "needs_review",
        re.compile(
            r"\b("
            r"cocaine|coke|heroin|meth(?:amphetamine)?|fentanyl|drug(?:s|ged)?|"
            r"overdose(?:d|s)?|crackhouse|traffick(?:ing|er)?"
            r")\b",
            re.IGNORECASE,
        ),
    ),
    (
        "mature_npc",
        "needs_review",
        re.compile(
            r"\b("
            r"npc(?:s)?|strip(?:ping|per|pers)?|strip\s+club|nude(?:s)?|nudity|naked|"
            r"wild\s+scene(?:s)?|nsfw|porn(?:ography)?|lap\s+dance"
            r")\b",
            re.IGNORECASE,
        ),
    ),
    (
        "profanity",
        "needs_review",
        re.compile(
            r"(?:\b("
            r"fuck(?:ing|ed|er|ers|s)?|motherfuck(?:er|ing|ers)?|"
            r"shit(?:ting|ty|s)?|bullshit|bitch(?:es|ing|y)?|"
            r"asshole(?:s)?|whore(?:s)?|slut(?:s)?|bastard(?:s)?"
            r")\b|(?<!\w)(?:f\*+(?:k|s|ing|ed|er)?|s\*+(?:t|s|ing|ed)?|b\*+(?:h|es|s)?)(?!\w))",
            re.IGNORECASE,
        ),
    ),
)


def assess_clip_safety(
    title: str = "",
    caption: str = "",
    transcript: str = "",
    tags: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Screen clip text & metadata against high-risk TikTok/Instagram enforcement triggers."""
    tag_text = " ".join(str(t).lstrip("#").strip() for t in (tags or ()) if str(t).strip())
    corpus = "\n".join(
        part.strip()
        for part in (str(title or ""), str(caption or ""), str(transcript or ""), tag_text)
        if str(part or "").strip()
    )
    if not corpus:
        return {"safety_status": "safe", "safety_flags": []}

    flags: list[str] = []
    seen_flags: set[str] = set()
    triggered_categories: set[str] = set()
    has_blocked_category = False

    for category, severity, pattern in _RULE_SETS:
        for match in pattern.finditer(corpus):
            matched_raw = re.sub(r"\s+", " ", match.group(0).strip().lower())
            if not matched_raw:
                continue
            triggered_categories.add(category)
            if severity == "blocked":
                has_blocked_category = True
            flag_token = f"{category}:{matched_raw}"
            if flag_token not in seen_flags:
                seen_flags.add(flag_token)
                flags.append(flag_token)

    if has_blocked_category or len(triggered_categories) >= 3:
        safety_status = "blocked"
    elif flags:
        safety_status = "needs_review"
    else:
        safety_status = "safe"

    return {
        "safety_status": safety_status,
        "safety_flags": flags,
    }
