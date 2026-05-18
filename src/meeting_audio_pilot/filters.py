from __future__ import annotations

import re
from dataclasses import dataclass
from enum import Enum

from rapidfuzz import fuzz

from meeting_audio_pilot.models import SourceCandidate

REJECT_TERMS = (
    "课程",
    "速成",
    "培训",
    "实操",
    "剪辑",
    "精华",
    "reaction",
    "dub",
    "配音",
    "搬运",
)

NOISE_WORDS = (
    "full session",
    "session",
    "完整版",
    "完整回放",
    "回放",
    "official",
)


class PrefilterAction(str, Enum):
    ACCEPT = "accept"
    DOWNGRADE = "downgrade"
    REJECT = "reject"


@dataclass(slots=True)
class PrefilterResult:
    action: PrefilterAction
    reasons: list[str]


def candidate_prefilter(candidate: SourceCandidate) -> PrefilterResult:
    reasons: list[str] = []
    if candidate.duration_sec < 35 * 60:
        reasons.append("duration_lt_35m")
    haystack = f"{candidate.title} {candidate.description}".lower()
    for term in REJECT_TERMS:
        if term.lower() in haystack:
            reasons.append(f"matched_reject_term:{term}")
    if reasons:
        return PrefilterResult(action=PrefilterAction.REJECT, reasons=reasons)
    return PrefilterResult(action=PrefilterAction.ACCEPT, reasons=["passed_prefilter"])


def build_duplicate_key(title: str) -> str:
    normalized = title.lower()
    normalized = re.sub(r"[|:,\-_/()\[\]]+", " ", normalized)
    for noise in NOISE_WORDS:
        normalized = normalized.replace(noise, " ")
    normalized = re.sub(r"\s+", " ", normalized).strip()
    tokens = sorted(normalized.split())
    return " ".join(tokens)


def near_duplicate_ratio(left_title: str, right_title: str) -> float:
    return float(fuzz.token_sort_ratio(left_title, right_title))

