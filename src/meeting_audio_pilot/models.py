from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(slots=True)
class SourceCandidate:
    bucket_id: str
    platform: str
    source_url: str
    video_id_or_bvid: str
    title: str
    uploader: str
    duration_sec: int
    domain: str
    language_target: str
    meeting_type: str
    description: str = ""
    shortlist_source: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class SampleRecord:
    sample_id: str
    offset_sec: int
    position: str
    duration_sec: int
    transcript_1: str
    transcript_2: str
    lid_lang: str
    deepseek_label: str
    deepseek_confidence: float
    deepseek_is_boilerplate: bool
    deepseek_is_meeting_speech: bool
    needs_review: bool
    guardrail_reasons: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class AssetRecord:
    bucket_id: str
    platform: str
    source_url: str
    video_id_or_bvid: str
    title: str
    uploader: str
    duration_sec: int
    domain: str
    language_target: str
    meeting_type: str
    decision: str
    decision_reason: str
    purity_summary: str
    local_audio_path: str
    audio_sha256: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class AssetDecision:
    decision: str
    reasons: list[str]
    threshold_summary: dict[str, Any]


@dataclass(slots=True)
class GuardrailedJudgment:
    label: str
    confidence: float
    is_target_language: bool
    is_boilerplate: bool
    is_meeting_speech: bool
    notes: str
    needs_review: bool
    guardrail_reasons: list[str]

