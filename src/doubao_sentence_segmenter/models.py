from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(slots=True)
class WordToken:
    text: str
    start_ms: int
    end_ms: int
    confidence: float | None = None


@dataclass(slots=True)
class Utterance:
    text: str
    start_ms: int
    end_ms: int
    words: list[WordToken] = field(default_factory=list)


@dataclass(slots=True)
class SentenceCandidate:
    text: str
    start_ms: int
    end_ms: int
    boundary_type: str
    words: list[WordToken] = field(default_factory=list)

    @property
    def duration_ms(self) -> int:
        return max(0, self.end_ms - self.start_ms)


@dataclass(slots=True)
class AudioSegmentPlan:
    segment_id: str
    text: str
    start_ms: int
    end_ms: int
    boundary_type: str
    cut_reason: str
    words: list[WordToken] = field(default_factory=list)
    flags: dict[str, object] = field(default_factory=dict)

    @property
    def duration_ms(self) -> int:
        return max(0, self.end_ms - self.start_ms)
