from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass(slots=True)
class SegmentationConfig:
    sample_rate: int = 16000
    channels: int = 1
    pause_sentence_boundary_ms: int = 1500
    weak_pause_boundary_ms: int = 600
    merge_pause_threshold_ms: int = 1000
    short_sentence_merge_threshold_ms: int = 8000
    max_merged_duration_ms: int = 24000
    long_sentence_threshold_ms: int = 45000
    fallback_target_ms: int = 24000
    max_sentences_per_segment: int = 3

    def to_summary_parameters(self) -> dict[str, int | float]:
        data = asdict(self)
        summary: dict[str, int | float] = {}
        for key, value in data.items():
            if key.endswith("_ms"):
                summary[key.removesuffix("_ms") + "_sec"] = round(value / 1000, 3)
            else:
                summary[key] = value
        return summary
