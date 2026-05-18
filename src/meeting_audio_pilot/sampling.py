from __future__ import annotations

from dataclasses import dataclass


@dataclass(slots=True)
class SpeechInterval:
    start_sec: int
    end_sec: int

    @property
    def duration_sec(self) -> int:
        return max(0, self.end_sec - self.start_sec)


@dataclass(slots=True)
class SamplePlanItem:
    offset_sec: int
    duration_sec: int
    position: str


def build_stratified_sample_plan(
    intervals: list[SpeechInterval], sample_duration_sec: int = 20
) -> list[SamplePlanItem]:
    if not intervals:
        return []

    min_start = min(interval.start_sec for interval in intervals)
    max_end = max(interval.end_sec for interval in intervals)
    if max_end <= min_start:
        return []

    total_span = max_end - min_start
    head_offsets = _section_offsets(min_start, min(min_start + 180, max_end), 2, sample_duration_sec)
    tail_offsets = _section_offsets(max(max_end - 180, min_start), max_end, 2, sample_duration_sec)
    core_offsets = _section_offsets(min_start, max_end, 11, sample_duration_sec)

    plan = [SamplePlanItem(offset, sample_duration_sec, "head") for offset in head_offsets]
    plan.extend(SamplePlanItem(offset, sample_duration_sec, "core") for offset in core_offsets)
    plan.extend(SamplePlanItem(offset, sample_duration_sec, "tail") for offset in tail_offsets)

    max_offset = max(min_start, max_end - sample_duration_sec)
    for item in plan:
        item.offset_sec = min(max(item.offset_sec, min_start), max_offset)

    if len(plan) != 15:
        raise AssertionError("sample plan must contain 15 items")
    return plan


def _section_offsets(start: int, end: int, count: int, duration: int) -> list[int]:
    if count <= 0:
        return []
    usable_end = max(start, end - duration)
    span = max(usable_end - start, 0)
    if count == 1:
        return [start]
    if span == 0:
        return [start for _ in range(count)]
    step = span / (count - 1)
    return [int(round(start + step * idx)) for idx in range(count)]

