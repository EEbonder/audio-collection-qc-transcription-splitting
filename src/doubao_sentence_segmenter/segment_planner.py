from __future__ import annotations

from .config import SegmentationConfig
from .models import AudioSegmentPlan, SentenceCandidate, WordToken


def plan_segments(
    sentences: list[SentenceCandidate],
    config: SegmentationConfig,
) -> list[AudioSegmentPlan]:
    pieces: list[AudioSegmentPlan] = []
    for sentence in sentences:
        if sentence.duration_ms > config.long_sentence_threshold_ms:
            pieces.extend(_split_long_sentence(sentence, config))
        else:
            pieces.append(_segment_from_sentence(sentence, "sentence_boundary", {}))
    merged = _merge_short_segments(pieces, config)
    return _renumber(merged)


def _split_long_sentence(
    sentence: SentenceCandidate,
    config: SegmentationConfig,
) -> list[AudioSegmentPlan]:
    words = sentence.words
    if not words:
        return [_segment_from_sentence(sentence, "fallback_long_sentence", {"fallback": True})]

    groups = _split_words_on_pauses(words, config.weak_pause_boundary_ms)
    if len(groups) == 1:
        groups = _split_words_by_target_duration(words, config.fallback_target_ms, config.max_merged_duration_ms)

    plans: list[AudioSegmentPlan] = []
    for group in groups:
        if not group:
            continue
        plans.append(
            AudioSegmentPlan(
                segment_id="",
                text=_join_word_text(group),
                start_ms=group[0].start_ms,
                end_ms=group[-1].end_ms,
                boundary_type="fallback_pause",
                cut_reason="fallback_long_sentence",
                words=group,
                flags={"fallback": True},
            )
        )
    return plans


def _split_words_on_pauses(words: list[WordToken], min_pause_ms: int) -> list[list[WordToken]]:
    groups: list[list[WordToken]] = []
    current: list[WordToken] = [words[0]]
    for previous, word in zip(words, words[1:]):
        gap = word.start_ms - previous.end_ms
        if gap >= min_pause_ms:
            groups.append(current)
            current = [word]
        else:
            current.append(word)
    groups.append(current)
    return groups


def _split_words_by_target_duration(
    words: list[WordToken],
    target_ms: int,
    max_duration_ms: int,
) -> list[list[WordToken]]:
    groups: list[list[WordToken]] = []
    current: list[WordToken] = []
    for word in words:
        if not current:
            current.append(word)
            continue
        duration_if_added = word.end_ms - current[0].start_ms
        if current and duration_if_added > max_duration_ms:
            groups.append(current)
            current = [word]
        elif duration_if_added >= target_ms:
            current.append(word)
            groups.append(current)
            current = []
        else:
            current.append(word)
    if current:
        groups.append(current)
    return groups


def _merge_short_segments(
    segments: list[AudioSegmentPlan],
    config: SegmentationConfig,
) -> list[AudioSegmentPlan]:
    merged: list[AudioSegmentPlan] = []
    index = 0
    while index < len(segments):
        current = segments[index]
        items = [current]
        index += 1
        while index < len(segments) and _can_merge(items, segments[index], config):
            items.append(segments[index])
            index += 1
        merged.append(_combine_items(items))
    return merged


def _can_merge(
    items: list[AudioSegmentPlan],
    next_item: AudioSegmentPlan,
    config: SegmentationConfig,
) -> bool:
    if len(items) >= config.max_sentences_per_segment:
        return False
    if any(item.flags.get("fallback") for item in items) or next_item.flags.get("fallback"):
        return False
    gap_ms = next_item.start_ms - items[-1].end_ms
    if gap_ms >= config.pause_sentence_boundary_ms:
        return False
    combined_duration = next_item.end_ms - items[0].start_ms
    if combined_duration > config.max_merged_duration_ms:
        return False
    current_duration = items[-1].duration_ms
    combined_text = " ".join(item.text for item in items)
    if current_duration < config.short_sentence_merge_threshold_ms:
        return True
    return len(combined_text) < 20 and gap_ms <= config.merge_pause_threshold_ms


def _combine_items(items: list[AudioSegmentPlan]) -> AudioSegmentPlan:
    if len(items) == 1:
        return items[0]
    words: list[WordToken] = []
    for item in items:
        words.extend(item.words)
    return AudioSegmentPlan(
        segment_id="",
        text=" ".join(item.text for item in items).strip(),
        start_ms=items[0].start_ms,
        end_ms=items[-1].end_ms,
        boundary_type=items[-1].boundary_type,
        cut_reason="merged_short_sentence",
        words=words,
        flags={"merged_sentence_count": len(items)},
    )


def _segment_from_sentence(
    sentence: SentenceCandidate,
    cut_reason: str,
    flags: dict[str, object],
) -> AudioSegmentPlan:
    return AudioSegmentPlan(
        segment_id="",
        text=sentence.text,
        start_ms=sentence.start_ms,
        end_ms=sentence.end_ms,
        boundary_type=sentence.boundary_type,
        cut_reason=cut_reason,
        words=sentence.words,
        flags=flags,
    )


def _renumber(segments: list[AudioSegmentPlan]) -> list[AudioSegmentPlan]:
    for index, segment in enumerate(segments, start=1):
        segment.segment_id = f"segment_{index:05d}"
    return segments


def _join_word_text(words: list[WordToken]) -> str:
    if all(_is_cjk_word(word.text) for word in words):
        return "".join(word.text for word in words)
    return " ".join(word.text for word in words)


def _is_cjk_word(text: str) -> bool:
    return all("\u4e00" <= char <= "\u9fff" for char in text.strip())
