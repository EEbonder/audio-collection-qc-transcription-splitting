from __future__ import annotations

from bisect import bisect_left
from unicodedata import category

from .models import SentenceCandidate, Utterance, WordToken

STRONG_SENTENCE_PUNCTUATION = set(".!?。！？")
WEAK_SENTENCE_PUNCTUATION = set(";；")


def sentences_from_utterance(utterance: Utterance) -> list[SentenceCandidate]:
    text = _squash_spaces(utterance.text)
    words = _valid_words(utterance.words)
    if not text:
        return []
    if not words:
        return [
            SentenceCandidate(
                text=text,
                start_ms=utterance.start_ms,
                end_ms=utterance.end_ms,
                boundary_type="utterance",
                words=[],
            )
        ]

    norm_end_positions = _word_norm_end_positions(words)
    boundaries = _sentence_boundaries(text)
    if not boundaries:
        return [
            SentenceCandidate(
                text=text,
                start_ms=words[0].start_ms,
                end_ms=words[-1].end_ms,
                boundary_type="utterance",
                words=words,
            )
        ]

    sentences: list[SentenceCandidate] = []
    previous_char_end = 0
    previous_word_end = 0
    for boundary in boundaries:
        word_end = _word_index_for_norm_count(norm_end_positions, boundary.norm_count)
        if word_end < previous_word_end:
            continue
        sentence_text = _squash_spaces(text[previous_char_end : boundary.char_end]).strip()
        sentence_words = words[previous_word_end : word_end + 1]
        if sentence_text and sentence_words:
            sentences.append(
                SentenceCandidate(
                    text=sentence_text,
                    start_ms=sentence_words[0].start_ms,
                    end_ms=sentence_words[-1].end_ms,
                    boundary_type=boundary.boundary_type,
                    words=sentence_words,
                )
            )
        previous_char_end = boundary.char_end
        previous_word_end = word_end + 1

    trailing_text = _squash_spaces(text[previous_char_end:]).strip()
    if trailing_text and previous_word_end < len(words):
        trailing_words = words[previous_word_end:]
        sentences.append(
            SentenceCandidate(
                text=trailing_text,
                start_ms=trailing_words[0].start_ms,
                end_ms=trailing_words[-1].end_ms,
                boundary_type="utterance",
                words=trailing_words,
            )
        )
    return sentences


def utterances_to_sentences(utterances: list[Utterance]) -> list[SentenceCandidate]:
    sentences: list[SentenceCandidate] = []
    for utterance in utterances:
        sentences.extend(sentences_from_utterance(utterance))
    return sentences


class _Boundary:
    __slots__ = ("char_end", "norm_count", "boundary_type")

    def __init__(self, char_end: int, norm_count: int, boundary_type: str) -> None:
        self.char_end = char_end
        self.norm_count = norm_count
        self.boundary_type = boundary_type


def _sentence_boundaries(text: str) -> list[_Boundary]:
    boundaries: list[_Boundary] = []
    norm_count = 0
    for index, char in enumerate(text):
        if _normalizable(char):
            norm_count += 1
        if char in STRONG_SENTENCE_PUNCTUATION:
            boundaries.append(_Boundary(index + 1, norm_count, "strong_punctuation"))
        elif char in WEAK_SENTENCE_PUNCTUATION:
            boundaries.append(_Boundary(index + 1, norm_count, "weak_punctuation"))
    return boundaries


def _word_norm_end_positions(words: list[WordToken]) -> list[int]:
    positions: list[int] = []
    total = 0
    for word in words:
        total += len(_normalize_text(word.text))
        positions.append(total)
    return positions


def _word_index_for_norm_count(norm_end_positions: list[int], norm_count: int) -> int:
    index = bisect_left(norm_end_positions, norm_count)
    return min(max(index, 0), len(norm_end_positions) - 1)


def _normalize_text(text: str) -> str:
    return "".join(char.lower() for char in text if _normalizable(char))


def _normalizable(char: str) -> bool:
    if char == "_":
        return True
    return char.isalnum() or category(char).startswith("L")


def _valid_words(words: list[WordToken]) -> list[WordToken]:
    return [word for word in words if word.text.strip() and word.end_ms >= word.start_ms]


def _squash_spaces(text: str) -> str:
    return " ".join(text.strip().split())
