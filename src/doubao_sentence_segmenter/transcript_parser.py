from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .models import Utterance, WordToken


def load_transcript(path: str | Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def parse_doubao_utterances(payload: dict[str, Any]) -> list[Utterance]:
    result = _first_mapping(payload, "result") or payload
    utterances_data = (
        _first_list(result, "utterances")
        or _first_list(result, "utterance")
        or _first_list(payload, "utterances")
        or []
    )
    if utterances_data:
        return [_parse_utterance(item) for item in utterances_data if isinstance(item, dict)]

    text = str(result.get("text") or payload.get("text") or "").strip()
    words = _parse_words(_first_list(result, "words") or _first_list(payload, "words") or [])
    if not text and words:
        text = " ".join(word.text for word in words)
    if not text:
        return []
    start_ms = words[0].start_ms if words else _int_field(result, "start_time", "start_ms", default=0)
    end_ms = words[-1].end_ms if words else _int_field(result, "end_time", "end_ms", default=start_ms)
    return [Utterance(text=text, start_ms=start_ms, end_ms=end_ms, words=words)]


def _parse_utterance(data: dict[str, Any]) -> Utterance:
    words = _parse_words(_first_list(data, "words") or [])
    start_ms = _int_field(data, "start_time", "start_ms", "start", default=words[0].start_ms if words else 0)
    end_ms = _int_field(data, "end_time", "end_ms", "end", default=words[-1].end_ms if words else start_ms)
    text = str(data.get("text") or data.get("utterance") or "").strip()
    if not text and words:
        text = " ".join(word.text for word in words)
    return Utterance(text=text, start_ms=start_ms, end_ms=end_ms, words=words)


def _parse_words(items: list[Any]) -> list[WordToken]:
    words: list[WordToken] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        text = str(item.get("text") or item.get("word") or "").strip()
        if not text:
            continue
        start_ms = _int_field(item, "start_time", "start_ms", "start", default=0)
        end_ms = _int_field(item, "end_time", "end_ms", "end", default=start_ms)
        confidence = item.get("confidence")
        words.append(
            WordToken(
                text=text,
                start_ms=start_ms,
                end_ms=end_ms,
                confidence=float(confidence) if confidence is not None else None,
            )
        )
    return words


def _first_mapping(data: dict[str, Any], key: str) -> dict[str, Any] | None:
    value = data.get(key)
    return value if isinstance(value, dict) else None


def _first_list(data: dict[str, Any], key: str) -> list[Any] | None:
    value = data.get(key)
    return value if isinstance(value, list) else None


def _int_field(data: dict[str, Any], *keys: str, default: int = 0) -> int:
    for key in keys:
        value = data.get(key)
        if value is None:
            continue
        try:
            return int(round(float(value)))
        except (TypeError, ValueError):
            continue
    return default
