from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True, slots=True)
class DeepSeekLanguageVerdict:
    target_language_match: bool | None
    confidence: float
    observed_language: str
    reason: str
    warnings: list[str]


@dataclass(frozen=True, slots=True)
class QualityStatus:
    status: str
    reason: str
    confidence: float
    observed_languages: list[str]
    warnings: list[str]


def parse_deepseek_verdict(content: str) -> DeepSeekLanguageVerdict:
    try:
        payload = _loads_json_object(content)
    except ValueError as exc:
        return DeepSeekLanguageVerdict(
            target_language_match=None,
            confidence=0.0,
            observed_language="unknown",
            reason=f"DeepSeek response is not valid JSON: {exc}",
            warnings=[],
        )
    warnings = payload.get("warnings") or []
    if isinstance(warnings, str):
        warnings = [warnings]
    return DeepSeekLanguageVerdict(
        target_language_match=_optional_bool(payload.get("target_language_match")),
        confidence=_bounded_float(payload.get("confidence"), default=0.0),
        observed_language=str(payload.get("observed_language") or "unknown"),
        reason=str(payload.get("reason") or ""),
        warnings=[str(item) for item in warnings if str(item).strip()],
    )


def decide_quality_status(
    expected_language: str,
    verdicts: list[DeepSeekLanguageVerdict],
    min_effective_sample_count: int = 3,
    reject_confidence_threshold: float = 0.75,
    accept_confidence_threshold: float = 0.70,
    majority_threshold: float = 0.60,
    min_match_count: int | None = None,
    min_match_ratio: float | None = None,
) -> QualityStatus:
    effective = [verdict for verdict in verdicts if verdict.target_language_match is not None and not _is_no_language(verdict)]
    warnings = sorted({warning for verdict in verdicts for warning in verdict.warnings})
    observed = sorted({verdict.observed_language for verdict in verdicts if verdict.observed_language})
    mismatches = [
        verdict
        for verdict in effective
        if verdict.target_language_match is False and verdict.confidence >= reject_confidence_threshold
    ]

    if len(effective) < min_effective_sample_count:
        return QualityStatus("review", "too_few_effective_samples", _mean_confidence(effective), observed, warnings)

    matches = [verdict for verdict in effective if verdict.target_language_match is True]
    mismatch_ratio = len(mismatches) / len(effective)
    if mismatch_ratio >= majority_threshold:
        return QualityStatus("rejected", "language_mismatch", _mean_confidence(effective), observed, warnings)

    match_ratio = len(matches) / len(effective)
    required_match_count = min_match_count if min_match_count is not None else 0
    required_match_ratio = min_match_ratio if min_match_ratio is not None else majority_threshold
    if (
        len(matches) >= required_match_count
        and match_ratio >= required_match_ratio
        and _mean_confidence(matches) >= accept_confidence_threshold
    ):
        return QualityStatus("accepted", "language_match", _mean_confidence(matches), observed, warnings)

    return QualityStatus("review", "low_language_confidence", _mean_confidence(effective), observed, warnings)


def build_language_prompt(expected_language: str, transcript: str) -> list[dict[str, str]]:
    system = (
        "You are a strict language quality checker for speech dataset construction. "
        "Only reject language mismatch. Meeting/domain mismatch should be warning only."
    )
    user = f"""
Expected language code: {expected_language}

Transcript:
{transcript[:5000]}

Return only JSON with this schema:
{{
  "target_language_match": true | false,
  "confidence": 0.0-1.0,
  "observed_language": "short language name",
  "reason": "brief reason",
  "warnings": ["optional meeting/domain risk only"]
}}
""".strip()
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def _loads_json_object(content: str) -> dict[str, Any]:
    text = content.strip()
    if text.startswith("```"):
        text = text.strip("`")
        if text.lower().startswith("json"):
            text = text[4:].strip()
    try:
        payload = json.loads(text)
    except json.JSONDecodeError:
        start = text.find("{")
        end = text.rfind("}")
        if start < 0 or end <= start:
            raise
        payload = json.loads(text[start : end + 1])
    if not isinstance(payload, dict):
        raise ValueError("top-level value is not an object")
    return payload


def _optional_bool(value: Any) -> bool | None:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in {"true", "yes", "1"}:
            return True
        if normalized in {"false", "no", "0"}:
            return False
    return None


def _bounded_float(value: Any, default: float) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return default
    return max(0.0, min(1.0, number))


def _mean_confidence(verdicts: list[DeepSeekLanguageVerdict]) -> float:
    if not verdicts:
        return 0.0
    return round(sum(verdict.confidence for verdict in verdicts) / len(verdicts), 4)


def _is_no_language(verdict: DeepSeekLanguageVerdict) -> bool:
    observed = verdict.observed_language.strip().lower()
    reason = verdict.reason.strip().lower()
    return observed in {"", "none", "unknown", "no language", "n/a"} and (
        "empty" in reason or "no language" in reason or "no speech" in reason or "no text" in reason
    )
