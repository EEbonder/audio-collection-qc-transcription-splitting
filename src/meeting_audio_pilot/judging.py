from __future__ import annotations

import re
from collections import Counter

from meeting_audio_pilot.models import AssetDecision, GuardrailedJudgment, SampleRecord


def sanitize_sample_judgment(
    data: dict,
    transcript: str,
    target_language: str,
) -> GuardrailedJudgment:
    label = str(data["label"])
    confidence = float(data["confidence"])
    notes = str(data.get("notes", ""))
    is_target_language = bool(data["is_target_language"])
    is_boilerplate = bool(data["is_boilerplate"])
    is_meeting_speech = bool(data["is_meeting_speech"])

    reasons: list[str] = []
    contains_cjk = bool(re.search(r"[\u4e00-\u9fff]", transcript))
    ascii_words = re.findall(r"[a-zA-Z]{2,}", transcript)

    if target_language == "en-US" and contains_cjk and confidence >= 0.9 and is_target_language:
        reasons.append("cross_script_mismatch")
    if target_language == "zh-CN" and ascii_words and len(ascii_words) >= 4 and confidence >= 0.9 and is_target_language:
        reasons.append("cross_script_mismatch")
    if not transcript.strip() and label != "NS":
        reasons.append("empty_transcript_non_ns")

    return GuardrailedJudgment(
        label=label,
        confidence=confidence,
        is_target_language=is_target_language,
        is_boilerplate=is_boilerplate,
        is_meeting_speech=is_meeting_speech,
        notes=notes,
        needs_review=bool(reasons),
        guardrail_reasons=reasons,
    )


def aggregate_asset_decision(samples: list[SampleRecord], llm_asset_decision: str) -> AssetDecision:
    usable = [sample for sample in samples if sample.deepseek_label != "NS"]
    core = [sample for sample in samples if sample.position == "core"]
    counts = Counter(sample.deepseek_label for sample in samples)
    core_counts = Counter(sample.deepseek_label for sample in core)

    reasons: list[str] = []
    decision = "review"
    summary = {
        "usable": len(usable),
        "core_t": core_counts.get("T", 0),
        "core_nt": core_counts.get("NT", 0),
        "core_m": core_counts.get("M", 0),
        "all_nt": counts.get("NT", 0),
    }

    if core_counts.get("NT", 0) >= 2:
        reasons.append("core_nt_ge_2")
        decision = "reject"
    elif (
        len(usable) >= 12
        and core_counts.get("T", 0) >= 10
        and core_counts.get("NT", 0) == 0
        and core_counts.get("M", 0) <= 1
        and _boundary_nt_is_boilerplate(samples)
        and llm_asset_decision == "accept"
    ):
        reasons.append("threshold_passed")
        decision = "accept"
    else:
        reasons.append("needs_review")

    return AssetDecision(decision=decision, reasons=reasons, threshold_summary=summary)


def _boundary_nt_is_boilerplate(samples: list[SampleRecord]) -> bool:
    nt_samples = [sample for sample in samples if sample.deepseek_label == "NT"]
    if len(nt_samples) > 1:
        return False
    if not nt_samples:
        return True
    sample = nt_samples[0]
    return sample.position in {"head", "tail"} and sample.deepseek_is_boilerplate

