from __future__ import annotations

from meeting_audio_pilot.judging import aggregate_asset_decision, sanitize_sample_judgment
from meeting_audio_pilot.models import AssetDecision, SampleRecord


def classify_samples_and_decide(
    samples: list[SampleRecord],
    judge_client,
    target_language: str,
    domain: str,
) -> tuple[AssetDecision, list[SampleRecord]]:
    judged_samples: list[SampleRecord] = []
    for sample in samples:
        try:
            raw = judge_client.classify_sample(
                target_language=target_language,
                domain=domain,
                sample_position=sample.position,
                transcript_1=sample.transcript_1,
                transcript_2=sample.transcript_2,
                lid_lang=sample.lid_lang,
                duration_sec=sample.duration_sec,
            )
            judgment = sanitize_sample_judgment(
                data=raw,
                transcript=sample.transcript_1 or sample.transcript_2,
                target_language=target_language,
            )
            sample.deepseek_label = judgment.label
            sample.deepseek_confidence = judgment.confidence
            sample.deepseek_is_boilerplate = judgment.is_boilerplate
            sample.deepseek_is_meeting_speech = judgment.is_meeting_speech
            sample.needs_review = judgment.needs_review
            sample.guardrail_reasons = judgment.guardrail_reasons
        except Exception as exc:
            sample.deepseek_label = "M"
            sample.deepseek_confidence = 0.0
            sample.deepseek_is_boilerplate = False
            sample.deepseek_is_meeting_speech = True
            sample.needs_review = True
            sample.guardrail_reasons = [f"judge_error:{type(exc).__name__}"]
            judged_samples.append(sample)
            return AssetDecision(
                decision="review",
                reasons=["sample_judgment_error"],
                threshold_summary={
                    "usable": 0,
                    "core_t": 0,
                    "core_nt": 0,
                    "core_m": 0,
                    "all_nt": 0,
                },
            ), _mark_remaining_samples_for_review(samples=judged_samples + samples[len(judged_samples) + 1 :])
        judged_samples.append(sample)

    summary = [
        {
            "sample_id": sample.sample_id,
            "position": sample.position,
            "label": sample.deepseek_label,
            "confidence": sample.deepseek_confidence,
            "lid_lang": sample.lid_lang,
            "is_boilerplate": sample.deepseek_is_boilerplate,
            "needs_review": sample.needs_review,
        }
        for sample in judged_samples
    ]
    try:
        llm_asset = judge_client.classify_asset(
            sample_summaries=summary,
            target_language=target_language,
            domain=domain,
        )
        decision = aggregate_asset_decision(judged_samples, llm_asset_decision=llm_asset["decision"])
    except Exception as exc:
        for sample in judged_samples:
            sample.needs_review = True
            sample.guardrail_reasons.append(f"asset_judge_error:{type(exc).__name__}")
        decision = AssetDecision(
            decision="review",
            reasons=["asset_judgment_error"],
            threshold_summary={
                "usable": len([sample for sample in judged_samples if sample.deepseek_label != "NS"]),
                "core_t": len([sample for sample in judged_samples if sample.position == "core" and sample.deepseek_label == "T"]),
                "core_nt": len([sample for sample in judged_samples if sample.position == "core" and sample.deepseek_label == "NT"]),
                "core_m": len([sample for sample in judged_samples if sample.position == "core" and sample.deepseek_label == "M"]),
                "all_nt": len([sample for sample in judged_samples if sample.deepseek_label == "NT"]),
            },
        )
    return decision, judged_samples


def _mark_remaining_samples_for_review(samples: list[SampleRecord]) -> list[SampleRecord]:
    for sample in samples:
        if not sample.deepseek_label:
            sample.deepseek_label = "M"
            sample.deepseek_confidence = 0.0
            sample.deepseek_is_boilerplate = False
            sample.deepseek_is_meeting_speech = True
        sample.needs_review = True
        if "judge_error:TimeoutError" not in sample.guardrail_reasons and not any(
            reason.startswith("judge_error:") for reason in sample.guardrail_reasons
        ):
            sample.guardrail_reasons.append("judge_error:UpstreamFailure")
    return samples
