from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Any, Callable

from .audio_windows import (
    TimeWindow,
    choose_sample_windows,
    estimate_cloud_seconds,
    export_window_wav,
    read_audio_info,
    safe_stem,
    write_json,
)
from .deepseek_client import DeepSeekClient
from .doubao_adapter import describe_doubao_auth, resolve_ffmpeg, transcribe_recording_file_flash
from .env import load_project_dotenv
from .language_qc import DeepSeekLanguageVerdict, decide_quality_status
from .manifest import AudioManifestRow, apply_language_overrides, discover_audio_files, write_jsonl
from .reports import write_report_bundle


def run_quality_check(
    audio_dir: str | Path,
    output_dir: str | Path,
    dry_run: bool = True,
    sample_count: int = 12,
    sample_sec: float = 20.0,
    seed: int = 20260507,
    limit_files: set[str] | None = None,
    progress: Callable[[str], None] | None = None,
    language_overrides: dict[str, str] | None = None,
    min_match_count: int | None = None,
    min_match_ratio: float | None = None,
    min_effective_sample_count: int = 3,
    reject_confidence_threshold: float = 0.75,
    accept_confidence_threshold: float = 0.70,
    mismatch_reject_ratio: float = 0.60,
) -> dict[str, Any]:
    load_project_dotenv(override=True)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)

    candidates = discover_audio_files(audio_dir)
    if limit_files:
        wanted = {Path(item).name for item in limit_files} | set(limit_files)
        candidates = [row for row in candidates if Path(row.audio_path).name in wanted or row.audio_path in wanted]
    candidates = apply_language_overrides(candidates, language_overrides)
    _progress(progress, f"质检候选文件数：{len(candidates)}")

    deepseek = None if dry_run else DeepSeekClient()
    ffmpeg_bin = "" if dry_run else resolve_ffmpeg()
    if not dry_run:
        auth_summary = describe_doubao_auth()
        _progress(
            progress,
            "豆包质检抽样认证："
            f"{auth_summary['auth_mode']}，凭证来源={auth_summary['credential_source']}，"
            f"env={auth_summary['project_env_path']}",
        )
    report_rows: list[dict[str, Any]] = []
    accepted: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []
    planned: list[dict[str, Any]] = []

    for file_index, row in enumerate(candidates, start=1):
        _progress(progress, f"质检文件 {file_index}/{len(candidates)}：{Path(row.audio_path).name}，语言={row.language}")
        result = _process_one(
            row,
            output,
            dry_run,
            sample_count,
            sample_sec,
            seed,
            deepseek,
            ffmpeg_bin,
            progress,
            min_match_count,
            min_match_ratio,
            min_effective_sample_count,
            reject_confidence_threshold,
            accept_confidence_threshold,
            mismatch_reject_ratio,
        )
        report_rows.append(result)
        manifest_row = {
            "audio_path": row.audio_path,
            "language": row.language,
            "domain": row.domain,
            "source_id": row.source_id,
            "quality_status": result["status"],
            "quality_report": str(output / "quality_report.json"),
        }
        planned.append(manifest_row)
        if result["status"] == "accepted":
            accepted.append(manifest_row)
        elif result["status"] == "rejected":
            rejected.append(manifest_row)
        _progress(progress, f"质检结果：{Path(row.audio_path).name} -> {result['status']} ({result.get('reason', '')})")

    write_report_bundle(output, report_rows, "quality_report")
    write_jsonl(output / "planned_manifest.jsonl", planned)
    write_jsonl(output / "accepted_manifest.jsonl", accepted)
    write_jsonl(output / "rejected_manifest.jsonl", rejected)
    summary = {
        "dry_run": dry_run,
        "file_count": len(report_rows),
        "accepted_count": len(accepted),
        "rejected_count": len(rejected),
        "review_count": sum(1 for row in report_rows if row.get("status") == "review"),
        "planned_cloud_sec": round(sum(float(row.get("planned_cloud_sec", 0)) for row in report_rows), 3),
    }
    write_json(output / "quality_summary.json", summary)
    return summary


def _process_one(
    row: AudioManifestRow,
    output: Path,
    dry_run: bool,
    sample_count: int,
    sample_sec: float,
    seed: int,
    deepseek: DeepSeekClient | None,
    ffmpeg_bin: str,
    progress: Callable[[str], None] | None = None,
    min_match_count: int | None = None,
    min_match_ratio: float | None = None,
    min_effective_sample_count: int = 3,
    reject_confidence_threshold: float = 0.75,
    accept_confidence_threshold: float = 0.70,
    mismatch_reject_ratio: float = 0.60,
) -> dict[str, Any]:
    info = read_audio_info(row.audio_path)
    windows = choose_sample_windows(info.duration_sec, sample_count=sample_count, sample_sec=sample_sec, seed=seed)
    cache_dir = output / "sample_transcripts" / safe_stem(row.audio_path)
    planned_cloud_sec = estimate_cloud_seconds(windows)
    _progress(
        progress,
        f"  时长={info.duration_sec:.1f}s，抽样={len(windows)}段，预计抽样送云端={planned_cloud_sec:.1f}s",
    )
    base = {
        **row.to_dict(),
        "duration_sec": round(info.duration_sec, 3),
        "sample_count": len(windows),
        "sample_sec": sample_sec,
        "planned_cloud_sec": planned_cloud_sec,
        "sample_windows": json.dumps([window.to_dict() for window in windows], ensure_ascii=False),
    }
    if dry_run:
        return {**base, "status": "dry_run", "reason": "planned_only", "warnings": ""}

    verdicts: list[DeepSeekLanguageVerdict] = []
    sample_rows: list[dict[str, Any]] = []
    for index, window in enumerate(windows, start=1):
        _progress(
            progress,
            f"  抽样 {index}/{len(windows)}：{window.start_sec:.1f}-{window.end_sec:.1f}s，调用豆包录音识别...",
        )
        transcript = _transcribe_sample_window(
            source_audio=Path(row.audio_path),
            window=window,
            sample_dir=cache_dir,
            sample_id=index,
            language=row.language,
            ffmpeg_bin=ffmpeg_bin,
        )
        text = str((transcript.get("result") or {}).get("text") or "")
        verdict = _language_verdict_for_text(deepseek, row.language, text)
        _progress(
            progress,
            "  抽样判定 "
            f"{index}/{len(windows)}：match={verdict.target_language_match}，"
            f"observed={verdict.observed_language}，confidence={verdict.confidence:.2f}，text_len={len(text)}",
        )
        verdicts.append(verdict)
        sample_rows.append(
            {
                "sample_id": index,
                "window": window.to_dict(),
                "transcript_text": text,
                "verdict": asdict(verdict),
            }
        )
    write_json(cache_dir / "samples.json", sample_rows)
    status = decide_quality_status(
        row.language,
        verdicts,
        min_effective_sample_count=min_effective_sample_count,
        reject_confidence_threshold=reject_confidence_threshold,
        accept_confidence_threshold=accept_confidence_threshold,
        majority_threshold=mismatch_reject_ratio,
        min_match_count=min_match_count,
        min_match_ratio=min_match_ratio,
    )
    return {
        **base,
        "status": status.status,
        "reason": status.reason,
        "confidence": status.confidence,
        "observed_languages": json.dumps(status.observed_languages, ensure_ascii=False),
        "warnings": json.dumps(status.warnings, ensure_ascii=False),
    }


def _progress(progress: Callable[[str], None] | None, message: str) -> None:
    if progress:
        progress(message)


def _language_verdict_for_text(
    deepseek: DeepSeekClient | None,
    language: str,
    text: str,
) -> DeepSeekLanguageVerdict:
    if not text.strip():
        return DeepSeekLanguageVerdict(
            target_language_match=None,
            confidence=0.0,
            observed_language="none",
            reason="Empty transcript, no language detected.",
            warnings=[],
        )
    if deepseek is None:
        return DeepSeekLanguageVerdict(None, 0.0, "unknown", "DeepSeek unavailable", [])
    return deepseek.classify_language(language, text)


def _transcribe_sample_window(
    source_audio: Path,
    window: TimeWindow,
    sample_dir: Path,
    sample_id: int,
    language: str,
    ffmpeg_bin: str,
) -> dict[str, Any]:
    sample_audio = sample_dir / f"sample_{sample_id:02d}.wav"
    export_window_wav(source_audio, window, sample_audio, ffmpeg_bin)
    transcript_dir = sample_dir / f"sample_{sample_id:02d}_transcript"
    return transcribe_recording_file_flash(sample_audio, transcript_dir, language, bitrate="32k")
