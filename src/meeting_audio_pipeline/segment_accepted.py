from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from .audio_windows import (
    TimeWindow,
    build_processing_windows,
    detect_long_non_speech_intervals,
    estimate_cloud_seconds,
    export_window_wav,
    merge_transcripts,
    read_audio_info,
    safe_stem,
    shift_transcript_timestamps,
    split_windows,
    write_json,
)
from .doubao_adapter import resolve_ffmpeg, run_segmentation_from_transcript, transcribe_streaming
from .env import load_project_dotenv
from .manifest import read_manifest
from .reports import write_report_bundle


def run_segment_accepted(
    manifest_path: str | Path,
    output_dir: str | Path,
    dry_run: bool = True,
    long_gap_sec: float = 180.0,
    padding_sec: float = 2.0,
    max_asr_window_sec: float = 300.0,
    asr_window_overlap_sec: float = 2.0,
    no_export: bool = False,
) -> dict[str, Any]:
    load_project_dotenv(override=True)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    rows = read_manifest(manifest_path)
    report_rows: list[dict[str, Any]] = []
    ffmpeg_bin = "" if dry_run else resolve_ffmpeg()

    for row in rows:
        report_rows.append(
            _process_one(
                row=row,
                output=output,
                dry_run=dry_run,
                long_gap_sec=long_gap_sec,
                padding_sec=padding_sec,
                max_asr_window_sec=max_asr_window_sec,
                asr_window_overlap_sec=asr_window_overlap_sec,
                no_export=no_export,
                ffmpeg_bin=ffmpeg_bin,
            )
        )

    write_report_bundle(output, report_rows, "segmentation_report")
    summary = {
        "dry_run": dry_run,
        "file_count": len(report_rows),
        "planned_cloud_sec": round(sum(float(row.get("planned_cloud_sec", 0)) for row in report_rows), 3),
        "segment_count": sum(int(row.get("segment_count", 0)) for row in report_rows),
    }
    write_json(output / "segmentation_summary.json", summary)
    return summary


def _process_one(
    row: dict[str, Any],
    output: Path,
    dry_run: bool,
    long_gap_sec: float,
    padding_sec: float,
    max_asr_window_sec: float,
    asr_window_overlap_sec: float,
    no_export: bool,
    ffmpeg_bin: str,
) -> dict[str, Any]:
    audio_path = Path(row["audio_path"])
    language = str(row["language"])
    info = read_audio_info(audio_path)
    run_dir = output / safe_stem(audio_path)
    run_dir.mkdir(parents=True, exist_ok=True)

    skipped = detect_long_non_speech_intervals(audio_path, min_gap_sec=long_gap_sec)
    windows = build_processing_windows(info.duration_sec, skipped, padding_sec=padding_sec, min_skip_sec=long_gap_sec)
    asr_windows = split_windows(windows, max_window_sec=max_asr_window_sec, overlap_sec=asr_window_overlap_sec)
    planned_cloud_sec = estimate_cloud_seconds(asr_windows)
    write_json(run_dir / "skipped_intervals.json", [window.to_dict() for window in skipped])
    write_json(run_dir / "processing_windows.json", [window.to_dict() for window in windows])
    write_json(run_dir / "asr_windows.json", [window.to_dict() for window in asr_windows])

    base = {
        "audio_path": str(audio_path),
        "language": language,
        "domain": row.get("domain", ""),
        "duration_sec": round(info.duration_sec, 3),
        "skipped_interval_count": len(skipped),
        "skipped_sec": round(sum(window.duration_sec for window in skipped), 3),
        "processing_window_count": len(windows),
        "asr_window_count": len(asr_windows),
        "planned_cloud_sec": planned_cloud_sec,
        "output_dir": str(run_dir),
    }
    if dry_run:
        return {**base, "status": "dry_run", "segment_count": 0}

    shifted_transcripts: list[dict[str, Any]] = []
    for index, window in enumerate(asr_windows, start=1):
        window_dir = run_dir / "window_transcripts" / f"window_{index:04d}"
        shifted_transcripts.append(
            _transcribe_processing_window(
                source_audio=audio_path,
                window=window,
                window_dir=window_dir,
                window_index=index,
                language=language,
                ffmpeg_bin=ffmpeg_bin,
            )
        )
    _finalize_transcripts(
        shifted_transcripts=shifted_transcripts,
        audio_path=audio_path,
        run_dir=run_dir,
        language=language,
        no_export=no_export,
    )
    result = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    return {**base, "status": "segmented", "segment_count": result.get("segment_count", 0)}


def _finalize_transcripts(
    shifted_transcripts: list[dict[str, Any]],
    audio_path: Path,
    run_dir: Path,
    language: str,
    no_export: bool,
) -> None:
    merged = merge_transcripts(shifted_transcripts)
    write_json(run_dir / "raw_transcript.json", merged)
    run_segmentation_from_transcript(audio_path, merged, run_dir, language, no_export=no_export)


def _transcribe_processing_window(
    source_audio: Path,
    window: TimeWindow,
    window_dir: Path,
    window_index: int,
    language: str,
    ffmpeg_bin: str,
) -> dict[str, Any]:
    cache_path = window_dir / "shifted_transcript.json"
    if cache_path.exists():
        return json.loads(cache_path.read_text(encoding="utf-8"))
    window_audio = window_dir / f"window_{window_index:04d}.wav"
    export_window_wav(source_audio, window, window_audio, ffmpeg_bin)
    last_error: Exception | None = None
    for attempt in range(1, 4):
        try:
            transcript = transcribe_streaming(window_audio, window_dir / "transcript", language, realtime=False)
            shifted = shift_transcript_timestamps(transcript, int(round(window.start_sec * 1000)))
            write_json(cache_path, shifted)
            return shifted
        except Exception as exc:  # noqa: BLE001 - transient network/API failures are retried per window.
            last_error = exc
            time.sleep(2 * attempt)
    assert last_error is not None
    raise last_error
