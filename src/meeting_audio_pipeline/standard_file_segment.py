from __future__ import annotations

import csv
import hashlib
import json
import re
import subprocess
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

from .audio_windows import TimeWindow, merge_transcripts, read_audio_info, shift_transcript_timestamps, split_windows
from .doubao_adapter import (
    StandardDoubaoAsrClient,
    convert_to_mp3,
    describe_doubao_auth,
    resolve_ffmpeg,
    run_segmentation_from_transcript,
)
from .env import load_project_dotenv
from .manifest import read_manifest
from .reports import write_report_bundle
from .tos_uploader import TosUploader, build_tos_object_key


def run_standard_file_segmentation(
    manifest_path: str | Path,
    output_dir: str | Path,
    bitrate: str = "64k",
    no_export: bool = False,
    progress: Callable[[str], None] | None = None,
    run_id: str | None = None,
    poll_interval_sec: float = 10.0,
    timeout_sec: int = 7200,
    max_standard_window_sec: float = 7200.0,
    standard_window_overlap_sec: float = 0.0,
) -> dict[str, Any]:
    load_project_dotenv(override=True)
    rows = read_manifest(manifest_path)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    run_id = run_id or datetime.now().strftime("%Y%m%d_%H%M%S")
    ffmpeg_bin = resolve_ffmpeg()
    uploader = TosUploader.from_env()
    auth_summary = describe_doubao_auth()
    _progress(
        progress,
        "豆包标准版认证："
        f"{auth_summary['auth_mode']}，凭证来源={auth_summary['credential_source']}，"
        f"resource_id={auth_summary['resource_id']}，env={auth_summary['project_env_path']}",
    )
    asr_client = StandardDoubaoAsrClient.from_env(timeout_sec=timeout_sec)
    report_rows: list[dict[str, Any]] = []
    dataset_rows: list[dict[str, Any]] = []
    source_rows: list[dict[str, Any]] = []

    _progress(progress, f"待标准版分割 accepted 文件数：{len(rows)}")
    for index, row in enumerate(rows, start=1):
        audio_path = Path(row["audio_path"])
        language = str(row["language"])
        domain = str(row.get("domain") or "")
        source_id = str(row.get("source_id") or audio_path.stem)
        traceability = _traceability_from_manifest_row(row)
        source_key = make_source_key(language=language, domain=domain, source_id=source_id, source_audio=audio_path)
        run_dir = source_output_dir(output, language, domain, source_key)
        run_dir.mkdir(parents=True, exist_ok=True)
        completed = load_completed_source_summary(run_dir, output, run_id, source_key, row, audio_path, language, domain, source_id, traceability)
        if completed is not None:
            report_rows.append(completed)
            source_rows.append(completed)
            dataset_rows.extend(_load_source_manifest_rows(run_dir, output, run_id, source_key))
            _progress(progress, f"标准版分割文件 {index}/{len(rows)}：{audio_path.name} 已完成，跳过重跑")
            continue
        audio_info = read_audio_info(audio_path)
        windows = split_windows(
            [TimeWindow(0.0, round(audio_info.duration_sec, 3))],
            max_window_sec=max_standard_window_sec,
            overlap_sec=standard_window_overlap_sec,
        )

        _progress(
            progress,
            f"标准版分割文件 {index}/{len(rows)}：{audio_path.name}，"
            f"时长={audio_info.duration_sec:.1f}s，ASR分块={len(windows)}",
        )
        standard_result = transcribe_standard_windows(
            audio_path=audio_path,
            run_dir=run_dir,
            language=language,
            domain=domain,
            run_id=run_id,
            windows=windows,
            ffmpeg_bin=ffmpeg_bin,
            bitrate=bitrate,
            uploader=uploader,
            asr_client=asr_client,
            poll_interval_sec=poll_interval_sec,
            timeout_sec=timeout_sec,
            progress=progress,
            file_index=index,
            file_count=len(rows),
        )
        transcript = standard_result["transcript"]
        naming_context = {
            "segment_prefix": make_standard_segment_prefix(language, domain, source_key),
            "source_key": source_key,
            "language": language,
            "domain": domain,
            "source_id": source_id,
            "source_audio_path": str(audio_path),
            "tos_object_key": ";".join(standard_result["object_keys"]),
            "asr_task_id": ";".join(standard_result["task_ids"]),
            "asr_log_id": ";".join(standard_result["log_ids"]),
            "asr_audio_path": ";".join(standard_result["asr_audio_paths"]),
            **traceability,
        }
        _progress(progress, f"标准版分割文件 {index}/{len(rows)}：规划并导出音频文本对...")
        result = run_segmentation_from_transcript(
            audio_path,
            transcript,
            run_dir,
            language,
            no_export=no_export,
            naming_context=naming_context,
        )
        summary = {
            "run_id": run_id,
            "source_key": source_key,
            "audio_path": str(audio_path),
            "source_audio_name": audio_path.name,
            "language": language,
            "domain": domain,
            "source_id": source_id,
            "output_dir": str(run_dir),
            "tos_object_key": ";".join(standard_result["object_keys"]),
            "asr_audio_path": ";".join(standard_result["asr_audio_paths"]),
            "asr_task_id": ";".join(standard_result["task_ids"]),
            "standard_window_count": len(windows),
            "segment_count": len(result["segments"]),
            "status": "segmented",
            **traceability,
        }
        report_rows.append(summary)
        source_rows.append(summary)
        dataset_rows.extend(_load_source_manifest_rows(run_dir, output, run_id, source_key))
        _progress(progress, f"标准版分割结果：{audio_path.name} -> {len(result['segments'])} 条")

    write_report_bundle(output, report_rows, "standard_file_segmentation_report")
    write_tabular_bundle(output / "dataset_manifest", dataset_rows)
    write_tabular_bundle(output / "sources_manifest", source_rows)
    summary = {
        "run_id": run_id,
        "file_count": len(report_rows),
        "segment_count": sum(int(row["segment_count"]) for row in report_rows),
        "output_dir": str(output),
        "asr_backend": "standard_tos",
        "dataset_manifest_csv": str(output / "dataset_manifest.csv"),
        "dataset_manifest_jsonl": str(output / "dataset_manifest.jsonl"),
        "sources_manifest_csv": str(output / "sources_manifest.csv"),
        "sources_manifest_jsonl": str(output / "sources_manifest.jsonl"),
    }
    write_json(output / "standard_file_segmentation_summary.json", summary)
    write_json(output / "run_summary.json", summary)
    return summary


def run_standard_file_transcription(
    manifest_path: str | Path,
    output_dir: str | Path,
    bitrate: str = "64k",
    progress: Callable[[str], None] | None = None,
    run_id: str | None = None,
    poll_interval_sec: float = 10.0,
    timeout_sec: int = 7200,
    max_standard_window_sec: float = 7200.0,
    standard_window_overlap_sec: float = 0.0,
) -> dict[str, Any]:
    load_project_dotenv(override=True)
    rows = read_manifest(manifest_path)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    run_id = run_id or datetime.now().strftime("%Y%m%d_%H%M%S")
    if not rows:
        return write_empty_transcription_outputs(output, run_id, "standard_tos")

    ffmpeg_bin = resolve_ffmpeg()
    uploader = TosUploader.from_env()
    auth_summary = describe_doubao_auth()
    _progress(
        progress,
        "Standard ASR auth: "
        f"{auth_summary['auth_mode']}, credential_source={auth_summary['credential_source']}, "
        f"resource_id={auth_summary['resource_id']}, env={auth_summary['project_env_path']}",
    )
    asr_client = StandardDoubaoAsrClient.from_env(timeout_sec=timeout_sec)
    transcription_rows: list[dict[str, Any]] = []

    _progress(progress, f"Accepted files for transcription: {len(rows)}")
    for index, row in enumerate(rows, start=1):
        audio_path = Path(row["audio_path"])
        language = str(row["language"])
        domain = str(row.get("domain") or "")
        source_id = str(row.get("source_id") or audio_path.stem)
        traceability = _traceability_from_manifest_row(row)
        source_key = make_source_key(language=language, domain=domain, source_id=source_id, source_audio=audio_path)
        run_dir = source_output_dir(output, language, domain, source_key)
        run_dir.mkdir(parents=True, exist_ok=True)

        completed = load_completed_transcription_summary(
            run_dir=run_dir,
            run_id=run_id,
            source_key=source_key,
            row=row,
            audio_path=audio_path,
            language=language,
            domain=domain,
            source_id=source_id,
            traceability=traceability,
        )
        if completed is not None:
            transcription_rows.append(completed)
            _progress(progress, f"Transcription file {index}/{len(rows)}: {audio_path.name} already has transcript, skipped ASR")
            continue

        audio_info = read_audio_info(audio_path)
        windows = split_windows(
            [TimeWindow(0.0, round(audio_info.duration_sec, 3))],
            max_window_sec=max_standard_window_sec,
            overlap_sec=standard_window_overlap_sec,
        )
        _progress(
            progress,
            f"Transcription file {index}/{len(rows)}: {audio_path.name}, duration={audio_info.duration_sec:.1f}s, ASR windows={len(windows)}",
        )
        standard_result = transcribe_standard_windows(
            audio_path=audio_path,
            run_dir=run_dir,
            language=language,
            domain=domain,
            run_id=run_id,
            windows=windows,
            ffmpeg_bin=ffmpeg_bin,
            bitrate=bitrate,
            uploader=uploader,
            asr_client=asr_client,
            poll_interval_sec=poll_interval_sec,
            timeout_sec=timeout_sec,
            progress=progress,
            file_index=index,
            file_count=len(rows),
        )
        summary = build_transcription_summary(
            run_dir=run_dir,
            run_id=run_id,
            source_key=source_key,
            row=row,
            audio_path=audio_path,
            language=language,
            domain=domain,
            source_id=source_id,
            traceability=traceability,
            object_keys=standard_result["object_keys"],
            task_ids=standard_result["task_ids"],
            log_ids=standard_result["log_ids"],
            asr_audio_paths=standard_result["asr_audio_paths"],
            standard_window_count=len(windows),
        )
        write_json(run_dir / "transcription_source.json", {**summary, "source_manifest_row": row})
        transcription_rows.append(summary)
        _progress(progress, f"Transcription result: {audio_path.name} -> raw_transcript.json")

    write_report_bundle(output, transcription_rows, "standard_file_transcription_report")
    write_tabular_bundle(output / "transcription_manifest", transcription_rows)
    summary = {
        "run_id": run_id,
        "file_count": len(transcription_rows),
        "output_dir": str(output),
        "asr_backend": "standard_tos",
        "transcription_manifest_csv": str(output / "transcription_manifest.csv"),
        "transcription_manifest_jsonl": str(output / "transcription_manifest.jsonl"),
    }
    write_json(output / "standard_file_transcription_summary.json", summary)
    write_json(output / "run_summary.json", summary)
    return summary


def run_standard_transcript_split(
    transcript_dir: str | Path,
    output_dir: str | Path,
    transcription_manifest: str | Path | None = None,
    no_export: bool = False,
    progress: Callable[[str], None] | None = None,
    run_id: str | None = None,
) -> dict[str, Any]:
    transcript_root = Path(transcript_dir)
    manifest_path = Path(transcription_manifest) if transcription_manifest else transcript_root / "transcription_manifest.jsonl"
    rows = read_manifest(manifest_path)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    run_id = run_id or _first_non_empty(rows, "run_id") or datetime.now().strftime("%Y%m%d_%H%M%S")
    if not rows:
        return write_empty_split_outputs(output, run_id, "empty_transcription_manifest")

    report_rows: list[dict[str, Any]] = []
    dataset_rows: list[dict[str, Any]] = []
    source_rows: list[dict[str, Any]] = []
    _progress(progress, f"Transcript files for splitting: {len(rows)}")
    for index, row in enumerate(rows, start=1):
        audio_path = Path(str(row.get("audio_path") or row.get("source_audio_path") or ""))
        if not str(audio_path):
            raise ValueError(f"Transcription manifest row has no audio_path: row {index}")
        language = str(row.get("language") or "auto")
        domain = str(row.get("domain") or "")
        source_id = str(row.get("source_id") or audio_path.stem)
        source_key = str(row.get("source_key") or make_source_key(language, domain, source_id, audio_path))
        traceability = _traceability_from_manifest_row(row)
        transcript_source_dir = Path(str(row.get("output_dir") or row.get("transcript_output_dir") or transcript_root))
        raw_transcript_path = Path(str(row.get("raw_transcript_path") or transcript_source_dir / "raw_transcript.json"))
        if not raw_transcript_path.exists():
            raise FileNotFoundError(f"raw_transcript.json not found for row {index}: {raw_transcript_path}")

        run_dir = source_output_dir(output, language, domain, source_key)
        run_dir.mkdir(parents=True, exist_ok=True)
        completed = load_completed_source_summary(
            run_dir,
            output,
            run_id,
            source_key,
            row,
            audio_path,
            language,
            domain,
            source_id,
            traceability,
        )
        if completed is not None:
            report_rows.append(completed)
            source_rows.append(completed)
            dataset_rows.extend(_load_source_manifest_rows(run_dir, output, run_id, source_key))
            _progress(progress, f"Split file {index}/{len(rows)}: {audio_path.name} already segmented, skipped")
            continue

        transcript = json.loads(raw_transcript_path.read_text(encoding="utf-8"))
        write_json(run_dir / "raw_transcript.json", transcript)
        window_rows = _load_windows_for_split(row, transcript_source_dir)
        tos_info = _load_tos_for_split(row, transcript_source_dir)
        if window_rows:
            write_json(run_dir / "standard_windows.json", window_rows)
        if tos_info:
            write_json(run_dir / "tos_object.json", tos_info)

        naming_context = build_split_naming_context(
            row=row,
            window_rows=window_rows,
            tos_info=tos_info,
            source_key=source_key,
            language=language,
            domain=domain,
            source_id=source_id,
            audio_path=audio_path,
            traceability=traceability,
        )
        _progress(progress, f"Split file {index}/{len(rows)}: {audio_path.name}, planning segments")
        result = run_segmentation_from_transcript(
            audio_path,
            transcript,
            run_dir,
            language,
            no_export=no_export,
            naming_context=naming_context,
        )
        summary = {
            "run_id": run_id,
            "source_key": source_key,
            "audio_path": str(audio_path),
            "source_audio_name": audio_path.name,
            "language": language,
            "domain": domain,
            "source_id": source_id,
            "output_dir": str(run_dir),
            "tos_object_key": naming_context.get("tos_object_key", ""),
            "asr_audio_path": naming_context.get("asr_audio_path", ""),
            "asr_task_id": naming_context.get("asr_task_id", ""),
            "standard_window_count": len(window_rows) if window_rows else row.get("standard_window_count", ""),
            "segment_count": len(result["segments"]),
            "status": "segmented",
            **traceability,
        }
        report_rows.append(summary)
        source_rows.append(summary)
        dataset_rows.extend(_load_source_manifest_rows(run_dir, output, run_id, source_key))
        _progress(progress, f"Split result: {audio_path.name} -> {len(result['segments'])} segments")

    write_report_bundle(output, report_rows, "standard_file_segmentation_report")
    write_tabular_bundle(output / "dataset_manifest", dataset_rows)
    write_tabular_bundle(output / "sources_manifest", source_rows)
    summary = {
        "run_id": run_id,
        "file_count": len(report_rows),
        "segment_count": sum(int(row["segment_count"]) for row in report_rows),
        "output_dir": str(output),
        "asr_backend": "none",
        "transcription_manifest": str(manifest_path),
        "dataset_manifest_csv": str(output / "dataset_manifest.csv"),
        "dataset_manifest_jsonl": str(output / "dataset_manifest.jsonl"),
        "sources_manifest_csv": str(output / "sources_manifest.csv"),
        "sources_manifest_jsonl": str(output / "sources_manifest.jsonl"),
    }
    write_json(output / "standard_file_segmentation_summary.json", summary)
    write_json(output / "run_summary.json", summary)
    return summary


def transcribe_standard_windows(
    audio_path: Path,
    run_dir: Path,
    language: str,
    domain: str,
    run_id: str,
    windows: list[TimeWindow],
    ffmpeg_bin: str,
    bitrate: str,
    uploader: TosUploader,
    asr_client: StandardDoubaoAsrClient,
    poll_interval_sec: float,
    timeout_sec: int,
    progress: Callable[[str], None] | None,
    file_index: int,
    file_count: int,
) -> dict[str, Any]:
    shifted_transcripts: list[dict[str, Any]] = []
    window_rows: list[dict[str, Any]] = []
    object_keys: list[str] = []
    task_ids: list[str] = []
    log_ids: list[str] = []
    asr_audio_paths: list[str] = []
    for window_index, window in enumerate(windows, start=1):
        window_dir = run_dir if len(windows) == 1 else run_dir / "standard_windows" / f"window_{window_index:04d}"
        window_dir.mkdir(parents=True, exist_ok=True)
        if len(windows) == 1 and window.start_sec <= 0.001:
            asr_audio = prepare_asr_audio(audio_path, window_dir / f"{audio_path.stem}_asr.mp3", ffmpeg_bin, bitrate)
            object_key = build_tos_object_key(
                prefix=uploader.config.prefix,
                run_id=run_id,
                language=language,
                domain=domain,
                source_audio=audio_path,
                suffix=asr_audio.suffix,
            )
        else:
            asr_audio = prepare_asr_window_audio(
                audio_path,
                window,
                window_dir / f"{audio_path.stem}_part{window_index:04d}_asr.mp3",
                ffmpeg_bin,
                bitrate,
            )
            object_key = build_window_tos_object_key(
                prefix=uploader.config.prefix,
                run_id=run_id,
                language=language,
                domain=domain,
                source_audio=audio_path,
                part_index=window_index,
                suffix=asr_audio.suffix,
            )
        raw_path = window_dir / "raw_transcript.json"
        task_path = window_dir / "asr_task.json"
        if raw_path.exists():
            payload = json.loads(raw_path.read_text(encoding="utf-8"))
            task = _read_json_if_exists(task_path)
            asr_result = {
                "task_id": str(task.get("task_id") or ""),
                "log_id": str(task.get("log_id") or ""),
                "payload": payload,
            }
            _progress(
                progress,
                f"标准版分割文件 {file_index}/{file_count} 分块 {window_index}/{len(windows)}：已有 transcript，跳过 ASR",
            )
        elif task_path.exists():
            task = _read_json_if_exists(task_path)
            request_id = str(task.get("task_id") or "")
            if not request_id:
                raise RuntimeError(f"Existing ASR task file has no task_id: {task_path}")
            _progress(
                progress,
                f"标准版分割文件 {file_index}/{file_count} 分块 {window_index}/{len(windows)}：继续轮询已有 task={request_id}",
            )
            payload = asr_client.poll_with_retries(
                request_id,
                poll_interval_sec=poll_interval_sec,
                timeout_sec=timeout_sec,
            )
            write_json(raw_path, payload)
            asr_result = {"task_id": request_id, "log_id": str(task.get("log_id") or ""), "payload": payload}
        else:
            _progress(
                progress,
                f"标准版分割文件 {file_index}/{file_count} 分块 {window_index}/{len(windows)}："
                f"{window.start_sec:.1f}-{window.end_sec:.1f}s，上传到 TOS object={object_key}",
            )
            audio_url = uploader.upload_and_presign(asr_audio, object_key, content_type="audio/mpeg")
            _progress(
                progress,
                f"标准版分割文件 {file_index}/{file_count} 分块 {window_index}/{len(windows)}：提交豆包标准版识别并轮询...",
            )
            asr_result = asr_client.transcribe_url(
                audio_url=audio_url,
                language=language,
                audio_format=asr_audio.suffix.lstrip("."),
                output_dir=window_dir,
                poll_interval_sec=poll_interval_sec,
                timeout_sec=timeout_sec,
            )
        shifted = shift_transcript_timestamps(asr_result["payload"], int(round(window.start_sec * 1000)))
        shifted_transcripts.append(shifted)
        object_keys.append(object_key)
        task_ids.append(str(asr_result.get("task_id") or ""))
        log_ids.append(str(asr_result.get("log_id") or ""))
        asr_audio_paths.append(str(asr_audio))
        window_rows.append(
            {
                **window.to_dict(),
                "window_index": window_index,
                "asr_audio_path": str(asr_audio),
                "tos_object_key": object_key,
                "asr_task_id": asr_result.get("task_id", ""),
                "asr_log_id": asr_result.get("log_id", ""),
            }
        )
    transcript = merge_transcripts(shifted_transcripts)
    write_json(run_dir / "raw_transcript.json", transcript)
    write_json(run_dir / "standard_windows.json", window_rows)
    write_json(
        run_dir / "tos_object.json",
        {
            "bucket": uploader.config.bucket,
            "object_keys": object_keys,
            "asr_audio_paths": asr_audio_paths,
            "presign_expires_sec": uploader.config.presign_expires_sec,
        },
    )
    return {
        "transcript": transcript,
        "object_keys": object_keys,
        "task_ids": task_ids,
        "log_ids": log_ids,
        "asr_audio_paths": asr_audio_paths,
        "windows": window_rows,
    }


def load_completed_source_summary(
    run_dir: Path,
    output_root: Path,
    run_id: str,
    source_key: str,
    row: dict[str, Any],
    audio_path: Path,
    language: str,
    domain: str,
    source_id: str,
    traceability: dict[str, Any],
) -> dict[str, Any] | None:
    manifest_path = run_dir / "manifest.json"
    if not manifest_path.exists():
        return None
    try:
        manifest_rows = json.loads(manifest_path.read_text(encoding="utf-8"))
    except Exception:
        return None
    if not isinstance(manifest_rows, list):
        return None
    tos_info = _read_json_if_exists(run_dir / "tos_object.json")
    window_rows = _read_json_if_exists(run_dir / "standard_windows.json")
    if not isinstance(window_rows, list):
        window_rows = []
    object_keys = tos_info.get("object_keys") or ([tos_info["object_key"]] if tos_info.get("object_key") else [])
    asr_audio_paths = tos_info.get("asr_audio_paths") or ([tos_info["asr_audio_path"]] if tos_info.get("asr_audio_path") else [])
    task_ids = [str(item.get("asr_task_id") or "") for item in window_rows if isinstance(item, dict)]
    return {
        "run_id": run_id,
        "source_key": source_key,
        "audio_path": str(audio_path),
        "source_audio_name": audio_path.name,
        "language": language,
        "domain": domain,
        "source_id": source_id,
        "output_dir": str(run_dir),
        "tos_object_key": ";".join(str(item) for item in object_keys),
        "asr_audio_path": ";".join(str(item) for item in asr_audio_paths),
        "asr_task_id": ";".join(task_ids),
        "standard_window_count": len(window_rows) if window_rows else "",
        "segment_count": len(manifest_rows),
        "status": "segmented",
        **traceability,
    }


def load_completed_transcription_summary(
    run_dir: Path,
    run_id: str,
    source_key: str,
    row: dict[str, Any],
    audio_path: Path,
    language: str,
    domain: str,
    source_id: str,
    traceability: dict[str, Any],
) -> dict[str, Any] | None:
    raw_path = run_dir / "raw_transcript.json"
    if not raw_path.exists():
        return None
    window_rows = _read_json_if_exists(run_dir / "standard_windows.json")
    if not isinstance(window_rows, list):
        window_rows = []
    tos_info = _read_json_if_exists(run_dir / "tos_object.json")
    object_keys = tos_info.get("object_keys") or ([tos_info["object_key"]] if tos_info.get("object_key") else [])
    asr_audio_paths = tos_info.get("asr_audio_paths") or ([tos_info["asr_audio_path"]] if tos_info.get("asr_audio_path") else [])
    task_ids = [str(item.get("asr_task_id") or "") for item in window_rows if isinstance(item, dict)]
    log_ids = [str(item.get("asr_log_id") or "") for item in window_rows if isinstance(item, dict)]
    return build_transcription_summary(
        run_dir=run_dir,
        run_id=run_id,
        source_key=source_key,
        row=row,
        audio_path=audio_path,
        language=language,
        domain=domain,
        source_id=source_id,
        traceability=traceability,
        object_keys=[str(item) for item in object_keys],
        task_ids=task_ids,
        log_ids=log_ids,
        asr_audio_paths=[str(item) for item in asr_audio_paths],
        standard_window_count=len(window_rows) if window_rows else "",
    )


def build_transcription_summary(
    run_dir: Path,
    run_id: str,
    source_key: str,
    row: dict[str, Any],
    audio_path: Path,
    language: str,
    domain: str,
    source_id: str,
    traceability: dict[str, Any],
    object_keys: list[str],
    task_ids: list[str],
    log_ids: list[str],
    asr_audio_paths: list[str],
    standard_window_count: int | str,
) -> dict[str, Any]:
    return {
        "run_id": run_id,
        "source_key": source_key,
        "audio_path": str(audio_path),
        "source_audio_name": audio_path.name,
        "language": language,
        "domain": domain,
        "source_id": source_id,
        "output_dir": str(run_dir),
        "raw_transcript_path": str(run_dir / "raw_transcript.json"),
        "tos_object_key": ";".join(object_keys),
        "asr_audio_path": ";".join(asr_audio_paths),
        "asr_task_id": ";".join(task_ids),
        "asr_log_id": ";".join(log_ids),
        "standard_window_count": standard_window_count,
        "status": "transcribed",
        **traceability,
    }


def prepare_asr_audio(source_audio: str | Path, output_audio: str | Path, ffmpeg_bin: str, bitrate: str) -> Path:
    return convert_to_mp3(source_audio, output_audio, ffmpeg_bin, bitrate=bitrate)


def prepare_asr_window_audio(
    source_audio: str | Path,
    window: TimeWindow,
    output_audio: str | Path,
    ffmpeg_bin: str,
    bitrate: str,
) -> Path:
    output = Path(output_audio)
    output.parent.mkdir(parents=True, exist_ok=True)
    command = [
        ffmpeg_bin,
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-ss",
        f"{window.start_sec:.3f}",
        "-to",
        f"{window.end_sec:.3f}",
        "-i",
        str(source_audio),
        "-ar",
        "16000",
        "-ac",
        "1",
        "-b:a",
        bitrate,
        str(output),
    ]
    result = subprocess.run(command, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(result.stderr.strip() or result.stdout.strip() or "ffmpeg window mp3 conversion failed")
    return output


def build_window_tos_object_key(
    prefix: str,
    run_id: str,
    language: str,
    domain: str,
    source_audio: str | Path,
    part_index: int,
    suffix: str = ".mp3",
) -> str:
    base = build_tos_object_key(prefix, run_id, language, domain, source_audio, suffix=suffix)
    return base.replace("_asr", f"_part{part_index:04d}_asr", 1)


def write_json(path: str | Path, payload: Any) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def write_tabular_bundle(path_stem: str | Path, rows: list[dict[str, Any]]) -> None:
    stem = Path(path_stem)
    stem.parent.mkdir(parents=True, exist_ok=True)
    fields = _field_order(rows)
    with (stem.with_suffix(".csv")).open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    with (stem.with_suffix(".jsonl")).open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def write_empty_transcription_outputs(output: str | Path, run_id: str, asr_backend: str) -> dict[str, Any]:
    output_path = Path(output)
    output_path.mkdir(parents=True, exist_ok=True)
    write_tabular_bundle(output_path / "transcription_manifest", [])
    summary = {
        "run_id": run_id,
        "file_count": 0,
        "output_dir": str(output_path),
        "asr_backend": asr_backend,
        "transcription_manifest_csv": str(output_path / "transcription_manifest.csv"),
        "transcription_manifest_jsonl": str(output_path / "transcription_manifest.jsonl"),
        "status": "empty_manifest",
    }
    write_json(output_path / "standard_file_transcription_summary.json", summary)
    write_json(output_path / "run_summary.json", summary)
    return summary


def write_empty_split_outputs(output: str | Path, run_id: str, status: str = "empty_manifest") -> dict[str, Any]:
    output_path = Path(output)
    output_path.mkdir(parents=True, exist_ok=True)
    write_tabular_bundle(output_path / "dataset_manifest", [])
    write_tabular_bundle(output_path / "sources_manifest", [])
    summary = {
        "run_id": run_id,
        "file_count": 0,
        "segment_count": 0,
        "output_dir": str(output_path),
        "asr_backend": "none",
        "dataset_manifest_csv": str(output_path / "dataset_manifest.csv"),
        "dataset_manifest_jsonl": str(output_path / "dataset_manifest.jsonl"),
        "sources_manifest_csv": str(output_path / "sources_manifest.csv"),
        "sources_manifest_jsonl": str(output_path / "sources_manifest.jsonl"),
        "status": status,
    }
    write_json(output_path / "standard_file_segmentation_summary.json", summary)
    write_json(output_path / "run_summary.json", summary)
    return summary


def make_source_key(language: str, domain: str, source_id: str, source_audio: str | Path) -> str:
    base = _slug(source_id or Path(source_audio).stem, max_len=64)
    digest = hashlib.sha1(str(source_audio).encode("utf-8")).hexdigest()[:8]
    return f"{base}_{digest}"


def source_output_dir(output_root: str | Path, language: str, domain: str, source_key: str) -> Path:
    return Path(output_root) / _slug(language) / _slug(domain or "unknown_domain") / _slug(source_key, max_len=96)


def make_standard_segment_prefix(language: str, domain: str, source_key: str) -> str:
    return "_".join([_slug(language), _slug(domain or "unknown_domain"), _slug(source_key, max_len=96)])


def _load_source_manifest_rows(run_dir: Path, output_root: Path, run_id: str, source_key: str) -> list[dict[str, Any]]:
    manifest = run_dir / "manifest.json"
    if not manifest.exists():
        return []
    rows = json.loads(manifest.read_text(encoding="utf-8"))
    normalized: list[dict[str, Any]] = []
    for row in rows:
        segment_path = Path(str(row.get("segment_audio_path") or ""))
        relative_segment_path = _safe_relative_path(segment_path, output_root) if segment_path else ""
        normalized.append(
            {
                "run_id": run_id,
                "source_key": source_key,
                "segment_uid": row.get("segment_uid") or f"{source_key}_seg{int(row.get('segment_index', 0)):06d}",
                "relative_segment_path": relative_segment_path,
                **row,
            }
        )
    return normalized


def _safe_relative_path(path: Path, root: Path) -> str:
    try:
        return str(path.resolve().relative_to(root.resolve()))
    except Exception:
        return str(path)


def _read_json_if_exists(path: str | Path) -> dict[str, Any] | list[Any]:
    json_path = Path(path)
    if not json_path.exists():
        return {}
    try:
        return json.loads(json_path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _load_windows_for_split(row: dict[str, Any], transcript_source_dir: Path) -> list[dict[str, Any]]:
    windows_path = Path(str(row.get("standard_windows_path") or transcript_source_dir / "standard_windows.json"))
    rows = _read_json_if_exists(windows_path)
    if isinstance(rows, list):
        return [item for item in rows if isinstance(item, dict)]
    fallback = {
        "asr_audio_path": row.get("asr_audio_path", ""),
        "tos_object_key": row.get("tos_object_key", ""),
        "asr_task_id": row.get("asr_task_id", ""),
        "asr_log_id": row.get("asr_log_id", ""),
    }
    return [fallback] if any(fallback.values()) else []


def _load_tos_for_split(row: dict[str, Any], transcript_source_dir: Path) -> dict[str, Any]:
    tos_path = Path(str(row.get("tos_object_path") or transcript_source_dir / "tos_object.json"))
    tos_info = _read_json_if_exists(tos_path)
    if isinstance(tos_info, dict) and tos_info:
        return tos_info
    object_keys = _split_semicolon(row.get("tos_object_key", ""))
    asr_audio_paths = _split_semicolon(row.get("asr_audio_path", ""))
    if not object_keys and not asr_audio_paths:
        return {}
    return {"object_keys": object_keys, "asr_audio_paths": asr_audio_paths}


def build_split_naming_context(
    row: dict[str, Any],
    window_rows: list[dict[str, Any]],
    tos_info: dict[str, Any],
    source_key: str,
    language: str,
    domain: str,
    source_id: str,
    audio_path: Path,
    traceability: dict[str, Any],
) -> dict[str, Any]:
    object_keys = tos_info.get("object_keys") or _split_semicolon(row.get("tos_object_key", ""))
    asr_audio_paths = tos_info.get("asr_audio_paths") or _split_semicolon(row.get("asr_audio_path", ""))
    task_ids = _split_semicolon(row.get("asr_task_id", "")) or [
        str(item.get("asr_task_id") or "") for item in window_rows if item.get("asr_task_id")
    ]
    log_ids = _split_semicolon(row.get("asr_log_id", "")) or [
        str(item.get("asr_log_id") or "") for item in window_rows if item.get("asr_log_id")
    ]
    return {
        "segment_prefix": make_standard_segment_prefix(language, domain, source_key),
        "source_key": source_key,
        "language": language,
        "domain": domain,
        "source_id": source_id,
        "source_audio_path": str(audio_path),
        "tos_object_key": ";".join(str(item) for item in object_keys),
        "asr_task_id": ";".join(task_ids),
        "asr_log_id": ";".join(log_ids),
        "asr_audio_path": ";".join(str(item) for item in asr_audio_paths),
        **traceability,
    }


def _split_semicolon(value: Any) -> list[str]:
    return [item for item in str(value or "").split(";") if item]


def _first_non_empty(rows: list[dict[str, Any]], key: str) -> str:
    for row in rows:
        value = str(row.get(key) or "")
        if value:
            return value
    return ""


def _slug(value: str, max_len: int = 64) -> str:
    cleaned = re.sub(r"[^0-9A-Za-z._-]+", "_", str(value).strip())
    cleaned = cleaned.strip("._-") or "unknown"
    return cleaned[:max_len]


def _field_order(rows: list[dict[str, Any]]) -> list[str]:
    preferred = [
        "run_id",
        "source_key",
        "segment_uid",
        "segment_index",
        "segment_id",
        "relative_segment_path",
        "segment_audio_path",
        "language",
        "domain",
        "source_id",
        "source_url",
        "platform",
        "video_id_or_bvid",
        "title",
        "uploader",
        "bucket_id",
        "meeting_type",
        "audio_sha256",
        "source_audio_sha256",
        "quality_status",
        "quality_reason",
        "quality_confidence",
        "source_audio_path",
        "source_audio_name",
        "tos_object_key",
        "asr_task_id",
        "asr_log_id",
        "asr_audio_path",
        "standard_window_count",
        "start_ms",
        "end_ms",
        "duration_ms",
        "text",
        "cut_reason",
        "boundary_type",
        "flags",
        "status",
        "output_dir",
        "segment_count",
    ]
    keys = {key for row in rows for key in row.keys()}
    return [key for key in preferred if key in keys] + sorted(keys - set(preferred))


def _traceability_from_manifest_row(row: dict[str, Any]) -> dict[str, Any]:
    fields = [
        "source_url",
        "platform",
        "video_id_or_bvid",
        "title",
        "uploader",
        "bucket_id",
        "meeting_type",
        "audio_sha256",
        "source_audio_sha256",
        "quality_status",
        "quality_reason",
        "quality_confidence",
        "collection_run_root",
        "quality_report",
    ]
    metadata = {field: row[field] for field in fields if field in row and row[field] not in (None, "")}
    if "source_audio_sha256" not in metadata and metadata.get("audio_sha256"):
        metadata["source_audio_sha256"] = metadata["audio_sha256"]
    return metadata


def _progress(progress: Callable[[str], None] | None, message: str) -> None:
    if progress:
        progress(message)
