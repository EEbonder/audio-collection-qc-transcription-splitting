from __future__ import annotations

import os
import subprocess
import sys
import threading
import time
import csv
import hashlib
import json
import base64
import re
from pathlib import Path
from typing import Any

from .env import PROJECT_ENV_PATH, PROJECT_ROOT, load_project_dotenv, project_dotenv_values


LOCAL_SRC = PROJECT_ROOT / "src"


def ensure_reference_importable(reference_src: str | Path = LOCAL_SRC) -> None:
    src = Path(reference_src)
    if str(src) not in sys.path:
        sys.path.insert(0, str(src))


def make_credentials():
    load_project_dotenv(override=True)
    ensure_reference_importable()
    from doubao_sentence_segmenter.asr_client import DoubaoCredentials

    auth_mode = (os.getenv("DOUBAO_AUTH_MODE") or "").strip().lower()
    if auth_mode not in {"", "legacy", "api_key"}:
        raise RuntimeError("DOUBAO_AUTH_MODE must be one of: legacy, api_key.")
    api_key = os.getenv("DOUBAO_API_KEY") or None
    app_id = os.getenv("DOUBAO_APP_ID") or None
    access_token = os.getenv("DOUBAO_ACCESS_TOKEN") or None
    if auth_mode == "api_key":
        return DoubaoCredentials(api_key=api_key, app_id=None, access_token=None)
    if app_id and access_token:
        return DoubaoCredentials(api_key=None, app_id=app_id, access_token=access_token)
    return DoubaoCredentials(
        api_key=api_key,
        app_id=app_id,
        access_token=access_token,
    )


def describe_doubao_auth(resource_id: str | None = None) -> dict[str, str]:
    load_project_dotenv(override=True)
    project_values = project_dotenv_values()
    auth_mode = (os.getenv("DOUBAO_AUTH_MODE") or "").strip().lower()
    api_key = os.getenv("DOUBAO_API_KEY") or None
    app_id = os.getenv("DOUBAO_APP_ID") or None
    access_token = os.getenv("DOUBAO_ACCESS_TOKEN") or None
    if auth_mode == "api_key":
        mode = "api_key" if api_key else "missing_api_key"
        source = "project .env" if "DOUBAO_API_KEY" in project_values else "process env"
    elif app_id and access_token:
        mode = "legacy"
        source = (
            "project .env"
            if {"DOUBAO_APP_ID", "DOUBAO_ACCESS_TOKEN"}.issubset(project_values)
            else "process env"
        )
    elif api_key:
        mode = "api_key"
        source = "project .env" if "DOUBAO_API_KEY" in project_values else "process env"
    else:
        mode = "missing"
        source = "none"
    return {
        "auth_mode": mode,
        "credential_source": source,
        "project_env_path": str(PROJECT_ENV_PATH),
        "resource_id": resource_id or os.getenv("DOUBAO_AUC_RESOURCE_ID") or "volc.bigasr.auc",
    }


def transcribe_streaming(
    input_audio: str | Path,
    output_dir: str | Path,
    language: str,
    realtime: bool = False,
    chunk_ms: int = 200,
) -> dict[str, Any]:
    ensure_reference_importable()
    from doubao_sentence_segmenter.streaming_pipeline import build_pcm_command, transcribe_local_streaming

    if realtime:
        from doubao_sentence_segmenter.streaming_client import DoubaoStreamingClient

        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        pcm_path = output_path / "input_16k_mono.pcm"
        import subprocess

        subprocess.run(build_pcm_command(resolve_ffmpeg(), str(input_audio), str(pcm_path)), check=True)
        client = RealtimeDoubaoStreamingClient(make_credentials())
        transcript = client.transcribe_pcm_file(pcm_path, language=language, chunk_ms=chunk_ms)
        _write_raw_transcript(output_path / "raw_transcript.json", transcript)
        return transcript
    transcript = transcribe_local_streaming(
        input_audio=input_audio,
        output_dir=output_dir,
        language=language,
        credentials=make_credentials(),
        chunk_ms=chunk_ms,
    )
    _write_raw_transcript(Path(output_dir) / "raw_transcript.json", transcript)
    return transcript


def run_segmentation_from_transcript(
    source_audio: str | Path,
    transcript: dict[str, Any],
    output_dir: str | Path,
    language: str,
    no_export: bool = False,
    naming_context: dict[str, Any] | None = None,
) -> dict[str, Any]:
    ensure_reference_importable()
    from doubao_sentence_segmenter.artifacts import write_artifacts
    from doubao_sentence_segmenter.audio_exporter import export_audio_segments
    from doubao_sentence_segmenter.config import SegmentationConfig
    from doubao_sentence_segmenter.segment_planner import plan_segments
    from doubao_sentence_segmenter.sentence_alignment import utterances_to_sentences
    from doubao_sentence_segmenter.transcript_parser import parse_doubao_utterances

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    config = SegmentationConfig()
    utterances = parse_doubao_utterances(transcript)
    sentences = utterances_to_sentences(utterances)
    segments = plan_segments(sentences, config)
    if no_export:
        output_audio_files = {}
    elif naming_context:
        output_audio_files = export_audio_segments_with_context(
            source_audio=source_audio,
            output_dir=output_path,
            segments=segments,
            sample_rate=config.sample_rate,
            channels=config.channels,
            segment_prefix=str(naming_context["segment_prefix"]),
        )
    else:
        output_audio_files = export_audio_segments(
            source_audio=source_audio,
            output_dir=output_path,
            segments=segments,
            sample_rate=config.sample_rate,
            channels=config.channels,
        )
    decisions = [
        {
            "segment_id": segment.segment_id,
            "start_time": round(segment.start_ms / 1000, 3),
            "end_time": round(segment.end_ms / 1000, 3),
            "cut_reason": segment.cut_reason,
            "boundary_type": segment.boundary_type,
            "flags": segment.flags,
            "text": segment.text,
        }
        for segment in segments
    ]
    benchmark = {
        "input_file": str(source_audio),
        "language": language,
        "outputs": {"segment_count": len(segments), "decision_count": len(decisions)},
        "runtime": config.to_summary_parameters(),
    }
    write_artifacts(
        output_dir=output_path,
        source_audio=str(source_audio),
        output_audio_files=output_audio_files,
        language=language,
        segments=segments,
        decisions=decisions,
        config=config,
        benchmark=benchmark,
    )
    if naming_context:
        write_traceable_manifest(
            output_dir=output_path,
            segments=segments,
            output_audio_files=output_audio_files,
            naming_context=naming_context,
        )
    return {"segments": segments, "decisions": decisions, "output_audio_files": output_audio_files}


def transcribe_recording_file_flash(
    input_audio: str | Path,
    output_dir: str | Path,
    language: str,
    bitrate: str = "32k",
    timeout_sec: int = 7200,
) -> dict[str, Any]:
    ensure_reference_importable()
    from doubao_sentence_segmenter.asr_client import (
        DEFAULT_DIRECT_BASE_URL,
        DEFAULT_FLASH_RESOURCE_ID,
        SUCCESS_STATUS_CODES,
    )

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    mp3_path = output_path / f"{Path(input_audio).stem}_flash.mp3"
    convert_to_mp3(input_audio, mp3_path, resolve_ffmpeg(), bitrate=bitrate)
    credentials = make_credentials()
    credentials.resource_id = DEFAULT_FLASH_RESOURCE_ID
    transcript = _recognize_recording_flash(
        file_path=mp3_path,
        language=language,
        credentials=credentials,
        base_url=DEFAULT_DIRECT_BASE_URL,
        timeout_sec=timeout_sec,
        success_status_codes=SUCCESS_STATUS_CODES,
    )
    _write_raw_transcript(output_path / "raw_transcript.json", transcript)
    return transcript


def transcribe_recording_file_standard(
    audio_url: str,
    output_dir: str | Path,
    language: str,
    audio_format: str = "mp3",
    poll_interval_sec: float = 5.0,
    timeout_sec: int = 7200,
) -> dict[str, Any]:
    result = StandardDoubaoAsrClient.from_env(timeout_sec=timeout_sec).transcribe_url(
        audio_url=audio_url,
        language=language,
        audio_format=audio_format,
        output_dir=output_dir,
        poll_interval_sec=poll_interval_sec,
        timeout_sec=timeout_sec,
    )
    return result["payload"]


class StandardDoubaoAsrClient:
    def __init__(self, credentials, base_url: str, timeout_sec: int = 60) -> None:
        ensure_reference_importable()
        from doubao_sentence_segmenter.asr_client import DoubaoAucClient

        self._client = DoubaoAucClient(credentials, base_url=base_url, timeout_sec=timeout_sec)

    @classmethod
    def from_env(cls, timeout_sec: int = 60) -> "StandardDoubaoAsrClient":
        ensure_reference_importable()
        from doubao_sentence_segmenter.asr_client import DEFAULT_BASE_URL

        credentials = make_credentials()
        credentials.resource_id = os.getenv("DOUBAO_AUC_RESOURCE_ID") or "volc.bigasr.auc"
        base_url = os.getenv("DOUBAO_AUC_BASE_URL") or DEFAULT_BASE_URL
        return cls(credentials, base_url=base_url, timeout_sec=timeout_sec)

    def transcribe_url(
        self,
        audio_url: str,
        language: str,
        audio_format: str,
        output_dir: str | Path,
        poll_interval_sec: float = 5.0,
        timeout_sec: int = 7200,
    ) -> dict[str, Any]:
        output = Path(output_dir)
        output.mkdir(parents=True, exist_ok=True)
        request_id = self.submit(audio_url, language=language, audio_format=audio_format)
        task = {"task_id": request_id, "audio_format": audio_format, "language": language}
        (output / "asr_task.json").write_text(json.dumps(task, ensure_ascii=False, indent=2), encoding="utf-8")
        payload = self.poll_with_retries(request_id, poll_interval_sec=poll_interval_sec, timeout_sec=timeout_sec)
        _write_raw_transcript(output / "raw_transcript.json", payload)
        log_id = getattr(self._client, "_log_ids_by_request", {}).get(request_id, "")
        return {"task_id": request_id, "log_id": log_id, "payload": payload}

    def submit(self, audio_url: str, language: str, audio_format: str) -> str:
        ensure_reference_importable()
        import uuid
        from doubao_sentence_segmenter.asr_client import DoubaoAsrError, SUCCESS_STATUS_CODES, _status_code

        request_id = str(uuid.uuid4())
        response = self._client.session.post(
            f"{self._client.base_url}/submit",
            headers=self._client._headers(request_id, sequence="-1"),
            data=json.dumps(standard_submit_payload(audio_url, language, audio_format), ensure_ascii=False).encode("utf-8"),
            timeout=self._client.timeout_sec,
        )
        self._client._raise_for_response(response)
        status = _status_code(response)
        if status and status not in SUCCESS_STATUS_CODES:
            raise DoubaoAsrError(f"Submit failed with status {status}: {response.text[:1000]}")
        final_request_id = response.headers.get("X-Api-Request-Id") or request_id
        log_id = response.headers.get("X-Tt-Logid")
        if log_id and hasattr(self._client, "_log_ids_by_request"):
            self._client._log_ids_by_request[final_request_id] = log_id
        return final_request_id

    def poll(self, request_id: str, poll_interval_sec: float = 5.0, timeout_sec: int = 7200) -> dict[str, Any]:
        return self._client.poll(request_id, poll_interval_sec=poll_interval_sec, timeout_sec=timeout_sec)

    def poll_with_retries(
        self,
        request_id: str,
        poll_interval_sec: float = 5.0,
        timeout_sec: int = 7200,
        retry_count: int = 6,
    ) -> dict[str, Any]:
        deadline = time.monotonic() + timeout_sec
        attempts = 0
        while True:
            remaining = max(1, int(deadline - time.monotonic()))
            try:
                return self.poll(request_id, poll_interval_sec=poll_interval_sec, timeout_sec=remaining)
            except Exception as exc:  # noqa: BLE001 - cloud query can return transient 5xx task states.
                attempts += 1
                if attempts > retry_count or not _retryable_poll_error(exc) or time.monotonic() >= deadline:
                    raise
                time.sleep(max(1.0, poll_interval_sec))


def standard_submit_payload(audio_url: str, language: str | None, audio_format: str | None) -> dict[str, Any]:
    audio: dict[str, Any] = {"url": audio_url}
    if audio_format:
        audio["format"] = audio_format.lstrip(".").lower()
    if language and language.lower() != "auto":
        audio["language"] = language
    return {
        "user": {"uid": "meeting_audio_pipeline"},
        "audio": audio,
        "request": {
            "model_name": "bigmodel",
            "enable_itn": True,
            "enable_punc": True,
            "enable_ddc": False,
            "show_utterances": True,
        },
    }


def _retryable_poll_error(exc: Exception) -> bool:
    text = str(exc)
    status_match = re.search(r"(?:status|http)\s+(\d+)", text, flags=re.IGNORECASE)
    if status_match:
        return status_match.group(1).startswith("5")
    retryable_fragments = ("timed out", "time-out", "timeout", "gateway time", "connection", "temporarily", "remote end closed")
    return any(fragment in text.lower() for fragment in retryable_fragments)


def _recognize_recording_flash(
    file_path: str | Path,
    language: str,
    credentials,
    base_url: str,
    timeout_sec: int,
    success_status_codes: set[str],
) -> dict[str, Any]:
    ensure_reference_importable()
    from doubao_sentence_segmenter.asr_client import DoubaoAucClient, DoubaoAsrError, _status_code
    import uuid

    client = DoubaoAucClient(credentials, base_url=base_url, timeout_sec=timeout_sec)
    request_id = str(uuid.uuid4())
    response = client.session.post(
        f"{client.base_url}/recognize/flash",
        headers=client._headers(request_id, sequence="-1"),
        data=json.dumps(recording_flash_payload(file_path, language), ensure_ascii=False).encode("utf-8"),
        timeout=timeout_sec,
    )
    client._raise_for_response(response)
    status = _status_code(response)
    if status not in success_status_codes:
        try:
            payload = response.json()
        except ValueError:
            payload = {}
        if isinstance(payload.get("result"), dict):
            return payload
        raise DoubaoAsrError(f"Flash recognition failed with status {status}: {response.text[:1000]}")
    return response.json()


def recording_flash_payload(file_path: str | Path, language: str | None) -> dict[str, Any]:
    file_data = Path(file_path).read_bytes()
    audio: dict[str, Any] = {"data": base64.b64encode(file_data).decode("utf-8"), "format": Path(file_path).suffix.lstrip(".").lower()}
    if language and language.lower() != "auto":
        audio["language"] = language
    return {
        "user": {"uid": "meeting_audio_pipeline"},
        "audio": audio,
        "request": {
            "model_name": "bigmodel",
            "enable_itn": True,
            "enable_punc": True,
            "enable_ddc": False,
            "show_utterances": True,
        },
    }


def export_audio_segments_with_context(
    source_audio: str | Path,
    output_dir: str | Path,
    segments: list[Any],
    sample_rate: int,
    channels: int,
    segment_prefix: str,
) -> dict[str, Path]:
    ensure_reference_importable()
    from doubao_sentence_segmenter.audio_exporter import AudioExportError, resolve_ffmpeg as _resolve_ffmpeg

    source_path = Path(source_audio)
    if not source_path.exists():
        raise AudioExportError(f"Source audio not found: {source_path}")
    segment_dir = Path(output_dir) / "segments"
    segment_dir.mkdir(parents=True, exist_ok=True)
    ffmpeg = _resolve_ffmpeg()
    output_files: dict[str, Path] = {}
    for index, segment in enumerate(segments, start=1):
        output_path = segment_dir / f"{segment_prefix}_seg{index:06d}_{int(segment.start_ms):07d}_{int(segment.end_ms):07d}.wav"
        command = [
            ffmpeg,
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-ss",
            f"{segment.start_ms / 1000:.3f}",
            "-to",
            f"{segment.end_ms / 1000:.3f}",
            "-i",
            str(source_path),
            "-ar",
            str(sample_rate),
            "-ac",
            str(channels),
            str(output_path),
        ]
        result = subprocess.run(command, capture_output=True, text=True)
        if result.returncode != 0:
            raise AudioExportError(
                f"ffmpeg failed for {segment.segment_id}: {result.stderr.strip() or result.stdout.strip()}"
            )
        output_files[segment.segment_id] = output_path
    return output_files


def write_traceable_manifest(
    output_dir: str | Path,
    segments: list[Any],
    output_audio_files: dict[str, Path],
    naming_context: dict[str, Any],
) -> None:
    output = Path(output_dir)
    rows = []
    for index, segment in enumerate(segments, start=1):
        segment_path = output_audio_files.get(segment.segment_id)
        rows.append(
            {
                "segment_index": index,
                "segment_id": segment.segment_id,
                "segment_audio_path": str(segment_path or ""),
                "source_key": naming_context.get("source_key", ""),
                "segment_uid": f"{naming_context.get('source_key', '')}_seg{index:06d}".strip("_"),
                "language": naming_context.get("language", ""),
                "domain": naming_context.get("domain", ""),
                "source_id": naming_context.get("source_id", ""),
                "source_audio_path": naming_context.get("source_audio_path", ""),
                "source_audio_name": Path(str(naming_context.get("source_audio_path", ""))).name,
                "tos_object_key": naming_context.get("tos_object_key", ""),
                "asr_task_id": naming_context.get("asr_task_id", ""),
                "asr_log_id": naming_context.get("asr_log_id", ""),
                "asr_audio_path": naming_context.get("asr_audio_path", ""),
                "start_ms": int(segment.start_ms),
                "end_ms": int(segment.end_ms),
                "duration_ms": int(segment.end_ms) - int(segment.start_ms),
                "text": segment.text,
                "cut_reason": segment.cut_reason,
                "boundary_type": segment.boundary_type,
                "flags": json.dumps(segment.flags, ensure_ascii=False),
                **_traceability_fields(naming_context),
            }
        )
    fields = list(rows[0].keys()) if rows else [
        "segment_index",
        "segment_id",
        "segment_audio_path",
        "source_key",
        "segment_uid",
        "language",
        "domain",
        "source_id",
        "source_audio_path",
        "tos_object_key",
        "asr_task_id",
        "start_ms",
        "end_ms",
        "text",
    ]
    (output / "manifest.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    with (output / "manifest.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def make_segment_prefix(language: str, domain: str, source_audio: str | Path) -> str:
    stem = _slug(Path(source_audio).stem, max_len=36)
    digest = hashlib.sha1(str(source_audio).encode("utf-8")).hexdigest()[:8]
    return "_".join(part for part in (_slug(language), _slug(domain), f"{stem}_{digest}") if part)


def _traceability_fields(naming_context: dict[str, Any]) -> dict[str, Any]:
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
    return {field: naming_context[field] for field in fields if field in naming_context and naming_context[field] not in (None, "")}


def _slug(value: str, max_len: int = 64) -> str:
    cleaned = re.sub(r"[^0-9A-Za-z._-]+", "_", str(value).strip())
    cleaned = cleaned.strip("._-") or "unknown"
    return cleaned[:max_len]


def resolve_ffmpeg() -> str:
    ensure_reference_importable()
    from doubao_sentence_segmenter.audio_exporter import resolve_ffmpeg as _resolve_ffmpeg

    return _resolve_ffmpeg()


def convert_to_mp3(input_audio: str | Path, output_audio: str | Path, ffmpeg_bin: str, bitrate: str = "32k") -> Path:
    output = Path(output_audio)
    output.parent.mkdir(parents=True, exist_ok=True)
    command = [
        ffmpeg_bin,
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-i",
        str(input_audio),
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
        raise RuntimeError(result.stderr.strip() or result.stdout.strip() or "ffmpeg mp3 conversion failed")
    return output


def _write_raw_transcript(path: Path, transcript: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(transcript, ensure_ascii=False, indent=2), encoding="utf-8")


class RealtimeDoubaoStreamingClient:
    def __init__(self, credentials, send_interval_sec: float | None = None) -> None:
        ensure_reference_importable()
        from doubao_sentence_segmenter.streaming_client import DoubaoStreamingClient

        self._client = DoubaoStreamingClient(credentials)
        self.send_interval_sec = send_interval_sec

    def transcribe_pcm_file(self, pcm_path: str | Path, language: str, chunk_ms: int = 200):
        ensure_reference_importable()
        import websocket
        from doubao_sentence_segmenter.asr_client import DoubaoAsrError
        from doubao_sentence_segmenter.streaming_client import (
            build_audio_request,
            build_full_client_request,
            normalize_streaming_responses,
            parse_server_message,
            streaming_request_payload,
        )
        import uuid

        request_id = str(uuid.uuid4())
        ws = websocket.create_connection(
            self._client.url,
            header=[f"{key}: {value}" for key, value in self._client._headers(request_id).items()],
            timeout=self._client.connect_timeout_sec,
        )
        responses = []
        errors = []
        done = threading.Event()
        interval = self.send_interval_sec if self.send_interval_sec is not None else 0.1

        def receive_loop():
            while not done.is_set():
                try:
                    parsed = parse_server_message(ws.recv())
                    responses.append(parsed["payload"])
                    if parsed.get("sequence") is not None and parsed["sequence"] < 0:
                        done.set()
                        return
                except Exception as exc:  # noqa: BLE001 - receiver reports async websocket failures.
                    errors.append(exc)
                    done.set()
                    return

        try:
            ws.send_binary(build_full_client_request(streaming_request_payload(language)))
            receiver = threading.Thread(target=receive_loop, daemon=True)
            receiver.start()
            pcm = Path(pcm_path).read_bytes()
            chunk_size = int(16000 * 2 * chunk_ms / 1000)
            if chunk_size <= 0:
                raise DoubaoAsrError(f"Invalid chunk_ms: {chunk_ms}")
            chunks = [pcm[index : index + chunk_size] for index in range(0, len(pcm), chunk_size)]
            for index, chunk in enumerate(chunks):
                if errors:
                    raise errors[0]
                if done.is_set() and index < len(chunks) - 1:
                    raise DoubaoAsrError("Streaming ASR connection closed before all audio chunks were sent.")
                if index and interval > 0:
                    time.sleep(interval)
                is_last = index == len(chunks) - 1
                ws.send_binary(build_audio_request(chunk, is_last=is_last))
            done.wait(timeout=max(60.0, len(chunks) * interval + 120.0))
            if errors:
                raise errors[0]
            return normalize_streaming_responses(responses)
        finally:
            done.set()
            ws.close()
