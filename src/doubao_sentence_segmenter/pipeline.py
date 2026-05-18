from __future__ import annotations

import time
from datetime import datetime
from pathlib import Path
from typing import Any

from .artifacts import write_artifacts
from .asr_client import (
    DEFAULT_DIRECT_BASE_URL,
    DEFAULT_FLASH_RESOURCE_ID,
    DoubaoAucClient,
    DoubaoCredentials,
    write_raw_transcript,
)
from .audio_exporter import export_audio_segments
from .config import SegmentationConfig
from .models import AudioSegmentPlan
from .segment_planner import plan_segments
from .sentence_alignment import utterances_to_sentences
from .streaming_pipeline import transcribe_local_streaming
from .transcript_parser import load_transcript, parse_doubao_utterances


def run_pipeline(
    input_audio: str | Path,
    output_dir: str | Path,
    language: str,
    config: SegmentationConfig,
    audio_url: str | None = None,
    transcript_json: str | Path | None = None,
    api_mode: str = "standard",
    credentials: DoubaoCredentials | None = None,
    poll_interval_sec: float = 5.0,
    api_timeout_sec: int = 3600,
    no_export: bool = False,
    ffmpeg_bin: str | None = None,
) -> dict[str, Any]:
    started_at = datetime.now().astimezone().isoformat()
    t0 = time.perf_counter()
    stages: dict[str, float] = {}

    def stage(name: str):
        return _StageTimer(stages, name)

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    with stage("transcribe_sec"):
        transcript = _load_or_transcribe(
            audio_url=audio_url,
            transcript_json=transcript_json,
            credentials=credentials,
            api_mode=api_mode,
            language=language,
            input_audio=input_audio,
            output_dir=output_path,
            poll_interval_sec=poll_interval_sec,
            api_timeout_sec=api_timeout_sec,
        )

    with stage("parse_transcript_sec"):
        utterances = parse_doubao_utterances(transcript)
        sentences = utterances_to_sentences(utterances)

    with stage("plan_segments_sec"):
        segments = plan_segments(sentences, config)
        decisions = _decisions(segments)

    with stage("export_audio_sec"):
        output_audio_files = (
            {}
            if no_export
            else export_audio_segments(
                source_audio=input_audio,
                output_dir=output_path,
                segments=segments,
                sample_rate=config.sample_rate,
                channels=config.channels,
                ffmpeg_bin=ffmpeg_bin,
            )
        )

    ended_at = datetime.now().astimezone().isoformat()
    benchmark = {
        "run_id": datetime.now().astimezone().strftime("%Y%m%dT%H%M%S%z"),
        "input_file": str(input_audio),
        "language": language,
        "started_at": started_at,
        "ended_at": ended_at,
        "wall_clock_sec": round(time.perf_counter() - t0, 6),
        "stages": stages,
        "outputs": {
            "segment_count": len(segments),
            "fallback_segment_count": sum(1 for segment in segments if segment.flags.get("fallback")),
            "decision_count": len(decisions),
        },
        "runtime": config.to_summary_parameters(),
    }

    with stage("write_artifacts_sec"):
        write_artifacts(
            output_dir=output_path,
            source_audio=str(input_audio),
            output_audio_files=output_audio_files,
            language=language,
            segments=segments,
            decisions=decisions,
            config=config,
            benchmark=benchmark,
        )
    return {
        "output_dir": str(output_path),
        "segments": segments,
        "benchmark": benchmark,
    }


def _load_or_transcribe(
    audio_url: str | None,
    transcript_json: str | Path | None,
    credentials: DoubaoCredentials | None,
    api_mode: str,
    language: str,
    input_audio: str | Path,
    output_dir: Path,
    poll_interval_sec: float,
    api_timeout_sec: int,
) -> dict[str, Any]:
    if transcript_json:
        return load_transcript(transcript_json)
    if api_mode == "streaming":
        streaming_credentials = credentials or DoubaoCredentials()
        transcript = transcribe_local_streaming(
            input_audio=input_audio,
            output_dir=output_dir,
            language=language,
            credentials=streaming_credentials,
        )
        write_raw_transcript(output_dir / "raw_transcript.json", transcript)
        return transcript
    if api_mode == "flash":
        flash_credentials = credentials or DoubaoCredentials()
        flash_credentials.resource_id = DEFAULT_FLASH_RESOURCE_ID
        client = DoubaoAucClient(flash_credentials, base_url=DEFAULT_DIRECT_BASE_URL, timeout_sec=api_timeout_sec)
        transcript = client.recognize_local_file(file_path=input_audio, language=language)
        write_raw_transcript(output_dir / "raw_transcript.json", transcript)
        return transcript
    if not audio_url:
        raise ValueError(
            "Cloud transcription requires --audio-url because Doubao recording-file ASR pulls audio from a URL. "
            "Use --transcript-json for an offline run."
        )
    client = DoubaoAucClient(credentials or DoubaoCredentials())
    transcript = client.transcribe_url(
        audio_url=audio_url,
        language=language,
        audio_format=Path(input_audio).suffix.lstrip("."),
        poll_interval_sec=poll_interval_sec,
        timeout_sec=api_timeout_sec,
    )
    write_raw_transcript(output_dir / "raw_transcript.json", transcript)
    return transcript


def _decisions(segments: list[AudioSegmentPlan]) -> list[dict[str, Any]]:
    return [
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


class _StageTimer:
    def __init__(self, stages: dict[str, float], name: str) -> None:
        self.stages = stages
        self.name = name
        self.started = 0.0

    def __enter__(self) -> None:
        self.started = time.perf_counter()

    def __exit__(self, exc_type, exc, tb) -> None:
        self.stages[self.name] = round(time.perf_counter() - self.started, 6)
