from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Any

from .asr_client import DoubaoCredentials
from .audio_exporter import resolve_ffmpeg
from .streaming_client import DoubaoStreamingClient


def transcribe_local_streaming(
    input_audio: str | Path,
    output_dir: str | Path,
    language: str,
    credentials: DoubaoCredentials,
    ffmpeg_bin: str | None = None,
    chunk_ms: int = 200,
) -> dict[str, Any]:
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    pcm_path = output_path / "input_16k_mono.pcm"
    ffmpeg = ffmpeg_bin or resolve_ffmpeg()
    subprocess.run(build_pcm_command(ffmpeg, str(input_audio), str(pcm_path)), check=True)
    client = DoubaoStreamingClient(credentials)
    return client.transcribe_pcm_file(pcm_path, language=language, chunk_ms=chunk_ms)


def build_pcm_command(ffmpeg: str, input_audio: str, pcm_path: str) -> list[str]:
    return [
        ffmpeg,
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-i",
        input_audio,
        "-ar",
        "16000",
        "-ac",
        "1",
        "-f",
        "s16le",
        pcm_path,
    ]
