from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

from .models import AudioSegmentPlan


class AudioExportError(RuntimeError):
    pass


def export_audio_segments(
    source_audio: str | Path,
    output_dir: str | Path,
    segments: list[AudioSegmentPlan],
    sample_rate: int = 16000,
    channels: int = 1,
    ffmpeg_bin: str | None = None,
) -> dict[str, Path]:
    source_path = Path(source_audio)
    if not source_path.exists():
        raise AudioExportError(f"Source audio not found: {source_path}")
    segment_dir = Path(output_dir) / "segments"
    segment_dir.mkdir(parents=True, exist_ok=True)
    ffmpeg = resolve_ffmpeg(ffmpeg_bin)
    output_files: dict[str, Path] = {}
    for segment in segments:
        output_path = segment_dir / f"{segment.segment_id}.wav"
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


def resolve_ffmpeg(ffmpeg_bin: str | None = None) -> str:
    if ffmpeg_bin:
        return ffmpeg_bin
    on_path = shutil.which("ffmpeg")
    if on_path:
        return on_path
    try:
        import imageio_ffmpeg
    except ImportError as exc:
        raise AudioExportError("Install ffmpeg or imageio-ffmpeg before exporting audio.") from exc
    return imageio_ffmpeg.get_ffmpeg_exe()
