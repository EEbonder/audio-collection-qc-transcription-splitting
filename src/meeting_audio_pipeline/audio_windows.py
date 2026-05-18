from __future__ import annotations

import copy
import json
import math
import random
import re
import subprocess
import tempfile
import wave
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True, slots=True)
class TimeWindow:
    start_sec: float
    end_sec: float

    @property
    def duration_sec(self) -> float:
        return round(max(0.0, self.end_sec - self.start_sec), 6)

    def to_dict(self) -> dict[str, float]:
        return {"start_sec": round(self.start_sec, 3), "end_sec": round(self.end_sec, 3), "duration_sec": round(self.duration_sec, 3)}


@dataclass(frozen=True, slots=True)
class AudioInfo:
    path: str
    duration_sec: float
    sample_rate: int
    channels: int
    sample_width_bytes: int
    frames: int

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["duration_sec"] = round(self.duration_sec, 3)
        return data


def read_wav_info(path: str | Path) -> AudioInfo:
    audio_path = Path(path)
    with wave.open(str(audio_path), "rb") as handle:
        frames = handle.getnframes()
        sample_rate = handle.getframerate()
        return AudioInfo(
            path=str(audio_path),
            duration_sec=frames / sample_rate,
            sample_rate=sample_rate,
            channels=handle.getnchannels(),
            sample_width_bytes=handle.getsampwidth(),
            frames=frames,
        )


def read_audio_info(path: str | Path) -> AudioInfo:
    audio_path = Path(path)
    if audio_path.suffix.lower() == ".wav":
        return read_wav_info(audio_path)
    return _probe_audio_info(audio_path)


def _probe_audio_info(path: Path) -> AudioInfo:
    info = _probe_audio_info_with_soundfile(path)
    if info is not None:
        return info
    info = _probe_audio_info_with_ffprobe(path)
    if info is not None:
        return info
    return _probe_audio_info_with_ffmpeg(path)


def _probe_audio_info_with_soundfile(path: Path) -> AudioInfo | None:
    try:
        import soundfile as sf
    except ImportError:
        return None
    try:
        with sf.SoundFile(str(path)) as handle:
            return AudioInfo(
                path=str(path),
                duration_sec=len(handle) / handle.samplerate,
                sample_rate=handle.samplerate,
                channels=handle.channels,
                sample_width_bytes=0,
                frames=len(handle),
            )
    except Exception:
        return None


def _probe_audio_info_with_ffprobe(path: Path) -> AudioInfo | None:
    ffprobe = _resolve_ffprobe()
    command = [
        ffprobe,
        "-v",
        "error",
        "-print_format",
        "json",
        "-show_entries",
        "format=duration:stream=sample_rate,channels",
        str(path),
    ]
    try:
        result = subprocess.run(command, capture_output=True, text=True)
    except FileNotFoundError:
        return None
    if result.returncode != 0:
        return None
    payload = json.loads(result.stdout)
    streams = payload.get("streams") or []
    first_stream = streams[0] if streams else {}
    duration = float((payload.get("format") or {}).get("duration") or 0.0)
    sample_rate = int(first_stream.get("sample_rate") or 0)
    channels = int(first_stream.get("channels") or 0)
    return AudioInfo(
        path=str(path),
        duration_sec=duration,
        sample_rate=sample_rate,
        channels=channels,
        sample_width_bytes=0,
        frames=0,
    )


def _probe_audio_info_with_ffmpeg(path: Path) -> AudioInfo:
    command = [_resolve_ffmpeg(), "-hide_banner", "-i", str(path), "-f", "null", "-"]
    result = subprocess.run(command, capture_output=True, text=True)
    text = f"{result.stderr}\n{result.stdout}"
    match = re.search(r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)", text)
    if not match:
        raise RuntimeError(text.strip() or "ffmpeg audio metadata failed")
    hours, minutes, seconds = match.groups()
    duration = int(hours) * 3600 + int(minutes) * 60 + float(seconds)
    return AudioInfo(
        path=str(path),
        duration_sec=duration,
        sample_rate=0,
        channels=0,
        sample_width_bytes=0,
        frames=0,
    )


def _resolve_ffmpeg() -> str:
    try:
        import imageio_ffmpeg
    except ImportError:
        return "ffmpeg"
    return imageio_ffmpeg.get_ffmpeg_exe()


def _resolve_ffprobe() -> str:
    try:
        import imageio_ffmpeg
    except ImportError:
        return "ffprobe"
    ffmpeg = Path(imageio_ffmpeg.get_ffmpeg_exe())
    candidate = ffmpeg.with_name("ffprobe.exe")
    if candidate.exists():
        return str(candidate)
    return "ffprobe"


def choose_sample_windows(
    duration_sec: float,
    sample_count: int = 12,
    sample_sec: float = 20.0,
    seed: int = 20260507,
) -> list[TimeWindow]:
    if duration_sec <= 0 or sample_count <= 0 or sample_sec <= 0:
        return []
    if duration_sec <= sample_sec:
        return [TimeWindow(0.0, round(duration_sec, 3))]

    starts = [0.0, max(0.0, (duration_sec - sample_sec) / 2), max(0.0, duration_sec - sample_sec)]
    remaining = max(0, sample_count - len(starts))
    rng = random.Random(seed)
    if remaining:
        max_start = max(0.0, duration_sec - sample_sec)
        bucket = max_start / remaining
        for index in range(remaining):
            left = bucket * index
            right = bucket * (index + 1)
            starts.append(rng.uniform(left, right))

    windows_by_key: dict[tuple[int, int], TimeWindow] = {}
    seen: set[tuple[int, int]] = set()
    for start in starts:
        bounded_start = min(max(0.0, start), max(0.0, duration_sec - sample_sec))
        end = min(duration_sec, bounded_start + sample_sec)
        key = (round(bounded_start * 1000), round(end * 1000))
        if key in seen:
            continue
        seen.add(key)
        windows_by_key[key] = TimeWindow(round(bounded_start, 3), round(end, 3))
    return list(windows_by_key.values())[:sample_count]


def detect_long_non_speech_intervals(
    audio_path: str | Path,
    min_gap_sec: float = 180.0,
    frame_ms: int = 30,
    aggressiveness: int = 2,
    bridge_speech_gap_sec: float = 0.6,
) -> list[TimeWindow]:
    try:
        import webrtcvad
    except ImportError as exc:
        raise RuntimeError("webrtcvad is required for long non-speech detection.") from exc

    path = _ensure_vad_ready_wav(Path(audio_path))
    cleanup_path = path if path != Path(audio_path) else None
    try:
        with wave.open(str(path), "rb") as handle:
            sample_rate = handle.getframerate()
            channels = handle.getnchannels()
            sample_width = handle.getsampwidth()
            if sample_rate != 16000 or channels != 1 or sample_width != 2:
                raise ValueError(f"VAD expects 16kHz mono 16-bit PCM WAV, got {sample_rate}Hz/{channels}ch/{sample_width}B.")
            frames = handle.readframes(handle.getnframes())
            duration_sec = handle.getnframes() / sample_rate
    finally:
        if cleanup_path and cleanup_path.exists():
            cleanup_path.unlink(missing_ok=True)

    frame_bytes = int(sample_rate * sample_width * frame_ms / 1000)
    vad = webrtcvad.Vad(aggressiveness)
    speech_flags = [
        vad.is_speech(frames[index : index + frame_bytes], sample_rate)
        for index in range(0, len(frames) - frame_bytes + 1, frame_bytes)
    ]
    if not speech_flags:
        return [TimeWindow(0.0, round(duration_sec, 3))] if duration_sec >= min_gap_sec else []

    bridge_frames = max(0, int(round(bridge_speech_gap_sec * 1000 / frame_ms)))
    flags = speech_flags[:]
    index = 0
    while index < len(flags):
        if not flags[index]:
            index += 1
            continue
        end = index
        while end < len(flags) and flags[end]:
            end += 1
        if index > 0 and end < len(flags) and (end - index) <= bridge_frames:
            for fill_index in range(index, end):
                flags[fill_index] = False
        index = end

    intervals: list[TimeWindow] = []
    index = 0
    while index < len(flags):
        if flags[index]:
            index += 1
            continue
        end = index
        while end < len(flags) and not flags[end]:
            end += 1
        start_sec = index * frame_ms / 1000
        end_sec = min(duration_sec, end * frame_ms / 1000)
        if end_sec - start_sec >= min_gap_sec:
            intervals.append(TimeWindow(round(start_sec, 3), round(end_sec, 3)))
        index = end
    return intervals


def _ensure_vad_ready_wav(path: Path) -> Path:
    try:
        with wave.open(str(path), "rb") as handle:
            if handle.getframerate() == 16000 and handle.getnchannels() == 1 and handle.getsampwidth() == 2:
                return path
    except wave.Error:
        pass
    try:
        import imageio_ffmpeg
    except ImportError as exc:
        raise RuntimeError("imageio-ffmpeg is required to normalize audio for VAD.") from exc
    temp = Path(tempfile.NamedTemporaryFile(prefix="meeting_vad_", suffix=".wav", delete=False).name)
    command = [
        imageio_ffmpeg.get_ffmpeg_exe(),
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-i",
        str(path),
        "-ar",
        "16000",
        "-ac",
        "1",
        str(temp),
    ]
    result = subprocess.run(command, capture_output=True, text=True)
    if result.returncode != 0:
        temp.unlink(missing_ok=True)
        raise RuntimeError(result.stderr.strip() or result.stdout.strip() or "ffmpeg VAD normalization failed")
    return temp


def build_processing_windows(
    duration_sec: float,
    skipped_intervals: list[TimeWindow],
    padding_sec: float = 2.0,
    min_window_sec: float = 5.0,
    min_skip_sec: float = 180.0,
) -> list[TimeWindow]:
    if duration_sec <= 0:
        return []
    if not skipped_intervals:
        return [TimeWindow(0.0, round(duration_sec, 3))]

    windows: list[TimeWindow] = []
    cursor = 0.0
    long_intervals = [interval for interval in skipped_intervals if interval.duration_sec >= min_skip_sec]
    if not long_intervals:
        return [TimeWindow(0.0, round(duration_sec, 3))]

    for interval in sorted(long_intervals, key=lambda item: item.start_sec):
        start = max(0.0, min(interval.start_sec, duration_sec))
        end = max(0.0, min(interval.end_sec, duration_sec))
        candidate_end = min(duration_sec, start + padding_sec)
        if candidate_end - cursor >= min_window_sec:
            windows.append(TimeWindow(round(cursor, 3), round(candidate_end, 3)))
        cursor = max(cursor, max(0.0, end - padding_sec))
    if duration_sec - cursor >= min_window_sec:
        windows.append(TimeWindow(round(cursor, 3), round(duration_sec, 3)))
    return windows


def estimate_cloud_seconds(windows: list[TimeWindow]) -> float:
    return round(sum(window.duration_sec for window in windows), 3)


def split_windows(
    windows: list[TimeWindow],
    max_window_sec: float = 300.0,
    overlap_sec: float = 2.0,
) -> list[TimeWindow]:
    split: list[TimeWindow] = []
    for window in windows:
        if window.duration_sec <= max_window_sec:
            split.append(window)
            continue
        cursor = window.start_sec
        while cursor < window.end_sec:
            end = min(window.end_sec, cursor + max_window_sec)
            if end - cursor > 0:
                split.append(TimeWindow(round(cursor, 3), round(end, 3)))
            if end >= window.end_sec:
                break
            cursor = max(cursor + 1.0, end - overlap_sec)
    return split


def shift_transcript_timestamps(transcript: dict[str, Any], offset_ms: int) -> dict[str, Any]:
    shifted = copy.deepcopy(transcript)

    def visit(value: Any) -> None:
        if isinstance(value, dict):
            for key in ("start_time", "end_time", "start_ms", "end_ms", "start", "end"):
                if key in value:
                    try:
                        value[key] = int(round(float(value[key]))) + offset_ms
                    except (TypeError, ValueError):
                        pass
            for nested in value.values():
                visit(nested)
        elif isinstance(value, list):
            for item in value:
                visit(item)

    visit(shifted)
    return shifted


def merge_transcripts(transcripts: list[dict[str, Any]]) -> dict[str, Any]:
    utterances: list[dict[str, Any]] = []
    texts: list[str] = []
    for transcript in transcripts:
        result = transcript.get("result") if isinstance(transcript.get("result"), dict) else transcript
        current = result.get("utterances") or result.get("utterance") or []
        if isinstance(current, list):
            utterances.extend(item for item in current if isinstance(item, dict))
        text = str(result.get("text") or "").strip()
        if text:
            texts.append(text)
    return {"result": {"text": " ".join(texts).strip(), "utterances": utterances}, "window_transcripts": transcripts}


def write_json(path: str | Path, payload: Any) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def export_window_wav(
    source_audio: str | Path,
    window: TimeWindow,
    output_path: str | Path,
    ffmpeg_bin: str,
    sample_rate: int = 16000,
    channels: int = 1,
) -> Path:
    output = Path(output_path)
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
        str(sample_rate),
        "-ac",
        str(channels),
        str(output),
    ]
    result = subprocess.run(command, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(result.stderr.strip() or result.stdout.strip() or "ffmpeg window export failed")
    return output


def safe_stem(path: str | Path) -> str:
    return Path(path).stem.replace(" ", "_")
