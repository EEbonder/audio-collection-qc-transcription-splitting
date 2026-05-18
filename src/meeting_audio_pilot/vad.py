from __future__ import annotations

import contextlib
import importlib
import math
import struct
import wave
from pathlib import Path

from meeting_audio_pilot.sampling import SpeechInterval

_SUPPORTED_FRAME_MS = {10, 20, 30}


def detect_speech_intervals(
    wav_path: str | Path,
    *,
    use_webrtcvad: bool = True,
    webrtcvad_mode: int = 2,
    frame_duration_ms: int = 30,
    energy_threshold: int = 700,
    min_silence_duration_sec: float = 0.3,
    min_speech_duration_sec: float = 0.5,
) -> list[SpeechInterval]:
    path = Path(wav_path)
    pcm_bytes, sample_rate = _read_mono_16k_pcm16(path)
    frame_size_bytes = _frame_size_bytes(sample_rate, frame_duration_ms)
    flags = _detect_frame_flags(
        pcm_bytes,
        sample_rate,
        frame_size_bytes=frame_size_bytes,
        use_webrtcvad=use_webrtcvad,
        webrtcvad_mode=webrtcvad_mode,
        energy_threshold=energy_threshold,
    )
    intervals = _flags_to_intervals(flags, frame_duration_ms / 1000.0)
    return _merge_and_filter_intervals(
        intervals,
        min_silence_duration_sec=min_silence_duration_sec,
        min_speech_duration_sec=min_speech_duration_sec,
    )


def _read_mono_16k_pcm16(path: Path) -> tuple[bytes, int]:
    with contextlib.closing(wave.open(str(path), "rb")) as handle:
        channels = handle.getnchannels()
        sample_width = handle.getsampwidth()
        sample_rate = handle.getframerate()
        if channels != 1 or sample_width != 2 or sample_rate != 16000:
            raise ValueError("detect_speech_intervals requires mono 16k PCM16 WAV input")
        return handle.readframes(handle.getnframes()), sample_rate


def _frame_size_bytes(sample_rate: int, frame_duration_ms: int) -> int:
    if frame_duration_ms not in _SUPPORTED_FRAME_MS:
        raise ValueError("frame_duration_ms must be one of 10, 20, 30")
    samples_per_frame = sample_rate * frame_duration_ms // 1000
    return samples_per_frame * 2


def _detect_frame_flags(
    pcm_bytes: bytes,
    sample_rate: int,
    *,
    frame_size_bytes: int,
    use_webrtcvad: bool,
    webrtcvad_mode: int,
    energy_threshold: int,
) -> list[bool]:
    frames = list(_iter_frames(pcm_bytes, frame_size_bytes))
    if not frames:
        return []

    if use_webrtcvad:
        vad_module = _load_webrtcvad()
        if vad_module is not None:
            vad = vad_module.Vad(webrtcvad_mode)
            return [vad.is_speech(frame, sample_rate) for frame in frames]

    return [_frame_rms(frame) >= energy_threshold for frame in frames]


def _load_webrtcvad():
    try:
        return importlib.import_module("webrtcvad")
    except ImportError:
        return None


def _iter_frames(pcm_bytes: bytes, frame_size_bytes: int):
    for start in range(0, len(pcm_bytes), frame_size_bytes):
        frame = pcm_bytes[start : start + frame_size_bytes]
        if len(frame) == frame_size_bytes:
            yield frame


def _frame_rms(frame: bytes) -> int:
    sample_count = len(frame) // 2
    if sample_count == 0:
        return 0
    samples = struct.unpack("<" + "h" * sample_count, frame)
    mean_square = sum(sample * sample for sample in samples) / sample_count
    return int(round(math.sqrt(mean_square)))


def _flags_to_intervals(flags: list[bool], frame_duration_sec: float) -> list[tuple[float, float]]:
    intervals: list[tuple[float, float]] = []
    start_index: int | None = None
    for index, is_speech in enumerate(flags):
        if is_speech and start_index is None:
            start_index = index
        if not is_speech and start_index is not None:
            intervals.append((start_index * frame_duration_sec, index * frame_duration_sec))
            start_index = None
    if start_index is not None:
        intervals.append((start_index * frame_duration_sec, len(flags) * frame_duration_sec))
    return intervals


def _merge_and_filter_intervals(
    intervals: list[tuple[float, float]],
    *,
    min_silence_duration_sec: float,
    min_speech_duration_sec: float,
) -> list[SpeechInterval]:
    if not intervals:
        return []

    merged: list[list[float]] = [[intervals[0][0], intervals[0][1]]]
    for start_sec, end_sec in intervals[1:]:
        current = merged[-1]
        gap_sec = start_sec - current[1]
        if gap_sec < min_silence_duration_sec:
            current[1] = max(current[1], end_sec)
            continue
        merged.append([start_sec, end_sec])

    return [
        SpeechInterval(start_sec=start_sec, end_sec=end_sec)
        for start_sec, end_sec in merged
        if (end_sec - start_sec) >= min_speech_duration_sec
    ]
