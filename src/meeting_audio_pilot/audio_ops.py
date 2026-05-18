from __future__ import annotations

import hashlib
import wave
from pathlib import Path


def slice_wav_samples(source: Path, output: Path, offset_sec: int, duration_sec: int) -> None:
    with wave.open(str(source), "rb") as reader:
        framerate = reader.getframerate()
        sampwidth = reader.getsampwidth()
        nchannels = reader.getnchannels()
        start_frame = int(offset_sec * framerate)
        frame_count = int(duration_sec * framerate)
        reader.setpos(start_frame)
        frames = reader.readframes(frame_count)

    output.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(output), "wb") as writer:
        writer.setframerate(framerate)
        writer.setsampwidth(sampwidth)
        writer.setnchannels(nchannels)
        writer.writeframes(frames)


def compute_audio_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()

