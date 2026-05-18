from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass(slots=True)
class RuntimeManifest:
    python_executable: str
    ffmpeg_path: str
    env_name: str
    dependency_versions: dict[str, str]


def build_runtime_manifest(
    python_executable: str,
    ffmpeg_path: str,
    env_name: str,
    dependency_versions: dict[str, str],
) -> RuntimeManifest:
    return RuntimeManifest(
        python_executable=python_executable,
        ffmpeg_path=ffmpeg_path,
        env_name=env_name,
        dependency_versions=dependency_versions,
    )


def save_runtime_manifest(path: Path, manifest: RuntimeManifest) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(asdict(manifest), ensure_ascii=False, indent=2), encoding="utf-8")

