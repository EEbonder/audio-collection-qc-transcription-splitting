from __future__ import annotations

import json
import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable
import re


@dataclass(frozen=True, slots=True)
class AudioManifestRow:
    audio_path: str
    language: str
    domain: str
    source_id: str

    def to_dict(self) -> dict[str, str]:
        return {
            "audio_path": self.audio_path,
            "language": self.language,
            "domain": self.domain,
            "source_id": self.source_id,
        }


LANGUAGE_PREFIX_MAP = {
    "zh": "zh-CN",
    "en": "en-US",
    "fr": "fr-FR",
    "de": "de-DE",
    "it": "it-IT",
    "es": "es-MX",
    "pt": "pt-BR",
    "ar": "ar-SA",
    "ru": "ru-RU",
    "id": "id-ID",
    "ms": "ms-MY",
    "vi": "vi-VN",
    "th": "th-TH",
    "ja": "ja-JP",
    "ko": "ko-KR",
}

LANGUAGE_CODE_RE = re.compile(r"^[a-z]{2,3}-[A-Z]{2}$")


def discover_audio_files(audio_dir: str | Path, suffixes: tuple[str, ...] = (".wav", ".mp3", ".m4a", ".ogg")) -> list[AudioManifestRow]:
    rows: list[AudioManifestRow] = []
    for path in sorted(Path(audio_dir).iterdir()):
        if not path.is_file() or path.suffix.lower() not in suffixes:
            continue
        rows.append(row_from_path(path))
    return rows


def apply_language_overrides(
    rows: Iterable[AudioManifestRow],
    language_overrides: dict[str, str] | None,
) -> list[AudioManifestRow]:
    if not language_overrides:
        return list(rows)
    updated: list[AudioManifestRow] = []
    for row in rows:
        filename = Path(row.audio_path).name
        language = language_overrides.get(filename) or language_overrides.get(row.source_id) or language_overrides.get("*") or row.language
        updated.append(AudioManifestRow(row.audio_path, language, row.domain, row.source_id))
    return updated


def row_from_path(path: str | Path) -> AudioManifestRow:
    audio_path = Path(path)
    parts = audio_path.stem.split("_")
    prefix = parts[0].lower() if parts else ""
    if len(parts) == 1 and LANGUAGE_CODE_RE.match(audio_path.stem):
        return AudioManifestRow(str(audio_path), audio_path.stem, "", audio_path.stem)
    language = LANGUAGE_PREFIX_MAP.get(prefix, prefix)
    if len(parts) >= 4:
        domain = "_".join(parts[1:-2])
        source_id = "_".join(parts[-2:])
    elif len(parts) >= 3:
        domain = parts[1]
        source_id = parts[2]
    else:
        domain = ""
        source_id = audio_path.stem
    return AudioManifestRow(str(audio_path), language, domain, source_id)


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    jsonl_path = Path(path)
    if not jsonl_path.exists():
        return rows
    for line in jsonl_path.read_text(encoding="utf-8-sig").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def read_manifest(path: str | Path) -> list[dict[str, Any]]:
    manifest_path = Path(path)
    if manifest_path.suffix.lower() == ".csv":
        return read_csv_manifest(manifest_path)
    return read_jsonl(manifest_path)


def read_csv_manifest(path: str | Path) -> list[dict[str, Any]]:
    csv_path = Path(path)
    if not csv_path.exists():
        return []
    with csv_path.open("r", encoding="utf-8-sig", newline="") as handle:
        return [dict(row) for row in csv.DictReader(handle)]


def write_jsonl(path: str | Path, rows: Iterable[dict[str, Any]]) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
