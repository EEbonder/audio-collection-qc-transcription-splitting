from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Iterable


HANDOFF_DIR_NAME = "handoff"


def export_handoff(run_root: str | Path, output_dir: str | Path | None = None) -> dict[str, Any]:
    root = Path(run_root)
    output = Path(output_dir) if output_dir is not None else root / HANDOFF_DIR_NAME
    output.mkdir(parents=True, exist_ok=True)

    accepted_rows = _read_jsonl(root / "reports" / "quality_curated" / "accepted.jsonl")
    handoff_rows = [_to_handoff_row(root, row) for row in accepted_rows]
    source_rows = [_to_source_metadata_row(row) for row in handoff_rows]

    _write_jsonl(output / "accepted_manifest.jsonl", handoff_rows)
    _write_csv(output / "accepted_manifest.csv", handoff_rows)
    _write_jsonl(output / "source_metadata.jsonl", source_rows)
    _write_csv(output / "source_metadata.csv", source_rows)

    summary = {
        "run_root": str(root),
        "output_dir": str(output),
        "accepted_count": len(handoff_rows),
        "accepted_manifest_jsonl": str(output / "accepted_manifest.jsonl"),
        "accepted_manifest_csv": str(output / "accepted_manifest.csv"),
        "source_metadata_jsonl": str(output / "source_metadata.jsonl"),
        "source_metadata_csv": str(output / "source_metadata.csv"),
        "downstream_manifest_contract": "accepted_manifest.jsonl fields audio_path/language/domain/source_id plus traceability fields",
    }
    (output / "handoff_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    (output / "README_handoff.md").write_text(_handoff_readme(summary), encoding="utf-8")
    return summary


def _to_handoff_row(run_root: Path, row: dict[str, Any]) -> dict[str, Any]:
    audio_path = _resolve_audio_path(run_root, str(row.get("local_audio_path") or row.get("audio_path") or ""))
    language = str(row.get("language_target") or row.get("language") or "")
    source_id = str(row.get("video_id_or_bvid") or row.get("source_id") or audio_path.stem)
    audio_sha256 = str(row.get("audio_sha256") or row.get("source_audio_sha256") or "")
    return {
        "audio_path": str(audio_path.resolve()),
        "language": language,
        "domain": str(row.get("domain") or ""),
        "source_id": source_id,
        "quality_status": str(row.get("quality_status") or "accepted"),
        "quality_report": str((run_root / "reports" / "quality_curated" / "accepted.jsonl").resolve()),
        "bucket_id": str(row.get("bucket_id") or ""),
        "platform": str(row.get("platform") or ""),
        "source_url": str(row.get("source_url") or ""),
        "video_id_or_bvid": str(row.get("video_id_or_bvid") or ""),
        "title": str(row.get("title") or ""),
        "uploader": str(row.get("uploader") or ""),
        "duration_sec": _int_or_empty(row.get("duration_sec")),
        "meeting_type": str(row.get("meeting_type") or ""),
        "audio_sha256": audio_sha256,
        "source_audio_sha256": audio_sha256,
        "quality_reason": str(row.get("quality_reason") or ""),
        "quality_confidence": _float_or_empty(row.get("quality_confidence")),
        "collection_run_root": str(run_root.resolve()),
        "local_audio_path": str(audio_path.resolve()),
    }


def _resolve_audio_path(run_root: Path, value: str) -> Path:
    path = Path(value)
    if path.is_absolute():
        return path
    if path.parts and path.parts[0].lower() == run_root.name.lower():
        return run_root.parent / path
    candidate = run_root / path
    if candidate.exists():
        return candidate
    cwd_candidate = Path.cwd() / path
    if cwd_candidate.exists():
        return cwd_candidate
    return candidate


def _to_source_metadata_row(row: dict[str, Any]) -> dict[str, Any]:
    return {
        "source_id": row["source_id"],
        "audio_path": row["audio_path"],
        "language": row["language"],
        "domain": row["domain"],
        "bucket_id": row["bucket_id"],
        "platform": row["platform"],
        "source_url": row["source_url"],
        "video_id_or_bvid": row["video_id_or_bvid"],
        "title": row["title"],
        "uploader": row["uploader"],
        "duration_sec": row["duration_sec"],
        "meeting_type": row["meeting_type"],
        "source_audio_sha256": row["source_audio_sha256"],
        "quality_status": row["quality_status"],
        "quality_reason": row["quality_reason"],
        "quality_confidence": row["quality_confidence"],
    }


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        raise FileNotFoundError(f"Missing accepted quality report: {path}")
    return [json.loads(line) for line in path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]


def _write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    fields = _fieldnames(rows)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _fieldnames(rows: list[dict[str, Any]]) -> list[str]:
    if not rows:
        return ["audio_path", "language", "domain", "source_id", "quality_status", "source_url"]
    keys = {key for row in rows for key in row}
    preferred = [
        "audio_path",
        "language",
        "domain",
        "source_id",
        "quality_status",
        "quality_report",
        "bucket_id",
        "platform",
        "source_url",
        "video_id_or_bvid",
        "title",
        "uploader",
        "duration_sec",
        "meeting_type",
        "audio_sha256",
        "source_audio_sha256",
        "quality_reason",
        "quality_confidence",
        "collection_run_root",
        "local_audio_path",
    ]
    return [key for key in preferred if key in keys] + sorted(keys - set(preferred))


def _int_or_empty(value: Any) -> Any:
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return ""


def _float_or_empty(value: Any) -> Any:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return ""
    return int(number) if number.is_integer() else number


def _handoff_readme(summary: dict[str, Any]) -> str:
    manifest = str(Path(summary["accepted_manifest_jsonl"]).resolve())
    return f"""# Meeting Audio Handoff

Use `accepted_manifest.jsonl` as the direct input for the downstream quality/segmentation project.

Run from the downstream project root:

```powershell
C:\\Users\\yan\\.conda\\envs\\audioseg311\\python.exe .\\run_segment_accepted.py `
  --manifest-path "{manifest}" `
  --output-dir ".\\outputs\\segments_<run_id>" `
  --asr-backend standard_tos
```

Traceability contract:

- `audio_path + start_ms + end_ms` locates the segment inside the long audio.
- `source_url` locates the original public video page.
- `source_audio_sha256` verifies the local long-audio file.
"""
