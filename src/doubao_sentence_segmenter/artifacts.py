from __future__ import annotations

import csv
import json
from pathlib import Path
from statistics import mean, median
from typing import Any

from .config import SegmentationConfig
from .models import AudioSegmentPlan


MANIFEST_FIELDS = [
    "segment_id",
    "start_time",
    "end_time",
    "duration",
    "text",
    "language",
    "cut_reason",
    "boundary_type",
    "confidence",
    "flags",
    "source_audio",
    "output_file",
]


def write_artifacts(
    output_dir: str | Path,
    source_audio: str,
    output_audio_files: dict[str, str | Path],
    language: str,
    segments: list[AudioSegmentPlan],
    decisions: list[dict[str, Any]],
    config: SegmentationConfig,
    benchmark: dict[str, Any],
) -> None:
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    (output_path / "segments").mkdir(parents=True, exist_ok=True)

    manifest = [
        _manifest_row(segment, source_audio, output_audio_files.get(segment.segment_id), language)
        for segment in segments
    ]
    _write_json(output_path / "manifest.json", manifest)
    _write_csv(output_path / "manifest.csv", MANIFEST_FIELDS, manifest)
    _write_json(output_path / "decisions.json", decisions)
    _write_json(output_path / "summary.json", _summary(source_audio, language, segments, decisions, config))
    _write_json(output_path / "benchmark.json", benchmark)
    _write_csv(output_path / "benchmark.csv", list(_flatten(benchmark).keys()), [_flatten(benchmark)])
    _write_report(output_path / "report.html", manifest)


def _manifest_row(
    segment: AudioSegmentPlan,
    source_audio: str,
    output_audio: str | Path | None,
    language: str,
) -> dict[str, str]:
    confidence_values = [word.confidence for word in segment.words if word.confidence is not None]
    confidence = "" if not confidence_values else f"{mean(confidence_values):.4f}"
    return {
        "segment_id": segment.segment_id,
        "start_time": _sec(segment.start_ms),
        "end_time": _sec(segment.end_ms),
        "duration": _sec(segment.duration_ms),
        "text": segment.text,
        "language": language,
        "cut_reason": segment.cut_reason,
        "boundary_type": segment.boundary_type,
        "confidence": confidence,
        "flags": json.dumps(segment.flags, ensure_ascii=False, sort_keys=True),
        "source_audio": source_audio,
        "output_file": str(output_audio or ""),
    }


def _summary(
    source_audio: str,
    language: str,
    segments: list[AudioSegmentPlan],
    decisions: list[dict[str, Any]],
    config: SegmentationConfig,
) -> dict[str, Any]:
    durations = [segment.duration_ms / 1000 for segment in segments]
    stats = {
        "min": round(min(durations), 3) if durations else 0,
        "max": round(max(durations), 3) if durations else 0,
        "mean": round(mean(durations), 3) if durations else 0,
        "median": round(median(durations), 3) if durations else 0,
    }
    return {
        "input_file": source_audio,
        "language": language,
        "segment_count": len(segments),
        "decision_count": len(decisions),
        "fallback_segment_count": sum(1 for segment in segments if segment.flags.get("fallback")),
        "total_duration_sec": round(sum(durations), 3),
        "duration_stats_sec": stats,
        "parameters": config.to_summary_parameters(),
    }


def _write_json(path: Path, data: Any) -> None:
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def _write_csv(path: Path, fields: list[str], rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _write_report(path: Path, manifest: list[dict[str, str]]) -> None:
    rows = "\n".join(
        "<tr>"
        f"<td>{row['segment_id']}</td><td>{row['start_time']}</td><td>{row['end_time']}</td>"
        f"<td>{row['duration']}</td><td>{_html_escape(row['text'])}</td>"
        "</tr>"
        for row in manifest[:500]
    )
    path.write_text(
        "<!doctype html><meta charset='utf-8'><title>Segmentation Report</title>"
        "<style>body{font-family:Segoe UI,Arial,sans-serif;margin:24px}"
        "table{border-collapse:collapse;width:100%}td,th{border:1px solid #ddd;padding:6px}"
        "th{background:#f4f4f4;text-align:left}</style>"
        "<h1>Segmentation Report</h1>"
        "<table><thead><tr><th>ID</th><th>Start</th><th>End</th><th>Duration</th><th>Text</th></tr></thead>"
        f"<tbody>{rows}</tbody></table>",
        encoding="utf-8",
    )


def _flatten(data: dict[str, Any]) -> dict[str, Any]:
    flat: dict[str, Any] = {}

    def visit(prefix: str, value: Any) -> None:
        if isinstance(value, dict):
            for key, nested in value.items():
                visit(f"{prefix}.{key}" if prefix else key, nested)
        else:
            flat[prefix] = value

    visit("", data)
    return flat


def _sec(value_ms: int) -> str:
    return f"{value_ms / 1000:.3f}"


def _html_escape(text: str) -> str:
    return (
        text.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
    )
