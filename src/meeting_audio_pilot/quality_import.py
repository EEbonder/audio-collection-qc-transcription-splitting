from __future__ import annotations

import csv
import json
import shutil
from collections import defaultdict
from pathlib import Path
from typing import Any


QUALITY_OUTPUT_DIR_NAME = "quality_curated"


def import_quality_results(
    run_root: Path,
    quality_dir: Path,
    *,
    archive_rejected: bool = False,
    archive_review: bool = False,
) -> dict[str, Any]:
    run_root = Path(run_root)
    quality_dir = Path(quality_dir)
    output_dir = run_root / "reports" / QUALITY_OUTPUT_DIR_NAME
    output_dir.mkdir(parents=True, exist_ok=True)

    source_rows = _read_jsonl(run_root / "reports" / "download_inventory_merged.jsonl")
    source_by_audio = {_normalize_path(row["local_audio_path"]): row for row in source_rows}
    quality_rows = _read_quality_rows(quality_dir)

    merged: list[dict[str, Any]] = []
    for quality in quality_rows:
        source = source_by_audio.get(_normalize_path(quality["audio_path"]))
        if source is None:
            source = _minimal_source_row(quality)
        merged_row = _merge_source_and_quality(source, quality)
        if archive_rejected and merged_row["quality_status"] == "rejected":
            merged_row["archived_audio_path"] = str(
                _archive_audio(run_root, Path(merged_row["local_audio_path"]), "quality_rejected")
            )
        elif archive_review and merged_row["quality_status"] not in {"accepted", "rejected"}:
            merged_row["archived_audio_path"] = str(
                _archive_audio(run_root, Path(merged_row["local_audio_path"]), "quality_review")
            )
        else:
            merged_row["archived_audio_path"] = ""
        merged.append(merged_row)

    accepted = [row for row in merged if row["quality_status"] == "accepted"]
    rejected = [row for row in merged if row["quality_status"] == "rejected"]
    review = [row for row in merged if row["quality_status"] not in {"accepted", "rejected"}]
    bucket_summary = _bucket_summary(merged)

    _write_jsonl(output_dir / "accepted.jsonl", accepted)
    _write_jsonl(output_dir / "rejected.jsonl", rejected)
    _write_jsonl(output_dir / "review_queue.jsonl", review)
    _write_jsonl(output_dir / "all_quality_results.jsonl", merged)
    _write_csv(output_dir / "accepted.csv", accepted)
    _write_csv(output_dir / "rejected.csv", rejected)
    _write_csv(output_dir / "review_queue.csv", review)
    _write_csv(output_dir / "all_quality_results.csv", merged)
    (output_dir / "bucket_summary.json").write_text(
        json.dumps(bucket_summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    summary = {
        "quality_dir": str(quality_dir),
        "total_count": len(merged),
        "accepted_count": len(accepted),
        "rejected_count": len(rejected),
        "review_count": len(review),
        "archive_rejected": archive_rejected,
        "archive_review": archive_review,
        "output_dir": str(output_dir),
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return {**summary, "bucket_summary": bucket_summary}


def _read_quality_rows(quality_dir: Path) -> list[dict[str, Any]]:
    json_path = quality_dir / "quality_report.json"
    csv_path = quality_dir / "quality_report.csv"
    if json_path.exists():
        payload = json.loads(json_path.read_text(encoding="utf-8-sig"))
        if isinstance(payload, list):
            return [dict(row) for row in payload]
        if isinstance(payload, dict) and isinstance(payload.get("rows"), list):
            return [dict(row) for row in payload["rows"]]
        raise ValueError(f"Unsupported quality_report.json shape: {json_path}")
    if csv_path.exists():
        with csv_path.open("r", encoding="utf-8-sig", newline="") as handle:
            return [dict(row) for row in csv.DictReader(handle)]
    raise FileNotFoundError(f"Missing quality_report.json or quality_report.csv in {quality_dir}")


def _merge_source_and_quality(source: dict[str, Any], quality: dict[str, Any]) -> dict[str, Any]:
    duration = _int_or_float(quality.get("duration_sec")) or _int_or_float(source.get("duration_sec")) or 0
    return {
        "bucket_id": source.get("bucket_id", ""),
        "platform": source.get("platform", ""),
        "source_url": source.get("source_url", ""),
        "video_id_or_bvid": source.get("video_id_or_bvid", ""),
        "title": source.get("title", ""),
        "uploader": source.get("uploader", ""),
        "duration_sec": int(round(duration)),
        "domain": source.get("domain") or quality.get("domain", ""),
        "language_target": source.get("language_target") or quality.get("language", ""),
        "meeting_type": source.get("meeting_type", ""),
        "local_audio_path": source.get("local_audio_path") or quality.get("audio_path", ""),
        "audio_sha256": source.get("audio_sha256", ""),
        "quality_status": quality.get("status", ""),
        "quality_reason": quality.get("reason", ""),
        "quality_confidence": _float_or_zero(quality.get("confidence")),
        "observed_languages": quality.get("observed_languages", ""),
        "quality_warnings": quality.get("warnings", ""),
        "quality_sample_count": int(_int_or_float(quality.get("sample_count")) or 0),
        "planned_cloud_sec": _float_or_zero(quality.get("planned_cloud_sec")),
    }


def _minimal_source_row(quality: dict[str, Any]) -> dict[str, Any]:
    audio = Path(quality.get("audio_path", ""))
    return {
        "bucket_id": _bucket_from_filename(audio.name),
        "platform": "",
        "source_url": "",
        "video_id_or_bvid": quality.get("source_id", audio.stem),
        "title": audio.stem,
        "uploader": "",
        "duration_sec": quality.get("duration_sec", 0),
        "domain": quality.get("domain", ""),
        "language_target": quality.get("language", ""),
        "meeting_type": "",
        "local_audio_path": str(audio),
        "audio_sha256": "",
    }


def _bucket_from_filename(filename: str) -> str:
    stem = Path(filename).stem
    parts = stem.split("_")
    if len(parts) >= 2:
        return "_".join(parts[:2]) if parts[1] != "light" else "_".join(parts[:3])
    return stem


def _bucket_summary(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[row["bucket_id"]].append(row)
    summary: list[dict[str, Any]] = []
    for bucket_id in sorted(grouped):
        bucket_rows = grouped[bucket_id]
        accepted = [row for row in bucket_rows if row["quality_status"] == "accepted"]
        rejected = [row for row in bucket_rows if row["quality_status"] == "rejected"]
        review = [row for row in bucket_rows if row["quality_status"] not in {"accepted", "rejected"}]
        accepted_sec = sum(int(row["duration_sec"]) for row in accepted)
        rejected_sec = sum(int(row["duration_sec"]) for row in rejected)
        review_sec = sum(int(row["duration_sec"]) for row in review)
        summary.append(
            {
                "bucket_id": bucket_id,
                "language_target": bucket_rows[0].get("language_target", ""),
                "domain": bucket_rows[0].get("domain", ""),
                "accepted_count": len(accepted),
                "rejected_count": len(rejected),
                "review_count": len(review),
                "accepted_duration_sec": accepted_sec,
                "accepted_duration_hours": round(accepted_sec / 3600, 4),
                "rejected_duration_sec": rejected_sec,
                "rejected_duration_hours": round(rejected_sec / 3600, 4),
                "review_duration_sec": review_sec,
                "review_duration_hours": round(review_sec / 3600, 4),
                "needs_more_for_10h": accepted_sec < 36000,
                "shortfall_to_10h_sec": max(0, 36000 - accepted_sec),
                "shortfall_to_10h_hours": round(max(0, 36000 - accepted_sec) / 3600, 4),
            }
        )
    return summary


def _archive_audio(run_root: Path, audio_path: Path, archive_name: str) -> Path:
    archive_audio = run_root / "rubbish" / archive_name / "audio" / audio_path.name
    archive_audio.parent.mkdir(parents=True, exist_ok=True)
    if audio_path.exists():
        shutil.move(str(audio_path), archive_audio)
    return archive_audio


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = _fieldnames(rows)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _fieldnames(rows: list[dict[str, Any]]) -> list[str]:
    if rows:
        return list(rows[0].keys())
    return [
        "bucket_id",
        "platform",
        "source_url",
        "video_id_or_bvid",
        "title",
        "uploader",
        "duration_sec",
        "domain",
        "language_target",
        "meeting_type",
        "local_audio_path",
        "audio_sha256",
        "quality_status",
        "quality_reason",
        "quality_confidence",
        "observed_languages",
        "quality_warnings",
        "quality_sample_count",
        "planned_cloud_sec",
        "archived_audio_path",
    ]


def _normalize_path(path: str) -> str:
    return str(Path(path).resolve()).lower()


def _int_or_float(value: Any) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _float_or_zero(value: Any) -> float:
    return _int_or_float(value) or 0.0
