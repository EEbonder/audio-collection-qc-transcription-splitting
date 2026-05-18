from __future__ import annotations

import csv
import json
import shutil
import wave
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path

from meeting_audio_pilot.models import AssetRecord, SourceCandidate
from meeting_audio_pilot.reporting import write_asset_reports
from meeting_audio_pilot.sources import SourceManifest, write_source_manifest


DOWNLOAD_BATCH_PREFIXES = ("download_",)
IGNORED_BATCH_DIRS = {"smoke_en"}
LEGACY_SOURCE_NAMES = {
    "english_sources_manifest.json",
    "english_retry_manifest.json",
    "english_smoke_manifest.json",
    "chinese_sources_manifest.json",
    "chinese_extension_manifest.json",
    "chinese_youtube_trade_banking_manifest.json",
}


def consolidate_download_batches(run_root: Path, archive_dir_name: str = "rubbish") -> dict:
    run_root = Path(run_root)
    archive_root = run_root / archive_dir_name
    archive_batches_root = archive_root / "archived_batches"
    legacy_sources_root = archive_root / "legacy_sources"
    legacy_raw_root = archive_root / "legacy_raw"
    audio_root = run_root / "audio"
    raw_root = run_root / "raw"
    reports_root = run_root / "reports"
    sources_root = run_root / "sources"

    for path in (archive_batches_root, legacy_sources_root, legacy_raw_root, audio_root, raw_root, reports_root, sources_root):
        path.mkdir(parents=True, exist_ok=True)

    candidate_batches = sorted(
        path
        for path in run_root.iterdir()
        if path.is_dir() and path.name.startswith(DOWNLOAD_BATCH_PREFIXES)
    )
    ignored_batches = sorted(
        path
        for path in run_root.iterdir()
        if path.is_dir() and path.name in IGNORED_BATCH_DIRS
    )
    all_batches = candidate_batches + ignored_batches

    merged_rows = _collect_review_rows(all_batches)
    selected = _select_best_assets(merged_rows)
    copied_rows = _materialize_selected_assets(selected, audio_root, raw_root)

    assets = [_asset_record_from_row(row) for row in copied_rows]
    report_paths = write_asset_reports(reports_root, assets, assets)
    _write_jsonl(reports_root / "download_inventory_merged.jsonl", copied_rows)
    _write_csv(reports_root / "download_inventory_merged.csv", copied_rows)
    bucket_summary = _build_bucket_summary(copied_rows)
    (reports_root / "download_bucket_summary.json").write_text(
        json.dumps(bucket_summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    merge_summary = {
        "selected_count": len(copied_rows),
        "selected_batches": sorted({row["source_batch"] for row in copied_rows}),
        "archived_batch_dirs": [path.name for path in all_batches],
        "report_paths": {
            "review_jsonl": str(report_paths.review_jsonl),
            "merged_jsonl": str(reports_root / "download_inventory_merged.jsonl"),
            "bucket_summary_json": str(reports_root / "download_bucket_summary.json"),
            "consolidated_manifest_json": str(sources_root / "consolidated_download_manifest.json"),
        },
    }
    (reports_root / "download_merge_summary.json").write_text(
        json.dumps(merge_summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    manifest = SourceManifest(
        sources=[
            SourceCandidate(
                bucket_id=row["bucket_id"],
                platform=row["platform"],
                source_url=row["source_url"],
                video_id_or_bvid=row["video_id_or_bvid"],
                title=row["title"],
                uploader=row["uploader"],
                duration_sec=int(row["duration_sec"]),
                domain=row["domain"],
                language_target=row["language_target"],
                meeting_type=row["meeting_type"],
                shortlist_source=row["source_batch"],
            )
            for row in copied_rows
        ]
    )
    write_source_manifest(sources_root / "consolidated_download_manifest.json", manifest)

    _archive_legacy_sources(sources_root, legacy_sources_root)
    _archive_legacy_raw(raw_root, legacy_raw_root)
    _archive_batches(all_batches, archive_batches_root)

    return {
        "selected_count": len(copied_rows),
        "assets": assets,
        "report_paths": report_paths,
        "bucket_summary": bucket_summary,
        "merge_summary_path": reports_root / "download_merge_summary.json",
    }


def _collect_review_rows(batch_dirs: list[Path]) -> list[dict]:
    rows: list[dict] = []
    for batch_dir in batch_dirs:
        report_path = batch_dir / "reports" / "review_queue.jsonl"
        if not report_path.exists():
            continue
        for line in report_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            item = json.loads(line)
            item["source_batch"] = batch_dir.name
            item["source_report_path"] = str(report_path)
            rows.append(item)
    return rows


def _select_best_assets(rows: list[dict]) -> list[dict]:
    grouped: dict[tuple[str, str, str], list[dict]] = defaultdict(list)
    for row in rows:
        key = (row["bucket_id"], row["platform"], row["video_id_or_bvid"])
        grouped[key].append(row)

    selected: list[dict] = []
    for key in sorted(grouped):
        candidates = grouped[key]
        chosen = max(candidates, key=_selection_rank)
        path = Path(chosen["local_audio_path"])
        if not path.exists():
            continue
        if not chosen.get("audio_sha256"):
            continue
        if chosen["source_batch"] in IGNORED_BATCH_DIRS:
            continue
        selected.append(chosen)
    return selected


def _selection_rank(row: dict) -> tuple[int, int, int, str]:
    path_exists = int(Path(row["local_audio_path"]).exists())
    has_sha = int(bool(row.get("audio_sha256")))
    is_download_only = int(row.get("decision_reason") == "download_only")
    batch = row.get("source_batch", "")
    return (path_exists, has_sha, is_download_only, batch)


def _materialize_selected_assets(rows: list[dict], audio_root: Path, raw_root: Path) -> list[dict]:
    materialized: list[dict] = []
    for row in rows:
        original_audio = Path(row["local_audio_path"])
        target_audio = audio_root / original_audio.name
        if original_audio.resolve() != target_audio.resolve():
            shutil.copy2(original_audio, target_audio)

        row_copy = dict(row)
        row_copy["local_audio_path"] = str(target_audio)
        row_copy["consolidated_duration_sec"] = _wav_duration_sec(target_audio)
        _copy_related_raw_files(row, target_audio, raw_root)
        materialized.append(row_copy)
    return materialized


def _copy_related_raw_files(row: dict, target_audio: Path, raw_root: Path) -> None:
    source_batch = row["source_batch"]
    source_audio = Path(row["local_audio_path"])
    batch_dir = source_audio.parents[1]
    stem = target_audio.stem
    batch_raw_dir = batch_dir / "raw"
    if not batch_raw_dir.exists():
        return
    for item in batch_raw_dir.glob(f"{stem}*"):
        if item.is_file():
            shutil.copy2(item, raw_root / item.name)


def _asset_record_from_row(row: dict) -> AssetRecord:
    return AssetRecord(
        bucket_id=row["bucket_id"],
        platform=row["platform"],
        source_url=row["source_url"],
        video_id_or_bvid=row["video_id_or_bvid"],
        title=row["title"],
        uploader=row["uploader"],
        duration_sec=int(row.get("consolidated_duration_sec") or row["duration_sec"]),
        domain=row["domain"],
        language_target=row["language_target"],
        meeting_type=row["meeting_type"],
        decision="review",
        decision_reason="download_only_consolidated",
        purity_summary=f"source_batch={row['source_batch']}",
        local_audio_path=row["local_audio_path"],
        audio_sha256=row["audio_sha256"],
    )


def _build_bucket_summary(rows: list[dict]) -> list[dict]:
    grouped: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        grouped[row["bucket_id"]].append(row)
    summary: list[dict] = []
    for bucket_id in sorted(grouped):
        bucket_rows = grouped[bucket_id]
        total_duration_sec = sum(int(row.get("consolidated_duration_sec") or row["duration_sec"]) for row in bucket_rows)
        summary.append(
            {
                "bucket_id": bucket_id,
                "asset_count": len(bucket_rows),
                "total_duration_sec": total_duration_sec,
                "total_duration_hours": round(total_duration_sec / 3600, 4),
                "language_target": bucket_rows[0]["language_target"],
                "domain": bucket_rows[0]["domain"],
            }
        )
    return summary


def _archive_legacy_sources(sources_root: Path, archive_root: Path) -> None:
    for path in sources_root.iterdir():
        if path.is_file() and path.name in LEGACY_SOURCE_NAMES:
            shutil.move(str(path), archive_root / path.name)


def _archive_legacy_raw(raw_root: Path, archive_root: Path) -> None:
    for path in raw_root.iterdir():
        if path.is_file():
            shutil.move(str(path), archive_root / path.name)


def _archive_batches(batch_dirs: list[Path], archive_root: Path) -> None:
    for batch_dir in batch_dirs:
        if batch_dir.exists():
            shutil.move(str(batch_dir), archive_root / batch_dir.name)


def _wav_duration_sec(path: Path) -> int:
    with wave.open(str(path), "rb") as handle:
        frames = handle.getnframes()
        frame_rate = handle.getframerate()
    return int(round(frames / frame_rate))


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def _write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8-sig")
        return
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
