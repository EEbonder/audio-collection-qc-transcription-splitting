from __future__ import annotations

import csv
import json
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable

from .audio_windows import read_audio_info


def summarize_segment_roots(roots: Iterable[str | Path]) -> dict[str, Any]:
    root_paths = [Path(root) for root in roots]
    manifest_paths = _find_manifest_paths(root_paths)
    source_rows = [_summarize_source_manifest(path, root_paths) for path in manifest_paths]
    source_rows.sort(key=lambda row: (row["language"], row["domain"], row["source_key"]))
    return {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "roots": [str(path) for path in root_paths],
        "totals": _finalize_group(_sum_rows(source_rows)),
        "by_language": _group_rows(source_rows, ["language"]),
        "by_domain": _group_rows(source_rows, ["language", "domain"]),
        "sources": source_rows,
        "warnings": _collect_warnings(source_rows),
    }


def write_duration_report(report: dict[str, Any], output_dir: str | Path, stem: str = "segment_duration_report") -> dict[str, str]:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    paths = {
        "summary_json": str(output / f"{stem}.json"),
        "sources_csv": str(output / f"{stem}_sources.csv"),
        "by_language_csv": str(output / f"{stem}_by_language.csv"),
        "by_domain_csv": str(output / f"{stem}_by_domain.csv"),
    }
    Path(paths["summary_json"]).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    _write_csv(Path(paths["sources_csv"]), report["sources"])
    _write_csv(Path(paths["by_language_csv"]), report["by_language"])
    _write_csv(Path(paths["by_domain_csv"]), report["by_domain"])
    return paths


def format_duration(seconds: float) -> str:
    total_seconds = int(round(seconds))
    hours, remainder = divmod(total_seconds, 3600)
    minutes, sec = divmod(remainder, 60)
    return f"{hours:02d}:{minutes:02d}:{sec:02d}"


def _find_manifest_paths(roots: list[Path]) -> list[Path]:
    paths: set[Path] = set()
    for root in roots:
        if root.is_file() and root.name == "manifest.csv":
            paths.add(root.resolve())
        elif root.is_dir():
            paths.update(path.resolve() for path in root.rglob("manifest.csv"))
    return sorted(paths)


def _summarize_source_manifest(manifest_path: Path, roots: list[Path]) -> dict[str, Any]:
    rows = _read_manifest_rows(manifest_path)
    first = rows[0] if rows else {}
    language = _first_text(first.get("language"), _infer_language(manifest_path))
    domain = _first_text(first.get("domain"), _infer_domain(manifest_path))
    source_key = _first_text(first.get("source_key"), manifest_path.parent.name)
    source_audio_path_text = _first_text(first.get("source_audio_path"))
    source_audio_path = Path(source_audio_path_text) if source_audio_path_text else None
    before_sec, before_source = _source_duration_sec(source_audio_path, rows)
    after_sec, missing_after = _segments_duration_sec(rows)
    removed_sec = max(0.0, before_sec - after_sec)
    root = _owning_root(manifest_path, roots)
    data = {
        "root": str(root) if root is not None else "",
        "language": language,
        "domain": domain,
        "source_key": source_key,
        "source_audio_path": source_audio_path_text,
        "source_count": 1,
        "segment_count": len(rows),
        "before_duration_sec": round(before_sec, 3),
        "before_duration_hms": format_duration(before_sec),
        "after_duration_sec": round(after_sec, 3),
        "after_duration_hms": format_duration(after_sec),
        "removed_duration_sec": round(removed_sec, 3),
        "removed_duration_hms": format_duration(removed_sec),
        "retention_ratio": _ratio(after_sec, before_sec),
        "retention_percent": round(_ratio(after_sec, before_sec) * 100, 2),
        "removed_ratio": _ratio(removed_sec, before_sec),
        "removed_percent": round(_ratio(removed_sec, before_sec) * 100, 2),
        "before_duration_source": before_source,
        "missing_source_count": 1 if before_source.startswith("missing") else 0,
        "missing_after_duration_count": missing_after,
        "manifest_path": str(manifest_path),
    }
    return data


def _read_manifest_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def _source_duration_sec(source_audio_path: Path | None, rows: list[dict[str, str]]) -> tuple[float, str]:
    if source_audio_path is not None and source_audio_path.exists():
        return read_audio_info(source_audio_path).duration_sec, "audio_file"
    fallback = _max_end_ms_duration(rows)
    if source_audio_path is None:
        return fallback, "missing_source_path_max_end_ms"
    return fallback, "missing_source_file_max_end_ms"


def _segments_duration_sec(rows: list[dict[str, str]]) -> tuple[float, int]:
    total_ms = 0.0
    missing_count = 0
    for row in rows:
        duration_ms = _float_or_none(row.get("duration_ms"))
        if duration_ms is None:
            start_ms = _float_or_none(row.get("start_ms"))
            end_ms = _float_or_none(row.get("end_ms"))
            if start_ms is not None and end_ms is not None:
                duration_ms = max(0.0, end_ms - start_ms)
        if duration_ms is None:
            duration_ms = _segment_audio_duration_ms(row)
        if duration_ms is None:
            missing_count += 1
            continue
        total_ms += max(0.0, duration_ms)
    return total_ms / 1000.0, missing_count


def _segment_audio_duration_ms(row: dict[str, str]) -> float | None:
    segment_path_text = _first_text(row.get("segment_audio_path"))
    if not segment_path_text:
        return None
    segment_path = Path(segment_path_text)
    if not segment_path.exists():
        return None
    return read_audio_info(segment_path).duration_sec * 1000.0


def _max_end_ms_duration(rows: list[dict[str, str]]) -> float:
    values = [_float_or_none(row.get("end_ms")) for row in rows]
    max_end = max((value for value in values if value is not None), default=0.0)
    return max_end / 1000.0


def _group_rows(rows: list[dict[str, Any]], keys: list[str]) -> list[dict[str, Any]]:
    buckets: dict[tuple[Any, ...], dict[str, Any]] = {}
    for row in rows:
        key = tuple(row.get(name, "") for name in keys)
        bucket = buckets.setdefault(key, {name: row.get(name, "") for name in keys} | _empty_totals())
        _add_to_bucket(bucket, row)
    grouped = [_finalize_group(bucket) for bucket in buckets.values()]
    grouped.sort(key=lambda row: tuple(str(row.get(name, "")) for name in keys))
    return grouped


def _sum_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    bucket = _empty_totals()
    for row in rows:
        _add_to_bucket(bucket, row)
    return bucket


def _empty_totals() -> dict[str, Any]:
    return {
        "source_count": 0,
        "segment_count": 0,
        "before_duration_sec": 0.0,
        "after_duration_sec": 0.0,
        "missing_source_count": 0,
        "missing_after_duration_count": 0,
    }


def _add_to_bucket(bucket: dict[str, Any], row: dict[str, Any]) -> None:
    bucket["source_count"] += int(row.get("source_count") or 0)
    bucket["segment_count"] += int(row.get("segment_count") or 0)
    bucket["before_duration_sec"] += float(row.get("before_duration_sec") or 0.0)
    bucket["after_duration_sec"] += float(row.get("after_duration_sec") or 0.0)
    bucket["missing_source_count"] += int(row.get("missing_source_count") or 0)
    bucket["missing_after_duration_count"] += int(row.get("missing_after_duration_count") or 0)


def _finalize_group(bucket: dict[str, Any]) -> dict[str, Any]:
    before_sec = float(bucket.get("before_duration_sec") or 0.0)
    after_sec = float(bucket.get("after_duration_sec") or 0.0)
    removed_sec = max(0.0, before_sec - after_sec)
    finalized = dict(bucket)
    finalized["before_duration_sec"] = round(before_sec, 3)
    finalized["before_duration_hms"] = format_duration(before_sec)
    finalized["after_duration_sec"] = round(after_sec, 3)
    finalized["after_duration_hms"] = format_duration(after_sec)
    finalized["removed_duration_sec"] = round(removed_sec, 3)
    finalized["removed_duration_hms"] = format_duration(removed_sec)
    finalized["retention_ratio"] = _ratio(after_sec, before_sec)
    finalized["retention_percent"] = round(finalized["retention_ratio"] * 100, 2)
    finalized["removed_ratio"] = _ratio(removed_sec, before_sec)
    finalized["removed_percent"] = round(finalized["removed_ratio"] * 100, 2)
    return finalized


def _collect_warnings(rows: list[dict[str, Any]]) -> list[str]:
    counts: dict[str, int] = defaultdict(int)
    for row in rows:
        if row.get("missing_source_count"):
            counts["source audio missing; before duration used max end_ms fallback"] += 1
        missing_after = int(row.get("missing_after_duration_count") or 0)
        if missing_after:
            counts["some segments have no duration"] += missing_after
    return [f"{message}: {count}" for message, count in sorted(counts.items())]


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    fields = sorted({key for row in rows for key in row.keys()})
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _owning_root(path: Path, roots: list[Path]) -> Path | None:
    resolved = path.resolve()
    for root in sorted((item.resolve() for item in roots if item.exists()), key=lambda item: len(str(item)), reverse=True):
        try:
            resolved.relative_to(root)
            return root
        except ValueError:
            continue
    return None


def _infer_language(manifest_path: Path) -> str:
    try:
        return manifest_path.parent.parent.parent.name
    except IndexError:
        return ""


def _infer_domain(manifest_path: Path) -> str:
    try:
        return manifest_path.parent.parent.name
    except IndexError:
        return ""


def _ratio(numerator: float, denominator: float) -> float:
    if denominator <= 0:
        return 0.0
    return round(numerator / denominator, 6)


def _float_or_none(value: Any) -> float | None:
    if value is None or value == "":
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _first_text(*values: Any) -> str:
    for value in values:
        if value is not None and str(value) != "":
            return str(value)
    return ""
