from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path

from meeting_audio_pilot.models import AssetRecord, SampleRecord


@dataclass(slots=True)
class ReportPaths:
    accepted_csv: Path
    accepted_jsonl: Path
    rejected_csv: Path
    rejected_jsonl: Path
    review_csv: Path
    review_jsonl: Path


def write_asset_reports(
    output_dir: Path,
    assets: list[AssetRecord],
    reviews: list[AssetRecord],
) -> ReportPaths:
    output_dir.mkdir(parents=True, exist_ok=True)
    accepted = [asset for asset in assets if asset.decision == "accept"]
    rejected = [asset for asset in assets if asset.decision == "reject"]

    accepted_csv = output_dir / "accepted.csv"
    accepted_jsonl = output_dir / "accepted.jsonl"
    rejected_csv = output_dir / "rejected.csv"
    rejected_jsonl = output_dir / "rejected.jsonl"
    review_csv = output_dir / "review_queue.csv"
    review_jsonl = output_dir / "review_queue.jsonl"

    _write_csv(accepted_csv, accepted)
    _write_jsonl(accepted_jsonl, accepted)
    _write_csv(rejected_csv, rejected)
    _write_jsonl(rejected_jsonl, rejected)
    _write_csv(review_csv, reviews)
    _write_jsonl(review_jsonl, reviews)

    return ReportPaths(
        accepted_csv=accepted_csv,
        accepted_jsonl=accepted_jsonl,
        rejected_csv=rejected_csv,
        rejected_jsonl=rejected_jsonl,
        review_csv=review_csv,
        review_jsonl=review_jsonl,
    )


def _write_csv(path: Path, assets: list[AssetRecord]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        fieldnames = list(AssetRecord.__dataclass_fields__.keys())
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for asset in assets:
            writer.writerow(asset.to_dict())


def _write_jsonl(path: Path, assets: list[AssetRecord]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for asset in assets:
            handle.write(json.dumps(asset.to_dict(), ensure_ascii=False) + "\n")

