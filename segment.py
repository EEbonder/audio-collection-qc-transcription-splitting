from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys
from typing import Any


ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from meeting_audio_pipeline.cli_utils import log
from meeting_audio_pipeline.env import load_project_dotenv
from meeting_audio_pipeline.manifest import read_manifest
from meeting_audio_pipeline.recording_file_segment import run_recording_file_segmentation
from meeting_audio_pipeline.standard_file_segment import run_standard_file_segmentation


DEFAULT_MANIFEST_PATH = Path("outputs") / "quality" / "accepted_manifest.jsonl"
DEFAULT_SEGMENT_OUTPUT_DIR = Path("outputs") / "segments"


def run_segment_only(
    *,
    manifest_path: str | Path = DEFAULT_MANIFEST_PATH,
    output_dir: str | Path = DEFAULT_SEGMENT_OUTPUT_DIR,
    bitrate: str = "64k",
    no_export: bool = False,
    asr_backend: str = "standard_tos",
    poll_interval_sec: float = 10.0,
    timeout_sec: int = 7200,
    run_id: str | None = None,
) -> dict[str, Any]:
    log("Segmentation only: reading accepted manifest")
    log(f"Accepted manifest: {Path(manifest_path)}")
    log(f"Segment output: {Path(output_dir)}")
    log(f"ASR backend: {asr_backend}")
    rows = read_manifest(manifest_path)
    if not rows:
        return _write_empty_segmentation_outputs(output_dir, asr_backend, run_id)
    if asr_backend == "standard_tos":
        return run_standard_file_segmentation(
            manifest_path=manifest_path,
            output_dir=output_dir,
            bitrate=bitrate,
            no_export=no_export,
            progress=log,
            run_id=run_id,
            poll_interval_sec=poll_interval_sec,
            timeout_sec=timeout_sec,
        )
    if asr_backend == "flash":
        return run_recording_file_segmentation(
            manifest_path=manifest_path,
            output_dir=output_dir,
            bitrate=bitrate,
            no_export=no_export,
            progress=log,
        )
    raise ValueError(f"Unsupported --asr-backend: {asr_backend}")


def _write_empty_segmentation_outputs(
    output_dir: str | Path,
    asr_backend: str,
    run_id: str | None,
) -> dict[str, Any]:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    _write_empty_table(output / "dataset_manifest")
    _write_empty_table(output / "sources_manifest")
    summary = {
        "run_id": run_id or "",
        "file_count": 0,
        "segment_count": 0,
        "output_dir": str(output),
        "asr_backend": asr_backend,
        "dataset_manifest_csv": str(output / "dataset_manifest.csv"),
        "dataset_manifest_jsonl": str(output / "dataset_manifest.jsonl"),
        "sources_manifest_csv": str(output / "sources_manifest.csv"),
        "sources_manifest_jsonl": str(output / "sources_manifest.jsonl"),
        "status": "empty_manifest",
    }
    (output / "run_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    if asr_backend == "standard_tos":
        (output / "standard_file_segmentation_summary.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    return summary


def _write_empty_table(path_stem: Path) -> None:
    csv_path = path_stem.with_suffix(".csv")
    jsonl_path = path_stem.with_suffix(".jsonl")
    with csv_path.open("w", encoding="utf-8-sig", newline="") as handle:
        csv.writer(handle).writerow([])
    jsonl_path.write_text("", encoding="utf-8")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="segment.py",
        description="Compatibility all-in-one entry point: read accepted_manifest.jsonl, transcribe, and write dataset_manifest plus segment audio.",
    )
    parser.add_argument("--manifest-path", default=str(DEFAULT_MANIFEST_PATH), help="Path to accepted_manifest.jsonl/csv.")
    parser.add_argument("--output-dir", default=str(DEFAULT_SEGMENT_OUTPUT_DIR), help="Segmentation output directory.")
    parser.add_argument(
        "--asr-backend",
        choices=["standard_tos", "flash"],
        default="standard_tos",
        help="standard_tos uploads ASR copy to TOS; flash uses the recording-file flash API.",
    )
    parser.add_argument("--bitrate", default="64k", help="MP3 bitrate for the ASR upload/call copy.")
    parser.add_argument("--poll-interval-sec", type=float, default=10.0, help="Polling interval for standard_tos.")
    parser.add_argument("--timeout-sec", type=int, default=7200, help="Per-file timeout for standard_tos.")
    parser.add_argument("--run-id", default=None, help="Optional run id for TOS object keys.")
    parser.add_argument("--no-export", action="store_true", help="Write manifests without exporting segment wav files.")
    return parser


def main(argv: list[str] | None = None) -> int:
    load_project_dotenv(override=True)
    args = build_parser().parse_args(argv)
    summary = run_segment_only(
        manifest_path=args.manifest_path,
        output_dir=args.output_dir,
        bitrate=args.bitrate,
        no_export=args.no_export,
        asr_backend=args.asr_backend,
        poll_interval_sec=args.poll_interval_sec,
        timeout_sec=args.timeout_sec,
        run_id=args.run_id,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
