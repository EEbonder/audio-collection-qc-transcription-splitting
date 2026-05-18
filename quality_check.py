from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any


ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from meeting_audio_pipeline.cli_utils import log, parse_language_overrides, parse_limit_files
from meeting_audio_pipeline.env import load_project_dotenv
from meeting_audio_pipeline.quality_check import run_quality_check
from meeting_audio_pilot.handoff_export import export_handoff
from meeting_audio_pilot.quality_import import import_quality_results


DEFAULT_QUALITY_OUTPUT_DIR = Path("outputs") / "quality"


def run_quality_only(
    *,
    audio_dir: str | Path,
    output_dir: str | Path = DEFAULT_QUALITY_OUTPUT_DIR,
    dry_run: bool = True,
    limit_files: set[str] | None = None,
    sample_count: int = 12,
    sample_sec: float = 20.0,
    seed: int = 20260507,
    language_overrides: dict[str, str] | None = None,
    min_match_count: int | None = None,
    min_match_ratio: float | None = None,
    min_effective_sample_count: int = 3,
    reject_confidence_threshold: float = 0.75,
    accept_confidence_threshold: float = 0.70,
    mismatch_reject_ratio: float = 0.60,
    run_root: str | Path | None = None,
    import_to_run: bool = False,
    archive_rejected: bool = False,
    archive_review: bool = False,
    export_handoff_after_import: bool = False,
    handoff_dir: str | Path | None = None,
) -> dict[str, Any]:
    mode = "real-run" if not dry_run else "dry-run"
    log(f"Quality check only: mode={mode}")
    log(f"Audio input: {Path(audio_dir)}")
    log(f"Quality output: {Path(output_dir)}")
    quality_summary = run_quality_check(
        audio_dir=audio_dir,
        output_dir=output_dir,
        dry_run=dry_run,
        sample_count=sample_count,
        sample_sec=sample_sec,
        seed=seed,
        limit_files=limit_files,
        progress=log,
        language_overrides=language_overrides,
        min_match_count=min_match_count,
        min_match_ratio=min_match_ratio,
        min_effective_sample_count=min_effective_sample_count,
        reject_confidence_threshold=reject_confidence_threshold,
        accept_confidence_threshold=accept_confidence_threshold,
        mismatch_reject_ratio=mismatch_reject_ratio,
    )
    result: dict[str, Any] = {"quality": quality_summary, "quality_dir": str(output_dir)}

    if import_to_run:
        if run_root is None:
            raise ValueError("--import-to-run requires --run-root")
        import_summary = import_quality_results(
            run_root=Path(run_root),
            quality_dir=Path(output_dir),
            archive_rejected=archive_rejected,
            archive_review=archive_review,
        )
        result["quality_import"] = import_summary
        if export_handoff_after_import:
            result["handoff"] = export_handoff(Path(run_root), Path(handoff_dir) if handoff_dir else None)

    return result


def import_existing_quality_results(
    *,
    run_root: str | Path,
    quality_dir: str | Path,
    import_to_run: bool = True,
    archive_rejected: bool = False,
    archive_review: bool = False,
    export_handoff_after_import: bool = False,
    handoff_dir: str | Path | None = None,
) -> dict[str, Any]:
    if not import_to_run:
        raise ValueError("import_existing_quality_results requires import_to_run=True")
    result: dict[str, Any] = {
        "quality_dir": str(quality_dir),
        "run_root": str(run_root),
    }
    import_summary = import_quality_results(
        run_root=Path(run_root),
        quality_dir=Path(quality_dir),
        archive_rejected=archive_rejected,
        archive_review=archive_review,
    )
    result["quality_import"] = import_summary
    if export_handoff_after_import:
        result["handoff"] = export_handoff(Path(run_root), Path(handoff_dir) if handoff_dir else None)
    return result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="quality_check.py",
        description="Quality-check-only entry point: sample long audio, call ASR/LLM when --run is set, and write accepted/rejected manifests.",
    )
    subparsers = parser.add_subparsers(dest="command")
    import_parser = subparsers.add_parser(
        "import-results",
        help="Import an existing quality_report.json/csv into a collection run and optionally export handoff.",
    )
    import_parser.add_argument("--run-root", type=Path, required=True, help="Collection run root.")
    import_parser.add_argument("--quality-dir", type=Path, required=True, help="Existing quality report directory.")
    import_parser.add_argument("--archive-rejected", action="store_true", help="Move rejected long audio under run-root/rubbish.")
    import_parser.add_argument("--archive-review", action="store_true", help="Move review long audio under run-root/rubbish.")
    import_parser.add_argument("--export-handoff", action="store_true", help="Export handoff/accepted_manifest.jsonl after import.")
    import_parser.add_argument("--handoff-dir", type=Path, default=None, help="Optional handoff output directory.")

    parser.add_argument("--audio-dir", help="Directory containing long audio files to quality check.")
    parser.add_argument("--output-dir", default=str(DEFAULT_QUALITY_OUTPUT_DIR), help="Quality report output directory.")
    parser.add_argument("--limit-files", default=None, help="Comma-separated filenames to process.")
    parser.add_argument(
        "--language",
        default=None,
        help="Target language, or per-file mapping such as vi-VN.mp3=vi-VN,id-ID.mp3=id-ID.",
    )
    parser.add_argument("--run", action="store_true", help="Actually call Doubao and DeepSeek. Without this, only plans samples.")
    parser.add_argument("--sample-count", type=int, default=12, help="Sample windows per file.")
    parser.add_argument("--sample-sec", type=float, default=20.0, help="Seconds per sample window.")
    parser.add_argument("--min-match-count", type=int, default=None, help="Minimum matching samples required for acceptance.")
    parser.add_argument("--min-match-ratio", type=float, default=None, help="Minimum matching sample ratio required for acceptance.")
    parser.add_argument("--min-effective-sample-count", type=int, default=3, help="Minimum non-empty samples needed to decide.")
    parser.add_argument("--mismatch-reject-ratio", type=float, default=0.60, help="Wrong-language ratio that triggers rejection.")
    parser.add_argument("--reject-confidence-threshold", type=float, default=0.75, help="Confidence threshold for rejection statistics.")
    parser.add_argument("--accept-confidence-threshold", type=float, default=0.70, help="Mean confidence threshold for acceptance.")
    parser.add_argument("--seed", type=int, default=20260507, help="Sampling seed.")
    parser.add_argument("--run-root", type=Path, default=None, help="Optional collection run root for importing curated QC results.")
    parser.add_argument("--import-to-run", action="store_true", help="Import QC output into <run-root>/reports/quality_curated.")
    parser.add_argument("--archive-rejected", action="store_true", help="Move rejected long audio under run-root/rubbish.")
    parser.add_argument("--archive-review", action="store_true", help="Move review long audio under run-root/rubbish.")
    parser.add_argument("--export-handoff", action="store_true", help="After --import-to-run, export handoff/accepted_manifest.jsonl.")
    parser.add_argument("--handoff-dir", type=Path, default=None, help="Optional handoff output directory.")
    return parser


def main(argv: list[str] | None = None) -> int:
    load_project_dotenv(override=True)
    args = build_parser().parse_args(argv)
    if args.command == "import-results":
        summary = import_existing_quality_results(
            run_root=args.run_root,
            quality_dir=args.quality_dir,
            archive_rejected=args.archive_rejected,
            archive_review=args.archive_review,
            export_handoff_after_import=args.export_handoff,
            handoff_dir=args.handoff_dir,
        )
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return 0
    if not args.audio_dir:
        build_parser().error("--audio-dir is required unless using the import-results subcommand")
    summary = run_quality_only(
        audio_dir=args.audio_dir,
        output_dir=args.output_dir,
        dry_run=not args.run,
        limit_files=parse_limit_files(args.limit_files),
        sample_count=args.sample_count,
        sample_sec=args.sample_sec,
        seed=args.seed,
        language_overrides=parse_language_overrides(args.language),
        min_match_count=args.min_match_count,
        min_match_ratio=args.min_match_ratio,
        min_effective_sample_count=args.min_effective_sample_count,
        mismatch_reject_ratio=args.mismatch_reject_ratio,
        reject_confidence_threshold=args.reject_confidence_threshold,
        accept_confidence_threshold=args.accept_confidence_threshold,
        run_root=args.run_root,
        import_to_run=args.import_to_run,
        archive_rejected=args.archive_rejected,
        archive_review=args.archive_review,
        export_handoff_after_import=args.export_handoff,
        handoff_dir=args.handoff_dir,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
