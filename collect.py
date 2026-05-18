from __future__ import annotations

import argparse
from dataclasses import asdict, is_dataclass
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from meeting_audio_pilot.consolidation import consolidate_download_batches
from meeting_audio_pilot.config import SourceToolConfig
from meeting_audio_pilot.fs_layout import ensure_run_layout
from meeting_audio_pilot.handoff_export import export_handoff
from meeting_audio_pilot.orchestrator import download_source_manifest
from meeting_audio_pilot.sources import (
    SourceManifest,
    fetch_bilibili_metadata,
    fetch_yt_dlp_metadata,
    import_shortlist,
    write_source_manifest,
)
from meeting_audio_pipeline.env import load_project_dotenv


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="collect.py",
        description="Collection-only entry point: create run folders, import source manifests, download audio, consolidate candidates.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    init_run = subparsers.add_parser("init-run", help="Create the standard run directory layout.")
    init_run.add_argument("--root", type=Path, required=True, help="Run root, for example runs/pilot_fr_20260518.")

    source_import = subparsers.add_parser("import-shortlist", help="Convert a CSV/JSON/JSONL shortlist into sources/manifest.json.")
    source_import.add_argument("--input", type=Path, required=True, help="Input shortlist with source metadata.")
    source_import.add_argument("--output", type=Path, required=True, help="Output source manifest JSON.")

    download_manifest = subparsers.add_parser("download-manifest", help="Download and normalize sources into a candidate batch.")
    download_manifest.add_argument("--root", type=Path, required=True, help="Batch run root, often runs/<run>/download_batch_01.")
    download_manifest.add_argument("--manifest", type=Path, required=True, help="Source manifest JSON.")
    download_manifest.add_argument(
        "--ffmpeg-path",
        default=SourceToolConfig().ffmpeg_path,
        help="ffmpeg executable path. Default: FFMPEG_PATH, ffmpeg on PATH, or imageio-ffmpeg fallback.",
    )
    download_manifest.add_argument("--jobs", type=int, default=2, help="Parallel download jobs.")

    consolidate_downloads = subparsers.add_parser(
        "consolidate-downloads",
        help="Merge download_batch_* candidate outputs into the active run audio/reports/sources folders.",
    )
    consolidate_downloads.add_argument("--root", type=Path, required=True, help="Active run root containing download_batch_* folders.")
    consolidate_downloads.add_argument("--archive-dir-name", default="rubbish", help="Archive folder name under the run root.")

    export_handoff_parser = subparsers.add_parser(
        "export-handoff",
        help="Export reports/quality_curated/accepted.jsonl to handoff/accepted_manifest.jsonl.",
    )
    export_handoff_parser.add_argument("--root", type=Path, required=True, help="Run root with curated quality results.")
    export_handoff_parser.add_argument("--output-dir", type=Path, default=None, help="Output handoff directory.")

    youtube_meta = subparsers.add_parser("youtube-metadata", help="Inspect YouTube metadata with yt-dlp.")
    youtube_meta.add_argument("--url", required=True, help="YouTube URL.")

    bilibili_meta = subparsers.add_parser("bilibili-metadata", help="Inspect Bilibili metadata.")
    bilibili_meta.add_argument("--url", required=True, help="Bilibili URL.")

    return parser


def main(argv: list[str] | None = None) -> int:
    load_project_dotenv(override=True)
    args = build_parser().parse_args(argv)

    if args.command == "init-run":
        layout = ensure_run_layout(args.root)
        print(json.dumps({k: str(v) for k, v in asdict(layout).items()}, ensure_ascii=False, indent=2))
        return 0

    if args.command == "import-shortlist":
        candidates = import_shortlist(args.input)
        write_source_manifest(args.output, SourceManifest(sources=candidates))
        print(args.output)
        return 0

    if args.command == "download-manifest":
        result = download_source_manifest(
            run_root=args.root,
            manifest_path=args.manifest,
            ffmpeg_path=args.ffmpeg_path,
            jobs=args.jobs,
        )
        print(
            json.dumps(
                {
                    "review_jsonl": str(result["report_paths"].review_jsonl),
                    "sampling_details": str(result["sampling_details"]),
                    "llm_judgments": str(result["llm_judgments"]),
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return 0

    if args.command == "consolidate-downloads":
        result = consolidate_download_batches(
            run_root=args.root,
            archive_dir_name=args.archive_dir_name,
        )
        print(
            json.dumps(
                {
                    "selected_count": result["selected_count"],
                    "merge_summary": str(result["merge_summary_path"]),
                    "review_jsonl": str(result["report_paths"].review_jsonl),
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return 0

    if args.command == "export-handoff":
        print(json.dumps(export_handoff(run_root=args.root, output_dir=args.output_dir), ensure_ascii=False, indent=2))
        return 0

    if args.command == "youtube-metadata":
        print(json.dumps(fetch_yt_dlp_metadata(args.url), ensure_ascii=False, indent=2))
        return 0

    if args.command == "bilibili-metadata":
        metadata = fetch_bilibili_metadata(args.url)
        selected_page = metadata.get("selected_page")
        if is_dataclass(selected_page):
            metadata["selected_page"] = asdict(selected_page)
        print(json.dumps(metadata, ensure_ascii=False, indent=2))
        return 0

    raise ValueError(f"Unsupported command: {args.command}")


if __name__ == "__main__":
    raise SystemExit(main())
