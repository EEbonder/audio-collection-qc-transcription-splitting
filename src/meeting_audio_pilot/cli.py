from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import os
from pathlib import Path

from meeting_audio_pilot.fs_layout import ensure_run_layout
from meeting_audio_pilot.config import SourceToolConfig, load_pipeline_secrets
from meeting_audio_pilot.consolidation import consolidate_download_batches
from meeting_audio_pilot.handoff_export import export_handoff
from meeting_audio_pilot.orchestrator import download_source_manifest, run_source_manifest, write_runtime_manifest_for_run
from meeting_audio_pilot.quality_import import import_quality_results
from meeting_audio_pilot.sources import (
    SourceManifest,
    fetch_bilibili_metadata,
    fetch_yt_dlp_metadata,
    import_shortlist,
    write_source_manifest,
)


DEFAULT_FFMPEG_PATH = SourceToolConfig().ffmpeg_path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="meeting-audio-pilot")
    subparsers = parser.add_subparsers(dest="command", required=True)

    runtime_manifest = subparsers.add_parser("runtime-manifest")
    runtime_manifest.add_argument("--output", type=Path, required=True)

    init_run = subparsers.add_parser("init-run")
    init_run.add_argument("--root", type=Path, required=True)

    source_import = subparsers.add_parser("import-shortlist")
    source_import.add_argument("--input", type=Path, required=True)
    source_import.add_argument("--output", type=Path, required=True)

    run_manifest = subparsers.add_parser("run-manifest")
    run_manifest.add_argument("--root", type=Path, required=True)
    run_manifest.add_argument("--manifest", type=Path, required=True)
    run_manifest.add_argument(
        "--ffmpeg-path",
        default=DEFAULT_FFMPEG_PATH,
    )

    download_manifest = subparsers.add_parser("download-manifest")
    download_manifest.add_argument("--root", type=Path, required=True)
    download_manifest.add_argument("--manifest", type=Path, required=True)
    download_manifest.add_argument(
        "--ffmpeg-path",
        default=DEFAULT_FFMPEG_PATH,
    )
    download_manifest.add_argument("--jobs", type=int, default=2)

    consolidate_downloads = subparsers.add_parser("consolidate-downloads")
    consolidate_downloads.add_argument("--root", type=Path, required=True)
    consolidate_downloads.add_argument("--archive-dir-name", default="rubbish")

    import_quality = subparsers.add_parser("import-quality-results")
    import_quality.add_argument("--root", type=Path, required=True)
    import_quality.add_argument("--quality-dir", type=Path, required=True)
    import_quality.add_argument("--archive-rejected", action="store_true")
    import_quality.add_argument("--archive-review", action="store_true")

    export_handoff_parser = subparsers.add_parser("export-handoff")
    export_handoff_parser.add_argument("--root", type=Path, required=True)
    export_handoff_parser.add_argument("--output-dir", type=Path, default=None)

    youtube_meta = subparsers.add_parser("youtube-metadata")
    youtube_meta.add_argument("--url", required=True)

    bilibili_meta = subparsers.add_parser("bilibili-metadata")
    bilibili_meta.add_argument("--url", required=True)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "init-run":
        layout = ensure_run_layout(args.root)
        print(json.dumps({k: str(v) for k, v in asdict(layout).items()}, ensure_ascii=False))
        return 0

    if args.command == "runtime-manifest":
        actual_output = write_runtime_manifest_for_run(
            run_root=args.output.parent.parent,
            env_name="audioseg311",
            ffmpeg_path=DEFAULT_FFMPEG_PATH,
        )
        if actual_output != args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(actual_output.read_text(encoding="utf-8"), encoding="utf-8")
        print(args.output)
        return 0

    if args.command == "import-shortlist":
        candidates = import_shortlist(args.input)
        write_source_manifest(args.output, SourceManifest(sources=candidates))
        print(args.output)
        return 0

    if args.command == "run-manifest":
        result = run_source_manifest(
            run_root=args.root,
            manifest_path=args.manifest,
            ffmpeg_path=args.ffmpeg_path,
            secrets=load_pipeline_secrets(),
        )
        print(
            json.dumps(
                {
                    "accepted_jsonl": str(result["report_paths"].accepted_jsonl),
                    "rejected_jsonl": str(result["report_paths"].rejected_jsonl),
                    "review_jsonl": str(result["report_paths"].review_jsonl),
                    "sampling_details": str(result["sampling_details"]),
                    "llm_judgments": str(result["llm_judgments"]),
                },
                ensure_ascii=False,
            )
        )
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
            )
        )
        return 0

    if args.command == "import-quality-results":
        result = import_quality_results(
            run_root=args.root,
            quality_dir=args.quality_dir,
            archive_rejected=args.archive_rejected,
            archive_review=args.archive_review,
        )
        print(json.dumps(result, ensure_ascii=False))
        return 0

    if args.command == "export-handoff":
        result = export_handoff(run_root=args.root, output_dir=args.output_dir)
        print(json.dumps(result, ensure_ascii=False))
        return 0

    if args.command == "youtube-metadata":
        print(json.dumps(fetch_yt_dlp_metadata(args.url), ensure_ascii=False))
        return 0

    if args.command == "bilibili-metadata":
        metadata = fetch_bilibili_metadata(args.url)
        metadata["selected_page"] = metadata["selected_page"].__dict__ if hasattr(metadata["selected_page"], "__dict__") else {
            "page": metadata["selected_page"].page,
            "cid": metadata["selected_page"].cid,
            "part": metadata["selected_page"].part,
            "duration_sec": metadata["selected_page"].duration_sec,
        }
        print(json.dumps(metadata, ensure_ascii=False))
        return 0

    raise NotImplementedError(args.command)


if __name__ == "__main__":
    raise SystemExit(main())
