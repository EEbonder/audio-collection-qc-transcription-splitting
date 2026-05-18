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

from meeting_audio_pipeline.cli_utils import log
from meeting_audio_pipeline.env import load_project_dotenv
from meeting_audio_pipeline.standard_file_segment import run_standard_transcript_split


DEFAULT_TRANSCRIPT_DIR = Path("outputs") / "transcripts"
DEFAULT_SEGMENT_OUTPUT_DIR = Path("outputs") / "segments"


def run_split_only(
    *,
    transcript_dir: str | Path = DEFAULT_TRANSCRIPT_DIR,
    transcription_manifest: str | Path | None = None,
    output_dir: str | Path = DEFAULT_SEGMENT_OUTPUT_DIR,
    no_export: bool = False,
    run_id: str | None = None,
) -> dict[str, Any]:
    log("Split only: reading transcription manifest")
    log(f"Transcript dir: {Path(transcript_dir)}")
    log(f"Transcription manifest: {Path(transcription_manifest) if transcription_manifest else Path(transcript_dir) / 'transcription_manifest.jsonl'}")
    log(f"Segment output: {Path(output_dir)}")
    return run_standard_transcript_split(
        transcript_dir=transcript_dir,
        transcription_manifest=transcription_manifest,
        output_dir=output_dir,
        no_export=no_export,
        progress=log,
        run_id=run_id,
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="split.py",
        description="Split-only entry point: read transcription_manifest plus raw transcripts and write dataset_manifest plus segment audio.",
    )
    parser.add_argument("--transcript-dir", default=str(DEFAULT_TRANSCRIPT_DIR), help="Directory created by transcribe.py.")
    parser.add_argument(
        "--transcription-manifest",
        default=None,
        help="Optional explicit transcription_manifest.jsonl/csv path. Defaults to <transcript-dir>/transcription_manifest.jsonl.",
    )
    parser.add_argument("--output-dir", default=str(DEFAULT_SEGMENT_OUTPUT_DIR), help="Segmentation output directory.")
    parser.add_argument("--run-id", default=None, help="Optional run id for segment manifests.")
    parser.add_argument("--no-export", action="store_true", help="Write manifests without exporting segment wav files.")
    return parser


def main(argv: list[str] | None = None) -> int:
    load_project_dotenv(override=True)
    args = build_parser().parse_args(argv)
    summary = run_split_only(
        transcript_dir=args.transcript_dir,
        transcription_manifest=args.transcription_manifest,
        output_dir=args.output_dir,
        no_export=args.no_export,
        run_id=args.run_id,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
