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
from meeting_audio_pipeline.manifest import read_manifest
from meeting_audio_pipeline.standard_file_segment import (
    run_standard_file_transcription,
    write_empty_transcription_outputs,
)


DEFAULT_MANIFEST_PATH = Path("outputs") / "quality" / "accepted_manifest.jsonl"
DEFAULT_TRANSCRIPT_OUTPUT_DIR = Path("outputs") / "transcripts"


def run_transcribe_only(
    *,
    manifest_path: str | Path = DEFAULT_MANIFEST_PATH,
    output_dir: str | Path = DEFAULT_TRANSCRIPT_OUTPUT_DIR,
    bitrate: str = "64k",
    asr_backend: str = "standard_tos",
    poll_interval_sec: float = 10.0,
    timeout_sec: int = 7200,
    run_id: str | None = None,
) -> dict[str, Any]:
    log("Transcription only: reading accepted manifest")
    log(f"Accepted manifest: {Path(manifest_path)}")
    log(f"Transcript output: {Path(output_dir)}")
    log(f"ASR backend: {asr_backend}")
    rows = read_manifest(manifest_path)
    if not rows:
        return write_empty_transcription_outputs(output_dir, run_id or "", asr_backend)
    if asr_backend == "standard_tos":
        return run_standard_file_transcription(
            manifest_path=manifest_path,
            output_dir=output_dir,
            bitrate=bitrate,
            progress=log,
            run_id=run_id,
            poll_interval_sec=poll_interval_sec,
            timeout_sec=timeout_sec,
        )
    raise ValueError(f"Unsupported --asr-backend for transcribe.py: {asr_backend}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="transcribe.py",
        description="Transcription-only entry point: read accepted_manifest.jsonl and write raw ASR transcripts.",
    )
    parser.add_argument("--manifest-path", default=str(DEFAULT_MANIFEST_PATH), help="Path to accepted_manifest.jsonl/csv.")
    parser.add_argument("--output-dir", default=str(DEFAULT_TRANSCRIPT_OUTPUT_DIR), help="Transcription output directory.")
    parser.add_argument(
        "--asr-backend",
        choices=["standard_tos"],
        default="standard_tos",
        help="standard_tos uploads ASR copy to TOS and calls Doubao standard ASR.",
    )
    parser.add_argument("--bitrate", default="64k", help="MP3 bitrate for the ASR upload copy.")
    parser.add_argument("--poll-interval-sec", type=float, default=10.0, help="Polling interval for standard_tos.")
    parser.add_argument("--timeout-sec", type=int, default=7200, help="Per-file timeout for standard_tos.")
    parser.add_argument("--run-id", default=None, help="Optional run id for TOS object keys.")
    return parser


def main(argv: list[str] | None = None) -> int:
    load_project_dotenv(override=True)
    args = build_parser().parse_args(argv)
    summary = run_transcribe_only(
        manifest_path=args.manifest_path,
        output_dir=args.output_dir,
        bitrate=args.bitrate,
        asr_backend=args.asr_backend,
        poll_interval_sec=args.poll_interval_sec,
        timeout_sec=args.timeout_sec,
        run_id=args.run_id,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
