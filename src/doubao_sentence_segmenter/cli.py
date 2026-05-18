from __future__ import annotations

import argparse
import os
from pathlib import Path

from .asr_client import DEFAULT_RESOURCE_ID, DoubaoCredentials
from .config import SegmentationConfig
from .pipeline import run_pipeline


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Split long audio into sentence-boundary clips using Doubao ASR word timestamps."
    )
    parser.add_argument("--input", required=True, help="Local source audio path used for cutting.")
    parser.add_argument("--output", required=True, help="Output artifact directory.")
    parser.add_argument("--language", default="auto", help="Recognition language, for example zh-CN or en-US.")
    parser.add_argument("--audio-url", help="Public URL passed to Doubao recording-file ASR.")
    parser.add_argument("--transcript-json", help="Use an existing Doubao JSON result instead of calling the API.")
    parser.add_argument(
        "--api-mode",
        choices=["standard", "flash"],
        default="standard",
        help="standard uses submit/query with --audio-url; flash uploads the local input as base64.",
    )
    parser.add_argument("--api-key", default=os.getenv("DOUBAO_API_KEY"), help="Doubao API key.")
    parser.add_argument("--app-id", default=os.getenv("DOUBAO_APP_ID"), help="Legacy app id.")
    parser.add_argument("--access-token", default=os.getenv("DOUBAO_ACCESS_TOKEN"), help="Legacy access token.")
    parser.add_argument(
        "--resource-id",
        default=os.getenv("DOUBAO_RESOURCE_ID", DEFAULT_RESOURCE_ID),
        help="Doubao ASR resource id.",
    )
    parser.add_argument("--poll-interval", type=float, default=5.0, help="Query polling interval in seconds.")
    parser.add_argument("--api-timeout", type=int, default=3600, help="Maximum API polling time in seconds.")
    parser.add_argument("--no-export", action="store_true", help="Write manifests without cutting audio.")
    parser.add_argument("--ffmpeg-bin", help="Explicit ffmpeg binary path.")

    parser.add_argument("--sample-rate", type=int, default=16000)
    parser.add_argument("--channels", type=int, default=1)
    parser.add_argument("--short-sentence-merge-sec", type=float, default=8.0)
    parser.add_argument("--max-merged-duration-sec", type=float, default=24.0)
    parser.add_argument("--long-sentence-threshold-sec", type=float, default=45.0)
    parser.add_argument("--fallback-target-sec", type=float, default=24.0)
    parser.add_argument("--pause-sentence-boundary-sec", type=float, default=1.5)
    parser.add_argument("--weak-pause-boundary-sec", type=float, default=0.6)
    parser.add_argument("--max-sentences-per-segment", type=int, default=3)

    args = parser.parse_args(argv)
    config = SegmentationConfig(
        sample_rate=args.sample_rate,
        channels=args.channels,
        short_sentence_merge_threshold_ms=_sec_to_ms(args.short_sentence_merge_sec),
        max_merged_duration_ms=_sec_to_ms(args.max_merged_duration_sec),
        long_sentence_threshold_ms=_sec_to_ms(args.long_sentence_threshold_sec),
        fallback_target_ms=_sec_to_ms(args.fallback_target_sec),
        pause_sentence_boundary_ms=_sec_to_ms(args.pause_sentence_boundary_sec),
        weak_pause_boundary_ms=_sec_to_ms(args.weak_pause_boundary_sec),
        max_sentences_per_segment=args.max_sentences_per_segment,
    )
    credentials = DoubaoCredentials(
        api_key=args.api_key,
        app_id=args.app_id,
        access_token=args.access_token,
        resource_id=args.resource_id,
    )
    result = run_pipeline(
        input_audio=Path(args.input),
        output_dir=Path(args.output),
        language=args.language,
        config=config,
        audio_url=args.audio_url,
        transcript_json=args.transcript_json,
        api_mode=args.api_mode,
        credentials=credentials,
        poll_interval_sec=args.poll_interval,
        api_timeout_sec=args.api_timeout,
        no_export=args.no_export,
        ffmpeg_bin=args.ffmpeg_bin,
    )
    print(f"Wrote {len(result['segments'])} segments to {result['output_dir']}")


def _sec_to_ms(value: float) -> int:
    return int(round(value * 1000))
