from __future__ import annotations

import importlib.metadata
import json
import os
import subprocess
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from meeting_audio_pilot.audio_ops import compute_audio_sha256, slice_wav_samples
from meeting_audio_pilot.config import PipelineSecrets
from meeting_audio_pilot.deepseek_client import DeepSeekClient
from meeting_audio_pilot.doubao_asr import DoubaoAsrClient, DoubaoAsrConfig
from meeting_audio_pilot.fs_layout import ensure_run_layout
from meeting_audio_pilot.ffmpeg_ops import normalize_to_wav
from meeting_audio_pilot.filters import candidate_prefilter
from meeting_audio_pilot.models import AssetRecord, SampleRecord
from meeting_audio_pilot.pipeline import classify_samples_and_decide
from meeting_audio_pilot.reporting import write_asset_reports
from meeting_audio_pilot.sources import (
    build_youtube_download_command,
    download_bilibili_audio,
    read_source_manifest,
)
from meeting_audio_pilot.runtime import build_runtime_manifest, save_runtime_manifest
from meeting_audio_pilot.sampling import build_stratified_sample_plan
from meeting_audio_pilot.vad import detect_speech_intervals


def write_runtime_manifest_for_run(run_root: Path, env_name: str, ffmpeg_path: str) -> Path:
    layout = ensure_run_layout(run_root)
    dependency_versions = {}
    for dep in [
        "numpy",
        "requests",
        "pandas",
        "scipy",
        "yt-dlp",
        "websocket-client",
        "soundfile",
        "webrtcvad",
        "rapidfuzz",
        "openai",
    ]:
        try:
            dependency_versions[dep] = importlib.metadata.version(dep)
        except importlib.metadata.PackageNotFoundError:
            continue
    manifest = build_runtime_manifest(
        python_executable=os.sys.executable,
        ffmpeg_path=ffmpeg_path,
        env_name=env_name,
        dependency_versions=dependency_versions,
    )
    output = layout.reports / "runtime_manifest.json"
    save_runtime_manifest(output, manifest)
    return output


def save_sample_records(path: Path, records: list[SampleRecord]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record.to_dict(), ensure_ascii=False) + "\n")


def save_llm_judgments(path: Path, judgments: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for item in judgments:
            handle.write(json.dumps(item, ensure_ascii=False) + "\n")


def prepare_source_audio(
    *,
    candidate,
    run_root: Path,
    ffmpeg_path: str,
) -> Path:
    layout = ensure_run_layout(run_root)
    stem = f"{candidate.bucket_id}_{candidate.video_id_or_bvid}"
    normalized_audio_path = layout.audio / f"{stem}.wav"
    if normalized_audio_path.exists():
        return normalized_audio_path

    if candidate.platform == "youtube":
        raw_template = layout.raw / f"{stem}.%(ext)s"
        command = build_youtube_download_command(
            url=candidate.source_url,
            output_template=raw_template,
            ffmpeg_path=ffmpeg_path,
        )
        subprocess.run(command, check=True)
        downloaded_candidates = sorted(layout.raw.glob(f"{stem}.*"))
        source_media = next(
            path for path in downloaded_candidates if path.suffix.lower() in {".m4a", ".mp3", ".wav", ".webm", ".opus"}
        )
        normalize_to_wav(ffmpeg_path, source_media, normalized_audio_path)
        return normalized_audio_path

    if candidate.platform == "bilibili":
        raw_audio_path = layout.raw / f"{stem}.m4a"
        download_bilibili_audio(candidate.source_url, raw_audio_path)
        normalize_to_wav(ffmpeg_path, raw_audio_path, normalized_audio_path)
        return normalized_audio_path

    raise ValueError(f"Unsupported platform: {candidate.platform}")


def process_asset(
    *,
    candidate,
    normalized_audio_path: Path,
    run_root: Path,
    ffmpeg_path: str,
    secrets: PipelineSecrets,
) -> tuple[AssetRecord, list[SampleRecord], list[dict]]:
    prefilter = candidate_prefilter(candidate)
    if prefilter.action == "reject":
        asset = AssetRecord(
            bucket_id=candidate.bucket_id,
            platform=candidate.platform,
            source_url=candidate.source_url,
            video_id_or_bvid=candidate.video_id_or_bvid,
            title=candidate.title,
            uploader=candidate.uploader,
            duration_sec=candidate.duration_sec,
            domain=candidate.domain,
            language_target=candidate.language_target,
            meeting_type=candidate.meeting_type,
            decision="reject",
            decision_reason=";".join(prefilter.reasons),
            purity_summary="prefilter_reject",
            local_audio_path=str(normalized_audio_path),
            audio_sha256="",
        )
        return asset, [], []

    intervals = detect_speech_intervals(normalized_audio_path, use_webrtcvad=True)
    plan = build_stratified_sample_plan(intervals, sample_duration_sec=20)
    if len(plan) != 15:
        asset = AssetRecord(
            bucket_id=candidate.bucket_id,
            platform=candidate.platform,
            source_url=candidate.source_url,
            video_id_or_bvid=candidate.video_id_or_bvid,
            title=candidate.title,
            uploader=candidate.uploader,
            duration_sec=candidate.duration_sec,
            domain=candidate.domain,
            language_target=candidate.language_target,
            meeting_type=candidate.meeting_type,
            decision="review",
            decision_reason="insufficient_sample_plan",
            purity_summary="sample_plan_failed",
            local_audio_path=str(normalized_audio_path),
            audio_sha256=compute_audio_sha256(normalized_audio_path),
        )
        return asset, [], []

    sample_dir = ensure_run_layout(run_root).tmp / "samples" / candidate.bucket_id / candidate.video_id_or_bvid
    sample_dir.mkdir(parents=True, exist_ok=True)
    asr = DoubaoAsrClient(
        DoubaoAsrConfig(
            app_id=secrets.doubao_app_id,
            access_token=secrets.doubao_access_token,
        )
    )
    judge = DeepSeekClient(api_key=secrets.deepseek_api_key)
    sample_records: list[SampleRecord] = []
    llm_judgments: list[dict] = []
    for idx, item in enumerate(plan, start=1):
        sample_path = sample_dir / f"{idx:02d}_{item.position}_{item.offset_sec}.wav"
        slice_wav_samples(
            normalized_audio_path,
            sample_path,
            offset_sec=item.offset_sec,
            duration_sec=item.duration_sec,
        )
        transcript = asr.transcribe_file(sample_path, language="", enable_lid=True)
        sample = SampleRecord(
            sample_id=f"{candidate.video_id_or_bvid}_{idx:02d}",
            offset_sec=item.offset_sec,
            position=item.position,
            duration_sec=item.duration_sec,
            transcript_1=transcript.text,
            transcript_2="",
            lid_lang=transcript.lid_lang,
            deepseek_label="",
            deepseek_confidence=0.0,
            deepseek_is_boilerplate=False,
            deepseek_is_meeting_speech=True,
            needs_review=False,
        )
        sample_records.append(sample)

    decision, judged_samples = classify_samples_and_decide(
        samples=sample_records,
        judge_client=judge,
        target_language=candidate.language_target,
        domain=candidate.domain,
    )
    for sample in judged_samples:
        llm_judgments.append(
            {
                "sample_id": sample.sample_id,
                "label": sample.deepseek_label,
                "confidence": sample.deepseek_confidence,
                "needs_review": sample.needs_review,
                "guardrail_reasons": sample.guardrail_reasons,
            }
        )

    asset = AssetRecord(
        bucket_id=candidate.bucket_id,
        platform=candidate.platform,
        source_url=candidate.source_url,
        video_id_or_bvid=candidate.video_id_or_bvid,
        title=candidate.title,
        uploader=candidate.uploader,
        duration_sec=candidate.duration_sec,
        domain=candidate.domain,
        language_target=candidate.language_target,
        meeting_type=candidate.meeting_type,
        decision=decision.decision,
        decision_reason=";".join(decision.reasons),
        purity_summary=json.dumps(decision.threshold_summary, ensure_ascii=False),
        local_audio_path=str(normalized_audio_path),
        audio_sha256=compute_audio_sha256(normalized_audio_path),
    )
    return asset, judged_samples, llm_judgments


def run_source_manifest(
    *,
    run_root: Path,
    manifest_path: Path,
    ffmpeg_path: str,
    secrets: PipelineSecrets,
) -> dict:
    layout = ensure_run_layout(run_root)
    manifest = read_source_manifest(manifest_path)
    assets: list[AssetRecord] = []
    reviews: list[AssetRecord] = []
    all_samples: list[SampleRecord] = []
    all_judgments: list[dict] = []

    for candidate in manifest.sources:
        try:
            normalized_audio_path = prepare_source_audio(
                candidate=candidate,
                run_root=run_root,
                ffmpeg_path=ffmpeg_path,
            )
            asset, sample_records, llm_judgments = process_asset(
                candidate=candidate,
                normalized_audio_path=normalized_audio_path,
                run_root=run_root,
                ffmpeg_path=ffmpeg_path,
                secrets=secrets,
            )
        except Exception as exc:
            fallback_audio_path = layout.audio / f"{candidate.bucket_id}_{candidate.video_id_or_bvid}.wav"
            asset = AssetRecord(
                bucket_id=candidate.bucket_id,
                platform=candidate.platform,
                source_url=candidate.source_url,
                video_id_or_bvid=candidate.video_id_or_bvid,
                title=candidate.title,
                uploader=candidate.uploader,
                duration_sec=candidate.duration_sec,
                domain=candidate.domain,
                language_target=candidate.language_target,
                meeting_type=candidate.meeting_type,
                decision="review",
                decision_reason=f"pipeline_error:{type(exc).__name__}",
                purity_summary="pipeline_error",
                local_audio_path=str(fallback_audio_path),
                audio_sha256="",
            )
            sample_records = []
            llm_judgments = [
                {
                    "scope": "asset",
                    "video_id_or_bvid": candidate.video_id_or_bvid,
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                }
            ]

        assets.append(asset)
        if asset.decision == "review":
            reviews.append(asset)
        all_samples.extend(sample_records)
        all_judgments.extend(llm_judgments)

    report_paths = write_asset_reports(layout.reports, assets, reviews)
    save_sample_records(layout.reports / "sampling_details.jsonl", all_samples)
    save_llm_judgments(layout.reports / "llm_judgments.jsonl", all_judgments)
    return {
        "assets": assets,
        "reviews": reviews,
        "report_paths": report_paths,
        "sampling_details": layout.reports / "sampling_details.jsonl",
        "llm_judgments": layout.reports / "llm_judgments.jsonl",
    }


def download_source_manifest(
    *,
    run_root: Path,
    manifest_path: Path,
    ffmpeg_path: str,
    jobs: int = 2,
) -> dict:
    layout = ensure_run_layout(run_root)
    manifest = read_source_manifest(manifest_path)

    def _download_one(candidate):
        normalized_audio_path = prepare_source_audio(
            candidate=candidate,
            run_root=run_root,
            ffmpeg_path=ffmpeg_path,
        )
        return AssetRecord(
            bucket_id=candidate.bucket_id,
            platform=candidate.platform,
            source_url=candidate.source_url,
            video_id_or_bvid=candidate.video_id_or_bvid,
            title=candidate.title,
            uploader=candidate.uploader,
            duration_sec=candidate.duration_sec,
            domain=candidate.domain,
            language_target=candidate.language_target,
            meeting_type=candidate.meeting_type,
            decision="review",
            decision_reason="download_only",
            purity_summary="downloaded_only",
            local_audio_path=str(normalized_audio_path),
            audio_sha256=compute_audio_sha256(normalized_audio_path),
        )

    assets: list[AssetRecord] = []
    reviews: list[AssetRecord] = []
    judgments: list[dict] = []

    with ThreadPoolExecutor(max_workers=max(1, jobs)) as executor:
        futures = {executor.submit(_download_one, candidate): candidate for candidate in manifest.sources}
        for future in as_completed(futures):
            candidate = futures[future]
            try:
                asset = future.result()
            except Exception as exc:
                asset = AssetRecord(
                    bucket_id=candidate.bucket_id,
                    platform=candidate.platform,
                    source_url=candidate.source_url,
                    video_id_or_bvid=candidate.video_id_or_bvid,
                    title=candidate.title,
                    uploader=candidate.uploader,
                    duration_sec=candidate.duration_sec,
                    domain=candidate.domain,
                    language_target=candidate.language_target,
                    meeting_type=candidate.meeting_type,
                    decision="review",
                    decision_reason=f"download_error:{type(exc).__name__}",
                    purity_summary="download_error",
                    local_audio_path=str(layout.audio / f"{candidate.bucket_id}_{candidate.video_id_or_bvid}.wav"),
                    audio_sha256="",
                )
                judgments.append(
                    {
                        "scope": "download",
                        "video_id_or_bvid": candidate.video_id_or_bvid,
                        "error_type": type(exc).__name__,
                        "error": str(exc),
                    }
                )
            assets.append(asset)
            reviews.append(asset)

    report_paths = write_asset_reports(layout.reports, assets, reviews)
    save_sample_records(layout.reports / "sampling_details.jsonl", [])
    save_llm_judgments(layout.reports / "llm_judgments.jsonl", judgments)
    return {
        "assets": assets,
        "reviews": reviews,
        "report_paths": report_paths,
        "sampling_details": layout.reports / "sampling_details.jsonl",
        "llm_judgments": layout.reports / "llm_judgments.jsonl",
    }
