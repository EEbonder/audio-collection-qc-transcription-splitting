from __future__ import annotations

import csv
import importlib.util
import json
import os
from pathlib import Path
import wave


ROOT = Path(__file__).resolve().parents[1]


def load_module(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / f"{name}.py")
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def option_dests(parser) -> set[str]:
    return {
        action.dest
        for action in parser._actions
        if action.dest != "help"
    }


def test_collect_entrypoint_exposes_collection_only_commands():
    collect = load_module("collect")
    parser = collect.build_parser()
    actions = [action for action in parser._actions if action.dest == "command"]
    assert actions
    commands = set(actions[0].choices)

    assert {
        "init-run",
        "import-shortlist",
        "download-manifest",
        "consolidate-downloads",
        "export-handoff",
        "youtube-metadata",
        "bilibili-metadata",
    }.issubset(commands)
    assert "quality-check" not in commands
    assert "segment" not in commands


def test_quality_entrypoint_accepts_audio_and_run_root_outputs():
    quality_check = load_module("quality_check")
    parser = quality_check.build_parser()
    dests = option_dests(parser)

    assert "audio_dir" in dests
    assert "output_dir" in dests
    assert "run_root" in dests
    assert "import_to_run" in dests
    assert "export_handoff" in dests
    actions = [action for action in parser._actions if action.dest == "command"]
    assert actions
    assert "import-results" in actions[0].choices
    assert "manifest_path" not in dests
    assert "asr_backend" not in dests


def test_segment_entrypoint_accepts_only_accepted_manifest_input():
    segment = load_module("segment")
    parser = segment.build_parser()
    dests = option_dests(parser)

    assert "manifest_path" in dests
    assert "output_dir" in dests
    assert "asr_backend" in dests
    assert "audio_dir" not in dests
    assert "sample_count" not in dests


def test_transcribe_entrypoint_accepts_quality_manifest_without_split_options():
    transcribe = load_module("transcribe")
    parser = transcribe.build_parser()
    dests = option_dests(parser)

    assert "manifest_path" in dests
    assert "output_dir" in dests
    assert "asr_backend" in dests
    assert "bitrate" in dests
    assert "poll_interval_sec" in dests
    assert "timeout_sec" in dests
    assert "no_export" not in dests
    assert "transcript_dir" not in dests


def test_split_entrypoint_accepts_transcription_manifest_without_asr_options():
    split = load_module("split")
    parser = split.build_parser()
    dests = option_dests(parser)

    assert "transcript_dir" in dests
    assert "transcription_manifest" in dests
    assert "output_dir" in dests
    assert "no_export" in dests
    assert "manifest_path" not in dests
    assert "asr_backend" not in dests
    assert "bitrate" not in dests


def test_collect_init_run_creates_portable_run_layout(tmp_path: Path):
    collect = load_module("collect")
    run_root = tmp_path / "run"

    exit_code = collect.main(["init-run", "--root", str(run_root)])

    assert exit_code == 0
    for dirname in ["sources", "raw", "audio", "reports", "tmp"]:
        assert (run_root / dirname).is_dir()


def test_quality_dry_run_writes_stage_manifest_files(tmp_path: Path):
    quality_check = load_module("quality_check")
    audio_dir = tmp_path / "audio"
    output_dir = tmp_path / "quality"
    _write_wav(audio_dir / "id_logistics_demo.wav", duration_sec=2)

    result = quality_check.run_quality_only(
        audio_dir=audio_dir,
        output_dir=output_dir,
        dry_run=True,
        language_overrides={"*": "id-ID"},
        sample_count=2,
        sample_sec=1,
    )

    assert result["quality"]["dry_run"] is True
    assert result["quality"]["file_count"] == 1
    assert (output_dir / "planned_manifest.jsonl").exists()
    assert (output_dir / "accepted_manifest.jsonl").exists()
    assert (output_dir / "rejected_manifest.jsonl").exists()
    planned = _read_jsonl(output_dir / "planned_manifest.jsonl")
    assert planned[0]["quality_status"] == "dry_run"
    assert planned[0]["language"] == "id-ID"


def test_segment_empty_accepted_manifest_writes_empty_dataset_outputs(tmp_path: Path):
    segment = load_module("segment")
    manifest = tmp_path / "accepted_manifest.jsonl"
    output_dir = tmp_path / "segments"
    manifest.write_text("", encoding="utf-8")

    result = segment.run_segment_only(
        manifest_path=manifest,
        output_dir=output_dir,
        asr_backend="standard_tos",
        run_id="test_empty",
    )

    assert result["file_count"] == 0
    assert result["segment_count"] == 0
    assert (output_dir / "dataset_manifest.jsonl").exists()
    assert (output_dir / "dataset_manifest.csv").exists()
    with (output_dir / "dataset_manifest.csv").open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert rows == []


def test_transcribe_empty_accepted_manifest_writes_empty_transcription_outputs(tmp_path: Path):
    transcribe = load_module("transcribe")
    manifest = tmp_path / "accepted_manifest.jsonl"
    output_dir = tmp_path / "transcripts"
    manifest.write_text("", encoding="utf-8")

    result = transcribe.run_transcribe_only(
        manifest_path=manifest,
        output_dir=output_dir,
        asr_backend="standard_tos",
        run_id="test_empty",
    )

    assert result["file_count"] == 0
    assert result["status"] == "empty_manifest"
    assert (output_dir / "transcription_manifest.jsonl").exists()
    assert (output_dir / "transcription_manifest.csv").exists()
    assert _read_jsonl(output_dir / "transcription_manifest.jsonl") == []


def test_split_from_existing_transcript_writes_dataset_outputs(tmp_path: Path):
    split = load_module("split")
    audio = tmp_path / "audio" / "en_demo_source.wav"
    transcript_root = tmp_path / "transcripts"
    source_dir = transcript_root / "en-US" / "demo" / "source_a"
    output_dir = tmp_path / "segments"
    _write_wav(audio, duration_sec=4)
    raw_transcript = _simple_transcript()
    (source_dir).mkdir(parents=True)
    (source_dir / "raw_transcript.json").write_text(json.dumps(raw_transcript, ensure_ascii=False), encoding="utf-8")
    (source_dir / "standard_windows.json").write_text(
        json.dumps([{"asr_task_id": "task-1", "asr_log_id": "log-1", "asr_audio_path": "source_asr.mp3", "tos_object_key": "tos/key.mp3"}]),
        encoding="utf-8",
    )
    _write_jsonl(
        transcript_root / "transcription_manifest.jsonl",
        [
            {
                "run_id": "test_run",
                "source_key": "source_a",
                "audio_path": str(audio),
                "language": "en-US",
                "domain": "demo",
                "source_id": "source",
                "output_dir": str(source_dir),
                "raw_transcript_path": str(source_dir / "raw_transcript.json"),
                "tos_object_key": "tos/key.mp3",
                "asr_task_id": "task-1",
                "asr_log_id": "log-1",
                "asr_audio_path": "source_asr.mp3",
            }
        ],
    )

    result = split.run_split_only(
        transcript_dir=transcript_root,
        output_dir=output_dir,
        no_export=True,
    )

    rows = _read_jsonl(output_dir / "dataset_manifest.jsonl")
    assert result["file_count"] == 1
    assert result["segment_count"] == 1
    assert rows[0]["text"] == "Hello world."
    assert rows[0]["source_key"] == "source_a"


def test_segment_adapter_uses_bundled_sentence_segmenter():
    segment = load_module("segment")
    segment.ensure_reference_importable() if hasattr(segment, "ensure_reference_importable") else None

    import meeting_audio_pipeline.doubao_adapter as adapter

    adapter.ensure_reference_importable()
    import doubao_sentence_segmenter

    package_path = Path(doubao_sentence_segmenter.__file__).resolve()
    assert package_path.is_relative_to((ROOT / "src").resolve())


def test_dotenv_parser_ignores_inline_comments_for_unquoted_values(tmp_path: Path):
    from meeting_audio_pipeline.env import read_dotenv_values

    env_path = tmp_path / ".env"
    env_path.write_text(
        "DOUBAO_AUTH_MODE=legacy # Chinese note\n"
        "PLAIN=value#literal\n"
        "QUOTED='abc # keep this'\n",
        encoding="utf-8",
    )

    values = read_dotenv_values(env_path)

    assert values["DOUBAO_AUTH_MODE"] == "legacy"
    assert values["PLAIN"] == "value#literal"
    assert values["QUOTED"] == "abc # keep this"


def test_source_tool_config_falls_back_when_env_names_are_not_on_path(monkeypatch):
    from meeting_audio_pilot.config import SourceToolConfig

    monkeypatch.setenv("FFMPEG_PATH", "ffmpeg")
    monkeypatch.setenv("YT_DLP_PATH", "yt-dlp")
    monkeypatch.setenv("PATH", "")

    config = SourceToolConfig()

    assert config.ffmpeg_path != "ffmpeg"
    assert "ffmpeg" in config.ffmpeg_path.lower()
    assert config.yt_dlp_path[0] == os.sys.executable
    assert config.yt_dlp_path[1:] == ["-m", "yt_dlp"]


def test_collect_download_manifest_default_ffmpeg_uses_resolved_config(monkeypatch):
    monkeypatch.setenv("FFMPEG_PATH", "ffmpeg")
    monkeypatch.setenv("PATH", "")
    collect = load_module("collect")

    parser = collect.build_parser()
    args = parser.parse_args(
        [
            "download-manifest",
            "--root",
            "runs/x/download_batch_01",
            "--manifest",
            "runs/x/sources/manifest.json",
        ]
    )

    assert args.ffmpeg_path != "ffmpeg"
    assert "ffmpeg" in str(args.ffmpeg_path).lower()


def test_quality_import_to_run_exports_handoff_manifest(tmp_path: Path):
    quality_check = load_module("quality_check")
    run_root = tmp_path / "run"
    audio = run_root / "audio" / "id_logistics_ok.wav"
    quality_dir = run_root / "reports" / "quality_full"
    _write_wav(audio, duration_sec=3)
    _write_jsonl(
        run_root / "reports" / "download_inventory_merged.jsonl",
        [
            {
                "bucket_id": "id_logistics",
                "platform": "youtube",
                "source_url": "https://www.youtube.com/watch?v=ok",
                "video_id_or_bvid": "ok",
                "title": "Logistics Forum",
                "uploader": "Host",
                "duration_sec": 3,
                "domain": "logistics",
                "language_target": "id-ID",
                "meeting_type": "forum",
                "local_audio_path": str(audio),
                "audio_sha256": "sha-ok",
            }
        ],
    )
    quality_dir.mkdir(parents=True, exist_ok=True)
    (quality_dir / "quality_report.json").write_text(
        json.dumps(
            [
                {
                    "audio_path": str(audio),
                    "language": "id-ID",
                    "domain": "logistics",
                    "source_id": "ok",
                    "status": "accepted",
                    "reason": "language_match",
                    "confidence": 0.95,
                    "duration_sec": 3,
                    "sample_count": 1,
                    "planned_cloud_sec": 1,
                    "observed_languages": "[]",
                    "warnings": "[]",
                }
            ],
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    result = quality_check.import_existing_quality_results(
        run_root=run_root,
        quality_dir=quality_dir,
        import_to_run=True,
        export_handoff_after_import=True,
    )

    handoff = _read_jsonl(run_root / "handoff" / "accepted_manifest.jsonl")
    assert result["quality_import"]["accepted_count"] == 1
    assert result["handoff"]["accepted_count"] == 1
    assert handoff[0]["audio_path"] == str(audio.resolve())
    assert handoff[0]["quality_status"] == "accepted"
    assert handoff[0]["source_url"] == "https://www.youtube.com/watch?v=ok"


def _write_wav(path: Path, duration_sec: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(16000)
        handle.writeframes(b"\x00\x00" * 16000 * duration_sec)


def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def _simple_transcript() -> dict:
    return {
        "result": {
            "text": "Hello world.",
            "utterances": [
                {
                    "start_time": 0,
                    "end_time": 1000,
                    "text": "Hello world.",
                    "words": [
                        {"start_time": 0, "end_time": 400, "text": "Hello"},
                        {"start_time": 500, "end_time": 1000, "text": "world"},
                    ],
                }
            ],
        }
    }
