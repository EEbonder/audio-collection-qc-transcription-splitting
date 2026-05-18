from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

from .doubao_adapter import run_segmentation_from_transcript, transcribe_recording_file_flash
from .manifest import read_manifest
from .reports import write_report_bundle


def run_recording_file_segmentation(
    manifest_path: str | Path,
    output_dir: str | Path,
    bitrate: str = "32k",
    no_export: bool = False,
    progress: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    rows = read_manifest(manifest_path)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    report_rows: list[dict[str, Any]] = []
    _progress(progress, f"待分割 accepted 文件数：{len(rows)}")
    for index, row in enumerate(rows, start=1):
        audio_path = Path(row["audio_path"])
        run_dir = output / audio_path.stem
        _progress(progress, f"分割文件 {index}/{len(rows)}：{audio_path.name}，调用豆包录音文件识别...")
        transcript = transcribe_recording_file_flash(audio_path, run_dir, row["language"], bitrate=bitrate)
        _progress(progress, f"分割文件 {index}/{len(rows)}：{audio_path.name}，规划并导出音频文本对...")
        result = run_segmentation_from_transcript(audio_path, transcript, run_dir, row["language"], no_export=no_export)
        summary = {
            "audio_path": str(audio_path),
            "language": row["language"],
            "domain": row.get("domain", ""),
            "output_dir": str(run_dir),
            "segment_count": len(result["segments"]),
            "status": "segmented",
        }
        report_rows.append(summary)
        _progress(progress, f"分割结果：{audio_path.name} -> {len(result['segments'])} 条")
    write_report_bundle(output, report_rows, "recording_file_segmentation_report")
    return {
        "file_count": len(report_rows),
        "segment_count": sum(row["segment_count"] for row in report_rows),
        "output_dir": str(output),
    }


def _progress(progress: Callable[[str], None] | None, message: str) -> None:
    if progress:
        progress(message)
