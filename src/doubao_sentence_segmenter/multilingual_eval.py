from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True, slots=True)
class LanguageSpec:
    code: str
    label: str
    aliases: tuple[str, ...]
    search_queries: tuple[str, ...]


LANGUAGES: tuple[LanguageSpec, ...] = (
    LanguageSpec("zh-CN", "中文普通话", ("zh", "zh-cn", "cmn"), ("Mandarin Chinese lecture interview 20 minutes",)),
    LanguageSpec("en-US", "英语", ("en", "en-us"), ("English lecture interview 20 minutes",)),
    LanguageSpec("fr-FR", "法语", ("fr", "fr-fr"), ("French interview lecture 20 minutes",)),
    LanguageSpec("de-DE", "德语", ("de", "de-de"), ("German interview lecture 20 minutes",)),
    LanguageSpec("it-IT", "意大利语", ("it", "it-it"), ("Italian interview lecture 20 minutes",)),
    LanguageSpec("es-MX", "西班牙语", ("es", "es-mx"), ("Mexican Spanish interview 20 minutes",)),
    LanguageSpec("pt-BR", "葡萄牙语", ("pt", "pt-br"), ("Brazilian Portuguese interview 20 minutes",)),
    LanguageSpec("ar-SA", "阿拉伯语", ("ar", "ar-sa"), ("Arabic Saudi interview lecture 20 minutes",)),
    LanguageSpec("ru-RU", "俄语", ("ru", "ru-ru"), ("Russian interview lecture 20 minutes",)),
    LanguageSpec("id-ID", "印尼语", ("id", "id-id"), ("Indonesian lecture interview 20 minutes",)),
    LanguageSpec("ms-MY", "马来语", ("ms", "ms-my"), ("Malay Malaysia interview 20 minutes",)),
    LanguageSpec("vi-VN", "越南语", ("vi", "vi-vn"), ("Vietnamese interview lecture 20 minutes",)),
    LanguageSpec("th-TH", "泰语", ("th", "th-th"), ("Thai interview lecture 20 minutes",)),
    LanguageSpec("ja-JP", "日语", ("ja", "ja-jp"), ("Japanese lecture interview 20 minutes",)),
    LanguageSpec("ko-KR", "韩语", ("ko", "ko-kr"), ("Korean interview lecture 20 minutes",)),
)


def required_language_codes() -> list[str]:
    return [language.code for language in LANGUAGES]


def build_existing_source_map(audio_dir: str | Path) -> dict[str, Path]:
    audio_path = Path(audio_dir)
    if not audio_path.exists():
        return {}
    by_alias: dict[str, str] = {}
    for language in LANGUAGES:
        for alias in language.aliases:
            by_alias[alias.lower()] = language.code

    sources: dict[str, Path] = {}
    for file_path in sorted(audio_path.iterdir()):
        if not file_path.is_file():
            continue
        prefix = file_path.stem.split("_", 1)[0].lower()
        code = by_alias.get(prefix)
        if code and code not in sources:
            sources[code] = file_path
    return sources


def quality_label(row: dict[str, Any]) -> str:
    if row.get("status") != "ok":
        return "failed"
    segment_count = int(row.get("segment_count") or 0)
    coverage_sec = float(row.get("coverage_sec") or 0)
    fallback_count = int(row.get("fallback_segment_count") or 0)
    if segment_count <= 0 or coverage_sec <= 0:
        return "failed"
    if segment_count < 6 or coverage_sec < 240:
        return "needs_review"
    if fallback_count / max(segment_count, 1) > 0.2:
        return "needs_review"
    return "usable"


def collect_summary(language: LanguageSpec, output_dir: str | Path) -> dict[str, Any]:
    output_path = Path(output_dir)
    summary_path = output_path / "summary.json"
    benchmark_path = output_path / "benchmark.json"
    if not summary_path.exists():
        return {
            "language": language.code,
            "label": language.label,
            "status": "failed",
            "error": "summary.json missing",
        }
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    benchmark = json.loads(benchmark_path.read_text(encoding="utf-8")) if benchmark_path.exists() else {}
    durations = summary.get("duration_stats_sec", {})
    row = {
        "language": language.code,
        "label": language.label,
        "status": "ok",
        "segment_count": summary.get("segment_count", 0),
        "fallback_segment_count": summary.get("fallback_segment_count", 0),
        "coverage_sec": summary.get("total_duration_sec", 0),
        "duration_min_sec": durations.get("min", 0),
        "duration_mean_sec": durations.get("mean", 0),
        "duration_median_sec": durations.get("median", 0),
        "duration_max_sec": durations.get("max", 0),
        "wall_clock_sec": benchmark.get("wall_clock_sec", 0),
        "output_dir": str(output_path),
        "error": "",
    }
    row["quality"] = quality_label(row)
    return row


def write_report(rows: list[dict[str, Any]], output_dir: str | Path) -> None:
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    fields = [
        "language",
        "label",
        "status",
        "quality",
        "segment_count",
        "fallback_segment_count",
        "coverage_sec",
        "duration_min_sec",
        "duration_mean_sec",
        "duration_median_sec",
        "duration_max_sec",
        "wall_clock_sec",
        "source_kind",
        "source_detail",
        "output_dir",
        "error",
    ]
    with (output_path / "multilingual_flash_report.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    (output_path / "multilingual_flash_report.json").write_text(
        json.dumps(rows, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (output_path / "multilingual_flash_report.md").write_text(_markdown(rows), encoding="utf-8")


def _markdown(rows: list[dict[str, Any]]) -> str:
    ok = sum(1 for row in rows if row.get("status") == "ok")
    usable = sum(1 for row in rows if row.get("quality") == "usable")
    lines = [
        "# 豆包多语种音频分割报告",
        "",
        f"- 评测语种数：{len(rows)}",
        f"- API 成功运行数：{ok}",
        f"- 可用分割运行数：{usable}",
        "",
        "| 语种代码 | 语种 | 来源 | 状态 | 质量 | 段数 | 覆盖时长(s) | 平均段长(s) | 最大段长(s) | fallback 段数 |",
        "|---|---|---|---|---|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        display = _display_row(row)
        lines.append(
            "| {language} | {label} | {source_kind} | {status} | {quality} | {segment_count} | {coverage_sec} | "
            "{duration_mean_sec} | {duration_max_sec} | {fallback_segment_count} |".format(
                **display,
            )
        )
    failures = [row for row in rows if row.get("status") != "ok"]
    if failures:
        lines.extend(["", "## 失败项", ""])
        for row in failures:
            lines.append(f"- `{row['language']}` {row.get('label', '')}: {row.get('error', '')}")
    return "\n".join(lines) + "\n"


def _display_row(row: dict[str, Any]) -> dict[str, Any]:
    defaults: dict[str, Any] = {
        "language": "",
        "label": "",
        "status": "",
        "quality": quality_label(row),
        "source_kind": "",
        "source_detail": "",
        "segment_count": 0,
        "coverage_sec": 0,
        "duration_mean_sec": 0,
        "duration_max_sec": 0,
        "fallback_segment_count": 0,
        "error": "",
    }
    defaults.update(row)
    defaults["quality"] = row.get("quality", quality_label(row))
    return defaults
