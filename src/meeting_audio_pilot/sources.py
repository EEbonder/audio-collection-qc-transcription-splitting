from __future__ import annotations

import csv
import json
import subprocess
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlencode, urlparse
from urllib.request import Request, urlopen

from meeting_audio_pilot.config import SourceToolConfig
from meeting_audio_pilot.models import SourceCandidate


@dataclass(frozen=True, slots=True)
class ParsedYouTubeUrl:
    platform: str
    video_id: str
    url: str


@dataclass(frozen=True, slots=True)
class ParsedBilibiliUrl:
    platform: str
    bvid: str
    page: int | None
    url: str


@dataclass(frozen=True, slots=True)
class BilibiliPageSelection:
    page: int
    cid: int
    part: str
    duration_sec: int


@dataclass(slots=True)
class SourceManifest:
    version: int = 1
    sources: list[SourceCandidate] = field(default_factory=list)


def write_source_manifest(path: Path, manifest: SourceManifest) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "version": manifest.version,
        "sources": [source.to_dict() for source in manifest.sources],
    }
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def read_source_manifest(path: Path) -> SourceManifest:
    payload = json.loads(path.read_text(encoding="utf-8-sig"))
    sources = [SourceCandidate(**item) for item in payload.get("sources", [])]
    return SourceManifest(version=payload.get("version", 1), sources=sources)


def parse_youtube_url(url: str) -> ParsedYouTubeUrl:
    parsed = urlparse(url)
    host = parsed.netloc.lower()
    video_id = ""
    if host in {"youtu.be", "www.youtu.be"}:
        video_id = parsed.path.strip("/").split("/")[0]
    elif "/shorts/" in parsed.path:
        video_id = parsed.path.strip("/").split("/")[1]
    else:
        video_id = parse_qs(parsed.query).get("v", [""])[0]
    if not video_id:
        raise ValueError(f"Unsupported YouTube URL: {url}")
    return ParsedYouTubeUrl(platform="youtube", video_id=video_id, url=url)


def parse_bilibili_url(url: str) -> ParsedBilibiliUrl:
    parsed = urlparse(url)
    parts = [part for part in parsed.path.split("/") if part]
    bvid = next((part for part in parts if part.startswith("BV")), "")
    if not bvid:
        raise ValueError(f"Unsupported Bilibili URL: {url}")
    page_value = parse_qs(parsed.query).get("p", [None])[0]
    return ParsedBilibiliUrl(
        platform="bilibili",
        bvid=bvid,
        page=int(page_value) if page_value else None,
        url=url,
    )


def _command_prefix(command: str | list[str]) -> list[str]:
    return command if isinstance(command, list) else [command]


def fetch_yt_dlp_metadata(url: str, yt_dlp_path: str | list[str] | None = None) -> dict[str, Any]:
    config = SourceToolConfig()
    result = subprocess.run(
        _command_prefix(yt_dlp_path or config.yt_dlp_path)
        + [
            "--dump-single-json",
            "--no-warnings",
            url,
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    return json.loads(result.stdout)


def build_yt_dlp_download_command(
    url: str,
    output_template: Path,
    yt_dlp_path: str | list[str] | None = None,
    audio_format: str = "wav",
    ffmpeg_path: str | None = None,
) -> list[str]:
    config = SourceToolConfig()
    return _command_prefix(yt_dlp_path or config.yt_dlp_path) + [
        "--no-warnings",
        "--extract-audio",
        "--audio-format",
        audio_format,
        "--ffmpeg-location",
        ffmpeg_path or config.ffmpeg_path,
        "--output",
        str(output_template),
        url,
    ]


def fetch_bilibili_metadata(url: str, config: SourceToolConfig | None = None) -> dict[str, Any]:
    cfg = config or SourceToolConfig()
    parsed = parse_bilibili_url(url)
    view_payload = _fetch_json(f"{cfg.bilibili_view_api}?{urlencode({'bvid': parsed.bvid})}")
    view_data = view_payload["data"]
    pages = view_data.get("pages", [])
    selected_page = _select_bilibili_page(pages, preferred_page=parsed.page)
    playurl_payload = _fetch_json(
        f"{cfg.bilibili_playurl_api}?{urlencode({'bvid': parsed.bvid, 'cid': selected_page.cid, 'fnval': 0})}"
    )
    playurl_data = playurl_payload.get("data", {})
    duration_sec = int(playurl_data.get("timelength", selected_page.duration_sec * 1000) / 1000)
    selection = BilibiliPageSelection(
        page=selected_page.page,
        cid=selected_page.cid,
        part=selected_page.part,
        duration_sec=duration_sec,
    )
    return {
        "bvid": view_data["bvid"],
        "title": view_data.get("title", ""),
        "uploader": view_data.get("owner", {}).get("name", ""),
        "pages": pages,
        "selected_page": selection,
    }


def build_youtube_download_command(
    url: str,
    output_template: Path,
    yt_dlp_path: str | list[str] | None = None,
    ffmpeg_path: str | None = None,
) -> list[str]:
    config = SourceToolConfig()
    return _command_prefix(yt_dlp_path or config.yt_dlp_path) + [
        "-f",
        "bestaudio[ext=m4a]/bestaudio",
        "--extract-audio",
        "--audio-format",
        "m4a",
        "--ffmpeg-location",
        ffmpeg_path or config.ffmpeg_path,
        "--write-info-json",
        "--no-playlist",
        "-o",
        str(output_template),
        url,
    ]


def download_bilibili_audio(
    url: str,
    output_path: Path,
    config: SourceToolConfig | None = None,
) -> dict[str, Any]:
    cfg = config or SourceToolConfig()
    metadata = fetch_bilibili_metadata(url, cfg)
    parsed = parse_bilibili_url(url)
    selection: BilibiliPageSelection = metadata["selected_page"]
    playurl_payload = _fetch_json(
        f"{cfg.bilibili_playurl_api}?{urlencode({'bvid': parsed.bvid, 'cid': selection.cid, 'fnval': 16, 'qn': 64, 'fourk': 1})}",
        referer=f"https://www.bilibili.com/video/{parsed.bvid}/",
    )
    audio_streams = ((playurl_payload.get("data") or {}).get("dash") or {}).get("audio") or []
    if not audio_streams:
        raise ValueError("No Bilibili DASH audio streams available")
    audio = max(audio_streams, key=lambda item: item.get("bandwidth") or 0)
    audio_url = audio.get("baseUrl") or audio.get("base_url")
    if not audio_url:
        raise ValueError("Missing Bilibili audio URL")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    request = Request(
        audio_url,
        headers={
            "User-Agent": "Mozilla/5.0",
            "Referer": f"https://www.bilibili.com/video/{parsed.bvid}/",
        },
    )
    with urlopen(request) as response:
        output_path.write_bytes(response.read())
    return {
        "metadata": metadata,
        "audio_bandwidth": audio.get("bandwidth") or 0,
        "audio_id": audio.get("id"),
        "downloaded_path": str(output_path),
    }


def import_shortlist(path: Path) -> list[SourceCandidate]:
    suffix = path.suffix.lower()
    if suffix == ".json":
        rows = json.loads(path.read_text(encoding="utf-8"))
    elif suffix == ".jsonl":
        rows = [
            json.loads(line)
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
    elif suffix == ".csv":
        with path.open("r", encoding="utf-8-sig", newline="") as handle:
            rows = list(csv.DictReader(handle))
    else:
        raise ValueError(f"Unsupported shortlist format: {path}")
    return [_source_candidate_from_row(row) for row in rows]


def _fetch_json(url: str, referer: str | None = None) -> dict[str, Any]:
    headers = {"User-Agent": "Mozilla/5.0"}
    if referer:
        headers["Referer"] = referer
    request = Request(url, headers=headers)
    with urlopen(request) as response:
        return json.loads(response.read().decode("utf-8"))


def _select_bilibili_page(pages: list[dict[str, Any]], preferred_page: int | None) -> BilibiliPageSelection:
    if not pages:
        raise ValueError("Bilibili metadata contains no pages")
    if preferred_page is not None:
        for page in pages:
            if int(page["page"]) == preferred_page:
                return _page_selection_from_dict(page)
    longest = max(pages, key=lambda item: int(item.get("duration", 0)))
    return _page_selection_from_dict(longest)


def _page_selection_from_dict(page: dict[str, Any]) -> BilibiliPageSelection:
    return BilibiliPageSelection(
        page=int(page["page"]),
        cid=int(page["cid"]),
        part=page.get("part", ""),
        duration_sec=int(page.get("duration", 0)),
    )


def _source_candidate_from_row(row: dict[str, Any]) -> SourceCandidate:
    data = dict(row)
    data["duration_sec"] = int(data["duration_sec"])
    return SourceCandidate(**data)
