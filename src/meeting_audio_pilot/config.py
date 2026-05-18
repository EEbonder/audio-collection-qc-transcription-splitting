from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
from dataclasses import field
import shutil
from typing import Union


Command = Union[str, list[str]]


def _executable_available(value: str) -> bool:
    path = Path(value)
    if path.is_absolute() or len(path.parts) > 1:
        return path.exists()
    return shutil.which(value) is not None


def _default_yt_dlp_path() -> str:
    env_value = os.getenv("YT_DLP_PATH")
    if env_value and _executable_available(env_value):
        return env_value
    python_dir = Path(os.sys.executable).resolve().parent
    candidate = python_dir / "Scripts" / "yt-dlp.exe"
    if candidate.exists():
        return str(candidate)
    if shutil.which("yt-dlp"):
        return "yt-dlp"
    return [os.sys.executable, "-m", "yt_dlp"]


def _default_ffmpeg_path() -> str:
    env_value = os.getenv("FFMPEG_PATH")
    if env_value and _executable_available(env_value):
        return env_value
    if shutil.which("ffmpeg"):
        return "ffmpeg"
    try:
        import imageio_ffmpeg
    except ImportError:
        return env_value or "ffmpeg"
    return imageio_ffmpeg.get_ffmpeg_exe()


@dataclass(frozen=True, slots=True)
class SourceToolConfig:
    yt_dlp_path: Command = field(default_factory=_default_yt_dlp_path)
    ffmpeg_path: str = field(default_factory=_default_ffmpeg_path)
    bilibili_view_api: str = "https://api.bilibili.com/x/web-interface/view"
    bilibili_playurl_api: str = "https://api.bilibili.com/x/player/playurl"


@dataclass(frozen=True, slots=True)
class PipelineSecrets:
    doubao_app_id: str
    doubao_access_token: str
    deepseek_api_key: str


def load_pipeline_secrets() -> PipelineSecrets:
    return PipelineSecrets(
        doubao_app_id=os.environ["DOUBAO_APP_ID"],
        doubao_access_token=os.environ["DOUBAO_ACCESS_TOKEN"],
        deepseek_api_key=os.environ["DEEPSEEK_API_KEY"],
    )
