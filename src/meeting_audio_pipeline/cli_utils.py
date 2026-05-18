from __future__ import annotations

from pathlib import Path


def log(message: str) -> None:
    print(message, flush=True)


def parse_limit_files(value: str | None) -> set[str] | None:
    if not value:
        return None
    items = {Path(item.strip()).name for item in value.split(",") if item.strip()}
    return items or None


def parse_language_overrides(value: str | None) -> dict[str, str] | None:
    if not value:
        return None
    parts = [item.strip() for item in value.split(",") if item.strip()]
    if len(parts) == 1 and "=" not in parts[0]:
        return {"*": parts[0]}
    overrides: dict[str, str] = {}
    for item in parts:
        if "=" not in item:
            raise ValueError("--language 多文件写法必须是 文件名=语言代码，例如 id-ID.mp3=id-ID")
        key, language = item.split("=", 1)
        key = Path(key.strip()).name
        language = language.strip()
        if not key or not language:
            raise ValueError(f"无效 language 覆盖项：{item}")
        overrides[key] = language
    return overrides or None
