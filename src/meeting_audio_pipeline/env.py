from __future__ import annotations

import os
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROJECT_ENV_PATH = PROJECT_ROOT / ".env"


def read_dotenv_values(path: str | Path | None = None) -> dict[str, str]:
    env_path = Path(path) if path is not None else PROJECT_ENV_PATH
    values: dict[str, str] = {}
    if not env_path.exists():
        return values
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
            value = value[1:-1]
        else:
            value = _strip_inline_comment(value).strip()
        if key:
            values[key] = value
    return values


def _strip_inline_comment(value: str) -> str:
    for marker in (" #", "\t#"):
        index = value.find(marker)
        if index >= 0:
            return value[:index]
    return value


def load_dotenv(path: str | Path | None = None, override: bool = True) -> None:
    env_path = Path(path) if path is not None else PROJECT_ENV_PATH
    for key, value in read_dotenv_values(env_path).items():
        if override or key not in os.environ:
            os.environ[key] = value


def load_project_dotenv(override: bool = True) -> None:
    load_dotenv(PROJECT_ENV_PATH, override=override)


def project_dotenv_values() -> dict[str, str]:
    return read_dotenv_values(PROJECT_ENV_PATH)
