from __future__ import annotations

import json
import os
from typing import Any

from .language_qc import DeepSeekLanguageVerdict, build_language_prompt, parse_deepseek_verdict


DEFAULT_DEEPSEEK_URL = "https://api.deepseek.com/chat/completions"
DEFAULT_MODEL = "deepseek-chat"


class DeepSeekClient:
    def __init__(self, api_key: str | None = None, model: str = DEFAULT_MODEL, timeout_sec: int = 60) -> None:
        self.api_key = api_key or os.getenv("DEEPSEEK_API_KEY")
        self.model = model
        self.timeout_sec = timeout_sec
        if not self.api_key:
            raise RuntimeError("Set DEEPSEEK_API_KEY before running non-dry-run quality checks.")

    def classify_language(self, expected_language: str, transcript: str) -> DeepSeekLanguageVerdict:
        import requests

        response = requests.post(
            DEFAULT_DEEPSEEK_URL,
            headers={"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"},
            data=json.dumps(
                {
                    "model": self.model,
                    "messages": build_language_prompt(expected_language, transcript),
                    "temperature": 0,
                    "response_format": {"type": "json_object"},
                },
                ensure_ascii=False,
            ).encode("utf-8"),
            timeout=self.timeout_sec,
        )
        response.raise_for_status()
        payload: dict[str, Any] = response.json()
        content = payload["choices"][0]["message"]["content"]
        return parse_deepseek_verdict(content)
