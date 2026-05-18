from __future__ import annotations

import json
import time
from dataclasses import dataclass
from typing import Any

import requests


class TimeoutCircuitBreaker:
    def __init__(self, max_consecutive_timeouts: int = 3) -> None:
        self.max_consecutive_timeouts = max_consecutive_timeouts
        self.consecutive_timeouts = 0

    def allow_request(self) -> bool:
        return self.consecutive_timeouts < self.max_consecutive_timeouts

    def record_timeout(self) -> None:
        self.consecutive_timeouts += 1

    def record_success(self) -> None:
        self.consecutive_timeouts = 0


class RequestsTransport:
    def __init__(self, api_key: str, base_url: str = "https://api.deepseek.com") -> None:
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")

    def post_json(self, path: str, payload: dict[str, Any], timeout: tuple[int, int]) -> dict[str, Any]:
        response = requests.post(
            f"{self.base_url}{path}",
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            json=payload,
            timeout=timeout,
        )
        response.raise_for_status()
        return response.json()


class DeepSeekClient:
    def __init__(
        self,
        api_key: str,
        model: str = "deepseek-v4-flash",
        transport: Any | None = None,
        max_retries: int = 2,
    ) -> None:
        self.api_key = api_key
        self.model = model
        self.transport = transport or RequestsTransport(api_key=api_key)
        self.max_retries = max_retries
        self.breaker = TimeoutCircuitBreaker()

    def classify_sample(
        self,
        target_language: str,
        domain: str,
        sample_position: str,
        transcript_1: str,
        transcript_2: str,
        lid_lang: str,
        duration_sec: int,
    ) -> dict[str, Any]:
        if not self.breaker.allow_request():
            raise TimeoutError("deepseek_circuit_open")

        payload = {
            "model": self.model,
            "response_format": {"type": "json_object"},
            "temperature": 0,
            "max_tokens": 180,
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "You classify transcript samples for strict meeting audio language purity. "
                        "Return JSON only with keys: label, confidence, is_target_language, "
                        "is_boilerplate, is_meeting_speech, notes. "
                        "label must be one of T, NT, M, NS."
                    ),
                },
                {
                    "role": "user",
                    "content": json.dumps(
                        {
                            "target_language": target_language,
                            "domain": domain,
                            "sample_position": sample_position,
                            "transcript_1": transcript_1,
                            "transcript_2": transcript_2,
                            "lid_lang": lid_lang,
                            "duration_sec": duration_sec,
                        },
                        ensure_ascii=False,
                    ),
                },
            ],
        }

        last_error: Exception | None = None
        for attempt in range(self.max_retries + 1):
            try:
                response = self.transport.post_json("/chat/completions", payload, timeout=(30, 90))
                content = response["choices"][0]["message"]["content"]
                parsed = json.loads(content)
                self.breaker.record_success()
                return parsed
            except TimeoutError as exc:
                self.breaker.record_timeout()
                last_error = exc
            except requests.exceptions.Timeout as exc:
                self.breaker.record_timeout()
                last_error = exc
            except requests.exceptions.ConnectionError as exc:
                last_error = exc

            if attempt < self.max_retries:
                time.sleep(2**attempt)

        if last_error:
            raise last_error
        raise RuntimeError("deepseek_request_failed")

    def classify_asset(
        self,
        sample_summaries: list[dict[str, Any]],
        target_language: str,
        domain: str,
    ) -> dict[str, Any]:
        if not self.breaker.allow_request():
            raise TimeoutError("deepseek_circuit_open")

        payload = {
            "model": self.model,
            "response_format": {"type": "json_object"},
            "temperature": 0,
            "max_tokens": 220,
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "Aggregate strict meeting-language sample judgments. Return JSON only with "
                        "keys: decision, reason. decision must be one of accept, reject, review."
                    ),
                },
                {
                    "role": "user",
                    "content": json.dumps(
                        {
                            "target_language": target_language,
                            "domain": domain,
                            "sample_summaries": sample_summaries,
                        },
                        ensure_ascii=False,
                    ),
                },
            ],
        }

        last_error: Exception | None = None
        for attempt in range(self.max_retries + 1):
            try:
                response = self.transport.post_json("/chat/completions", payload, timeout=(30, 90))
                content = response["choices"][0]["message"]["content"]
                parsed = json.loads(content)
                self.breaker.record_success()
                return parsed
            except TimeoutError as exc:
                self.breaker.record_timeout()
                last_error = exc
            except requests.exceptions.Timeout as exc:
                self.breaker.record_timeout()
                last_error = exc
            except requests.exceptions.ConnectionError as exc:
                last_error = exc

            if attempt < self.max_retries:
                time.sleep(2**attempt)

        if last_error:
            raise last_error
        raise RuntimeError("deepseek_request_failed")
