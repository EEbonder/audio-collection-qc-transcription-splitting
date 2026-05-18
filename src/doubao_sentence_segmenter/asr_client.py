from __future__ import annotations

import json
import base64
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import requests


DEFAULT_BASE_URL = "https://openspeech.bytedance.com/api/v3/auc/bigmodel"
DEFAULT_DIRECT_BASE_URL = "https://openspeech-direct.zijieapi.com/api/v3/auc/bigmodel"
DEFAULT_RESOURCE_ID = "volc.seedasr.auc"
DEFAULT_FLASH_RESOURCE_ID = "volc.bigasr.auc_turbo"
PROCESSING_STATUS_CODES = {"20000001", "20000002", "20000003"}
SUCCESS_STATUS_CODES = {"20000000"}


class DoubaoAsrError(RuntimeError):
    pass


@dataclass(slots=True)
class DoubaoCredentials:
    api_key: str | None = None
    app_id: str | None = None
    access_token: str | None = None
    resource_id: str = DEFAULT_RESOURCE_ID

    def auth_mode(self) -> str:
        if self.api_key:
            return "api_key"
        if self.app_id and self.access_token:
            return "legacy"
        raise DoubaoAsrError("Provide DOUBAO_API_KEY, or DOUBAO_APP_ID plus DOUBAO_ACCESS_TOKEN.")


class DoubaoAucClient:
    def __init__(
        self,
        credentials: DoubaoCredentials,
        base_url: str = DEFAULT_BASE_URL,
        timeout_sec: int = 30,
    ) -> None:
        self.credentials = credentials
        self.base_url = base_url.rstrip("/")
        self.timeout_sec = timeout_sec
        self.session = requests.Session()
        self._log_ids_by_request: dict[str, str] = {}

    def transcribe_url(
        self,
        audio_url: str,
        language: str | None = None,
        audio_format: str | None = None,
        poll_interval_sec: float = 5.0,
        timeout_sec: int = 3600,
    ) -> dict[str, Any]:
        request_id = self.submit(audio_url=audio_url, language=language, audio_format=audio_format)
        return self.poll(request_id, poll_interval_sec=poll_interval_sec, timeout_sec=timeout_sec)

    def recognize_local_file(
        self,
        file_path: str | Path,
        language: str | None = None,
    ) -> dict[str, Any]:
        request_id = str(uuid.uuid4())
        response = self.session.post(
            f"{self.base_url}/recognize/flash",
            headers=self._headers(request_id, sequence="-1"),
            data=json.dumps(_flash_payload(file_path, language), ensure_ascii=False).encode("utf-8"),
            timeout=self.timeout_sec,
        )
        self._raise_for_response(response)
        status = _status_code(response)
        if status not in SUCCESS_STATUS_CODES:
            raise DoubaoAsrError(f"Flash recognition failed with status {status}: {response.text[:1000]}")
        return response.json()

    def submit(
        self,
        audio_url: str,
        language: str | None = None,
        audio_format: str | None = None,
    ) -> str:
        request_id = str(uuid.uuid4())
        payload = _submit_payload(audio_url, language, audio_format)
        response = self.session.post(
            f"{self.base_url}/submit",
            headers=self._headers(request_id, sequence="-1"),
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            timeout=self.timeout_sec,
        )
        self._raise_for_response(response)
        status = _status_code(response)
        if status and status not in SUCCESS_STATUS_CODES:
            raise DoubaoAsrError(f"Submit failed with status {status}: {response.text[:1000]}")
        final_request_id = response.headers.get("X-Api-Request-Id") or request_id
        log_id = response.headers.get("X-Tt-Logid")
        if log_id:
            self._log_ids_by_request[final_request_id] = log_id
        return final_request_id

    def poll(
        self,
        request_id: str,
        poll_interval_sec: float = 5.0,
        timeout_sec: int = 3600,
    ) -> dict[str, Any]:
        started = time.monotonic()
        while True:
            response = self.session.post(
                f"{self.base_url}/query",
                headers=self._headers(request_id, log_id=self._log_ids_by_request.get(request_id)),
                data=b"{}",
                timeout=self.timeout_sec,
            )
            self._raise_for_response(response)
            status = _status_code(response)
            if status in SUCCESS_STATUS_CODES or _payload_has_result(response):
                return response.json()
            if status not in PROCESSING_STATUS_CODES:
                raise DoubaoAsrError(f"Query failed with status {status}: {response.text[:1000]}")
            if time.monotonic() - started > timeout_sec:
                raise DoubaoAsrError(f"Timed out waiting for Doubao ASR request {request_id}.")
            time.sleep(poll_interval_sec)

    def _headers(
        self,
        request_id: str,
        sequence: str | None = None,
        log_id: str | None = None,
    ) -> dict[str, str]:
        mode = self.credentials.auth_mode()
        headers = {
            "Content-Type": "application/json",
            "X-Api-Resource-Id": self.credentials.resource_id,
            "X-Api-Request-Id": request_id,
        }
        if sequence is not None:
            headers["X-Api-Sequence"] = sequence
        if log_id:
            headers["X-Tt-Logid"] = log_id
        if mode == "api_key":
            headers["X-Api-Key"] = self.credentials.api_key or ""
            headers["X-Api-App-Key"] = self.credentials.api_key or ""
        else:
            headers["X-Api-App-Key"] = self.credentials.app_id or ""
            headers["X-Api-Access-Key"] = self.credentials.access_token or ""
        return headers

    @staticmethod
    def _raise_for_response(response: requests.Response) -> None:
        try:
            response.raise_for_status()
        except requests.HTTPError as exc:
            raise DoubaoAsrError(f"HTTP {response.status_code}: {response.text[:1000]}") from exc


def write_raw_transcript(path: str | Path, payload: dict[str, Any]) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def _submit_payload(
    audio_url: str,
    language: str | None,
    audio_format: str | None,
) -> dict[str, Any]:
    request: dict[str, Any] = {
        "model_name": "bigmodel",
        "enable_itn": True,
        "enable_punc": True,
        "enable_ddc": False,
        "show_utterances": True,
    }
    if language and language.lower() != "auto":
        request["language"] = language
    audio: dict[str, Any] = {"url": audio_url}
    if audio_format:
        audio["format"] = audio_format.lstrip(".").lower()
    return {
        "user": {"uid": "doubao_sentence_segmenter"},
        "audio": audio,
        "request": request,
    }


def _flash_payload(
    file_path: str | Path,
    language: str | None,
) -> dict[str, Any]:
    file_data = Path(file_path).read_bytes()
    request: dict[str, Any] = {
        "model_name": "bigmodel",
        "enable_itn": True,
        "enable_punc": True,
        "enable_ddc": False,
        "show_utterances": True,
    }
    if language and language.lower() != "auto":
        request["language"] = language
    return {
        "user": {"uid": "doubao_sentence_segmenter"},
        "audio": {"data": base64.b64encode(file_data).decode("utf-8")},
        "request": request,
    }


def _status_code(response: requests.Response) -> str | None:
    for key in ("X-Api-Status-Code", "X-Api-Status", "X-Api-Code"):
        value = response.headers.get(key)
        if value:
            return value
    try:
        payload = response.json()
    except ValueError:
        return None
    for key in ("code", "status_code", "status"):
        value = payload.get(key)
        if value is not None:
            return str(value)
    return None


def _payload_has_result(response: requests.Response) -> bool:
    try:
        payload = response.json()
    except ValueError:
        return False
    result = payload.get("result")
    return isinstance(result, dict) and bool(result.get("text") or result.get("utterances"))
