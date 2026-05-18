from __future__ import annotations

import gzip
import json
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import requests

from .asr_client import DoubaoAsrError, DoubaoCredentials


DEFAULT_STREAM_URL = "wss://openspeech.bytedance.com/api/v3/sauc/bigmodel_nostream"
DEFAULT_STREAM_RESOURCE_ID = "volc.bigasr.sauc.duration"

FULL_CLIENT_REQUEST = 0x01
AUDIO_ONLY_REQUEST = 0x02
FULL_SERVER_RESPONSE = 0x09
ERROR_RESPONSE = 0x0F

NO_SEQUENCE = 0x00
POS_SEQUENCE = 0x01
LAST_PACKET_NO_SEQUENCE = 0x02
LAST_PACKET_NEG_SEQUENCE = 0x03

JSON_SERIALIZATION = 0x01
NO_SERIALIZATION = 0x00
GZIP_COMPRESSION = 0x01
NO_COMPRESSION = 0x00


@dataclass(slots=True)
class DoubaoStreamingClient:
    credentials: DoubaoCredentials
    url: str = DEFAULT_STREAM_URL
    resource_id: str = DEFAULT_STREAM_RESOURCE_ID
    connect_timeout_sec: int = 30

    def transcribe_pcm_file(
        self,
        pcm_path: str | Path,
        language: str,
        chunk_ms: int = 200,
    ) -> dict[str, Any]:
        try:
            import websocket
        except ImportError as exc:
            raise DoubaoAsrError("websocket-client is required for streaming ASR.") from exc

        request_id = str(uuid.uuid4())
        ws = websocket.create_connection(
            self.url,
            header=[f"{key}: {value}" for key, value in self._headers(request_id).items()],
            timeout=self.connect_timeout_sec,
        )
        responses: list[dict[str, Any]] = []
        try:
            ws.send_binary(build_full_client_request(streaming_request_payload(language)))
            responses.append(parse_server_message(ws.recv())["payload"])
            pcm = Path(pcm_path).read_bytes()
            chunk_size = int(16000 * 2 * chunk_ms / 1000)
            if chunk_size <= 0:
                raise DoubaoAsrError(f"Invalid chunk_ms: {chunk_ms}")
            chunks = [pcm[index : index + chunk_size] for index in range(0, len(pcm), chunk_size)]
            for index, chunk in enumerate(chunks):
                is_last = index == len(chunks) - 1
                ws.send_binary(build_audio_request(chunk, is_last=is_last))
                parsed = parse_server_message(ws.recv())
                payload = parsed["payload"]
                responses.append(payload)
                if is_last:
                    return normalize_streaming_responses(responses)
            return normalize_streaming_responses(responses)
        finally:
            ws.close()

    def _headers(self, request_id: str) -> dict[str, str]:
        mode = self.credentials.auth_mode()
        headers = {
            "X-Api-Resource-Id": self.resource_id,
            "X-Api-Request-Id": request_id,
            "X-Api-Connect-Id": request_id,
            "X-Api-Sequence": "-1",
        }
        if mode == "api_key":
            headers["X-Api-Key"] = self.credentials.api_key or ""
        else:
            headers["X-Api-App-Key"] = self.credentials.app_id or ""
            headers["X-Api-Access-Key"] = self.credentials.access_token or ""
        return headers


def streaming_request_payload(language: str) -> dict[str, Any]:
    return {
        "user": {"uid": "doubao_stream_sentence_segmenter"},
        "audio": {
            "format": "pcm",
            "codec": "raw",
            "rate": 16000,
            "bits": 16,
            "channel": 1,
            "language": language,
        },
        "request": {
            "model_name": "bigmodel",
            "enable_itn": True,
            "enable_punc": True,
            "enable_ddc": False,
            "show_utterances": True,
            "result_type": "full",
        },
    }


def build_full_client_request(payload: dict[str, Any]) -> bytes:
    raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    compressed = gzip.compress(raw)
    header = _header(FULL_CLIENT_REQUEST, NO_SEQUENCE, JSON_SERIALIZATION, GZIP_COMPRESSION)
    return header + len(compressed).to_bytes(4, "big") + compressed


def build_audio_request(payload: bytes, is_last: bool = False) -> bytes:
    compressed = gzip.compress(payload)
    flags = LAST_PACKET_NO_SEQUENCE if is_last else NO_SEQUENCE
    header = _header(AUDIO_ONLY_REQUEST, flags, NO_SERIALIZATION, GZIP_COMPRESSION)
    return header + len(compressed).to_bytes(4, "big") + compressed


def parse_server_message(frame: bytes | str) -> dict[str, Any]:
    if isinstance(frame, str):
        raise DoubaoAsrError(f"Expected binary WebSocket frame, got text frame: {frame[:200]}")
    if len(frame) < 8:
        raise DoubaoAsrError("Server frame is too short.")
    header_size = (frame[0] & 0x0F) * 4
    message_type = frame[1] >> 4
    flags = frame[1] & 0x0F
    serialization = frame[2] >> 4
    compression = frame[2] & 0x0F
    offset = header_size
    sequence = None
    if message_type == FULL_SERVER_RESPONSE and flags in {POS_SEQUENCE, LAST_PACKET_NEG_SEQUENCE}:
        sequence = int.from_bytes(frame[offset : offset + 4], "big", signed=True)
        offset += 4
    if message_type == ERROR_RESPONSE:
        error_code = int.from_bytes(frame[offset : offset + 4], "big")
        offset += 4
        payload_size = int.from_bytes(frame[offset : offset + 4], "big")
        offset += 4
        message = frame[offset : offset + payload_size].decode("utf-8", errors="replace")
        raise DoubaoAsrError(f"Streaming ASR error {error_code}: {message}")
    payload_size = int.from_bytes(frame[offset : offset + 4], "big")
    offset += 4
    payload_bytes = frame[offset : offset + payload_size]
    if compression == GZIP_COMPRESSION:
        payload_bytes = gzip.decompress(payload_bytes)
    if serialization == JSON_SERIALIZATION:
        payload: Any = json.loads(payload_bytes.decode("utf-8"))
    else:
        payload = payload_bytes
    return {
        "message_type": message_type,
        "flags": flags,
        "sequence": sequence,
        "payload": payload,
    }


def normalize_streaming_responses(responses: list[dict[str, Any]]) -> dict[str, Any]:
    result_payloads = [response for response in responses if isinstance(response.get("result"), dict)]
    if not result_payloads:
        return {"result": {"text": "", "utterances": []}, "streaming_responses": responses}
    final_payload = dict(result_payloads[-1])
    final_payload["streaming_responses"] = responses
    return final_payload


def _header(message_type: int, flags: int, serialization: int, compression: int) -> bytes:
    return bytes(
        [
            0x11,
            ((message_type & 0x0F) << 4) | (flags & 0x0F),
            ((serialization & 0x0F) << 4) | (compression & 0x0F),
            0x00,
        ]
    )
