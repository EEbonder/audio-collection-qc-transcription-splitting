from __future__ import annotations

import gzip
import json
import struct
import time
import uuid
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import websocket


@dataclass(slots=True)
class DoubaoAsrConfig:
    app_id: str
    access_token: str
    resource_id: str = "volc.bigasr.sauc.duration"
    endpoint: str = "wss://openspeech.bytedance.com/api/v3/sauc/bigmodel_nostream"
    sample_rate: int = 16000
    channels: int = 1
    bits: int = 16
    chunk_ms: int = 200
    inter_chunk_sleep_sec: float = 0.02


@dataclass(slots=True)
class DoubaoTranscript:
    text: str
    raw_messages: list[dict[str, Any]]
    lid_lang: str
    utterances: list[dict[str, Any]]


class DoubaoAsrClient:
    def __init__(self, config: DoubaoAsrConfig) -> None:
        self.config = config

    def transcribe_file(
        self,
        audio_path: Path,
        language: str = "",
        enable_lid: bool = True,
    ) -> DoubaoTranscript:
        request_id = str(uuid.uuid4())
        headers = [
            f"X-Api-App-Key: {self.config.app_id}",
            f"X-Api-Access-Key: {self.config.access_token}",
            f"X-Api-Resource-Id: {self.config.resource_id}",
            f"X-Api-Request-Id: {request_id}",
            f"X-Api-Connect-Id: {request_id}",
            "X-Api-Sequence: -1",
        ]
        ws = websocket.create_connection(self.config.endpoint, header=headers, timeout=30)
        try:
            full_request = self._build_full_request(language=language, enable_lid=enable_lid)
            ws.send_binary(full_request)

            audio_bytes = self._load_audio_payload(audio_path)
            chunk_size = int(self.config.sample_rate * (self.config.bits // 8) * self.config.channels * self.config.chunk_ms / 1000)
            for chunk in _chunk_bytes(audio_bytes, chunk_size):
                ws.send_binary(self._build_audio_request(chunk, is_last=False))
                if self.config.inter_chunk_sleep_sec > 0:
                    time.sleep(self.config.inter_chunk_sleep_sec)
                _ = ws.recv()
            ws.send_binary(self._build_audio_request(b"", is_last=True))

            raw_messages: list[dict[str, Any]] = []
            while True:
                message = ws.recv()
                parsed = self._parse_server_message(message)
                raw_messages.append(parsed)
                if parsed.get("is_final"):
                    break
        finally:
            ws.close()

        text, lid_lang, utterances = self._extract_transcript_fields(raw_messages)
        return DoubaoTranscript(
            text=text,
            raw_messages=raw_messages,
            lid_lang=lid_lang,
            utterances=utterances,
        )

    def _extract_transcript_fields(self, raw_messages: list[dict[str, Any]]) -> tuple[str, str, list[dict[str, Any]]]:
        text_parts: list[str] = []
        utterances: list[dict[str, Any]] = []
        lid_lang = ""
        for message in raw_messages:
            payload = message.get("payload", {})
            result = payload.get("result", {})
            result_text = ""
            result_utterances: list[dict[str, Any]] = []
            if isinstance(result, dict):
                result_text = str(result.get("text", "") or "")
                result_utterances = list(result.get("utterances", []) or [])
            else:
                result_text = str(result or payload.get("text", "") or "")
            if result_text:
                text_parts.append(result_text)
            for utt in result_utterances or payload.get("utterances", []) or []:
                utterances.append(utt)
                additions = utt.get("additions", {}) or {}
                lid_lang = additions.get("lid_lang", lid_lang)
        return " ".join(part.strip() for part in text_parts if part and part.strip()).strip(), lid_lang, utterances

    def _load_audio_payload(self, audio_path: Path) -> bytes:
        with wave.open(str(audio_path), "rb") as handle:
            return handle.readframes(handle.getnframes())

    def _build_full_request(self, language: str, enable_lid: bool) -> bytes:
        request = {
            "user": {"uid": "meeting-audio-pilot", "platform": "windows", "app_version": "0.1.0"},
            "audio": {
                "language": language,
                "format": "pcm",
                "rate": self.config.sample_rate,
                "bits": self.config.bits,
                "channel": self.config.channels,
            },
            "request": {
                "model_name": "bigmodel",
                "enable_itn": True,
                "enable_punc": False,
                "enable_ddc": False,
                "show_utterances": True,
                "enable_lid": enable_lid,
                "result_type": "full",
            },
        }
        payload = gzip.compress(json.dumps(request, ensure_ascii=False).encode("utf-8"))
        header = bytes([0x11, 0x10, 0x11, 0x00])
        return header + struct.pack(">I", len(payload)) + payload

    def _build_audio_request(self, audio_bytes: bytes, is_last: bool) -> bytes:
        payload = gzip.compress(audio_bytes)
        flag_byte = 0x23 if is_last else 0x21
        header = bytes([0x11, flag_byte, 0x01, 0x00])
        sequence = -1 if is_last else 1
        return header + struct.pack(">i", sequence) + struct.pack(">I", len(payload)) + payload

    def _parse_server_message(self, message: bytes) -> dict[str, Any]:
        if isinstance(message, str):
            return {"payload": {"result": message}, "is_final": True}

        if len(message) < 8:
            return {"payload": {}, "is_final": True}

        header = message[:4]
        message_type = (header[1] & 0xF0) >> 4
        flags = header[1] & 0x0F
        has_sequence = flags in {0x01, 0x03}
        index = 4
        sequence = None
        if has_sequence:
            sequence = struct.unpack(">i", message[index : index + 4])[0]
            index += 4
        payload_size = struct.unpack(">I", message[index : index + 4])[0]
        index += 4
        payload_bytes = message[index : index + payload_size]
        try:
            payload_bytes = gzip.decompress(payload_bytes)
        except OSError:
            pass
        try:
            payload = json.loads(payload_bytes.decode("utf-8"))
        except Exception:
            payload = {"raw": payload_bytes.decode("utf-8", errors="ignore")}

        return {
            "message_type": message_type,
            "sequence": sequence,
            "payload": payload,
            "is_final": flags == 0x03,
        }


def _chunk_bytes(data: bytes, chunk_size: int) -> list[bytes]:
    return [data[idx : idx + chunk_size] for idx in range(0, len(data), chunk_size)] or [b""]
