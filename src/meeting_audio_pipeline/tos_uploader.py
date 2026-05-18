from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True, slots=True)
class TosConfig:
    access_key: str
    secret_key: str
    bucket: str
    region: str
    endpoint: str
    prefix: str = "asr-input"
    presign_expires_sec: int = 604800

    @classmethod
    def from_env(cls) -> "TosConfig":
        missing = [key for key in ("TOS_ACCESS_KEY", "TOS_SECRET_KEY") if not os.getenv(key)]
        if missing:
            raise RuntimeError(f"Missing TOS env vars: {', '.join(missing)}")
        return cls(
            access_key=os.environ["TOS_ACCESS_KEY"],
            secret_key=os.environ["TOS_SECRET_KEY"],
            bucket=os.getenv("TOS_BUCKET") or "meeting-asr-audio-2026",
            region=os.getenv("TOS_REGION") or "cn-beijing",
            endpoint=os.getenv("TOS_ENDPOINT") or "tos-cn-beijing.volces.com",
            prefix=os.getenv("TOS_PREFIX") or "asr-input",
            presign_expires_sec=int(os.getenv("TOS_PRESIGN_EXPIRES_SEC") or "604800"),
        )


class TosUploader:
    def __init__(self, config: TosConfig) -> None:
        import tos

        self.config = config
        self.client = tos.TosClientV2(
            ak=config.access_key,
            sk=config.secret_key,
            endpoint=config.endpoint,
            region=config.region,
        )

    @classmethod
    def from_env(cls) -> "TosUploader":
        return cls(TosConfig.from_env())

    def upload_and_presign(self, local_path: str | Path, object_key: str, content_type: str | None = None) -> str:
        import tos

        kwargs = {"content_type": content_type} if content_type else {}
        self.client.put_object_from_file(self.config.bucket, object_key, str(local_path), **kwargs)
        signed = self.client.pre_signed_url(
            tos.HttpMethodType.Http_Method_Get,
            self.config.bucket,
            object_key,
            expires=self.config.presign_expires_sec,
        )
        return str(getattr(signed, "signed_url", signed))


def build_tos_object_key(
    prefix: str,
    run_id: str,
    language: str,
    domain: str,
    source_audio: str | Path,
    suffix: str = ".mp3",
) -> str:
    stem = _slug(Path(source_audio).stem, max_len=80)
    digest = _short_hash(str(source_audio))
    domain_part = _slug(domain) if domain else "unknown_domain"
    return "/".join(
        [
            _strip_slashes(prefix),
            _slug(run_id),
            _slug(language),
            domain_part,
            f"{stem}_{digest}_asr{suffix if suffix.startswith('.') else '.' + suffix}",
        ]
    )


def _strip_slashes(value: str) -> str:
    return str(value).strip().strip("/") or "asr-input"


def _slug(value: str, max_len: int = 64) -> str:
    cleaned = re.sub(r"[^0-9A-Za-z._-]+", "_", str(value).strip())
    cleaned = cleaned.strip("._-") or "unknown"
    return cleaned[:max_len]


def _short_hash(value: str) -> str:
    import hashlib

    return hashlib.sha1(value.encode("utf-8")).hexdigest()[:8]
