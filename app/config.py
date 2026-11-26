"""Application configuration loaded from environment variables."""

from __future__ import annotations

import hashlib
import os
import re
from dataclasses import dataclass
from dotenv import load_dotenv

load_dotenv()

_TELEGRAM_SECRET_RE = re.compile(r"^[A-Za-z0-9_-]{1,256}$")


def sanitize_webhook_secret(raw_secret: str) -> str:
    """Return a Telegram-compatible secret_token ([A-Za-z0-9_-], 1..256 chars)."""
    secret = raw_secret.strip()
    if not secret:
        return ""
    if _TELEGRAM_SECRET_RE.fullmatch(secret):
        return secret
    # Render's generateValue produces Base64 (+, /, =), which Telegram setWebhook rejects.
    return hashlib.sha256(secret.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class Settings:
    """Runtime settings for the Telegram voice transcriber bot."""

    telegram_bot_token: str
    groq_api_key: str
    bot_access_password: str = ""
    allowed_chat_ids: frozenset[int] = frozenset()
    telegram_webhook_secret: str = ""
    webhook_base_url: str = ""
    groq_whisper_model: str = "whisper-large-v3-turbo"
    groq_summary_model: str = "llama-3.3-70b-versatile"
    whisper_language: str = ""
    summary_min_chars: int = 180
    max_file_size_bytes: int = 20 * 1024 * 1024  # Telegram Bot API download limit (20 MB)
    port: int = 8000

    @classmethod
    def from_env(cls) -> "Settings":
        """Load and validate required settings from environment variables."""
        telegram_bot_token = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
        groq_api_key = os.getenv("GROQ_API_KEY", "").strip()

        if not telegram_bot_token:
            raise ValueError("TELEGRAM_BOT_TOKEN environment variable is required")
        if not groq_api_key:
            raise ValueError("GROQ_API_KEY environment variable is required")

        # Render automatically sets RENDER_EXTERNAL_URL for Web Services
        webhook_base_url = (
            os.getenv("WEBHOOK_BASE_URL", "").strip()
            or os.getenv("RENDER_EXTERNAL_URL", "").strip()
        ).rstrip("/")

        summary_min_chars_raw = os.getenv("SUMMARY_MIN_CHARS", "180").strip()
        port_raw = os.getenv("PORT", "8000").strip()
        allowed_raw = os.getenv("ALLOWED_CHAT_IDS", "").strip()
        allowed_chat_ids = frozenset(
            int(item.strip()) for item in allowed_raw.split(",") if item.strip()
        )

        return cls(
            telegram_bot_token=telegram_bot_token,
            groq_api_key=groq_api_key,
            bot_access_password=os.getenv("BOT_ACCESS_PASSWORD", "").strip(),
            allowed_chat_ids=allowed_chat_ids,
            telegram_webhook_secret=sanitize_webhook_secret(
                os.getenv("TELEGRAM_WEBHOOK_SECRET", "")
            ),
            webhook_base_url=webhook_base_url,
            groq_whisper_model=os.getenv("GROQ_WHISPER_MODEL", "whisper-large-v3-turbo").strip(),
            groq_summary_model=os.getenv("GROQ_SUMMARY_MODEL", "llama-3.3-70b-versatile").strip(),
            whisper_language=os.getenv("WHISPER_LANGUAGE", "").strip(),
            summary_min_chars=max(0, int(summary_min_chars_raw)),
            port=int(port_raw),
        )
