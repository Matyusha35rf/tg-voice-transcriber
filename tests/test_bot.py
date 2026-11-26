"""Unit tests for the Telegram voice transcriber bot."""

from __future__ import annotations

from typing import Any
from unittest.mock import AsyncMock

import pytest
from fastapi.testclient import TestClient

from app.bot_handler import (
    BotHandler,
    build_html_messages,
    extract_audio_attachment,
    normalize_groq_filename,
)
from app.config import Settings, sanitize_webhook_secret
from app.groq_client import GroqAPIError
from app.main import create_app


def make_settings(**overrides: Any) -> Settings:
    defaults = {
        "telegram_bot_token": "test-token",
        "groq_api_key": "test-groq-key",
        "telegram_webhook_secret": "secret-123",
        "webhook_base_url": "",
        "summary_min_chars": 50,
    }
    defaults.update(overrides)
    return Settings(**defaults)


def test_extract_audio_attachment_variants() -> None:
    voice_msg = {"voice": {"file_id": "v1", "file_size": 1234, "mime_type": "audio/ogg"}}
    assert extract_audio_attachment(voice_msg).file_id == "v1"

    note_msg = {"video_note": {"file_id": "vn1", "file_size": 5555}}
    note = extract_audio_attachment(note_msg)
    assert note is not None
    assert note.default_filename == "video_note.mp4"

    doc_audio_msg = {
        "document": {"file_id": "d1", "file_name": "meeting.m4a", "mime_type": "application/octet-stream"}
    }
    doc = extract_audio_attachment(doc_audio_msg)
    assert doc is not None
    assert doc.file_id == "d1"

    plain_doc = {"document": {"file_id": "d2", "file_name": "notes.pdf", "mime_type": "application/pdf"}}
    assert extract_audio_attachment(plain_doc) is None


def test_normalize_groq_filename_converts_oga_to_ogg() -> None:
    assert normalize_groq_filename("voice/file_42.oga", "voice.ogg") == "file_42.ogg"
    assert normalize_groq_filename("video_notes/file_7.mp4", "video_note.mp4") == "file_7.mp4"
    assert normalize_groq_filename("music/file_9.unknown", "track.mp3") == "file_9.mp3"


def test_build_html_messages_escapes_and_splits_long_text() -> None:
    transcript = "Проверка <тега> & символов.\n" + ("Длинное предложение для проверки разбиения. " * 120)
    summary = "• Главный вывод <1> & 2"

    parts = build_html_messages(transcript, summary, max_chars=4096)

    assert len(parts) >= 2
    assert all(len(part) <= 4096 for part in parts)
    assert "&lt;тега&gt; &amp; символов" in parts[0]
    assert "Краткий пересказ:" in parts[-1]
    assert "&lt;1&gt; &amp; 2" in parts[-1]


@pytest.mark.asyncio
async def test_handler_transcribes_and_summarizes_long_voice() -> None:
    settings = make_settings(summary_min_chars=40)

    telegram = AsyncMock()
    telegram.send_message.return_value = {"message_id": 77}
    telegram.get_file_path.return_value = ("voice/file_10.oga", 2048)
    telegram.download_file.return_value = b"ogg-bytes"

    groq = AsyncMock()
    groq.transcribe.return_value = "Это достаточно длинное голосовое сообщение, которое нужно кратко пересказать."
    groq.summarize.return_value = "• Просят сделать краткий пересказ."

    handler = BotHandler(settings, telegram, groq)
    update = {
        "update_id": 1001,
        "message": {
            "message_id": 10,
            "chat": {"id": 555, "type": "private"},
            "voice": {"file_id": "file-abc", "file_size": 2048, "mime_type": "audio/ogg"},
        },
    }

    await handler.handle_update(update)
    # Duplicate update_id should be ignored
    await handler.handle_update(update)

    groq.transcribe.assert_awaited_once_with(
        audio_bytes=b"ogg-bytes",
        filename="file_10.ogg",
        mime_type="audio/ogg",
    )
    groq.summarize.assert_awaited_once()
    telegram.edit_message_text.assert_awaited_once()
    edited_text = telegram.edit_message_text.await_args.kwargs["text"]
    assert "Расшифровка:" in edited_text
    assert "Краткий пересказ:" in edited_text


@pytest.mark.asyncio
async def test_handler_skips_summary_for_short_voice_and_handles_summary_error() -> None:
    settings = make_settings(summary_min_chars=100)

    telegram = AsyncMock()
    telegram.send_message.return_value = {"message_id": 88}
    telegram.get_file_path.return_value = ("voice/file_1.oga", 512)
    telegram.download_file.return_value = b"ogg-bytes"

    groq = AsyncMock()
    groq.transcribe.return_value = "Ок, буду через пять минут."

    handler = BotHandler(settings, telegram, groq)
    await handler.handle_update(
        {
            "update_id": 2001,
            "message": {
                "message_id": 11,
                "chat": {"id": 555, "type": "private"},
                "voice": {"file_id": "file-short", "file_size": 512},
            },
        }
    )

    groq.summarize.assert_not_called()
    edited_text = telegram.edit_message_text.await_args.kwargs["text"]
    assert "Расшифровка:" in edited_text
    assert "Краткий пересказ:" not in edited_text

    # Now verify summary failure still returns transcript gracefully
    groq.transcribe.return_value = "А" * 150
    groq.summarize.side_effect = GroqAPIError("rate limited", status_code=429)
    await handler.handle_update(
        {
            "update_id": 2002,
            "message": {
                "message_id": 12,
                "chat": {"id": 555, "type": "private"},
                "voice": {"file_id": "file-long", "file_size": 1024},
            },
        }
    )
    fallback_text = telegram.edit_message_text.await_args.kwargs["text"]
    assert "А" * 150 in fallback_text
    assert "Краткий пересказ:" not in fallback_text


def test_webhook_secret_verification_and_health() -> None:
    app = create_app(make_settings(telegram_webhook_secret="my-secret"))
    with TestClient(app) as client:
        assert client.get("/health").json() == {"status": "ok"}

        app.state.handler = AsyncMock()
        app.state.handler.handle_update = AsyncMock(return_value=None)

        forbidden = client.post("/webhook", json={"update_id": 1})
        assert forbidden.status_code == 403

        ok = client.post(
            "/webhook",
            json={"update_id": 2},
            headers={"X-Telegram-Bot-Api-Secret-Token": "my-secret"},
        )
        assert ok.status_code == 200
        assert ok.json() == {"ok": True}


@pytest.mark.asyncio
async def test_password_protection_flow_and_allowed_chat_ids() -> None:
    settings = make_settings(
        bot_access_password="top-secret-password",
        allowed_chat_ids=frozenset({999}),
        summary_min_chars=100,
    )
    telegram = AsyncMock()
    telegram.send_message.return_value = {"message_id": 50}
    telegram.get_file_path.return_value = ("voice/file_5.oga", 500)
    telegram.download_file.return_value = b"ogg-bytes"

    groq = AsyncMock()
    groq.transcribe.return_value = "Привет!"

    handler = BotHandler(settings, telegram, groq)

    # 1. /start without password prompts for password
    await handler.handle_update(
        {
            "update_id": 3001,
            "message": {"message_id": 1, "chat": {"id": 111, "type": "private"}, "text": "/start"},
        }
    )
    assert "пароль" in telegram.send_message.await_args.kwargs["text"].lower()

    # 2. Voice before auth is blocked and does not call Groq
    await handler.handle_update(
        {
            "update_id": 3002,
            "message": {
                "message_id": 2,
                "chat": {"id": 111, "type": "private"},
                "voice": {"file_id": "v-blocked", "file_size": 100},
            },
        }
    )
    groq.transcribe.assert_not_called()
    assert "пароль" in telegram.send_message.await_args.kwargs["text"].lower()

    # 3. Wrong password keeps chat locked
    await handler.handle_update(
        {
            "update_id": 3003,
            "message": {"message_id": 3, "chat": {"id": 111, "type": "private"}, "text": "wrong"},
        }
    )
    assert "неверный пароль" in telegram.send_message.await_args.kwargs["text"].lower()

    # 4. Correct password unlocks chat and allows voice transcription
    await handler.handle_update(
        {
            "update_id": 3004,
            "message": {
                "message_id": 4,
                "chat": {"id": 111, "type": "private"},
                "text": "top-secret-password",
            },
        }
    )
    assert "доступ открыт" in telegram.send_message.await_args.kwargs["text"].lower()

    await handler.handle_update(
        {
            "update_id": 3005,
            "message": {
                "message_id": 5,
                "chat": {"id": 111, "type": "private"},
                "voice": {"file_id": "v-ok", "file_size": 500},
            },
        }
    )
    assert groq.transcribe.await_count == 1

    # 5. Pre-allowed chat_id 999 works without entering password
    await handler.handle_update(
        {
            "update_id": 3006,
            "message": {
                "message_id": 6,
                "chat": {"id": 999, "type": "private"},
                "voice": {"file_id": "v-whitelisted", "file_size": 500},
            },
        }
    )
    assert groq.transcribe.await_count == 2

    # 6. /start <password> also unlocks immediately in one step
    await handler.handle_update(
        {
            "update_id": 3007,
            "message": {
                "message_id": 7,
                "chat": {"id": 222, "type": "private"},
                "text": "/start top-secret-password",
            },
        }
    )
    assert "доступ открыт" in telegram.send_message.await_args.kwargs["text"].lower()


def test_sanitize_webhook_secret_handles_base64() -> None:
    assert sanitize_webhook_secret("") == ""
    assert sanitize_webhook_secret("valid_Secret-123") == "valid_Secret-123"
    # Render generateValue creates Base64 containing +, /, =
    sanitized = sanitize_webhook_secret("abc+def/ghi=")
    assert len(sanitized) == 64
    assert all(ch in "0123456789abcdef" for ch in sanitized)
    assert sanitized == sanitize_webhook_secret("abc+def/ghi=")

