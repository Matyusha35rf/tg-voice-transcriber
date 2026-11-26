"""Core Telegram update handling, audio extraction, transcription, and summary formatting."""

from __future__ import annotations

import hmac
import html
import logging
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import PurePosixPath
from typing import Any

from app.config import Settings
from app.groq_client import GroqAPIError, GroqClient
from app.telegram_client import TelegramAPIError, TelegramClient

logger = logging.getLogger(__name__)

SUPPORTED_AUDIO_EXTENSIONS = {
    ".flac",
    ".mp3",
    ".mp4",
    ".mpeg",
    ".mpga",
    ".m4a",
    ".ogg",
    ".oga",
    ".wav",
    ".webm",
}

TELEGRAM_MAX_MESSAGE_CHARS = 4096

START_TEXT = (
    "👋 Привет! Я расшифровываю голосовые сообщения, кружочки и аудиофайлы.\n\n"
    "Просто отправь или перешли мне:\n"
    "• голосовое сообщение;\n"
    "• видеосообщение (кружочек);\n"
    "• аудиофайл (MP3, OGG, M4A, WAV и др.).\n\n"
    "В ответ я пришлю чистую расшифровку, а для длинных сообщений — ещё и краткий пересказ."
)


@dataclass(frozen=True)
class AudioAttachment:
    """Normalized metadata for an incoming Telegram audio-bearing message."""

    file_id: str
    file_size: int | None
    default_filename: str
    mime_type: str


def extract_audio_attachment(message: dict[str, Any]) -> AudioAttachment | None:
    """Extract voice, video_note, audio, or audio-document info from a Telegram message."""
    if voice := message.get("voice"):
        return AudioAttachment(
            file_id=str(voice["file_id"]),
            file_size=voice.get("file_size"),
            default_filename="voice.ogg",
            mime_type=str(voice.get("mime_type") or "audio/ogg"),
        )

    if video_note := message.get("video_note"):
        return AudioAttachment(
            file_id=str(video_note["file_id"]),
            file_size=video_note.get("file_size"),
            default_filename="video_note.mp4",
            mime_type="video/mp4",
        )

    if audio := message.get("audio"):
        file_name = str(audio.get("file_name") or "audio.mp3")
        return AudioAttachment(
            file_id=str(audio["file_id"]),
            file_size=audio.get("file_size"),
            default_filename=file_name,
            mime_type=str(audio.get("mime_type") or "audio/mpeg"),
        )

    if document := message.get("document"):
        mime_type = str(document.get("mime_type") or "").lower()
        file_name = str(document.get("file_name") or "")
        ext = PurePosixPath(file_name).suffix.lower()
        if mime_type.startswith("audio/") or ext in SUPPORTED_AUDIO_EXTENSIONS:
            return AudioAttachment(
                file_id=str(document["file_id"]),
                file_size=document.get("file_size"),
                default_filename=file_name or "audio.ogg",
                mime_type=mime_type or "audio/ogg",
            )

    return None


def normalize_groq_filename(file_path: str, fallback_filename: str) -> str:
    """Ensure the filename sent to Groq has an accepted extension (e.g. .oga -> .ogg)."""
    candidate = PurePosixPath(file_path).name or fallback_filename
    path = PurePosixPath(candidate)
    ext = path.suffix.lower()

    if ext == ".oga":
        return f"{path.stem}.ogg"
    if ext in SUPPORTED_AUDIO_EXTENSIONS:
        return candidate

    fallback_ext = PurePosixPath(fallback_filename).suffix.lower()
    if fallback_ext == ".oga":
        return f"{path.stem}.ogg"
    if fallback_ext in SUPPORTED_AUDIO_EXTENSIONS:
        return f"{path.stem}{fallback_ext}"
    return f"{path.stem}.ogg"


def split_plain_text(text: str, max_len: int) -> list[str]:
    """Split plain text cleanly along newlines or spaces without exceeding max_len."""
    stripped = text.strip()
    if not stripped:
        return []
    if len(stripped) <= max_len:
        return [stripped]

    chunks: list[str] = []
    remaining = stripped
    while len(remaining) > max_len:
        window = remaining[:max_len]
        split_at = window.rfind("\n")
        if split_at < max_len // 3:
            split_at = window.rfind(" ")
        if split_at < max_len // 3:
            split_at = max_len

        chunk = remaining[:split_at].rstrip()
        if chunk:
            chunks.append(chunk)
        remaining = remaining[split_at:].lstrip()

    if remaining:
        chunks.append(remaining)
    return chunks


def _escape_fits(prefix_html: str, plain_text: str, limit: int) -> bool:
    return len(prefix_html) + len(html.escape(plain_text)) <= limit


def build_html_messages(
    transcript: str,
    summary: str = "",
    max_chars: int = TELEGRAM_MAX_MESSAGE_CHARS,
) -> list[str]:
    """Format transcript (and optional summary) into valid HTML chunks <= max_chars."""
    safe_transcript = html.escape(transcript.strip())
    transcript_header = "📝 <b>Расшифровка:</b>\n"

    if summary.strip():
        safe_summary = html.escape(summary.strip())
        summary_block = f"📌 <b>Краткий пересказ:</b>\n{safe_summary}"
        combined = f"{transcript_header}{safe_transcript}\n\n{summary_block}"
        if len(combined) <= max_chars:
            return [combined]
    else:
        combined = f"{transcript_header}{safe_transcript}"
        if len(combined) <= max_chars:
            return [combined]

    # Split transcript conservatively to account for HTML entity expansion (&, <, >)
    messages: list[str] = []
    chunk_limit = max(500, max_chars - 600)
    transcript_chunks = split_plain_text(transcript, chunk_limit)

    for idx, chunk in enumerate(transcript_chunks):
        header = transcript_header if idx == 0 else "📝 <b>Расшифровка (продолжение):</b>\n"
        if _escape_fits(header, chunk, max_chars):
            messages.append(f"{header}{html.escape(chunk)}")
        else:
            # Fallback if heavy HTML escaping expanded length past max_chars
            for sub_chunk in split_plain_text(chunk, max(200, max_chars // 2)):
                messages.append(f"{header}{html.escape(sub_chunk)}")
                header = "📝 <b>Расшифровка (продолжение):</b>\n"

    if summary.strip():
        summary_header = "📌 <b>Краткий пересказ:</b>\n"
        for idx, chunk in enumerate(split_plain_text(summary, chunk_limit)):
            header = summary_header if idx == 0 else "📌 <b>Краткий пересказ (продолжение):</b>\n"
            messages.append(f"{header}{html.escape(chunk)}")

    return messages


class BotHandler:
    """Coordinates incoming Telegram updates with Groq transcription and summarization."""

    def __init__(
        self,
        settings: Settings,
        telegram: TelegramClient,
        groq: GroqClient,
        max_seen_updates: int = 1000,
    ) -> None:
        self._settings = settings
        self._telegram = telegram
        self._groq = groq
        self._max_seen_updates = max_seen_updates
        self._seen_updates: OrderedDict[int, None] = OrderedDict()
        self._authorized_chats: set[int] = set(settings.allowed_chat_ids)

    def _is_authorized(self, chat_id: int) -> bool:
        if not self._settings.bot_access_password:
            return True
        return chat_id in self._authorized_chats

    def _verify_password(self, candidate: str) -> bool:
        expected = self._settings.bot_access_password
        return bool(expected) and hmac.compare_digest(candidate.strip(), expected)

    async def _handle_unauthorized(
        self,
        chat_id: int,
        message_id: int | None,
        text: str,
    ) -> None:
        if text.startswith("/start"):
            parts = text.split(maxsplit=1)
            if len(parts) == 2 and self._verify_password(parts[1]):
                self._authorized_chats.add(chat_id)
                logger.info("Authorized chat_id=%s via /start password", chat_id)
                await self._telegram.send_message(
                    chat_id=chat_id,
                    text=f"✅ Доступ открыт!\n\n{START_TEXT}",
                    reply_to_message_id=message_id,
                    parse_mode=None,
                )
                return

            await self._telegram.send_message(
                chat_id=chat_id,
                text="🔒 Бот защищён паролем.\nВведите пароль доступа:",
                reply_to_message_id=message_id,
                parse_mode=None,
            )
            return

        if text.startswith("/help"):
            await self._telegram.send_message(
                chat_id=chat_id,
                text="🔒 Для работы с ботом сначала введите пароль доступа.",
                reply_to_message_id=message_id,
                parse_mode=None,
            )
            return

        if text:
            if self._verify_password(text):
                self._authorized_chats.add(chat_id)
                logger.info("Authorized chat_id=%s", chat_id)
                await self._telegram.send_message(
                    chat_id=chat_id,
                    text=f"✅ Доступ открыт!\n\n{START_TEXT}",
                    reply_to_message_id=message_id,
                    parse_mode=None,
                )
            else:
                await self._telegram.send_message(
                    chat_id=chat_id,
                    text="❌ Неверный пароль. Попробуйте ещё раз.",
                    reply_to_message_id=message_id,
                    parse_mode=None,
                )
            return

        await self._telegram.send_message(
            chat_id=chat_id,
            text="🔒 Для работы с ботом сначала введите пароль доступа.",
            reply_to_message_id=message_id,
            parse_mode=None,
        )

    def _is_duplicate_update(self, update_id: int | None) -> bool:
        if update_id is None:
            return False
        if update_id in self._seen_updates:
            return True
        self._seen_updates[update_id] = None
        if len(self._seen_updates) > self._max_seen_updates:
            self._seen_updates.popitem(last=False)
        return False

    async def handle_update(self, update: dict[str, Any]) -> None:
        """Process a single Telegram Update payload."""
        update_id = update.get("update_id")
        if self._is_duplicate_update(update_id):
            logger.debug("Skipping duplicate update_id=%s", update_id)
            return

        message = update.get("message")
        if not isinstance(message, dict):
            return

        chat = message.get("chat") or {}
        chat_id = chat.get("id")
        message_id = message.get("message_id")
        if chat_id is None:
            return

        text = str(message.get("text") or "").strip()
        if not self._is_authorized(chat_id):
            await self._handle_unauthorized(chat_id, message_id, text)
            return

        if text.startswith("/logout") and self._settings.bot_access_password:
            if chat_id in self._settings.allowed_chat_ids:
                await self._telegram.send_message(
                    chat_id=chat_id,
                    text="ℹ️ Этот чат добавлен в постоянный список ALLOWED_CHAT_IDS.",
                    reply_to_message_id=message_id,
                    parse_mode=None,
                )
            else:
                self._authorized_chats.discard(chat_id)
                await self._telegram.send_message(
                    chat_id=chat_id,
                    text="🔒 Сессия завершена. Чтобы продолжить, снова введите пароль.",
                    reply_to_message_id=message_id,
                    parse_mode=None,
                )
            return

        if text.startswith("/start") or text.startswith("/help"):
            await self._telegram.send_message(
                chat_id=chat_id,
                text=START_TEXT,
                reply_to_message_id=message_id,
                parse_mode=None,
            )
            return

        attachment = extract_audio_attachment(message)
        if attachment is None:
            if chat.get("type") == "private" and text:
                await self._telegram.send_message(
                    chat_id=chat_id,
                    text="Отправь голосовое сообщение, кружочек или аудиофайл — я расшифрую его.",
                    reply_to_message_id=message_id,
                    parse_mode=None,
                )
            return

        if attachment.file_size and attachment.file_size > self._settings.max_file_size_bytes:
            await self._telegram.send_message(
                chat_id=chat_id,
                text="⚠️ Файл слишком большой (лимит Telegram Bot API для ботов — 20 МБ).",
                reply_to_message_id=message_id,
                parse_mode=None,
            )
            return

        await self._process_audio_message(chat_id, message_id, attachment)

    async def _process_audio_message(
        self,
        chat_id: int,
        message_id: int | None,
        attachment: AudioAttachment,
    ) -> None:
        status_message_id: int | None = None
        try:
            await self._telegram.send_chat_action(chat_id, "typing")
            status_msg = await self._telegram.send_message(
                chat_id=chat_id,
                text="🎙 Расшифровываю...",
                reply_to_message_id=message_id,
                parse_mode=None,
            )
            status_message_id = status_msg.get("message_id")

            file_path, remote_size = await self._telegram.get_file_path(attachment.file_id)
            if remote_size and remote_size > self._settings.max_file_size_bytes:
                await self._reply_or_edit(
                    chat_id,
                    status_message_id,
                    message_id,
                    ["⚠️ Файл слишком большой (лимит Telegram Bot API — 20 МБ)."],
                    parse_mode=None,
                )
                return

            audio_bytes = await self._telegram.download_file(file_path)
            groq_filename = normalize_groq_filename(file_path, attachment.default_filename)

            transcript = await self._groq.transcribe(
                audio_bytes=audio_bytes,
                filename=groq_filename,
                mime_type=attachment.mime_type,
            )

            if not transcript:
                await self._reply_or_edit(
                    chat_id,
                    status_message_id,
                    message_id,
                    ["🔇 Не удалось распознать речь в этом сообщении."],
                    parse_mode=None,
                )
                return

            summary = ""
            if len(transcript) >= self._settings.summary_min_chars:
                try:
                    summary = await self._groq.summarize(transcript)
                except GroqAPIError as exc:
                    logger.warning("Summary generation failed, returning transcript only: %s", exc)

            formatted_parts = build_html_messages(transcript, summary)
            await self._reply_or_edit(
                chat_id,
                status_message_id,
                message_id,
                formatted_parts,
                parse_mode="HTML",
            )
        except GroqAPIError as exc:
            logger.exception("Groq API failure while processing audio")
            error_text = (
                "⏳ Превышен лимит бесплатного API, попробуй через минуту."
                if exc.status_code == 429
                else "❌ Ошибка сервиса распознавания речи. Попробуй чуть позже."
            )
            await self._safe_send_error(chat_id, status_message_id, message_id, error_text)
        except TelegramAPIError:
            logger.exception("Telegram API failure while processing audio")
            await self._safe_send_error(
                chat_id,
                status_message_id,
                message_id,
                "❌ Не удалось загрузить файл из Telegram.",
            )
        except Exception:
            logger.exception("Unexpected error while processing audio")
            await self._safe_send_error(
                chat_id,
                status_message_id,
                message_id,
                "❌ Произошла внутренняя ошибка при обработке сообщения.",
            )

    async def _reply_or_edit(
        self,
        chat_id: int,
        status_message_id: int | None,
        reply_to_message_id: int | None,
        messages: list[str],
        parse_mode: str | None,
    ) -> None:
        if not messages:
            return

        first = messages[0]
        rest = messages[1:]

        if status_message_id is not None:
            await self._telegram.edit_message_text(
                chat_id=chat_id,
                message_id=status_message_id,
                text=first,
                parse_mode=parse_mode,
            )
        else:
            await self._telegram.send_message(
                chat_id=chat_id,
                text=first,
                reply_to_message_id=reply_to_message_id,
                parse_mode=parse_mode,
            )

        for part in rest:
            await self._telegram.send_message(
                chat_id=chat_id,
                text=part,
                reply_to_message_id=reply_to_message_id,
                parse_mode=parse_mode,
            )

    async def _safe_send_error(
        self,
        chat_id: int,
        status_message_id: int | None,
        reply_to_message_id: int | None,
        text: str,
    ) -> None:
        try:
            await self._reply_or_edit(
                chat_id,
                status_message_id,
                reply_to_message_id,
                [text],
                parse_mode=None,
            )
        except Exception:
            logger.exception("Failed to send error message to chat_id=%s", chat_id)
