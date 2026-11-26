"""Async Telegram Bot API client using httpx."""

from __future__ import annotations

from typing import Any
import httpx

TELEGRAM_API_BASE = "https://api.telegram.org"


class TelegramAPIError(RuntimeError):
    """Raised when Telegram Bot API returns an error."""


class TelegramClient:
    """Minimal async wrapper around Telegram Bot API."""

    def __init__(self, http_client: httpx.AsyncClient, bot_token: str) -> None:
        self._http = http_client
        self._bot_token = bot_token
        self._base_url = f"{TELEGRAM_API_BASE}/bot{bot_token}"
        self._file_base_url = f"{TELEGRAM_API_BASE}/file/bot{bot_token}"

    async def _post(self, method: str, payload: dict[str, Any], timeout: float = 30.0) -> Any:
        response = await self._http.post(
            f"{self._base_url}/{method}",
            json=payload,
            timeout=timeout,
        )
        if response.status_code >= 400:
            raise TelegramAPIError(f"Telegram {method} HTTP {response.status_code}: {response.text}")

        data = response.json()
        if not data.get("ok"):
            raise TelegramAPIError(f"Telegram {method} failed: {data}")
        return data.get("result")

    async def set_webhook(self, url: str, secret_token: str = "") -> bool:
        """Register webhook URL with Telegram."""
        payload: dict[str, Any] = {
            "url": url,
            "allowed_updates": ["message"],
            "drop_pending_updates": False,
        }
        if secret_token:
            payload["secret_token"] = secret_token
        return bool(await self._post("setWebhook", payload))

    async def delete_webhook(self, drop_pending_updates: bool = False) -> bool:
        """Remove active webhook (used before local long polling)."""
        return bool(
            await self._post(
                "deleteWebhook",
                {"drop_pending_updates": drop_pending_updates},
            )
        )

    async def get_updates(self, offset: int | None = None, timeout: int = 30) -> list[dict[str, Any]]:
        """Long-poll updates for local development."""
        payload: dict[str, Any] = {"timeout": timeout, "allowed_updates": ["message"]}
        if offset is not None:
            payload["offset"] = offset
        result = await self._post("getUpdates", payload, timeout=float(timeout + 10))
        return list(result or [])

    async def get_file_path(self, file_id: str) -> tuple[str, int | None]:
        """Resolve a Telegram file_id to (file_path, file_size)."""
        result = await self._post("getFile", {"file_id": file_id})
        return str(result["file_path"]), result.get("file_size")

    async def download_file(self, file_path: str) -> bytes:
        """Download file bytes from Telegram file storage."""
        response = await self._http.get(
            f"{self._file_base_url}/{file_path}",
            timeout=90.0,
        )
        if response.status_code >= 400:
            raise TelegramAPIError(
                f"Telegram file download HTTP {response.status_code}: {response.text}"
            )
        return response.content

    async def send_chat_action(self, chat_id: int, action: str = "typing") -> None:
        """Send chat action indicator."""
        await self._post("sendChatAction", {"chat_id": chat_id, "action": action})

    async def send_message(
        self,
        chat_id: int,
        text: str,
        reply_to_message_id: int | None = None,
        parse_mode: str | None = "HTML",
    ) -> dict[str, Any]:
        """Send a text message to a chat."""
        payload: dict[str, Any] = {"chat_id": chat_id, "text": text}
        if reply_to_message_id is not None:
            payload["reply_to_message_id"] = reply_to_message_id
        if parse_mode:
            payload["parse_mode"] = parse_mode
        return dict(await self._post("sendMessage", payload))

    async def edit_message_text(
        self,
        chat_id: int,
        message_id: int,
        text: str,
        parse_mode: str | None = "HTML",
    ) -> dict[str, Any]:
        """Edit an existing message in place."""
        payload: dict[str, Any] = {
            "chat_id": chat_id,
            "message_id": message_id,
            "text": text,
        }
        if parse_mode:
            payload["parse_mode"] = parse_mode
        return dict(await self._post("editMessageText", payload))
