"""Async client for Groq Speech-to-Text (Whisper) and Chat Completions."""

from __future__ import annotations

import httpx

GROQ_API_BASE = "https://api.groq.com/openai/v1"

SUMMARY_SYSTEM_PROMPT = (
    "Ты помощник, который делает краткий и точный пересказ расшифровки голосового сообщения. "
    "Отвечай на том же языке, на котором написана расшифровка (по умолчанию на русском). "
    "Выдели главную мысль и ключевые пункты (факты, вопросы, договорённости, задачи) в виде "
    "2–5 коротких буллитов через «• ». Не выдумывай ничего от себя и не добавляй вступлений вроде «Вот краткий пересказ»."
)


class GroqAPIError(RuntimeError):
    """Raised when the Groq API returns an error or unexpected response."""

    def __init__(self, message: str, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


class GroqClient:
    """Thin async wrapper around Groq's OpenAI-compatible REST endpoints."""

    def __init__(
        self,
        http_client: httpx.AsyncClient,
        api_key: str,
        whisper_model: str = "whisper-large-v3-turbo",
        summary_model: str = "llama-3.3-70b-versatile",
        whisper_language: str = "",
    ) -> None:
        self._http = http_client
        self._api_key = api_key
        self._whisper_model = whisper_model
        self._summary_model = summary_model
        self._whisper_language = whisper_language

    def _headers(self) -> dict[str, str]:
        return {"Authorization": f"Bearer {self._api_key}"}

    async def transcribe(self, audio_bytes: bytes, filename: str, mime_type: str = "audio/ogg") -> str:
        """Transcribe audio bytes using Groq Whisper."""
        data: dict[str, str] = {
            "model": self._whisper_model,
            "response_format": "json",
            "temperature": "0",
        }
        if self._whisper_language:
            data["language"] = self._whisper_language

        files = {"file": (filename, audio_bytes, mime_type)}

        response = await self._http.post(
            f"{GROQ_API_BASE}/audio/transcriptions",
            headers=self._headers(),
            data=data,
            files=files,
            timeout=120.0,
        )
        if response.status_code >= 400:
            raise GroqAPIError(
                f"Groq transcription error {response.status_code}: {response.text}",
                status_code=response.status_code,
            )

        payload = response.json()
        return str(payload.get("text", "")).strip()

    async def summarize(self, transcript: str) -> str:
        """Generate a concise bullet-point summary of the transcript."""
        payload = {
            "model": self._summary_model,
            "temperature": 0.2,
            "max_tokens": 500,
            "messages": [
                {"role": "system", "content": SUMMARY_SYSTEM_PROMPT},
                {"role": "user", "content": transcript},
            ],
        }

        response = await self._http.post(
            f"{GROQ_API_BASE}/chat/completions",
            headers={**self._headers(), "Content-Type": "application/json"},
            json=payload,
            timeout=60.0,
        )
        if response.status_code >= 400:
            raise GroqAPIError(
                f"Groq summary error {response.status_code}: {response.text}",
                status_code=response.status_code,
            )

        data = response.json()
        choices = data.get("choices") or []
        if not choices:
            return ""
        return str(choices[0].get("message", {}).get("content", "")).strip()
