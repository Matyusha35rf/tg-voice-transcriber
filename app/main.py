"""FastAPI webhook entrypoint and local polling runner."""

from __future__ import annotations

import argparse
import asyncio
import hmac
import logging
from contextlib import asynccontextmanager
from typing import Any

import httpx
from fastapi import FastAPI, Header, HTTPException, Request

from app.bot_handler import BotHandler
from app.config import Settings
from app.groq_client import GroqClient
from app.telegram_client import TelegramClient

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)


def create_app(settings: Settings | None = None) -> FastAPI:
    """Create and configure the FastAPI application."""
    app_settings = settings or Settings.from_env()
    background_tasks: set[asyncio.Task[Any]] = set()

    @asynccontextmanager
    async def lifespan(app_instance: FastAPI):
        async with httpx.AsyncClient() as http_client:
            telegram = TelegramClient(http_client, app_settings.telegram_bot_token)
            groq = GroqClient(
                http_client=http_client,
                api_key=app_settings.groq_api_key,
                whisper_model=app_settings.groq_whisper_model,
                summary_model=app_settings.groq_summary_model,
                whisper_language=app_settings.whisper_language,
            )
            handler = BotHandler(app_settings, telegram, groq)

            app_instance.state.settings = app_settings
            app_instance.state.telegram = telegram
            app_instance.state.handler = handler

            if app_settings.webhook_base_url:
                webhook_url = f"{app_settings.webhook_base_url}/webhook"
                for attempt in range(1, 4):
                    try:
                        await telegram.set_webhook(
                            url=webhook_url,
                            secret_token=app_settings.telegram_webhook_secret,
                        )
                        logger.info("Telegram webhook registered: %s", webhook_url)
                        break
                    except Exception:
                        logger.exception(
                            "Failed to register Telegram webhook (attempt %d/3)", attempt
                        )
                        if attempt < 3:
                            await asyncio.sleep(2)
            else:
                logger.warning(
                    "WEBHOOK_BASE_URL / RENDER_EXTERNAL_URL not set; skipping automatic setWebhook"
                )

            yield

            if background_tasks:
                logger.info("Waiting for %d background tasks to finish...", len(background_tasks))
                await asyncio.gather(*background_tasks, return_exceptions=True)

    app = FastAPI(title="Telegram Voice Transcriber Bot", lifespan=lifespan)

    @app.api_route("/", methods=["GET", "HEAD"])
    @app.api_route("/health", methods=["GET", "HEAD"])
    async def health() -> dict[str, str]:
        return {"status": "ok"}

    def _on_task_done(task: asyncio.Task[Any]) -> None:
        background_tasks.discard(task)
        if not task.cancelled():
            exc = task.exception()
            if exc is not None:
                logger.error("Unhandled error in background update handler", exc_info=exc)

    @app.post("/webhook")
    async def telegram_webhook(
        request: Request,
        x_telegram_bot_api_secret_token: str | None = Header(default=None),
    ) -> dict[str, bool]:
        expected_secret = app.state.settings.telegram_webhook_secret
        if expected_secret:
            provided = x_telegram_bot_api_secret_token or ""
            if not hmac.compare_digest(provided, expected_secret):
                logger.warning("Rejected /webhook request with invalid secret token")
                raise HTTPException(status_code=403, detail="Invalid webhook secret token")

        update = await request.json()
        task = asyncio.create_task(app.state.handler.handle_update(update))
        background_tasks.add(task)
        task.add_done_callback(_on_task_done)
        return {"ok": True}

    return app


async def run_polling(settings: Settings) -> None:
    """Run bot in long-polling mode for local testing without a public URL."""
    async with httpx.AsyncClient() as http_client:
        telegram = TelegramClient(http_client, settings.telegram_bot_token)
        groq = GroqClient(
            http_client=http_client,
            api_key=settings.groq_api_key,
            whisper_model=settings.groq_whisper_model,
            summary_model=settings.groq_summary_model,
            whisper_language=settings.whisper_language,
        )
        handler = BotHandler(settings, telegram, groq)

        await telegram.delete_webhook(drop_pending_updates=False)
        logger.info("Polling mode started. Press Ctrl+C to stop.")

        offset: int | None = None
        while True:
            try:
                updates = await telegram.get_updates(offset=offset, timeout=30)
                for update in updates:
                    offset = int(update["update_id"]) + 1
                    await handler.handle_update(update)
            except asyncio.CancelledError:
                break
            except Exception:
                logger.exception("Error in polling loop; retrying in 3s")
                await asyncio.sleep(3)


def main() -> None:
    """CLI entrypoint supporting both webhook server and local polling."""
    parser = argparse.ArgumentParser(description="Telegram Voice Transcriber Bot")
    parser.add_argument(
        "--polling",
        action="store_true",
        help="Run in local long-polling mode instead of starting the webhook server",
    )
    args = parser.parse_args()

    settings = Settings.from_env()
    if args.polling:
        try:
            asyncio.run(run_polling(settings))
        except KeyboardInterrupt:
            logger.info("Polling stopped.")
    else:
        import uvicorn

        uvicorn.run(
            create_app(settings),
            host="0.0.0.0",
            port=settings.port,
            log_level="info",
        )


if __name__ == "__main__":
    main()
