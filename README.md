# Telegram Voice Transcriber Bot (Free Tier)

Полностью бесплатный Telegram-бот для расшифровки голосовых сообщений, кружочков (`video_note`) и аудиофайлов с кратким пересказом.

- **Хостинг:** [Render](https://dashboard.render.com/) (Free Web Service)
- **Речь в текст:** Groq API (`whisper-large-v3-turbo`) — нативно принимает `.ogg`/`.mp4` без `ffmpeg`
- **Краткий пересказ:** Groq API (`llama-3.3-70b-versatile`) — работает по тому же бесплатному API-ключу

---

## Что понадобится

1. Токен Telegram-бота от `@BotFather` (`/newbot`).
2. Бесплатный API-ключ на [console.groq.com](https://console.groq.com/) (карта не требуется).

---

## Быстрый деплой на Render (бесплатно)

1. Загрузите этот проект в свой репозиторий на GitHub.
2. В [dashboard.render.com](https://dashboard.render.com/) выберите **New → Blueprint** (или **New → Web Service**).
   - Если используете **Blueprint**, Render сам подхватит файл `render.yaml`.
   - Если создаёте **Web Service** вручную:
     - **Build Command:** `pip install -r requirements.txt`
     - **Start Command:** `python -m app.main`
     - **Plan:** `Free`
     - **Health Check Path:** `/health`
3. В разделе **Environment Variables** добавьте:
   - `TELEGRAM_BOT_TOKEN` — токен от `@BotFather`
   - `GROQ_API_KEY` — ключ от Groq
   - `BOT_ACCESS_PASSWORD` — пароль доступа, который бот запросит при старте (если не задавать, бот будет открыт для всех)
   - `TELEGRAM_WEBHOOK_SECRET` — любая случайная строка (если деплоите через `render.yaml`, сгенерируется автоматически)
   - *(опционально)* `ALLOWED_CHAT_IDS` — список `chat_id` через запятую, чтобы не вводить пароль повторно после 15-минутного засыпания бесплатного Render (ваш `chat_id` также логируется в логах Render после первого входа по паролю)
4. После запуска сервис сам возьмёт адрес из `RENDER_EXTERNAL_URL` и автоматически зарегистрирует webhook в Telegram (`/webhook`).

### Как убрать задержку пробуждения на бесплатном Render (по желанию)

Бесплатный Web Service на Render засыпает после 15 минут без входящих HTTP-запросов (пробуждение занимает 30–60 секунд).
Чтобы бот отвечал мгновенно, можно настроить бесплатный внешний пинг `GET https://<ваш-сервис>.onrender.com/health` каждые 10–14 минут через [cron-job.org](https://cron-job.org/) или [UptimeRobot](https://uptimerobot.com/).
На аккаунт Render даётся **750 бесплатных часов в месяц** — этого хватает на непрерывную работу одного такого бота 24/7 (~744 часа).

---

## Локальный запуск для проверки

Для локальной разработки без белого IP и туннелей есть режим long polling:

```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
pip install -r requirements.txt

copy .env.example .env
# Заполните TELEGRAM_BOT_TOKEN и GROQ_API_KEY в .env

python -m app.main --polling
```

> При запуске `--polling` бот автоматически снимет webhook (`deleteWebhook`), а при следующем деплое на Render — снова включит webhook.

---

## Настройки (`.env`)

| Переменная | По умолчанию | Описание |
|---|---|---|
| `TELEGRAM_BOT_TOKEN` | — | Обязательно. Токен бота |
| `GROQ_API_KEY` | — | Обязательно. Бесплатный ключ Groq |
| `BOT_ACCESS_PASSWORD` | `""` | Пароль доступа к боту. Если пусто — доступ открыт всем |
| `ALLOWED_CHAT_IDS` | `""` | `chat_id` через запятую без повторного ввода пароля |
| `TELEGRAM_WEBHOOK_SECRET` | `""` | Секрет для проверки заголовка webhook от Telegram |
| `SUMMARY_MIN_CHARS` | `180` | От скольких символов текста добавлять краткий пересказ (`0` — всегда) |
| `WHISPER_LANGUAGE` | `""` | Код языка (`ru`, `en`, ...). Пусто = автоопределение |
| `GROQ_WHISPER_MODEL` | `whisper-large-v3-turbo` | Модель распознавания речи |
| `GROQ_SUMMARY_MODEL` | `llama-3.3-70b-versatile` | Модель для краткого пересказа |
