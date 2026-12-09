"""Entry point for the personal AI assistant and Python learning Telegram bot."""

import asyncio
import contextlib
import logging

from telegram import BotCommand, Update
from telegram.error import TelegramError
from telegram.ext import (
    Application,
    CallbackQueryHandler,
    CommandHandler,
    ContextTypes,
    MessageHandler,
    filters,
)

from config import BOT_NAME, GEMINI_API_KEY, TELEGRAM_BOT_TOKEN
from handlers.callbacks import handle_callback
from handlers.commands import (
    about_command,
    ask_command,
    calc_command,
    code_command,
    explain_command,
    help_command,
    menu_button_handler,
    model_command,
    note_command,
    player_command,
    players_command,
    quiz_command,
    remind_command,
    reset_command,
    start_command,
    stats_command,
    summarize_command,
    text_message_handler,
    todo_command,
    topics_command,
)
from handlers.common import send_long_message
from handlers.files import (
    audio_message_handler,
    document_message_handler,
    photo_message_handler,
    unsupported_message_handler,
)
from keyboards.menus import MENU_BUTTON_TEXTS
from services.database import init_db
from services.gemini import close_client
from services.reminders import reminder_worker


class SecretRedactingFormatter(logging.Formatter):
    """Remove configured credentials from every formatted log line."""

    def __init__(self, fmt: str) -> None:
        super().__init__(fmt)
        self.secrets = tuple(
            secret for secret in (TELEGRAM_BOT_TOKEN, GEMINI_API_KEY) if secret
        )

    def format(self, record: logging.LogRecord) -> str:
        text = super().format(record)
        for secret in self.secrets:
            text = text.replace(secret, "[REDACTED]")
        return text


log_handler = logging.StreamHandler()
log_handler.setFormatter(
    SecretRedactingFormatter("%(asctime)s %(levelname)s %(name)s: %(message)s")
)
logging.basicConfig(level=logging.INFO, handlers=[log_handler])

# These libraries can include request URLs in their logs. Keep them quiet.
for noisy_logger in ("httpx", "httpcore", "google_genai"):
    logging.getLogger(noisy_logger).setLevel(logging.WARNING)

logger = logging.getLogger(__name__)


async def setup_bot_commands(application: Application) -> None:
    """Register the command menu and start the background reminder worker."""
    await application.bot.set_my_commands(
        [
            BotCommand("start", "Open the main menu"),
            BotCommand("help", "Show help and available commands"),
            BotCommand("ask", "Ask a general or Python question"),
            BotCommand("player", "Identify an Indian cricket player from a photo"),
            BotCommand("players", "List trained Indian cricket players"),
            BotCommand("todo", "Manage your to-do list"),
            BotCommand("remind", "Schedule or view reminders"),
            BotCommand("note", "Save and view quick notes"),
            BotCommand("summarize", "Summarize text or articles"),
            BotCommand("calc", "Evaluate a math expression"),
            BotCommand("topics", "Get Python learning topics"),
            BotCommand("explain", "Explain a Python concept"),
            BotCommand("code", "Generate Python code"),
            BotCommand("quiz", "Take a Python quiz"),
            BotCommand("stats", "View your assistant stats"),
            BotCommand("reset", "Clear conversation context"),
            BotCommand("model", "Show model information"),
            BotCommand("about", "About this bot"),
        ]
    )
    application.bot_data["reminder_task"] = asyncio.create_task(
        reminder_worker(application.bot)
    )


async def shutdown(application: Application) -> None:
    """Stop background workers and release the Gemini client on shutdown."""
    reminder_task = application.bot_data.pop("reminder_task", None)
    if reminder_task is not None:
        reminder_task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await reminder_task
    await close_client()


async def error_handler(
    update: object,
    context: ContextTypes.DEFAULT_TYPE,
) -> None:
    """Log only the error type and send a safe message to the user."""
    error_name = type(context.error).__name__ if context.error else "UnknownError"
    logger.error("Unhandled update error: %s", error_name)

    if isinstance(update, Update) and update.effective_message:
        try:
            await send_long_message(
                update.effective_message,
                "⚠️ Something went wrong while processing that request. "
                "Please try again.",
            )
        except TelegramError:
            pass


def build_application() -> Application:
    application = (
        Application.builder()
        .token(TELEGRAM_BOT_TOKEN)
        .concurrent_updates(True)
        .post_init(setup_bot_commands)
        .post_shutdown(shutdown)
        .build()
    )

    application.add_handler(CommandHandler("start", start_command))
    application.add_handler(CommandHandler("help", help_command))
    application.add_handler(CommandHandler("ask", ask_command))
    application.add_handler(CommandHandler("player", player_command))
    application.add_handler(CommandHandler("players", players_command))
    application.add_handler(CommandHandler("todo", todo_command))
    application.add_handler(CommandHandler("remind", remind_command))
    application.add_handler(CommandHandler("note", note_command))
    application.add_handler(CommandHandler("summarize", summarize_command))
    application.add_handler(CommandHandler("calc", calc_command))
    application.add_handler(CommandHandler("topics", topics_command))
    application.add_handler(CommandHandler("explain", explain_command))
    application.add_handler(CommandHandler("code", code_command))
    application.add_handler(CommandHandler("quiz", quiz_command))
    application.add_handler(CommandHandler("stats", stats_command))
    application.add_handler(CommandHandler("reset", reset_command))
    application.add_handler(CommandHandler("model", model_command))
    application.add_handler(CommandHandler("about", about_command))

    application.add_handler(CallbackQueryHandler(handle_callback))
    application.add_handler(
        MessageHandler(filters.Text(MENU_BUTTON_TEXTS), menu_button_handler)
    )
    application.add_handler(
        MessageHandler(filters.TEXT & ~filters.COMMAND, text_message_handler)
    )
    application.add_handler(
        MessageHandler(filters.Document.ALL, document_message_handler)
    )
    application.add_handler(MessageHandler(filters.PHOTO, photo_message_handler))
    application.add_handler(
        MessageHandler(filters.VOICE | filters.AUDIO, audio_message_handler)
    )
    application.add_handler(
        MessageHandler(
            ~filters.COMMAND & ~filters.StatusUpdate.ALL,
            unsupported_message_handler,
        )
    )
    application.add_error_handler(error_handler)

    return application


def main() -> None:
    init_db()
    application = build_application()
    logger.info("Starting %s", BOT_NAME)
    application.run_polling(
        allowed_updates=Update.ALL_TYPES,
        drop_pending_updates=True,
    )


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        logger.info("Bot stopped.")
    except Exception as error:  # noqa: BLE001 - keep secret-bearing tracebacks out of logs
        logger.critical("Bot stopped due to %s", type(error).__name__)
        raise SystemExit(1) from None
