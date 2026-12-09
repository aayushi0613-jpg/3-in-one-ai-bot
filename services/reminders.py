"""Background asyncio worker for delivering due reminders."""

import asyncio
import logging
from datetime import UTC, datetime

from telegram import Bot
from telegram.constants import ParseMode
from telegram.error import TelegramError

from services.database import get_due_reminders, mark_reminder_sent
from services.formatter import markdown_to_telegram_html

logger = logging.getLogger(__name__)


async def process_due_reminders(bot: Bot) -> int:
    """Deliver all due reminders and mark them as sent. Returns count delivered."""
    now_iso = datetime.now(UTC).isoformat(timespec="seconds")
    due = get_due_reminders(now_iso)
    delivered = 0

    for reminder in due:
        text = markdown_to_telegram_html(
            f"## ⏰ Reminder\n\n> {reminder['message']}"
        )
        try:
            await bot.send_message(
                chat_id=reminder["chat_id"],
                text=text,
                parse_mode=ParseMode.HTML,
            )
            delivered += 1
        except TelegramError as error:
            logger.warning(
                "Failed to deliver reminder %s: %s",
                reminder["id"],
                type(error).__name__,
            )
            try:
                await bot.send_message(
                    chat_id=reminder["chat_id"],
                    text=f"Reminder: {reminder['message']}",
                )
                delivered += 1
            except TelegramError:
                pass
        finally:
            # Mark sent so an unreachable chat does not loop endlessly on every poll.
            mark_reminder_sent(reminder["id"])

    return delivered


async def reminder_worker(bot: Bot, poll_interval: float = 5.0) -> None:
    """Poll SQLite periodically and deliver due reminders until cancelled."""
    while True:
        try:
            await process_due_reminders(bot)
        except asyncio.CancelledError:
            raise
        except Exception as error:  # noqa: BLE001 - keep worker alive on transient errors
            logger.error("Reminder worker error: %s", type(error).__name__)
        await asyncio.sleep(poll_interval)
