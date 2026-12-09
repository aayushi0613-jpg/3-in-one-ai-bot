"""Shared helpers for Telegram handlers."""

import logging
import sqlite3
from typing import Any

from telegram import CallbackQuery, Message, Update
from telegram.constants import ChatAction, ParseMode
from telegram.error import BadRequest, TelegramError

from services.database import log_usage, save_user
from services.formatter import markdown_to_telegram_html, split_markdown_safely

logger = logging.getLogger(__name__)

MAX_OUTPUT_CHARS = 3200
MAX_INPUT_CHARS = 4000


def remember_user(update: Update, feature: str) -> None:
    """Save the user profile and usage without breaking the conversation."""
    user = update.effective_user
    if user is None:
        return

    try:
        save_user(user.id, user.username, user.first_name)
        log_usage(user.id, feature)
    except (sqlite3.Error, OSError) as error:
        logger.error("Database write failed: %s", type(error).__name__)


def split_message(text: str, limit: int = MAX_OUTPUT_CHARS) -> list[str]:
    """Split long text on natural boundaries while preserving code fences."""
    return split_markdown_safely(text, limit=limit)


async def send_long_message(
    message: Message,
    text: str,
    reply_markup: Any = None,
) -> None:
    """Send a response formatted as clean Telegram HTML with plain-text fallback."""
    chunks = split_message(text)
    if not chunks:
        chunks = ["I could not create a response. Please try again."]

    for index, chunk in enumerate(chunks):
        markup = reply_markup if index == len(chunks) - 1 else None
        rendered = markdown_to_telegram_html(chunk)
        try:
            await message.reply_text(
                rendered,
                parse_mode=ParseMode.HTML,
                reply_markup=markup,
            )
        except BadRequest:
            await message.reply_text(chunk, reply_markup=markup)


async def edit_message_text(
    query: CallbackQuery,
    text: str,
    reply_markup: Any = None,
) -> None:
    """Edit a callback message with Telegram HTML formatting and plain fallback."""
    rendered = markdown_to_telegram_html(text)
    try:
        await query.edit_message_text(
            rendered,
            parse_mode=ParseMode.HTML,
            reply_markup=reply_markup,
        )
    except BadRequest:
        await query.edit_message_text(text, reply_markup=reply_markup)


async def send_typing(update: Update) -> None:
    """Show a typing indicator while waiting for Gemini."""
    chat = update.effective_chat
    if chat is None:
        return

    try:
        await chat.send_action(ChatAction.TYPING)
    except TelegramError:
        pass
