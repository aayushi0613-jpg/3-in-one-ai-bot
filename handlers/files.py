"""Handlers for uploaded files, photos, and unsupported attachments."""

import asyncio
import io
import logging

from telegram import Update
from telegram.constants import ParseMode
from telegram.error import BadRequest
from telegram.ext import ContextTypes

from handlers.commands import (
    MAX_CONTEXT_HISTORY,
    MAX_NOTE_LENGTH,
    _get_message,
    _respond_with_gemini,
    _take_pending,
    _user_id,
    show_notes,
)
from handlers.common import remember_user, send_long_message, send_typing
from keyboards.menus import player_result_inline_keyboard
from services.database import add_conversation_turn, add_note, get_conversation_history
from services.face_engine import FaceEngineError
from services.file_extractor import (
    GEMINI_BINARY_MIMES,
    MAX_EXTRACTED_CHARS,
    decode_text_file,
    extract_document_text,
    infer_mime_type,
)
from services.formatter import markdown_to_telegram_html
from services.gemini import analyze_file_bytes, analyze_text_file
from services.player_classifier import (
    ClassifierNotReadyError,
    PlayerIdentificationResult,
    identify_players_with_ai,
)

logger = logging.getLogger(__name__)

MAX_FILE_BYTES = 10 * 1024 * 1024
MAX_TEXT_FILE_CHARS = MAX_EXTRACTED_CHARS

DEFAULT_FILE_PROMPT = (
    "Analyze this file. If it contains code, explain what it does and point out "
    "any bugs or improvements. Otherwise, summarize its key information."
)


def _build_file_prompt(pending_action: str | None, caption: str) -> str:
    if pending_action == "summarize":
        base = "Summarize this file clearly with a brief summary and key bullet points."
        return f"{base}\nAdditional note: {caption}" if caption else base
    if pending_action == "explain":
        base = "Explain the contents of this file clearly, step by step."
        return f"{base}\nAdditional note: {caption}" if caption else base
    return caption or DEFAULT_FILE_PROMPT


def _save_file_context(
    user_id: int | None,
    filename: str,
    prompt: str,
    response: str | None,
) -> None:
    if response is None or user_id is None:
        return
    summary_prompt = f"[Uploaded file: {filename}] {prompt}"
    add_conversation_turn(
        user_id,
        summary_prompt,
        response,
        max_messages=MAX_CONTEXT_HISTORY,
    )


def _format_player_result(result: PlayerIdentificationResult) -> str:
    lines = ["## 🏏 Cricket Player Identification & AI Analytics"]
    if len(result.predictions) > 1:
        lines.append(f"Detected **{result.face_count}** faces:")
    lines.append("")

    for idx, pred in enumerate(result.predictions, start=1):
        prefix = f"**Face {idx}:** " if len(result.predictions) > 1 else ""
        if pred.is_known:
            lines.append(
                f"{prefix}✅ **{pred.player_name}** _({pred.source})_\n"
                f"📊 **Confidence:** {pred.confidence:.1f}%"
            )
            if pred.role:
                lines.append(f"🎯 **Role:** {pred.role}")
            if pred.style:
                lines.append(f"🏏 **Style:** {pred.style}")
            if pred.analytics_summary:
                lines.append(f"> 📈 **AI Analytics:** {pred.analytics_summary}")
        else:
            lines.append(
                f"{prefix}❓ **Unknown Player** _(not identified as an Indian cricketer)_\n"
                f"📊 **Confidence:** {pred.confidence:.1f}% "
                f"_(below match threshold; closest dataset player: {pred.best_candidate})_"
            )
            if pred.analytics_summary:
                lines.append(f"> 🔎 **AI Note:** {pred.analytics_summary}")
        if len(result.predictions) > 1:
            lines.append("")

    lines.append("---")
    lines.append(f"_Pipeline: OpenCV + SFace + {result.model_name}_")
    return "\n".join(lines).strip()


async def _try_identify_player_image(
    update: Update,
    raw_bytes: bytes,
    mime_type: str,
    filename: str,
    pending_action: str | None,
    caption: str,
) -> bool:
    """Run hybrid OpenCV + ML + AI cricket player recognition when appropriate."""
    lowered_caption = caption.lower()
    explicit_request = pending_action == "player_id" or any(
        keyword in lowered_caption
        for keyword in ("player", "cricket", "who is", "identify")
    )
    auto_check = pending_action is None and not caption
    if not (explicit_request or auto_check):
        return False

    message = _get_message(update)
    if message is None:
        return True

    await send_typing(update)
    try:
        result = await identify_players_with_ai(
            raw_bytes,
            mime_type=mime_type,
            allow_ai_when_no_face=explicit_request,
        )
    except ClassifierNotReadyError as error:
        if explicit_request:
            await message.reply_text(f"⚠️ {error}")
            return True
        return False
    except FaceEngineError as error:
        if explicit_request:
            await message.reply_text(f"⚠️ {error}")
            return True
        return False

    if result.face_count == 0:
        if explicit_request:
            remember_user(update, "player_no_face")
            await message.reply_text(
                "⚠️ No face was detected in that image using OpenCV. "
                "Please upload a clearer front-facing photograph."
            )
            return True
        return False

    remember_user(update, "player_id")
    reply_text = _format_player_result(result)
    keyboard = player_result_inline_keyboard()

    if result.annotated_image:
        html_caption = markdown_to_telegram_html(reply_text)
        caption_text = html_caption if len(html_caption) <= 1024 else None
        try:
            await message.reply_photo(
                photo=io.BytesIO(result.annotated_image),
                caption=caption_text,
                parse_mode=ParseMode.HTML if caption_text else None,
                reply_markup=keyboard if caption_text else None,
            )
        except BadRequest:
            plain_caption = reply_text if len(reply_text) <= 1024 else None
            await message.reply_photo(
                photo=io.BytesIO(result.annotated_image),
                caption=plain_caption,
                reply_markup=keyboard if plain_caption else None,
            )
            caption_text = plain_caption
        if caption_text is None:
            await send_long_message(message, reply_text, keyboard)
    else:
        await send_long_message(message, reply_text, keyboard)

    _save_file_context(
        _user_id(update),
        filename,
        "Identify Indian cricket player",
        reply_text,
    )
    return True


async def _handle_image_bytes(
    update: Update,
    raw_bytes: bytes,
    mime_type: str,
    filename: str,
    pending_action: str | None,
    caption: str,
) -> None:
    """Handle either photo uploads or image document uploads."""
    if await _try_identify_player_image(
        update, raw_bytes, mime_type, filename, pending_action, caption
    ):
        return

    prompt = _build_file_prompt(
        pending_action,
        caption or "Describe this image and answer any visible questions or text in it.",
    )
    user_id = _user_id(update)
    history = (
        get_conversation_history(user_id, limit=MAX_CONTEXT_HISTORY)
        if user_id is not None
        else []
    )
    result = await _respond_with_gemini(
        update,
        "photo",
        analyze_file_bytes(raw_bytes, mime_type, filename, prompt, history=history),
    )
    _save_file_context(user_id, filename, prompt, result)


async def document_message_handler(
    update: Update,
    context: ContextTypes.DEFAULT_TYPE,
) -> None:
    """Handle uploaded documents (code, text, PDFs, or images sent as files)."""
    message = _get_message(update)
    if message is None or message.document is None:
        return

    document = message.document
    filename = document.file_name or "uploaded_file"
    pending_action = _take_pending(context)
    caption = (message.caption or "").strip()

    if document.file_size and document.file_size > MAX_FILE_BYTES:
        await message.reply_text(
            f"⚠️ '{filename}' is too large. Please send files under 10 MB."
        )
        return

    try:
        tg_file = await document.get_file()
        raw_bytes = bytes(await tg_file.download_as_bytearray())
    except Exception as error:  # noqa: BLE001 - report safe download failure to user
        logger.error("Failed to download document: %s", type(error).__name__)
        await message.reply_text(
            "⚠️ I could not download that file from Telegram. Please try sending it again."
        )
        return

    if not raw_bytes:
        await message.reply_text(f"⚠️ '{filename}' is empty.")
        return

    user_id = _user_id(update)
    mime_type = infer_mime_type(filename, document.mime_type)

    if mime_type.startswith("image/") and mime_type in GEMINI_BINARY_MIMES:
        await _handle_image_bytes(
            update, raw_bytes, mime_type, filename, pending_action, caption
        )
        return

    if mime_type in GEMINI_BINARY_MIMES:
        prompt = _build_file_prompt(pending_action, caption)
        history = (
            get_conversation_history(user_id, limit=MAX_CONTEXT_HISTORY)
            if user_id is not None
            else []
        )
        result = await _respond_with_gemini(
            update,
            "file_binary",
            analyze_file_bytes(raw_bytes, mime_type, filename, prompt, history=history),
        )
        _save_file_context(user_id, filename, prompt, result)
        return

    text_content = await asyncio.to_thread(
        extract_document_text,
        filename,
        mime_type,
        raw_bytes,
    )

    if text_content is not None:
        cleaned_text = text_content.strip()
        if not cleaned_text:
            await message.reply_text(f"⚠️ '{filename}' contains no readable text.")
            return

        if pending_action == "note_add":
            if len(cleaned_text) > MAX_NOTE_LENGTH:
                await message.reply_text(
                    f"⚠️ '{filename}' is too long to save as a quick note "
                    f"(max {MAX_NOTE_LENGTH} characters). Send it without /note "
                    "if you want me to summarize or analyze it instead."
                )
                return
            if user_id is not None:
                remember_user(update, "note_add")
                add_note(user_id, cleaned_text)
                await show_notes(update)
                return

        truncated_notice = ""
        if len(cleaned_text) > MAX_TEXT_FILE_CHARS:
            cleaned_text = cleaned_text[:MAX_TEXT_FILE_CHARS]
            truncated_notice = "(Note: only the first 24,000 characters were analyzed.)"

        prompt = _build_file_prompt(pending_action, caption)
        history = (
            get_conversation_history(user_id, limit=MAX_CONTEXT_HISTORY)
            if user_id is not None
            else []
        )
        result = await _respond_with_gemini(
            update,
            "file_text",
            analyze_text_file(filename, cleaned_text, prompt, history=history),
        )
        if result is not None and truncated_notice:
            await message.reply_text(truncated_notice)
        _save_file_context(user_id, filename, prompt, result)
        return

    remember_user(update, "file_unsupported")
    await message.reply_text(
        f"⚠️ I received '{filename}', but I could not extract readable content from {mime_type}.\n\n"
        "Supported formats include Word (.docx, .doc), Excel (.xlsx), PowerPoint (.pptx), "
        "OpenDocument (.odt, .ods, .odp), PDF, images, audio/video, Jupyter notebooks (.ipynb), "
        "SQLite (.db/.sqlite), ZIP archives, RTF, EPUB, and text/code files."
    )


async def photo_message_handler(
    update: Update,
    context: ContextTypes.DEFAULT_TYPE,
) -> None:
    """Handle photos sent to the bot."""
    message = _get_message(update)
    if message is None or not message.photo:
        return

    photo = message.photo[-1]
    pending_action = _take_pending(context)
    caption = (message.caption or "").strip()

    if photo.file_size and photo.file_size > MAX_FILE_BYTES:
        await message.reply_text("⚠️ That image is too large. Please send images under 10 MB.")
        return

    try:
        tg_file = await photo.get_file()
        raw_bytes = bytes(await tg_file.download_as_bytearray())
    except Exception as error:  # noqa: BLE001
        logger.error("Failed to download photo: %s", type(error).__name__)
        await message.reply_text(
            "⚠️ I could not download that image. Please try again."
        )
        return

    await _handle_image_bytes(
        update, raw_bytes, "image/jpeg", "photo.jpg", pending_action, caption
    )


async def audio_message_handler(
    update: Update,
    context: ContextTypes.DEFAULT_TYPE,
) -> None:
    """Handle Telegram voice notes and audio uploads via Gemini multimodal audio."""
    message = _get_message(update)
    if message is None:
        return

    media = message.voice or message.audio
    if media is None:
        return

    pending_action = _take_pending(context)
    caption = (message.caption or "").strip()
    is_voice = message.voice is not None
    filename = getattr(media, "file_name", None) or ("voice.ogg" if is_voice else "audio.mp3")
    mime_type = getattr(media, "mime_type", None) or ("audio/ogg" if is_voice else "audio/mpeg")

    if media.file_size and media.file_size > MAX_FILE_BYTES:
        await message.reply_text("⚠️ That audio file is too large. Please send files under 10 MB.")
        return

    try:
        tg_file = await media.get_file()
        raw_bytes = bytes(await tg_file.download_as_bytearray())
    except Exception as error:  # noqa: BLE001
        logger.error("Failed to download audio: %s", type(error).__name__)
        await message.reply_text("⚠️ I could not download that audio. Please try again.")
        return

    prompt = _build_file_prompt(
        pending_action,
        caption or "Transcribe or summarize this audio and answer any question in it.",
    )
    user_id = _user_id(update)
    history = (
        get_conversation_history(user_id, limit=MAX_CONTEXT_HISTORY)
        if user_id is not None
        else []
    )
    result = await _respond_with_gemini(
        update,
        "audio",
        analyze_file_bytes(raw_bytes, mime_type, filename, prompt, history=history),
    )
    _save_file_context(user_id, filename, prompt, result)


async def unsupported_message_handler(
    update: Update,
    context: ContextTypes.DEFAULT_TYPE,
) -> None:
    """Respond politely when a user sends an unsupported message type (e.g. voice/sticker)."""
    message = _get_message(update)
    if message is None:
        return

    _take_pending(context)
    remember_user(update, "unsupported_message")
    await message.reply_text(
        "ℹ️ I can't process that message type yet.\n\n"
        "You can send text messages, Word/Excel/PowerPoint (.docx, .xlsx, .pptx), "
        "PDFs, notebooks (.ipynb), ZIP archives, code/text files, or photos—or use /help."
    )
