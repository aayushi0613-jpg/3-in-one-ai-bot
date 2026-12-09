"""Telegram command handlers and shared user flows."""

import secrets
from collections.abc import Awaitable
from datetime import UTC, datetime

from telegram import Message, Update
from telegram.ext import ContextTypes

from config import BOT_NAME, is_admin
from handlers.common import (
    MAX_INPUT_CHARS,
    remember_user,
    send_long_message,
    send_typing,
)
from keyboards.menus import (
    MENU_ACTIONS,
    about_inline_keyboard,
    help_inline_keyboard,
    main_reply_keyboard,
    model_inline_keyboard,
    notes_inline_keyboard,
    player_prompt_inline_keyboard,
    quiz_options_keyboard,
    reminders_inline_keyboard,
    stats_inline_keyboard,
    todo_inline_keyboard,
    topics_inline_keyboard,
)
from services.player_classifier import (
    ClassifierNotReadyError,
    list_supported_players,
    load_classifier_bundle,
)
from services.assistant import (
    AssistantInputError,
    evaluate_expression,
    parse_reminder_input,
)
from services.database import (
    add_conversation_turn,
    add_note,
    add_reminder,
    add_todo,
    clear_completed_todos,
    clear_conversation_history,
    delete_note,
    delete_todo,
    get_conversation_history,
    get_user_stats,
    list_notes,
    list_pending_reminders,
    list_todos,
    toggle_todo,
)
from services.gemini import (
    GeminiError,
    answer_question,
    explain_concept,
    fetch_available_models,
    fetch_configured_model,
    fetch_model,
    generate_code,
    generate_quiz,
    generate_topics,
    summarize_text,
)
from services.model_settings import (
    ModelNameError,
    get_model_name,
    normalize_model_name,
    set_model_name,
)

PENDING_ACTION = "pending_action"
QUIZ_STATE = "active_quiz"
LAST_QUIZ_TOPIC = "last_quiz_topic"
MODEL_CHANGE_PENDING = "model_change"
MAX_TASK_LENGTH = 200
MAX_NOTE_LENGTH = 500
MAX_CONTEXT_HISTORY = 12


def _set_pending(context: ContextTypes.DEFAULT_TYPE, action: str) -> None:
    context.user_data[PENDING_ACTION] = action


def _take_pending(context: ContextTypes.DEFAULT_TYPE) -> str | None:
    return context.user_data.pop(PENDING_ACTION, None)


def _clear_pending(context: ContextTypes.DEFAULT_TYPE) -> None:
    context.user_data.pop(PENDING_ACTION, None)


def _get_message(update: Update) -> Message | None:
    return update.effective_message


def _user_id(update: Update) -> int | None:
    user = getattr(update, "effective_user", None)
    return user.id if user is not None else None


def _chat_id(update: Update) -> int | None:
    chat = getattr(update, "effective_chat", None)
    if chat is not None:
        return chat.id
    return _user_id(update)


def _command_text(context: ContextTypes.DEFAULT_TYPE) -> str:
    """Read command arguments safely when invoked from a reply button."""
    return " ".join(context.args or []).strip()


def is_admin_user(update: Update) -> bool:
    """Return whether the current Telegram user is the configured admin."""
    user = update.effective_user
    return user is not None and is_admin(user.id)


async def _validate_text(
    update: Update,
    text: str,
    max_length: int = MAX_INPUT_CHARS,
) -> bool:
    """Reject empty or oversized input with a friendly message."""
    message = _get_message(update)
    if message is None:
        return False
    if not text:
        await message.reply_text("Please send some text so I can help.")
        return False
    if len(text) > max_length:
        await message.reply_text(
            f"That message is too long. Please keep it under {max_length} characters."
        )
        return False
    return True


async def _respond_with_gemini(
    update: Update,
    feature: str,
    request: Awaitable[str],
    reply_markup=None,
) -> str | None:
    """Run an AI request, handle Gemini errors, and send the result."""
    message = _get_message(update)
    if message is None:
        return None

    remember_user(update, feature)
    await send_typing(update)

    try:
        result = await request
    except GeminiError as error:
        await message.reply_text(
            f"⚠️ {error}\n\nUse /model to check the configured model."
        )
        return None

    await send_long_message(message, result, reply_markup)
    return result


async def show_main_menu(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Send the welcome message with the persistent reply keyboard."""
    context.user_data.clear()
    remember_user(update, "start")

    message = _get_message(update)
    if message is None:
        return

    text = (
        f"## 👋 Welcome to {BOT_NAME}\n\n"
        "Your personal **AI Assistant**, **Python Tutor**, and **Cricket Player ID** bot.\n\n"
        "- **Cricket Player ID:** Upload a photo to identify Indian cricketers + AI analytics\n"
        "- **Context-Aware Q&A:** Ask general knowledge or Python questions naturally\n"
        "- **Smart Automation:** Manage your **To-Do List**, **Reminders**, and **Quick Notes**\n"
        "- **Document & Media AI:** Analyze `.docx`, `.xlsx`, `.pptx`, `.pdf`, `.zip`, code, and audio\n"
        "- **Python Learning:** Explain concepts, generate code, and take quizzes\n\n"
        "> 💡 _Tip: Just type a message, drop any file, or pick a tool below._"
    )
    await send_long_message(message, text, main_reply_keyboard())


async def start_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    await show_main_menu(update, context)


async def help_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    _clear_pending(context)
    remember_user(update, "help")

    message = _get_message(update)
    if message is None:
        return

    text = (
        f"## 🧭 {BOT_NAME} — Command Guide\n\n"
        "### 🏏 Cricket Player Face ID\n"
        "- `/player` — Upload a photo to identify an Indian cricket player\n"
        "- `/players` — List trained cricket players and classifier info\n\n"
        "### 🤖 AI Assistant & Context\n"
        "- `/ask <question>` — Ask general knowledge or Python questions\n"
        "- `/summarize <text>` — Summarize long text or articles\n"
        "- `/reset` — Clear recent conversation context\n\n"
        "### ⚙️ Everyday Automation & Tools\n"
        "- `/todo [add <task>]` — Manage your to-do list\n"
        "- `/remind [<time> <msg>]` — Set a reminder (e.g. `15m Take a break`)\n"
        "- `/note [add <text>]` — Save and view quick notes\n"
        "- `/calc <expr>` — Evaluate a math expression\n\n"
        "### 🐍 Python Learning & Info\n"
        "- `/topics` — Browse Python learning topics\n"
        "- `/explain <concept>` — Explain a Python concept\n"
        "- `/code <task>` — Generate Python code\n"
        "- `/quiz [topic]` — Take an interactive quiz\n"
        "- `/stats` — View your assistant stats\n"
        "- `/model` — Show Gemini model information\n"
        "- `/about` — About this bot\n\n"
        "> 📎 _You can also send any message, document (.docx, .xlsx, .pptx, .pdf), "
        "code/text file, archive (.zip), voice note, or photo directly._"
    )
    await send_long_message(message, text, help_inline_keyboard())


async def ask_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    _clear_pending(context)
    question = _command_text(context)

    if question:
        await _answer_question_flow(update, question)
        return

    remember_user(update, "ask_prompt")
    _set_pending(context, "ask")
    message = _get_message(update)
    if message is not None:
        await message.reply_text(
            "❓ What general knowledge or Python question would you like help with? "
            "You can include an error message or follow up on our chat."
        )


async def _answer_question_flow(update: Update, question: str) -> None:
    if not await _validate_text(update, question):
        return

    user_id = _user_id(update)
    history = (
        get_conversation_history(user_id, limit=MAX_CONTEXT_HISTORY)
        if user_id is not None
        else []
    )
    result = await _respond_with_gemini(
        update,
        "ask",
        answer_question(question, history=history),
    )
    if result is not None and user_id is not None:
        add_conversation_turn(
            user_id,
            question,
            result,
            max_messages=MAX_CONTEXT_HISTORY,
        )


async def reset_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    _clear_pending(context)
    remember_user(update, "reset")
    user_id = _user_id(update)
    if user_id is not None:
        clear_conversation_history(user_id)

    message = _get_message(update)
    if message is not None:
        await message.reply_text(
            "🧹 Conversation context cleared. Ask anything to start fresh!"
        )


async def summarize_command(
    update: Update,
    context: ContextTypes.DEFAULT_TYPE,
) -> None:
    _clear_pending(context)
    content = _command_text(context)

    if content:
        await _summarize_flow(update, content)
        return

    remember_user(update, "summarize_prompt")
    _set_pending(context, "summarize")
    message = _get_message(update)
    if message is not None:
        await message.reply_text(
            "📄 Send or paste the text you want me to summarize."
        )


async def _summarize_flow(update: Update, content: str) -> None:
    if not await _validate_text(update, content):
        return
    await _respond_with_gemini(update, "summarize", summarize_text(content))


async def calc_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    _clear_pending(context)
    expression = _command_text(context)

    if expression:
        await _calc_flow(update, expression)
        return

    remember_user(update, "calc_prompt")
    _set_pending(context, "calc")
    message = _get_message(update)
    if message is not None:
        await send_long_message(
            message,
            "🧮 **Quick Calculator**\n\n"
            "Send a math expression to evaluate.\n"
            "> Examples: `(18 + 6) * 2.5`, `sqrt(144) + 2**5`, `round(pi * 5**2, 2)`",
        )


async def _calc_flow(update: Update, expression: str) -> None:
    message = _get_message(update)
    if message is None:
        return

    remember_user(update, "calc")
    try:
        result = evaluate_expression(expression)
    except AssistantInputError as error:
        await message.reply_text(f"⚠️ {error}")
        return

    await send_long_message(message, f"🧮 `{expression}` = *{result}*")


def format_todos_text(todos: list[dict]) -> str:
    """Render the user's to-do list for Telegram."""
    if not todos:
        return (
            "✅ *Your To-Do List*\n\n"
            "You have no tasks yet. Tap *➕ Add Task* or send `/todo Buy groceries`."
        )

    open_count = sum(1 for item in todos if not item["is_done"])
    lines = [
        f"✅ *Your To-Do List* ({open_count} open / {len(todos)} total)",
        "",
    ]
    for item in todos[:10]:
        marker = "✅" if item["is_done"] else "⬜"
        lines.append(f"{marker} `{item['id']}.` {item['title']}")

    if len(todos) > 10:
        lines.append(f"\n_Showing first 10 of {len(todos)} tasks._")
    lines.append("\nTap a task below to toggle done or delete it.")
    return "\n".join(lines)


async def show_todos(update: Update) -> None:
    message = _get_message(update)
    user_id = _user_id(update)
    if message is None or user_id is None:
        return

    todos = list_todos(user_id)
    await send_long_message(
        message,
        format_todos_text(todos),
        todo_inline_keyboard(todos),
    )


async def prompt_todo_add(
    update: Update,
    context: ContextTypes.DEFAULT_TYPE,
) -> None:
    _set_pending(context, "todo_add")
    message = _get_message(update)
    if message is not None:
        await message.reply_text("✏️ What task would you like to add to your To-Do list?")


async def _add_todo_flow(update: Update, title: str) -> None:
    user_id = _user_id(update)
    if user_id is None or not await _validate_text(update, title, MAX_TASK_LENGTH):
        return

    remember_user(update, "todo_add")
    add_todo(user_id, title.strip())
    await show_todos(update)


async def todo_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    _clear_pending(context)
    remember_user(update, "todo")
    user_id = _user_id(update)
    message = _get_message(update)
    if user_id is None or message is None:
        return

    raw = _command_text(context)
    if not raw or raw.lower() == "list":
        await show_todos(update)
        return

    lowered = raw.lower()
    if lowered == "clear":
        removed = clear_completed_todos(user_id)
        await message.reply_text(f"🧹 Cleared {removed} completed task(s).")
        await show_todos(update)
        return

    if lowered.startswith("add "):
        await _add_todo_flow(update, raw[4:].strip())
        return

    for prefix, handler in (("done ", toggle_todo), ("toggle ", toggle_todo), ("del ", delete_todo), ("delete ", delete_todo)):
        if lowered.startswith(prefix):
            id_text = raw[len(prefix) :].strip()
            if not id_text.isdigit():
                await message.reply_text("⚠️ Please provide a numeric task ID.")
                return
            if handler(user_id, int(id_text)) in (None, False):
                await message.reply_text("⚠️ Task not found.")
                return
            await show_todos(update)
            return

    await _add_todo_flow(update, raw)


def format_notes_text(notes: list[dict]) -> str:
    """Render saved quick notes for Telegram."""
    if not notes:
        return (
            "📝 *Your Quick Notes*\n\n"
            "No saved notes yet. Tap *➕ Add Note* or send `/note Remember API docs`."
        )

    lines = [f"📝 *Your Quick Notes* ({len(notes)})", ""]
    for note in notes[:10]:
        lines.append(f"• `{note['id']}.` {note['content']}")

    if len(notes) > 10:
        lines.append(f"\n_Showing latest 10 of {len(notes)} notes._")
    lines.append("\nTap a note below to delete it.")
    return "\n".join(lines)


async def show_notes(update: Update) -> None:
    message = _get_message(update)
    user_id = _user_id(update)
    if message is None or user_id is None:
        return

    notes = list_notes(user_id)
    await send_long_message(
        message,
        format_notes_text(notes),
        notes_inline_keyboard(notes),
    )


async def prompt_note_add(
    update: Update,
    context: ContextTypes.DEFAULT_TYPE,
) -> None:
    _set_pending(context, "note_add")
    message = _get_message(update)
    if message is not None:
        await message.reply_text("📝 Send the note you want to save.")


async def _add_note_flow(update: Update, content: str) -> None:
    user_id = _user_id(update)
    if user_id is None or not await _validate_text(update, content, MAX_NOTE_LENGTH):
        return

    remember_user(update, "note_add")
    add_note(user_id, content.strip())
    await show_notes(update)


async def note_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    _clear_pending(context)
    remember_user(update, "note")
    user_id = _user_id(update)
    message = _get_message(update)
    if user_id is None or message is None:
        return

    raw = _command_text(context)
    if not raw or raw.lower() == "list":
        await show_notes(update)
        return

    lowered = raw.lower()
    if lowered.startswith("add "):
        await _add_note_flow(update, raw[4:].strip())
        return

    for prefix in ("del ", "delete "):
        if lowered.startswith(prefix):
            id_text = raw[len(prefix) :].strip()
            if not id_text.isdigit():
                await message.reply_text("⚠️ Please provide a numeric note ID.")
                return
            if not delete_note(user_id, int(id_text)):
                await message.reply_text("⚠️ Note not found.")
                return
            await show_notes(update)
            return

    await _add_note_flow(update, raw)


def format_reminders_text(reminders: list[dict]) -> str:
    """Render pending reminders for Telegram."""
    if not reminders:
        return (
            "⏰ *Your Reminders*\n\n"
            "No active reminders.\n"
            "Set one with `/remind 15m Drink water` or tap *➕ Set Reminder*."
        )

    lines = [f"⏰ *Active Reminders* ({len(reminders)})", ""]
    for item in reminders[:10]:
        due_display = item["due_at"].replace("T", " ") + " UTC"
        lines.append(f"• `{item['id']}.` {item['message']} _(due {due_display})_")
    lines.append("\nTap a reminder below to cancel it.")
    return "\n".join(lines)


async def show_reminders(update: Update) -> None:
    message = _get_message(update)
    user_id = _user_id(update)
    if message is None or user_id is None:
        return

    reminders = list_pending_reminders(user_id)
    await send_long_message(
        message,
        format_reminders_text(reminders),
        reminders_inline_keyboard(reminders),
    )


async def prompt_remind_add(
    update: Update,
    context: ContextTypes.DEFAULT_TYPE,
) -> None:
    _set_pending(context, "remind_add")
    message = _get_message(update)
    if message is not None:
        await send_long_message(
            message,
            "⏰ **Schedule a Reminder**\n\n"
            "Send `<time> <message>`.\n"
            "> Examples: `10m Stretch`, `1h30m Submit assignment`, `45s Check timer`",
        )


async def _add_reminder_flow(update: Update, raw_text: str) -> None:
    message = _get_message(update)
    user_id = _user_id(update)
    chat_id = _chat_id(update)
    if message is None or user_id is None or chat_id is None:
        return

    if not await _validate_text(update, raw_text, MAX_TASK_LENGTH):
        return

    try:
        delta, formatted_duration, reminder_text = parse_reminder_input(raw_text)
    except AssistantInputError as error:
        await message.reply_text(f"⚠️ {error}")
        return

    remember_user(update, "remind_add")
    due_at = (datetime.now(UTC) + delta).isoformat(timespec="seconds")
    add_reminder(user_id, chat_id, reminder_text, due_at)

    reminders = list_pending_reminders(user_id)
    await send_long_message(
        message,
        f"⏰ Reminder set for *{formatted_duration}* from now:\n_{reminder_text}_",
        reminders_inline_keyboard(reminders),
    )


async def remind_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    _clear_pending(context)
    remember_user(update, "remind")
    raw = _command_text(context)

    if not raw or raw.lower() == "list":
        await show_reminders(update)
        return

    await _add_reminder_flow(update, raw)


async def stats_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    _clear_pending(context)
    remember_user(update, "stats")
    message = _get_message(update)
    user_id = _user_id(update)
    if message is None or user_id is None:
        return

    stats = get_user_stats(user_id)
    text = (
        f"## 📊 {BOT_NAME} — Your Stats\n\n"
        f"• Open tasks: *{stats['open_todos']}* (Completed: {stats['done_todos']})\n"
        f"• Active reminders: *{stats['pending_reminders']}*\n"
        f"• Saved notes: *{stats['notes']}*\n"
        f"• Conversation context messages: *{stats['context_messages']}*\n"
        f"• Total actions used: *{stats['total_requests']}*"
    )
    await send_long_message(message, text, stats_inline_keyboard())


async def explain_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    _clear_pending(context)
    concept = _command_text(context)

    if concept:
        await _explain_flow(update, concept)
        return

    remember_user(update, "explain_prompt")
    _set_pending(context, "explain")
    message = _get_message(update)
    if message is not None:
        await message.reply_text(
            "💡 Which Python concept should I explain? "
            "For example: lists, loops, or decorators."
        )


async def _explain_flow(update: Update, concept: str) -> None:
    if not await _validate_text(update, concept):
        return
    await _respond_with_gemini(update, "explain", explain_concept(concept))


async def code_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    _clear_pending(context)
    task = _command_text(context)

    if task:
        await _code_flow(update, task)
        return

    remember_user(update, "code_prompt")
    _set_pending(context, "code")
    message = _get_message(update)
    if message is not None:
        await message.reply_text(
            "💻 What should I build? Describe the task and any input or output "
            "you expect."
        )


async def _code_flow(update: Update, task: str) -> None:
    if not await _validate_text(update, task):
        return
    await _respond_with_gemini(update, "code", generate_code(task))


async def topics_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    _clear_pending(context)
    await _respond_with_gemini(
        update,
        "topics",
        generate_topics(),
        topics_inline_keyboard(),
    )


async def quiz_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    _clear_pending(context)
    topic = _command_text(context) or "Python basics"
    await start_quiz(update, context, topic)


async def start_quiz(
    update: Update,
    context: ContextTypes.DEFAULT_TYPE,
    topic: str,
) -> None:
    """Generate and display a new multiple-choice quiz."""
    topic = topic.strip() or "Python basics"
    if len(topic) > 200:
        message = _get_message(update)
        if message is not None:
            await message.reply_text("Please use a shorter quiz topic.")
        return

    message = _get_message(update)
    if message is None:
        return

    remember_user(update, "quiz")
    await send_typing(update)

    try:
        quiz = await generate_quiz(topic)
    except GeminiError as error:
        await message.reply_text(
            f"⚠️ {error}\n\nTry /quiz again or use a different topic."
        )
        return

    token = secrets.token_hex(3)
    context.user_data[QUIZ_STATE] = {
        "token": token,
        "topic": topic,
        "question": quiz["question"],
        "options": quiz["options"],
        "correct_index": quiz["correct_index"],
        "explanation": quiz["explanation"],
    }
    context.user_data[LAST_QUIZ_TOPIC] = topic

    text = (
        f"📝 *Python Quiz*\n*Topic:* {topic}\n\n{quiz['question']}\n\nChoose an answer:"
    )
    await send_long_message(
        message,
        text,
        quiz_options_keyboard(token, quiz["options"]),
    )


def _format_model_value(value) -> str:
    if isinstance(value, list):
        return ", ".join(str(item) for item in value)
    return str(value)


async def _model_information_text() -> str:
    """Build model information using only values returned by Gemini."""
    lines = [
        "🤖 *Model Information*",
        f"*Configured model:* `{get_model_name()}`",
        "",
    ]

    model = None
    try:
        model = await fetch_configured_model()
    except GeminiError:
        lines.append("The configured model details were not returned by the API.")

    if model is not None:
        fields = [
            ("Name", model.name),
            ("Display name", model.display_name),
            ("Description", model.description),
            ("Version", model.version),
            ("Input token limit", model.input_token_limit),
            ("Output token limit", model.output_token_limit),
            ("Supported actions", model.supported_actions),
            ("Temperature", model.temperature),
            ("Max temperature", model.max_temperature),
            ("Top P", model.top_p),
            ("Top K", model.top_k),
        ]
        for label, value in fields:
            if value is None or value == "" or value == []:
                continue
            lines.append(f"*{label}:* {_format_model_value(value)}")

    available: list[str] = []
    try:
        available = await fetch_available_models(limit=20)
    except GeminiError:
        lines.append("")
        lines.append("The available model list was not returned by the API.")

    if available:
        lines.append("")
        lines.append("*Available generateContent models returned by the API:*")
        lines.extend(f"• `{name}`" for name in available)

    if model is None and not available:
        lines.append("")
        lines.append("No model information is available right now.")

    return "\n".join(lines)


async def model_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    _clear_pending(context)
    remember_user(update, "model")

    message = _get_message(update)
    if message is None:
        return

    await send_typing(update)
    text = await _model_information_text()
    await send_long_message(
        message,
        text,
        model_inline_keyboard(show_change=is_admin_user(update)),
    )


async def prompt_model_change(
    update: Update,
    context: ContextTypes.DEFAULT_TYPE,
) -> None:
    """Ask the admin to send a new Gemini model name."""
    message = _get_message(update)
    if message is None:
        return

    if not is_admin_user(update):
        await message.reply_text("⛔ Only the admin can change the model.")
        return

    context.user_data[PENDING_ACTION] = MODEL_CHANGE_PENDING
    await message.reply_text(
        "🔁 Send the Gemini model name you want to use.\n\n"
        "Example: gemini-3.5-flash-lite\n"
        "Open /model to see available model names."
    )


async def _change_model_flow(
    update: Update,
    context: ContextTypes.DEFAULT_TYPE,
    requested_name: str,
) -> None:
    message = _get_message(update)
    if message is None:
        return

    if not is_admin_user(update):
        context.user_data.pop(PENDING_ACTION, None)
        await message.reply_text("⛔ Only the admin can change the model.")
        return

    try:
        model_name = normalize_model_name(requested_name)
    except ModelNameError as error:
        context.user_data[PENDING_ACTION] = MODEL_CHANGE_PENDING
        await message.reply_text(f"⚠️ {error}")
        return

    remember_user(update, "model_change")
    await send_typing(update)

    try:
        model = await fetch_model(model_name)
    except GeminiError as error:
        context.user_data[PENDING_ACTION] = MODEL_CHANGE_PENDING
        await message.reply_text(
            f"⚠️ {error}\n\nSend another model name or use /model to check names."
        )
        return

    canonical_name = (model.name or model_name).removeprefix("models/")
    try:
        saved_name = set_model_name(canonical_name)
    except (ModelNameError, OSError) as error:
        context.user_data[PENDING_ACTION] = MODEL_CHANGE_PENDING
        detail = (
            str(error) if isinstance(error, ModelNameError) else "Could not save .env."
        )
        await message.reply_text(f"⚠️ {detail}")
        return

    context.user_data.pop(PENDING_ACTION, None)
    await message.reply_text(f"✅ Model changed to {saved_name}.")
    await model_command(update, context)


async def about_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    _clear_pending(context)
    remember_user(update, "about")

    message = _get_message(update)
    if message is None:
        return

    text = (
        f"## ℹ️ About {BOT_NAME}\n\n"
        f"**{BOT_NAME}** is an all-in-one Telegram AI bot combining:\n"
        "- **Personal AI Assistant:** General knowledge Q&A with conversation context, to-dos, reminders, quick notes, summaries, and calculator\n"
        "- **Cricket Player Face ID:** OpenCV face detection, SFace deep embeddings, ML classification, and Gemini AI analytics\n"
        "- **Python Tutor & File Analyzer:** Explanations, code generation, quizzes, and `.docx`/`.xlsx`/`.pptx`/`.pdf`/code analysis\n\n"
        f"**Configured model:** `{get_model_name()}`\n"
        "**Built with:** Python, python-telegram-bot, Google Gemini API, OpenCV, scikit-learn, and SQLite\n\n"
        "> 🔒 _AI requests are processed by the Gemini API. Your tasks, notes, reminders, "
        "and recent conversation context are stored in SQLite and can be cleared anytime with `/reset`._"
    )
    await send_long_message(message, text, about_inline_keyboard())


async def player_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    _clear_pending(context)
    remember_user(update, "player_prompt")
    _set_pending(context, "player_id")
    message = _get_message(update)
    if message is None:
        return

    text = (
        "🏏 *Indian Cricket Player Face Identifier*\n\n"
        "Send a photograph of an Indian cricket player and I will:\n"
        "1. Detect the face using OpenCV\n"
        "2. Extract deep facial features (SFace pretrained model)\n"
        "3. Predict the player and confidence score (or report *Unknown*)\n\n"
        "Upload a photo now!"
    )
    await send_long_message(message, text, player_prompt_inline_keyboard())


async def players_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    _clear_pending(context)
    remember_user(update, "players")
    message = _get_message(update)
    if message is None:
        return

    try:
        bundle = load_classifier_bundle()
        players = list_supported_players()
    except ClassifierNotReadyError as error:
        await message.reply_text(f"⚠️ {error}")
        return

    counts = bundle.get("sample_counts", {})
    cv_acc = bundle.get("cv_accuracy")
    model_name = bundle.get("model_name", "ML Classifier")

    lines = [
        f"🏏 *Trained Indian Cricket Players* ({len(players)})",
        f"*Classifier:* `{model_name}`",
    ]
    if isinstance(cv_acc, int | float):
        lines.append(f"*Cross-validation accuracy:* {cv_acc * 100:.1f}%")
    lines.append("")
    for player in players:
        sample_note = f" _({counts[player]} samples)_" if player in counts else ""
        lines.append(f"• {player}{sample_note}")
    lines.append("\nSend /player and upload a photo to test it!")
    await send_long_message(message, "\n".join(lines), player_prompt_inline_keyboard())


_MENU_COMMAND_MAP = {
    "topics": topics_command,
    "ask": ask_command,
    "player": player_command,
    "code": code_command,
    "quiz": quiz_command,
    "explain": explain_command,
    "todo": todo_command,
    "remind": remind_command,
    "note": note_command,
    "summarize": summarize_command,
    "calc": calc_command,
    "stats": stats_command,
    "model": model_command,
    "about": about_command,
}


async def menu_button_handler(
    update: Update,
    context: ContextTypes.DEFAULT_TYPE,
) -> None:
    """Route text from the persistent reply keyboard."""
    message = _get_message(update)
    if message is None or not message.text:
        return

    action = MENU_ACTIONS.get(message.text)
    handler = _MENU_COMMAND_MAP.get(action or "")
    if handler is not None:
        await handler(update, context)


async def text_message_handler(
    update: Update,
    context: ContextTypes.DEFAULT_TYPE,
) -> None:
    """Handle a pending input prompt or any free-form assistant message."""
    message = _get_message(update)
    if message is None or not message.text:
        return

    text = message.text.strip()
    pending_action = _take_pending(context)

    if pending_action == "explain":
        await _explain_flow(update, text)
    elif pending_action == "code":
        await _code_flow(update, text)
    elif pending_action == "summarize":
        await _summarize_flow(update, text)
    elif pending_action == "calc":
        await _calc_flow(update, text)
    elif pending_action == "todo_add":
        await _add_todo_flow(update, text)
    elif pending_action == "note_add":
        await _add_note_flow(update, text)
    elif pending_action == "remind_add":
        await _add_reminder_flow(update, text)
    elif pending_action == MODEL_CHANGE_PENDING:
        await _change_model_flow(update, context, text)
    else:
        await _answer_question_flow(update, text)
