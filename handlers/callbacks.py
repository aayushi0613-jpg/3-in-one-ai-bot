"""Inline keyboard callback handlers."""

from telegram import Update
from telegram.error import TelegramError
from telegram.ext import ContextTypes

from handlers.commands import (
    LAST_QUIZ_TOPIC,
    QUIZ_STATE,
    about_command,
    ask_command,
    calc_command,
    code_command,
    explain_command,
    format_notes_text,
    format_reminders_text,
    format_todos_text,
    is_admin_user,
    model_command,
    note_command,
    player_command,
    players_command,
    prompt_model_change,
    prompt_note_add,
    prompt_remind_add,
    prompt_todo_add,
    quiz_command,
    remind_command,
    show_main_menu,
    start_quiz,
    stats_command,
    summarize_command,
    todo_command,
    topics_command,
)
from handlers.common import edit_message_text
from keyboards.menus import (
    notes_inline_keyboard,
    quiz_result_keyboard,
    reminders_inline_keyboard,
    todo_inline_keyboard,
)
from services.database import (
    clear_completed_todos,
    clear_conversation_history,
    delete_note,
    delete_reminder,
    delete_todo,
    list_notes,
    list_pending_reminders,
    list_todos,
    toggle_todo,
)

ACTION_HANDLERS = {
    "topics": topics_command,
    "ask": ask_command,
    "player": player_command,
    "players": players_command,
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


async def handle_callback(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Route inline button presses."""
    query = update.callback_query
    if query is None or not query.data:
        return

    data = query.data

    if data.startswith("quiz:answer:"):
        await _handle_quiz_answer(update, context, data)
        return

    if data.startswith("todo:"):
        await _handle_todo_callback(update, context, data)
        return

    if data.startswith("note:"):
        await _handle_note_callback(update, context, data)
        return

    if data.startswith("remind:"):
        await _handle_remind_callback(update, context, data)
        return

    if data == "context:clear":
        user = update.effective_user
        if user is not None:
            clear_conversation_history(user.id)
        await query.answer("Conversation context cleared.")
        await edit_message_text(
            query,
            "🧹 Conversation context cleared. Ask anything to start fresh!",
        )
        return

    if data == "player:list":
        await query.answer()
        await players_command(update, context)
        return

    if data == "menu:home":
        await query.answer()
        await show_main_menu(update, context)
        return

    if data == "quiz:new":
        await query.answer()
        topic = context.user_data.get(LAST_QUIZ_TOPIC, "Python basics")
        await start_quiz(update, context, topic)
        return

    if data == "model:change":
        if not is_admin_user(update):
            await query.answer(
                "Only the admin can change the model.",
                show_alert=True,
            )
            return

        await query.answer()
        await prompt_model_change(update, context)
        return

    if data.startswith("action:"):
        action = data.split(":", 1)[1]
        handler = ACTION_HANDLERS.get(action)
        if handler is None:
            await query.answer("This button is no longer supported.", show_alert=True)
            return

        await query.answer()
        await handler(update, context)
        return

    await query.answer("This button is no longer supported.", show_alert=True)


async def _handle_todo_callback(
    update: Update,
    context: ContextTypes.DEFAULT_TYPE,
    data: str,
) -> None:
    query = update.callback_query
    user = update.effective_user
    if query is None or user is None:
        return

    if data == "todo:add":
        await query.answer()
        await prompt_todo_add(update, context)
        return

    if data == "todo:clear_done":
        removed = clear_completed_todos(user.id)
        await query.answer(f"Cleared {removed} completed task(s).")
        todos = list_todos(user.id)
        await edit_message_text(
            query,
            format_todos_text(todos),
            todo_inline_keyboard(todos),
        )
        return

    parts = data.split(":")
    if len(parts) != 3 or not parts[2].isdigit():
        await query.answer("Invalid task action.", show_alert=True)
        return

    todo_id = int(parts[2])
    action = parts[1]
    if action == "toggle":
        result = toggle_todo(user.id, todo_id)
        if result is None:
            await query.answer("Task not found.", show_alert=True)
            return
        await query.answer("Marked done!" if result else "Marked open.")
    elif action == "delete":
        if not delete_todo(user.id, todo_id):
            await query.answer("Task not found.", show_alert=True)
            return
        await query.answer("Task deleted.")
    else:
        await query.answer("This button is no longer supported.", show_alert=True)
        return

    todos = list_todos(user.id)
    await edit_message_text(
        query,
        format_todos_text(todos),
        todo_inline_keyboard(todos),
    )


async def _handle_note_callback(
    update: Update,
    context: ContextTypes.DEFAULT_TYPE,
    data: str,
) -> None:
    query = update.callback_query
    user = update.effective_user
    if query is None or user is None:
        return

    if data == "note:add":
        await query.answer()
        await prompt_note_add(update, context)
        return

    parts = data.split(":")
    if len(parts) != 3 or parts[1] != "delete" or not parts[2].isdigit():
        await query.answer("Invalid note action.", show_alert=True)
        return

    if not delete_note(user.id, int(parts[2])):
        await query.answer("Note not found.", show_alert=True)
        return

    await query.answer("Note deleted.")
    notes = list_notes(user.id)
    await edit_message_text(
        query,
        format_notes_text(notes),
        notes_inline_keyboard(notes),
    )


async def _handle_remind_callback(
    update: Update,
    context: ContextTypes.DEFAULT_TYPE,
    data: str,
) -> None:
    query = update.callback_query
    user = update.effective_user
    if query is None or user is None:
        return

    if data == "remind:add":
        await query.answer()
        await prompt_remind_add(update, context)
        return

    parts = data.split(":")
    if len(parts) != 3 or parts[1] != "delete" or not parts[2].isdigit():
        await query.answer("Invalid reminder action.", show_alert=True)
        return

    if not delete_reminder(user.id, int(parts[2])):
        await query.answer("Reminder not found.", show_alert=True)
        return

    await query.answer("Reminder cancelled.")
    reminders = list_pending_reminders(user.id)
    await edit_message_text(
        query,
        format_reminders_text(reminders),
        reminders_inline_keyboard(reminders),
    )


async def _handle_quiz_answer(
    update: Update,
    context: ContextTypes.DEFAULT_TYPE,
    data: str,
) -> None:
    query = update.callback_query
    if query is None:
        return

    parts = data.split(":")
    if len(parts) != 4:
        await query.answer("This answer button is not valid.", show_alert=True)
        return

    token = parts[2]
    try:
        selected_index = int(parts[3])
    except ValueError:
        await query.answer("This answer button is not valid.", show_alert=True)
        return

    quiz = context.user_data.get(QUIZ_STATE)
    if (
        not isinstance(quiz, dict)
        or quiz.get("token") != token
        or selected_index not in range(4)
    ):
        await query.answer(
            "This quiz is no longer active. Start a new one with /quiz.",
            show_alert=True,
        )
        try:
            await query.edit_message_reply_markup(reply_markup=None)
        except TelegramError:
            pass
        return

    options = quiz["options"]
    correct_index = quiz["correct_index"]
    correct_letter = "ABCD"[correct_index]
    selected_letter = "ABCD"[selected_index]
    is_correct = selected_index == correct_index

    context.user_data.pop(QUIZ_STATE, None)
    await query.answer("Correct!" if is_correct else "Not quite.")

    if is_correct:
        result_line = "✅ *Correct!*"
    else:
        result_line = f"❌ *Not quite.* The correct answer is *{correct_letter}*."

    lines = [
        "📝 *Python Quiz*",
        f"*Topic:* {quiz['topic']}",
        "",
        quiz["question"],
        "",
        f"Your answer: {selected_letter}. {options[selected_index]}",
        result_line,
    ]

    if not is_correct:
        lines.append(f"Correct answer: {correct_letter}. {options[correct_index]}")

    if quiz["explanation"]:
        lines.extend(["", f"💡 {quiz['explanation']}"])

    await edit_message_text(query, "\n".join(lines), quiz_result_keyboard())
