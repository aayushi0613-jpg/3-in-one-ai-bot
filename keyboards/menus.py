"""Reply and inline keyboards used by the bot."""

from typing import Any

from telegram import (
    InlineKeyboardButton,
    InlineKeyboardMarkup,
    KeyboardButton,
    ReplyKeyboardMarkup,
)

MENU_ACTIONS = {
    "❓ Ask AI": "ask",
    "🏏 Identify Player": "player",
    "✅ To-Do List": "todo",
    "⏰ Reminders": "remind",
    "📝 Quick Notes": "note",
    "📄 Summarize": "summarize",
    "🧮 Calculator": "calc",
    "📚 Python Topics": "topics",
    "💡 Explain Concept": "explain",
    "💻 Generate Code": "code",
    "🎯 Python Quiz": "quiz",
    "📊 My Stats": "stats",
    "🤖 Model Information": "model",
    "ℹ️ About Bot": "about",
}

MENU_BUTTON_TEXTS = tuple(MENU_ACTIONS)


def _truncate_label(text: str, limit: int = 28) -> str:
    compact = " ".join(text.split())
    if len(compact) <= limit:
        return compact
    return f"{compact[: limit - 3]}..."


def main_reply_keyboard() -> ReplyKeyboardMarkup:
    """Persistent reply keyboard with assistant, player ID, and Python actions."""
    keyboard = [
        [KeyboardButton("❓ Ask AI"), KeyboardButton("🏏 Identify Player")],
        [KeyboardButton("✅ To-Do List"), KeyboardButton("⏰ Reminders")],
        [KeyboardButton("📝 Quick Notes"), KeyboardButton("📄 Summarize")],
        [KeyboardButton("🧮 Calculator"), KeyboardButton("📚 Python Topics")],
        [KeyboardButton("💡 Explain Concept"), KeyboardButton("💻 Generate Code")],
        [KeyboardButton("🎯 Python Quiz"), KeyboardButton("📊 My Stats")],
        [KeyboardButton("🤖 Model Information"), KeyboardButton("ℹ️ About Bot")],
    ]
    return ReplyKeyboardMarkup(
        keyboard,
        resize_keyboard=True,
        input_field_placeholder="Ask anything, send a photo, or pick a tool...",
    )


def help_inline_keyboard() -> InlineKeyboardMarkup:
    """Quick actions shown with the help message."""
    return InlineKeyboardMarkup(
        [
            [
                InlineKeyboardButton("❓ Ask AI", callback_data="action:ask"),
                InlineKeyboardButton("🏏 Player ID", callback_data="action:player"),
            ],
            [
                InlineKeyboardButton("✅ To-Do", callback_data="action:todo"),
                InlineKeyboardButton("⏰ Reminders", callback_data="action:remind"),
            ],
            [
                InlineKeyboardButton("📝 Notes", callback_data="action:note"),
                InlineKeyboardButton("📄 Summarize", callback_data="action:summarize"),
            ],
            [
                InlineKeyboardButton("🧮 Calculator", callback_data="action:calc"),
                InlineKeyboardButton("📚 Topics", callback_data="action:topics"),
            ],
            [
                InlineKeyboardButton("💡 Explain", callback_data="action:explain"),
                InlineKeyboardButton("💻 Code", callback_data="action:code"),
            ],
            [
                InlineKeyboardButton("🎯 Quiz", callback_data="action:quiz"),
                InlineKeyboardButton("📊 Stats", callback_data="action:stats"),
            ],
            [
                InlineKeyboardButton("🤖 Model", callback_data="action:model"),
                InlineKeyboardButton("ℹ️ About", callback_data="action:about"),
            ],
        ]
    )


def player_prompt_inline_keyboard() -> InlineKeyboardMarkup:
    """Actions shown when prompting for a cricket player photo."""
    return InlineKeyboardMarkup(
        [
            [
                InlineKeyboardButton(
                    "📋 Supported Players", callback_data="player:list"
                ),
                InlineKeyboardButton("🏠 Main Menu", callback_data="menu:home"),
            ]
        ]
    )


def player_result_inline_keyboard() -> InlineKeyboardMarkup:
    """Actions shown after identifying a player photo."""
    return InlineKeyboardMarkup(
        [
            [
                InlineKeyboardButton(
                    "🏏 Identify Another", callback_data="action:player"
                ),
                InlineKeyboardButton(
                    "📋 Supported Players", callback_data="player:list"
                ),
            ],
            [InlineKeyboardButton("🏠 Main Menu", callback_data="menu:home")],
        ]
    )


def todo_inline_keyboard(todos: list[dict[str, Any]]) -> InlineKeyboardMarkup:
    """Interactive controls for toggling, adding, and deleting tasks."""
    rows: list[list[InlineKeyboardButton]] = []
    for item in todos[:10]:
        icon = "✅" if item["is_done"] else "⬜"
        label = f"{icon} {_truncate_label(item['title'], 26)}"
        rows.append(
            [
                InlineKeyboardButton(label, callback_data=f"todo:toggle:{item['id']}"),
                InlineKeyboardButton("🗑️", callback_data=f"todo:delete:{item['id']}"),
            ]
        )

    action_row = [InlineKeyboardButton("➕ Add Task", callback_data="todo:add")]
    if any(item["is_done"] for item in todos):
        action_row.append(
            InlineKeyboardButton("🧹 Clear Done", callback_data="todo:clear_done")
        )
    rows.append(action_row)
    rows.append([InlineKeyboardButton("🏠 Main Menu", callback_data="menu:home")])
    return InlineKeyboardMarkup(rows)


def notes_inline_keyboard(notes: list[dict[str, Any]]) -> InlineKeyboardMarkup:
    """Interactive controls for adding and deleting quick notes."""
    rows: list[list[InlineKeyboardButton]] = [
        [
            InlineKeyboardButton(
                f"🗑️ {_truncate_label(note['content'], 26)}",
                callback_data=f"note:delete:{note['id']}",
            )
        ]
        for note in notes[:10]
    ]
    rows.append([InlineKeyboardButton("➕ Add Note", callback_data="note:add")])
    rows.append([InlineKeyboardButton("🏠 Main Menu", callback_data="menu:home")])
    return InlineKeyboardMarkup(rows)


def reminders_inline_keyboard(
    reminders: list[dict[str, Any]],
) -> InlineKeyboardMarkup:
    """Interactive controls for scheduling or cancelling reminders."""
    rows: list[list[InlineKeyboardButton]] = [
        [
            InlineKeyboardButton(
                f"❌ {_truncate_label(item['message'], 26)}",
                callback_data=f"remind:delete:{item['id']}",
            )
        ]
        for item in reminders[:10]
    ]
    rows.append([InlineKeyboardButton("➕ Set Reminder", callback_data="remind:add")])
    rows.append([InlineKeyboardButton("🏠 Main Menu", callback_data="menu:home")])
    return InlineKeyboardMarkup(rows)


def stats_inline_keyboard() -> InlineKeyboardMarkup:
    """Actions shown under the user's assistant statistics."""
    return InlineKeyboardMarkup(
        [
            [
                InlineKeyboardButton(
                    "🧹 Clear Chat Context", callback_data="context:clear"
                )
            ],
            [InlineKeyboardButton("🏠 Main Menu", callback_data="menu:home")],
        ]
    )


def topics_inline_keyboard() -> InlineKeyboardMarkup:
    return InlineKeyboardMarkup(
        [
            [
                InlineKeyboardButton("💡 Explain", callback_data="action:explain"),
                InlineKeyboardButton("🎯 Quiz", callback_data="action:quiz"),
            ],
            [InlineKeyboardButton("🏠 Main Menu", callback_data="menu:home")],
        ]
    )


def model_inline_keyboard(show_change: bool = False) -> InlineKeyboardMarkup:
    rows = []
    if show_change:
        rows.append(
            [InlineKeyboardButton("🔁 Change Model", callback_data="model:change")]
        )
    rows.append(
        [
            InlineKeyboardButton("🔄 Refresh", callback_data="action:model"),
            InlineKeyboardButton("🏠 Main Menu", callback_data="menu:home"),
        ]
    )
    return InlineKeyboardMarkup(rows)


def about_inline_keyboard() -> InlineKeyboardMarkup:
    return InlineKeyboardMarkup(
        [[InlineKeyboardButton("🏠 Main Menu", callback_data="menu:home")]]
    )


def quiz_options_keyboard(token: str, options: list[str]) -> InlineKeyboardMarkup:
    letters = "ABCD"
    rows = [
        [
            InlineKeyboardButton(
                f"{letters[index]}. {option}",
                callback_data=f"quiz:answer:{token}:{index}",
            )
        ]
        for index, option in enumerate(options)
    ]
    return InlineKeyboardMarkup(rows)


def quiz_result_keyboard() -> InlineKeyboardMarkup:
    return InlineKeyboardMarkup(
        [
            [
                InlineKeyboardButton("🔄 New Quiz", callback_data="quiz:new"),
                InlineKeyboardButton("🏠 Main Menu", callback_data="menu:home"),
            ]
        ]
    )
