"""Unit tests for parsing, text splitting, callbacks, and SQLite storage."""

import logging
import os
import sqlite3
import sys
import tempfile
import unittest
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

# Allow the test suite to run without a local .env file.
os.environ.setdefault("TELEGRAM_BOT_TOKEN", "test-token")
os.environ.setdefault("GEMINI_API_KEY", "test-key")
os.environ.setdefault("GEMINI_MODEL", "test-model")
os.environ.setdefault("BOT_NAME", "Test Bot")
os.environ.setdefault("DATABASE_PATH", "database/test.db")
os.environ.setdefault("ADMIN_ID", "8893079651")

from bot import SecretRedactingFormatter, build_application
from config import ADMIN_ID, GEMINI_API_KEY, TELEGRAM_BOT_TOKEN
from handlers.callbacks import _handle_quiz_answer, handle_callback
from handlers.commands import (
    MODEL_CHANGE_PENDING,
    QUIZ_STATE,
    _answer_question_flow,
    _change_model_flow,
    _model_information_text,
    ask_command,
    calc_command,
    code_command,
    explain_command,
    note_command,
    player_command,
    players_command,
    quiz_command,
    remind_command,
    reset_command,
    stats_command,
    summarize_command,
    todo_command,
)
from handlers.common import split_message
from handlers.files import (
    MAX_FILE_BYTES,
    audio_message_handler,
    decode_text_file,
    document_message_handler,
    photo_message_handler,
    unsupported_message_handler,
)
from keyboards.menus import model_inline_keyboard
from services import database, model_settings
from services.assistant import (
    AssistantInputError,
    evaluate_expression,
    parse_reminder_input,
)
from services.face_engine import FaceEngineError, decode_image
from services.file_extractor import extract_document_text
from services.formatter import markdown_to_telegram_html, split_markdown_safely
from services.gemini import (
    GeminiError,
    _build_contents,
    parse_player_analytics,
    parse_quiz,
)
from services.player_classifier import (
    FacePrediction,
    PlayerIdentificationResult,
    classify_embedding,
    identify_players,
    identify_players_with_ai,
    merge_ml_and_ai_prediction,
)
from services.reminders import process_due_reminders


class QuizParsingTests(unittest.TestCase):
    def test_plain_json(self):
        quiz = parse_quiz(
            '{"question": "What is 2 + 2?", "options": ["1", "2", "4", "5"], '
            '"correct_index": 2, "explanation": "Two plus two is four."}'
        )
        self.assertEqual(quiz["correct_index"], 2)
        self.assertEqual(quiz["options"][2], "4")

    def test_fenced_json_is_accepted(self):
        raw = (
            "```json\n"
            '{"question": "Which type stores text?", "options": ["int", "str", '
            '"list", "float"], "correct_index": 1, "explanation": "Strings store text."}'
            "\n```"
        )
        self.assertEqual(parse_quiz(raw)["correct_index"], 1)

    def test_invalid_quiz_is_rejected(self):
        bad_values = [
            "not json",
            '{"question": "Q", "options": ["a", "b", "c"], "correct_index": 0}',
            '{"question": "Q", "options": ["a", "b", "c", "d"], "correct_index": true}',
            '{"question": "", "options": ["a", "b", "c", "d"], "correct_index": 0}',
        ]
        for raw in bad_values:
            with self.subTest(raw=raw), self.assertRaises(GeminiError):
                parse_quiz(raw)


class TextSplittingTests(unittest.TestCase):
    def test_long_text_is_split_within_limit(self):
        text = "\n".join(
            f"This is line {index} with some words." for index in range(200)
        )
        chunks = split_message(text, limit=120)
        self.assertGreater(len(chunks), 1)
        self.assertTrue(all(len(chunk) <= 120 for chunk in chunks))
        self.assertTrue(chunks[0].startswith("This is line 0"))
        self.assertTrue(chunks[-1].endswith("some words."))

    def test_empty_text_returns_no_chunks(self):
        self.assertEqual(split_message("   "), [])


class DatabaseTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.original_path = database.DATABASE_PATH
        database.DATABASE_PATH = Path(self.temp_dir.name) / "test.db"
        database.init_db()

    def tearDown(self):
        database.DATABASE_PATH = self.original_path
        self.temp_dir.cleanup()

    def test_user_and_usage_are_saved(self):
        database.save_user(42, "learner", "Sam")
        database.save_user(42, "learner_updated", "Sam")
        database.log_usage(42, "quiz")

        with closing(sqlite3.connect(database.DATABASE_PATH)) as connection:
            user = connection.execute(
                "SELECT username, first_name FROM users WHERE user_id = 42"
            ).fetchone()
            usage_count = connection.execute(
                "SELECT COUNT(*) FROM usage_events WHERE user_id = 42"
            ).fetchone()[0]

        self.assertEqual(user, ("learner_updated", "Sam"))
        self.assertEqual(usage_count, 1)


class FakeQuery:
    def __init__(self, data: str = ""):
        self.data = data
        self.answers = []
        self.edited_text = None

    async def answer(self, text=None, show_alert=False):
        self.answers.append((text, show_alert))

    async def edit_message_text(self, text, **kwargs):
        self.edited_text = text


class FakeMessage:
    def __init__(self):
        self.replies = []
        self.photos = []

    async def reply_text(self, text, **kwargs):
        self.replies.append((text, kwargs))

    async def reply_photo(self, photo, **kwargs):
        self.photos.append((photo, kwargs))


class ReplyButtonArgumentTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.message = FakeMessage()
        self.update = SimpleNamespace(effective_message=self.message)
        self.context = SimpleNamespace(args=None, user_data={})

    async def test_ask_explain_and_code_buttons_show_prompts(self):
        with patch("handlers.commands.remember_user"):
            await ask_command(self.update, self.context)
            self.assertEqual(self.context.user_data["pending_action"], "ask")

            await explain_command(self.update, self.context)
            self.assertEqual(self.context.user_data["pending_action"], "explain")

            await code_command(self.update, self.context)
            self.assertEqual(self.context.user_data["pending_action"], "code")

        self.assertIn("Python question", self.message.replies[0][0])
        self.assertIn("Python concept", self.message.replies[1][0])
        self.assertIn("What should I build", self.message.replies[2][0])

    async def test_quiz_button_uses_default_topic(self):
        with (
            patch("handlers.commands.remember_user"),
            patch("handlers.commands.start_quiz", new=AsyncMock()) as start_quiz,
        ):
            await quiz_command(self.update, self.context)

        start_quiz.assert_awaited_once_with(self.update, self.context, "Python basics")


class QuizCallbackTests(unittest.IsolatedAsyncioTestCase):
    async def test_correct_answer_updates_the_result(self):
        query = FakeQuery()
        context = SimpleNamespace(
            user_data={
                QUIZ_STATE: {
                    "token": "abc123",
                    "topic": "Lists",
                    "question": "Which method adds an item to a list?",
                    "options": ["append", "push", "add", "insert_last"],
                    "correct_index": 0,
                    "explanation": "append adds one item to the end of a list.",
                }
            }
        )

        await _handle_quiz_answer(
            SimpleNamespace(callback_query=query),
            context,
            "quiz:answer:abc123:0",
        )

        self.assertIn("Correct", query.edited_text)
        self.assertNotIn(QUIZ_STATE, context.user_data)
        self.assertEqual(query.answers[0][0], "Correct!")


class AdminModelChangeTests(unittest.IsolatedAsyncioTestCase):
    def test_change_button_is_only_shown_to_admin(self):
        def callback_data(markup):
            return [
                button.callback_data for row in markup.inline_keyboard for button in row
            ]

        self.assertIn("model:change", callback_data(model_inline_keyboard(True)))
        self.assertNotIn("model:change", callback_data(model_inline_keyboard(False)))

    async def test_non_admin_cannot_open_model_change_prompt(self):
        query = FakeQuery("model:change")
        update = SimpleNamespace(
            callback_query=query,
            effective_user=SimpleNamespace(id=123),
            effective_message=FakeMessage(),
        )
        context = SimpleNamespace(user_data={})

        await handle_callback(update, context)

        self.assertEqual(context.user_data, {})
        self.assertEqual(query.answers[0][0], "Only the admin can change the model.")
        self.assertTrue(query.answers[0][1])

    async def test_admin_gets_model_change_prompt(self):
        query = FakeQuery("model:change")
        message = FakeMessage()
        update = SimpleNamespace(
            callback_query=query,
            effective_user=SimpleNamespace(id=ADMIN_ID),
            effective_message=message,
        )
        context = SimpleNamespace(user_data={})

        await handle_callback(update, context)

        self.assertEqual(context.user_data["pending_action"], MODEL_CHANGE_PENDING)
        self.assertIn("Send the Gemini model name", message.replies[0][0])

    async def test_admin_model_change_validates_and_applies_model(self):
        message = FakeMessage()
        update = SimpleNamespace(
            effective_user=SimpleNamespace(id=ADMIN_ID),
            effective_message=message,
            effective_chat=None,
        )
        context = SimpleNamespace(user_data={})
        model = SimpleNamespace(name="models/gemini-test")

        with (
            patch("handlers.commands.remember_user"),
            patch("handlers.commands.fetch_model", new=AsyncMock(return_value=model)),
            patch(
                "handlers.commands.set_model_name",
                return_value="gemini-test",
            ) as set_model_name,
            patch("handlers.commands.model_command", new=AsyncMock()),
        ):
            await _change_model_flow(
                update,
                context,
                "gemini-test",
            )

        set_model_name.assert_called_once_with("gemini-test")
        self.assertNotIn(MODEL_CHANGE_PENDING, context.user_data)
        self.assertIn("Model changed to gemini-test", message.replies[0][0])


class ModelSettingsTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.original_env_path = model_settings.ENV_PATH
        self.original_model = model_settings.get_model_name()
        model_settings.ENV_PATH = Path(self.temp_dir.name) / ".env"

    def tearDown(self):
        model_settings.ENV_PATH = self.original_env_path
        model_settings._current_model = self.original_model
        self.temp_dir.cleanup()

    def test_model_name_is_validated_and_saved(self):
        saved = model_settings.set_model_name("gemini-3.5-flash-lite")

        self.assertEqual(saved, "gemini-3.5-flash-lite")
        self.assertEqual(model_settings.get_model_name(), "gemini-3.5-flash-lite")
        self.assertIn(
            "GEMINI_MODEL=gemini-3.5-flash-lite",
            model_settings.ENV_PATH.read_text(),
        )

    def test_invalid_model_name_is_rejected(self):
        with self.assertRaises(model_settings.ModelNameError):
            model_settings.set_model_name("bad model\nINJECTED=value")


class LogRedactionTests(unittest.TestCase):
    def test_credentials_are_removed_from_log_output(self):
        formatter = SecretRedactingFormatter("%(message)s")
        record = logging.LogRecord(
            "test",
            logging.ERROR,
            __file__,
            1,
            "token=%s key=%s",
            (TELEGRAM_BOT_TOKEN, GEMINI_API_KEY),
            None,
        )

        output = formatter.format(record)

        self.assertNotIn(TELEGRAM_BOT_TOKEN, output)
        self.assertNotIn(GEMINI_API_KEY, output)
        self.assertEqual(output, "token=[REDACTED] key=[REDACTED]")

    def test_credentials_are_removed_from_tracebacks(self):
        formatter = SecretRedactingFormatter("%(message)s")
        try:
            raise RuntimeError(f"{TELEGRAM_BOT_TOKEN} {GEMINI_API_KEY}")
        except RuntimeError:
            exc_info = sys.exc_info()

        record = logging.LogRecord(
            "test",
            logging.ERROR,
            __file__,
            1,
            "request failed",
            (),
            exc_info,
        )

        output = formatter.format(record)

        self.assertNotIn(TELEGRAM_BOT_TOKEN, output)
        self.assertNotIn(GEMINI_API_KEY, output)
        self.assertIn("[REDACTED] [REDACTED]", output)


class ModelInformationTests(unittest.IsolatedAsyncioTestCase):
    async def test_api_values_are_used_in_model_output(self):
        model = SimpleNamespace(
            name="models/test-model",
            display_name="Test Display",
            description="Description returned by the API.",
            version="v1",
            input_token_limit=1000,
            output_token_limit=200,
            supported_actions=["generateContent"],
            temperature=1.0,
            max_temperature=2.0,
            top_p=0.95,
            top_k=40,
        )

        with (
            patch(
                "handlers.commands.fetch_configured_model",
                new=AsyncMock(return_value=model),
            ),
            patch(
                "handlers.commands.fetch_available_models",
                new=AsyncMock(return_value=["models/test-model"]),
            ),
        ):
            text = await _model_information_text()

        self.assertIn("Description returned by the API.", text)
        self.assertIn("*Input token limit:* 1000", text)
        self.assertIn("models/test-model", text)


class AssistantUtilityTests(unittest.TestCase):
    def test_calculator_evaluates_math_expressions(self):
        self.assertEqual(evaluate_expression("2 + 3 * 4"), "14")
        self.assertEqual(evaluate_expression("sqrt(144) + 2^3"), "20")
        self.assertEqual(evaluate_expression("round(pi, 2)"), "3.14")

    def test_calculator_rejects_unsafe_or_invalid_inputs(self):
        for bad_expr in ("", "1 / 0", "__import__('os')", "2 ** 5000", "[1, 2]"):
            with self.subTest(expr=bad_expr), self.assertRaises(AssistantInputError):
                evaluate_expression(bad_expr)

    def test_reminder_parser_supports_compound_durations(self):
        delta, formatted, message = parse_reminder_input("1h30m Submit report")
        self.assertEqual(int(delta.total_seconds()), 5400)
        self.assertEqual(formatted, "1h 30m")
        self.assertEqual(message, "Submit report")

    def test_reminder_parser_rejects_invalid_inputs(self):
        for bad_input in ("10m", "soon Drink water", "0m Zero", "40d Too far"):
            with self.subTest(raw=bad_input), self.assertRaises(AssistantInputError):
                parse_reminder_input(bad_input)


class AssistantStorageTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.original_path = database.DATABASE_PATH
        database.DATABASE_PATH = Path(self.temp_dir.name) / "assistant_test.db"
        database.init_db()

    def tearDown(self):
        database.DATABASE_PATH = self.original_path
        self.temp_dir.cleanup()

    def test_conversation_history_trims_and_clears(self):
        for i in range(4):
            database.add_conversation_turn(7, f"q{i}", f"a{i}", max_messages=4)

        history = database.get_conversation_history(7, limit=10)
        self.assertEqual(
            history,
            [("user", "q2"), ("model", "a2"), ("user", "q3"), ("model", "a3")],
        )
        self.assertEqual(database.clear_conversation_history(7), 4)
        self.assertEqual(database.get_conversation_history(7), [])

    def test_todos_notes_reminders_and_stats_lifecycle(self):
        todo_id = database.add_todo(9, "Buy milk")
        self.assertEqual(len(database.list_todos(9)), 1)
        self.assertTrue(database.toggle_todo(9, todo_id))
        self.assertEqual(database.clear_completed_todos(9), 1)
        self.assertEqual(database.list_todos(9), [])

        note_id = database.add_note(9, "Meeting at 4pm")
        self.assertEqual(len(database.list_notes(9)), 1)
        self.assertTrue(database.delete_note(9, note_id))

        reminder_id = database.add_reminder(9, 100, "Stretch", "2020-01-01T00:00:00+00:00")
        due = database.get_due_reminders("2020-01-01T00:00:01+00:00")
        self.assertEqual([r["id"] for r in due], [reminder_id])
        self.assertTrue(database.delete_reminder(9, reminder_id))

        stats = database.get_user_stats(9)
        self.assertEqual(stats["open_todos"], 0)
        self.assertEqual(stats["notes"], 0)
        self.assertEqual(stats["pending_reminders"], 0)


class AssistantHandlerTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.original_path = database.DATABASE_PATH
        database.DATABASE_PATH = Path(self.temp_dir.name) / "handler_test.db"
        database.init_db()
        self.message = FakeMessage()
        self.user = SimpleNamespace(id=55, username="alice", first_name="Alice")
        self.chat = SimpleNamespace(id=55)
        self.context = SimpleNamespace(args=[], user_data={})

    async def asyncTearDown(self):
        database.DATABASE_PATH = self.original_path
        self.temp_dir.cleanup()

    def _make_update(self):
        return SimpleNamespace(
            effective_message=self.message,
            effective_user=self.user,
            effective_chat=self.chat,
        )

    async def test_todo_note_remind_and_calc_commands(self):
        update = self._make_update()

        self.context.args = ["add", "Read", "docs"]
        await todo_command(update, self.context)
        self.assertIn("Read docs", self.message.replies[-1][0])

        self.context.args = ["Remember", "keys"]
        await note_command(update, self.context)
        self.assertIn("Remember keys", self.message.replies[-1][0])

        self.context.args = ["10m", "Take", "break"]
        await remind_command(update, self.context)
        self.assertIn("10m", self.message.replies[-1][0])
        self.assertIn("Take break", self.message.replies[-1][0])

        self.context.args = ["(4", "+", "6)", "*", "3"]
        await calc_command(update, self.context)
        self.assertIn("<b>30</b>", self.message.replies[-1][0])

        self.context.args = []
        await stats_command(update, self.context)
        self.assertIn("Open tasks: <b>1</b>", self.message.replies[-1][0])
        self.assertIn("Active reminders: <b>1</b>", self.message.replies[-1][0])
        self.assertIn("Saved notes: <b>1</b>", self.message.replies[-1][0])

    async def test_todo_and_context_callbacks(self):
        todo_id = database.add_todo(55, "Write tests")
        database.add_conversation_turn(55, "hi", "hello")

        query = FakeQuery(f"todo:toggle:{todo_id}")
        update = SimpleNamespace(
            callback_query=query,
            effective_user=self.user,
            effective_message=self.message,
        )
        await handle_callback(update, self.context)
        self.assertIn("Marked done!", query.answers[0][0])
        self.assertTrue(database.list_todos(55)[0]["is_done"])

        clear_query = FakeQuery("context:clear")
        await handle_callback(
            SimpleNamespace(
                callback_query=clear_query,
                effective_user=self.user,
                effective_message=self.message,
            ),
            self.context,
        )
        self.assertEqual(database.get_conversation_history(55), [])

    async def test_conversation_context_is_passed_and_reset(self):
        update = self._make_update()
        with (
            patch("handlers.commands.send_typing", new=AsyncMock()),
            patch(
                "handlers.commands.answer_question",
                new=AsyncMock(side_effect=["Capital is Paris.", "Its population is ~2M."]),
            ) as mock_answer,
        ):
            await _answer_question_flow(update, "What is the capital of France?")
            await _answer_question_flow(update, "What is its population?")

        self.assertEqual(mock_answer.await_args_list[0].kwargs["history"], [])
        self.assertEqual(
            mock_answer.await_args_list[1].kwargs["history"],
            [
                ("user", "What is the capital of France?"),
                ("model", "Capital is Paris."),
            ],
        )

        await reset_command(update, self.context)
        self.assertEqual(database.get_conversation_history(55), [])

    async def test_summarize_prompt_and_due_reminder_worker(self):
        update = self._make_update()
        self.context.args = []
        await summarize_command(update, self.context)
        self.assertEqual(self.context.user_data["pending_action"], "summarize")

        database.add_reminder(55, 55, "Call home", "2020-01-01T00:00:00+00:00")
        bot = SimpleNamespace(send_message=AsyncMock())
        delivered = await process_due_reminders(bot)
        self.assertEqual(delivered, 1)
        bot.send_message.assert_awaited_once()
        self.assertEqual(database.list_pending_reminders(55), [])

    def test_build_contents_includes_history_and_concurrent_updates(self):
        contents = _build_contents("Follow up", [("user", "Hi"), ("model", "Hello")])
        self.assertEqual(len(contents), 3)
        self.assertEqual(contents[0].role, "user")
        self.assertEqual(contents[1].role, "model")
        self.assertEqual(contents[2].parts[0].text, "Follow up")

        app = build_application()
        self.assertTrue(app.concurrent_updates)


class FakeTelegramFile:
    def __init__(self, payload: bytes):
        self.payload = payload

    async def download_as_bytearray(self):
        return bytearray(self.payload)


class FileHandlerTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.original_path = database.DATABASE_PATH
        database.DATABASE_PATH = Path(self.temp_dir.name) / "files_test.db"
        database.init_db()
        self.message = FakeMessage()
        self.user = SimpleNamespace(id=77, username="bob", first_name="Bob")
        self.chat = SimpleNamespace(id=77)
        self.context = SimpleNamespace(args=[], user_data={})

    async def asyncTearDown(self):
        database.DATABASE_PATH = self.original_path
        self.temp_dir.cleanup()

    def _make_update(self, **msg_fields):
        for key, value in msg_fields.items():
            setattr(self.message, key, value)
        return SimpleNamespace(
            effective_message=self.message,
            effective_user=self.user,
            effective_chat=self.chat,
        )

    def test_decode_text_file_handles_utf8_and_rejects_binary(self):
        self.assertEqual(
            decode_text_file("script.py", "text/x-python", b"print('hi')"),
            "print('hi')",
        )
        self.assertIsNone(
            decode_text_file("archive.zip", "application/zip", b"PK\x03\x04\x00")
        )

    async def test_python_file_upload_triggers_analysis_and_saves_context(self):
        doc = SimpleNamespace(
            file_name="hello.py",
            mime_type="text/x-python",
            file_size=12,
            get_file=AsyncMock(return_value=FakeTelegramFile(b"print(1 + 1)")),
        )
        update = self._make_update(document=doc, caption="Explain this script")

        with (
            patch("handlers.commands.send_typing", new=AsyncMock()),
            patch(
                "handlers.files.analyze_text_file",
                new=AsyncMock(return_value="This prints 2."),
            ) as mock_analyze,
        ):
            await document_message_handler(update, self.context)

        mock_analyze.assert_awaited_once()
        self.assertEqual(mock_analyze.await_args.args[0], "hello.py")
        self.assertEqual(mock_analyze.await_args.args[1], "print(1 + 1)")
        self.assertIn("This prints 2.", self.message.replies[-1][0])
        self.assertEqual(len(database.get_conversation_history(77)), 2)

    async def test_pdf_file_upload_uses_binary_analysis(self):
        doc = SimpleNamespace(
            file_name="notes.pdf",
            mime_type="application/pdf",
            file_size=10,
            get_file=AsyncMock(return_value=FakeTelegramFile(b"%PDF-1.4...")),
        )
        self.context.user_data["pending_action"] = "summarize"
        update = self._make_update(document=doc, caption=None)

        with (
            patch("handlers.commands.send_typing", new=AsyncMock()),
            patch(
                "handlers.files.analyze_file_bytes",
                new=AsyncMock(return_value="PDF summary here."),
            ) as mock_binary,
        ):
            await document_message_handler(update, self.context)

        mock_binary.assert_awaited_once()
        self.assertIn("PDF summary here.", self.message.replies[-1][0])

    async def test_oversized_and_unsupported_files_reply_clearly(self):
        big_doc = SimpleNamespace(
            file_name="big.py",
            mime_type="text/x-python",
            file_size=MAX_FILE_BYTES + 1,
        )
        await document_message_handler(
            self._make_update(document=big_doc, caption=None),
            self.context,
        )
        self.assertIn("too large", self.message.replies[-1][0])

        bin_doc = SimpleNamespace(
            file_name="program.exe",
            mime_type="application/x-msdownload",
            file_size=10,
            get_file=AsyncMock(return_value=FakeTelegramFile(b"MZ\x90\x00\x03\x00")),
        )
        await document_message_handler(
            self._make_update(document=bin_doc, caption=None),
            self.context,
        )
        self.assertIn("could not extract readable content", self.message.replies[-1][0])

    async def test_docx_xlsx_pptx_ipynb_sqlite_zip_and_audio_are_analyzed(self):
        import io
        import zipfile

        # Build a realistic .docx in memory
        docx_buf = io.BytesIO()
        with zipfile.ZipFile(docx_buf, "w") as zf:
            zf.writestr(
                "word/document.xml",
                '<?xml version="1.0" encoding="UTF-8"?>'
                '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
                "<w:body><w:p><w:r><w:t>Quarterly Report Summary</w:t></w:r></w:p>"
                "<w:p><w:r><w:t>Revenue grew 25%.</w:t></w:r></w:p></w:body></w:document>",
            )

        docx_bytes = docx_buf.getvalue()
        extracted_docx = extract_document_text(
            "Report1.docx",
            "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            docx_bytes,
        )
        self.assertEqual(extracted_docx, "Quarterly Report Summary\nRevenue grew 25%.")

        # Test Report1.docx end-to-end through document_message_handler
        docx_doc = SimpleNamespace(
            file_name="Report1.docx",
            mime_type="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            file_size=len(docx_bytes),
            get_file=AsyncMock(return_value=FakeTelegramFile(docx_bytes)),
        )
        with (
            patch("handlers.commands.send_typing", new=AsyncMock()),
            patch(
                "handlers.files.analyze_text_file",
                new=AsyncMock(return_value="Report1 shows 25% revenue growth."),
            ) as mock_text_ai,
        ):
            await document_message_handler(
                self._make_update(document=docx_doc, caption="Summarize"),
                self.context,
            )
        mock_text_ai.assert_awaited_once()
        self.assertIn("Quarterly Report Summary", mock_text_ai.await_args.args[1])
        self.assertIn("25% revenue growth", self.message.replies[-1][0])

        # Build .xlsx in memory
        xlsx_buf = io.BytesIO()
        with zipfile.ZipFile(xlsx_buf, "w") as zf:
            zf.writestr(
                "xl/sharedStrings.xml",
                '<?xml version="1.0" encoding="UTF-8"?>'
                '<sst xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
                "<si><t>Player</t></si><si><t>Runs</t></si></sst>",
            )
            zf.writestr(
                "xl/worksheets/sheet1.xml",
                '<?xml version="1.0" encoding="UTF-8"?>'
                '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
                '<sheetData><row r="1">'
                '<c r="A1" t="s"><v>0</v></c>'
                '<c r="B1" t="s"><v>1</v></c>'
                '</row><row r="2"><c r="A2" t="inlineStr"><is><t>Kohli</t></is></c>'
                '<c r="B2"><v>100</v></c></row></sheetData></worksheet>',
            )
        xlsx_text = extract_document_text("scores.xlsx", None, xlsx_buf.getvalue())
        self.assertIn("Player\tRuns", xlsx_text)
        self.assertIn("Kohli\t100", xlsx_text)

        # Build .pptx in memory
        pptx_buf = io.BytesIO()
        with zipfile.ZipFile(pptx_buf, "w") as zf:
            zf.writestr(
                "ppt/slides/slide1.xml",
                '<?xml version="1.0" encoding="UTF-8"?>'
                '<p:sld xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main" '
                'xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main">'
                "<p:cSld><p:spTree><p:sp><p:txBody>"
                "<a:p><a:r><a:t>Welcome Slide</a:t></a:r></a:p>"
                "</p:txBody></p:sp></p:spTree></p:cSld></p:sld>",
            )
        pptx_text = extract_document_text("deck.pptx", None, pptx_buf.getvalue())
        self.assertIn("Slide 1", pptx_text)
        self.assertIn("Welcome Slide", pptx_text)

        # Build .odt, .rtf, .ipynb, .zip
        odt_buf = io.BytesIO()
        with zipfile.ZipFile(odt_buf, "w") as zf:
            zf.writestr(
                "content.xml",
                '<office:document-content xmlns:office="urn:oasis:names:tc:opendocument:xmlns:office:1.0" '
                'xmlns:text="urn:oasis:names:tc:opendocument:xmlns:text:1.0">'
                "<office:body><office:text><text:p>ODT Paragraph</text:p></office:text></office:body>"
                "</office:document-content>",
            )
        self.assertEqual(extract_document_text("doc.odt", None, odt_buf.getvalue()), "ODT Paragraph")

        rtf_bytes = br"{\rtf1\ansi{\fonttbl\f0 Arial;}Hello RTF\par Second line}"
        self.assertIn("Hello RTF", extract_document_text("note.rtf", None, rtf_bytes))

        ipynb_bytes = (
            b'{"cells": [{"cell_type": "markdown", "source": ["# Title"]}, '
            b'{"cell_type": "code", "source": ["x = 42\\n", "print(x)"]}]}'
        )
        ipynb_text = extract_document_text("lab.ipynb", None, ipynb_bytes)
        self.assertIn("# Title", ipynb_text)
        self.assertIn("print(x)", ipynb_text)

        zip_buf = io.BytesIO()
        with zipfile.ZipFile(zip_buf, "w") as zf:
            zf.writestr("main.py", "def add(a, b): return a + b")
        zip_text = extract_document_text("bundle.zip", "application/zip", zip_buf.getvalue())
        self.assertIn("main.py", zip_text)
        self.assertIn("def add(a, b)", zip_text)

        # Voice / audio message handling
        voice = SimpleNamespace(file_size=50, get_file=AsyncMock(return_value=FakeTelegramFile(b"OggS")))
        with (
            patch("handlers.commands.send_typing", new=AsyncMock()),
            patch("handlers.files.analyze_file_bytes", new=AsyncMock(return_value="Audio summary.")),
        ):
            await audio_message_handler(self._make_update(voice=voice, audio=None, caption=None), self.context)
        self.assertIn("Audio summary.", self.message.replies[-1][0])

    async def test_photo_and_unsupported_message_handlers_respond(self):
        photo = SimpleNamespace(
            file_size=100,
            get_file=AsyncMock(return_value=FakeTelegramFile(b"\xff\xd8\xff")),
        )
        update = self._make_update(photo=[photo], caption="What is in this photo?")

        with (
            patch("handlers.commands.send_typing", new=AsyncMock()),
            patch(
                "handlers.files.analyze_file_bytes",
                new=AsyncMock(return_value="It shows a terminal."),
            ),
        ):
            await photo_message_handler(update, self.context)

        self.assertIn("It shows a terminal.", self.message.replies[-1][0])

        await unsupported_message_handler(self._make_update(), self.context)
        self.assertIn("can't process that message type yet", self.message.replies[-1][0])


class CricketPlayerRecognitionTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.original_path = database.DATABASE_PATH
        database.DATABASE_PATH = Path(self.temp_dir.name) / "player_test.db"
        database.init_db()
        self.message = FakeMessage()
        self.user = SimpleNamespace(id=88, username="fan", first_name="Fan")
        self.chat = SimpleNamespace(id=88)
        self.context = SimpleNamespace(args=[], user_data={})

    async def asyncTearDown(self):
        database.DATABASE_PATH = self.original_path
        self.temp_dir.cleanup()

    def _make_update(self, **msg_fields):
        for key, value in msg_fields.items():
            setattr(self.message, key, value)
        return SimpleNamespace(
            effective_message=self.message,
            effective_user=self.user,
            effective_chat=self.chat,
        )

    def test_decode_image_rejects_invalid_bytes(self):
        with self.assertRaises(FaceEngineError):
            decode_image(b"not-an-image")

    def test_classify_embedding_identifies_known_and_rejects_unknown(self):
        import numpy as np

        class DummyClf:
            def predict_proba(self, X):
                if float(X[0][0]) > 0.7:
                    return np.array([[0.92, 0.08]])
                return np.array([[0.52, 0.48]])

        e1 = np.zeros(128, dtype=np.float32)
        e1[0] = 1.0
        e2 = np.zeros(128, dtype=np.float32)
        e2[1] = 1.0
        e_unknown = np.zeros(128, dtype=np.float32)
        e_unknown[2] = 1.0

        bundle = {
            "classifier": DummyClf(),
            "class_names": ["Virat Kohli", "Rohit Sharma"],
            "class_embeddings": {"Virat Kohli": np.array([e1]), "Rohit Sharma": np.array([e2])},
            "class_centroids": {"Virat Kohli": e1, "Rohit Sharma": e2},
            "cosine_threshold": 0.40,
            "prob_threshold": 0.40,
        }

        name, _, conf, _, is_known = classify_embedding(e1, bundle)
        self.assertTrue(is_known)
        self.assertEqual(name, "Virat Kohli")
        self.assertGreater(conf, 80.0)

        unk_name, _, _, _, unk_known = classify_embedding(e_unknown, bundle)
        self.assertFalse(unk_known)
        self.assertEqual(unk_name, "Unknown Player")

    def test_real_trained_model_predicts_player_and_rejects_unknown(self):
        kohli_sample = Path("data/cricket_players/Virat Kohli/01.jpg")
        unknown_sample = Path("data/unknown_controls/unknown_01.jpg")
        if not kohli_sample.exists() or not unknown_sample.exists():
            self.skipTest("Trained portrait samples not present")

        res_known = identify_players(kohli_sample.read_bytes())
        self.assertGreaterEqual(res_known.face_count, 1)
        self.assertTrue(res_known.predictions[0].is_known)
        self.assertEqual(res_known.predictions[0].player_name, "Virat Kohli")
        self.assertIsNotNone(res_known.annotated_image)

        res_unknown = identify_players(unknown_sample.read_bytes())
        self.assertGreaterEqual(res_unknown.face_count, 1)
        self.assertFalse(res_unknown.predictions[0].is_known)
        self.assertEqual(res_unknown.predictions[0].player_name, "Unknown Player")

    async def test_player_and_players_commands_and_photo_flow(self):
        update = self._make_update()
        await player_command(update, self.context)
        self.assertEqual(self.context.user_data["pending_action"], "player_id")
        self.assertIn("Indian Cricket Player", self.message.replies[-1][0])

        await players_command(update, self.context)
        self.assertIn("Trained Indian Cricket Players", self.message.replies[-1][0])

        photo = SimpleNamespace(
            file_size=100,
            get_file=AsyncMock(return_value=FakeTelegramFile(b"\xff\xd8\xff")),
        )
        self.context.user_data["pending_action"] = "player_id"
        mock_result = PlayerIdentificationResult(
            face_count=1,
            predictions=[
                FacePrediction(
                    bbox=(10.0, 10.0, 100.0, 100.0),
                    player_name="MS Dhoni",
                    best_candidate="MS Dhoni",
                    confidence=96.4,
                    cosine_similarity=0.81,
                    is_known=True,
                )
            ],
            annotated_image=b"fake-jpg-bytes",
            model_name="LogisticRegression",
        )
        with (
            patch("handlers.files.send_typing", new=AsyncMock()),
            patch(
                "handlers.files.identify_players_with_ai",
                new=AsyncMock(return_value=mock_result),
            ),
        ):
            await photo_message_handler(
                self._make_update(photo=[photo], caption=None),
                self.context,
            )

        self.assertEqual(len(self.message.photos), 1)
        caption = self.message.photos[0][1]["caption"]
        self.assertIn("MS Dhoni", caption)
        self.assertIn("96.4%", caption)

        # Also test no-face handling when user explicitly requested /player
        self.context.user_data["pending_action"] = "player_id"
        no_face_result = PlayerIdentificationResult(
            face_count=0,
            predictions=[],
            annotated_image=None,
            model_name="LogisticRegression",
        )
        with patch(
            "handlers.files.identify_players_with_ai",
            new=AsyncMock(return_value=no_face_result),
        ):
            with patch("handlers.files.send_typing", new=AsyncMock()):
                await photo_message_handler(
                    self._make_update(photo=[photo], caption=None),
                    self.context,
                )
        self.assertIn("No face was detected", self.message.replies[-1][0])

    async def test_hybrid_ml_and_ai_analytics_merging_and_parsing(self):
        parsed = parse_player_analytics(
            '{"is_indian_cricketer": true, "player_name": "Suryakumar Yadav", '
            '"confidence": 92, "role": "Middle-order Batsman", '
            '"style": "Right-handed bat", '
            '"analytics_summary": "360-degree T20 specialist with high strike rate."}'
        )
        self.assertTrue(parsed["is_indian_cricketer"])
        self.assertEqual(parsed["player_name"], "Suryakumar Yadav")

        # Out-of-dataset cricketer rescued by AI Vision + Analytics
        ml_unknown = FacePrediction(
            bbox=(0.0, 0.0, 50.0, 50.0),
            player_name="Unknown Player",
            best_candidate="Shubman Gill",
            confidence=29.0,
            cosine_similarity=0.31,
            is_known=False,
        )
        merged = merge_ml_and_ai_prediction(ml_unknown, parsed)
        self.assertTrue(merged.is_known)
        self.assertEqual(merged.player_name, "Suryakumar Yadav")
        self.assertEqual(merged.confidence, 92.0)
        self.assertEqual(merged.role, "Middle-order Batsman")
        self.assertIn("T20 specialist", merged.analytics_summary)

        # Non-cricketer remains Unknown Player
        non_cricket = parse_player_analytics(
            '{"is_indian_cricketer": false, "player_name": "Lionel Messi", '
            '"confidence": 95, "role": "", "style": "", '
            '"analytics_summary": "Not an Indian cricket player."}'
        )
        still_unknown = merge_ml_and_ai_prediction(ml_unknown, non_cricket)
        self.assertFalse(still_unknown.is_known)
        self.assertEqual(still_unknown.player_name, "Unknown Player")

        # End-to-end identify_players_with_ai with mocked Gemini on real portrait
        kohli_sample = Path("data/cricket_players/Virat Kohli/01.jpg")
        if kohli_sample.exists():
            ai_kohli = {
                "is_indian_cricketer": True,
                "player_name": "Virat Kohli",
                "confidence": 97,
                "role": "Top-order Batsman",
                "style": "Right-handed bat",
                "analytics_summary": "Elite chase master across all formats.",
            }
            with patch(
                "services.player_classifier.analyze_cricket_player_with_ai",
                new=AsyncMock(return_value=ai_kohli),
            ):
                res = await identify_players_with_ai(kohli_sample.read_bytes())
            self.assertEqual(res.face_count, 1)
            self.assertTrue(res.predictions[0].is_known)
            self.assertEqual(res.predictions[0].player_name, "Virat Kohli")
            self.assertEqual(res.predictions[0].role, "Top-order Batsman")
            self.assertIn("chase master", res.predictions[0].analytics_summary)


class TelegramFormatterTests(unittest.TestCase):
    def test_markdown_to_telegram_html_renders_rich_elements_and_escapes_safely(self):
        raw = (
            "## Summary\n"
            "Use **bold**, *also bold*, and `snake_case_var` with a < b.\n"
            "- First bullet\n"
            "1. First step\n"
            "> Key insight here\n"
            "```python\n"
            "if a < b:\n"
            "    print('ok')\n"
            "```"
        )
        rendered = markdown_to_telegram_html(raw)
        self.assertIn("<b><u>Summary</u></b>", rendered)
        self.assertIn("<b>bold</b>", rendered)
        self.assertIn("<b>also bold</b>", rendered)
        self.assertIn("<code>snake_case_var</code>", rendered)
        self.assertIn("a &lt; b", rendered)
        self.assertIn("• First bullet", rendered)
        self.assertIn("<b>1.</b> First step", rendered)
        self.assertIn("<blockquote>Key insight here</blockquote>", rendered)
        self.assertIn('<pre><code class="language-python">', rendered)
        self.assertIn("if a &lt; b:", rendered)

    def test_split_markdown_safely_keeps_code_fences_balanced(self):
        long_code = "```python\n" + "\n".join(f"x_{i} = {i}" for i in range(40)) + "\n```"
        chunks = split_markdown_safely(long_code, limit=120)
        self.assertGreater(len(chunks), 1)
        for chunk in chunks:
            self.assertTrue(chunk.startswith("```python\n"))
            self.assertTrue(chunk.endswith("```"))
