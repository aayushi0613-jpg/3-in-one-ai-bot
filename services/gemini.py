"""Gemini API calls and response parsing."""

import json
import logging
from typing import Any

from google import genai
from google.genai import types

from config import GEMINI_API_KEY
from services.model_settings import get_model_name

logger = logging.getLogger(__name__)

_client = genai.Client(api_key=GEMINI_API_KEY)

SYSTEM_INSTRUCTION = """
You are an intelligent, friendly personal AI assistant and Python tutor on Telegram.
Help users with:
1. General knowledge, everyday questions, productivity, document analysis, and writing.
2. Python programming questions, debugging error tracebacks, and writing clean Python 3 code.

Use recent conversation context when provided so follow-up questions feel natural.
Write with clean, visually polished Telegram-friendly formatting:
- Start with a clear bold title or concise 1-2 line direct answer.
- Use short scannable sections with **bold headings** and bullet points (`- `).
- Use `> ` blockquotes for key takeaways, tips, or warnings.
- Wrap short identifiers/commands in `backticks` and multi-line code in fenced blocks with language tags (```python).
- Keep paragraphs short (2-3 lines max) and avoid Markdown tables.
""".strip()

QUIZ_SCHEMA = {
    "type": "object",
    "properties": {
        "question": {"type": "string"},
        "options": {
            "type": "array",
            "items": {"type": "string"},
            "minItems": 4,
            "maxItems": 4,
        },
        "correct_index": {"type": "integer", "minimum": 0, "maximum": 3},
        "explanation": {"type": "string"},
    },
    "required": ["question", "options", "correct_index", "explanation"],
}

PLAYER_ANALYTICS_SCHEMA = {
    "type": "object",
    "properties": {
        "is_indian_cricketer": {"type": "boolean"},
        "player_name": {"type": "string"},
        "confidence": {"type": "integer", "minimum": 0, "maximum": 100},
        "role": {"type": "string"},
        "style": {"type": "string"},
        "analytics_summary": {"type": "string"},
    },
    "required": [
        "is_indian_cricketer",
        "player_name",
        "confidence",
        "role",
        "style",
        "analytics_summary",
    ],
}


class GeminiError(Exception):
    """A safe, user-facing Gemini error."""


def _make_config(
    temperature: float,
    response_mime_type: str | None = None,
    response_schema: dict[str, Any] | None = None,
) -> types.GenerateContentConfig:
    config = types.GenerateContentConfig(
        system_instruction=SYSTEM_INSTRUCTION,
        temperature=temperature,
        max_output_tokens=2400,
    )
    if response_mime_type:
        config.response_mime_type = response_mime_type
    if response_schema:
        config.response_schema = response_schema
    return config


def _build_contents(
    prompt: str,
    history: list[tuple[str, str]] | None = None,
    extra_parts: list[types.Part] | None = None,
) -> str | list[types.Content]:
    """Build single-turn text or multi-turn Content objects for Gemini."""
    if not history and not extra_parts:
        return prompt

    contents = [
        types.Content(
            role="model" if role == "model" else "user",
            parts=[types.Part.from_text(text=content)],
        )
        for role, content in (history or [])
        if content.strip()
    ]
    user_parts: list[types.Part] = list(extra_parts or [])
    user_parts.append(types.Part.from_text(text=prompt))
    contents.append(types.Content(role="user", parts=user_parts))
    return contents


async def _generate_contents(
    contents: str | list[types.Content],
    temperature: float = 0.4,
    response_mime_type: str | None = None,
    response_schema: dict[str, Any] | None = None,
) -> str:
    """Send contents to Gemini with shared error handling."""
    try:
        response = await _client.aio.models.generate_content(
            model=get_model_name(),
            contents=contents,
            config=_make_config(temperature, response_mime_type, response_schema),
        )
        text = response.text or ""
    except Exception as error:
        logger.error("Gemini request failed: %s", type(error).__name__)
        raise GeminiError(
            "Gemini could not process that request. Please try again in a moment."
        ) from error

    if not text.strip():
        raise GeminiError(
            "Gemini returned an empty response. Try rephrasing your request."
        )
    return text.strip()


async def _generate(
    prompt: str,
    temperature: float = 0.4,
    response_mime_type: str | None = None,
    response_schema: dict[str, Any] | None = None,
    history: list[tuple[str, str]] | None = None,
) -> str:
    """Send a prompt (optionally with conversation history) to Gemini."""
    return await _generate_contents(
        _build_contents(prompt, history),
        temperature=temperature,
        response_mime_type=response_mime_type,
        response_schema=response_schema,
    )


async def analyze_text_file(
    filename: str,
    content: str,
    prompt: str,
    history: list[tuple[str, str]] | None = None,
) -> str:
    """Analyze or answer questions about a text or source code file."""
    full_prompt = (
        f"The user uploaded a file named `{filename}`.\n"
        f"Request: {prompt}\n\n"
        f"File contents:\n```\n{content}\n```"
    )
    return await _generate(full_prompt, temperature=0.3, history=history)


async def analyze_file_bytes(
    data: bytes,
    mime_type: str,
    filename: str,
    prompt: str,
    history: list[tuple[str, str]] | None = None,
) -> str:
    """Analyze a binary file (such as a PDF or image) using Gemini."""
    file_part = types.Part.from_bytes(data=data, mime_type=mime_type)
    full_prompt = f"The user uploaded `{filename}` ({mime_type}).\nRequest: {prompt}"
    contents = _build_contents(full_prompt, history=history, extra_parts=[file_part])
    return await _generate_contents(contents, temperature=0.3)


def parse_player_analytics(raw_response: str) -> dict[str, Any]:
    """Parse and validate structured cricket player analytics JSON from Gemini."""
    text = raw_response.strip()
    if text.startswith("```"):
        text = text.split("\n", 1)[-1]
        if text.endswith("```"):
            text = text[:-3].strip()

    first_brace = text.find("{")
    last_brace = text.rfind("}")
    if first_brace != -1 and last_brace > first_brace:
        text = text[first_brace : last_brace + 1]

    try:
        data = json.loads(text)
    except json.JSONDecodeError as error:
        raise GeminiError("Invalid AI analytics JSON response.") from error

    if not isinstance(data, dict):
        raise GeminiError("Invalid AI analytics payload.")

    is_cricketer = bool(data.get("is_indian_cricketer", False))
    player_name = str(data.get("player_name", "")).strip() or "Unknown Player"
    raw_conf = data.get("confidence", 0)
    confidence = (
        max(0, min(100, int(raw_conf)))
        if isinstance(raw_conf, int | float) and not isinstance(raw_conf, bool)
        else 0
    )

    return {
        "is_indian_cricketer": is_cricketer,
        "player_name": player_name if is_cricketer else "Unknown Player",
        "confidence": confidence,
        "role": str(data.get("role", "")).strip(),
        "style": str(data.get("style", "")).strip(),
        "analytics_summary": str(data.get("analytics_summary", "")).strip(),
    }


async def analyze_cricket_player_with_ai(
    image_bytes: bytes,
    mime_type: str = "image/jpeg",
    ml_hint: str | None = None,
) -> dict[str, Any]:
    """Identify an Indian cricket player and return structured AI cricket analytics."""
    hint_line = (
        f"Local ML classifier hint (may be wrong or Unknown): {ml_hint}.\n"
        if ml_hint
        else ""
    )
    prompt = (
        "Examine the primary person visible in this image.\n"
        f"{hint_line}"
        "Determine whether this person is a recognizable Indian cricket player "
        "(past or present, men's or women's Indian cricket team).\n"
        "Return JSON with:\n"
        "- is_indian_cricketer: true ONLY if you recognize them as an Indian cricket player, else false.\n"
        "- player_name: exact full name of the Indian cricket player, or 'Unknown Player' if not.\n"
        "- confidence: integer 0-100 representing your visual identification confidence.\n"
        "- role: cricket role (e.g. 'Top-order Batsman', 'Fast Bowler', 'All-rounder', 'Wicketkeeper-Batsman'), or '' if unknown.\n"
        "- style: batting/bowling style (e.g. 'Right-handed bat • Right-arm fast'), or '' if unknown.\n"
        "- analytics_summary: 2 concise sentences of AI cricket analytics covering their playing profile, "
        "key strengths/impact, and visual jersey/context cues if any (keep under 280 chars; if unknown, briefly explain why)."
    )
    image_part = types.Part.from_bytes(data=image_bytes, mime_type=mime_type)
    contents = _build_contents(prompt, extra_parts=[image_part])
    raw = await _generate_contents(
        contents,
        temperature=0.2,
        response_mime_type="application/json",
        response_schema=PLAYER_ANALYTICS_SCHEMA,
    )
    return parse_player_analytics(raw)


async def answer_question(
    question: str,
    history: list[tuple[str, str]] | None = None,
) -> str:
    """Answer a general knowledge or Python question, using conversation context."""
    return await _generate(question, history=history)


async def summarize_text(text: str) -> str:
    """Summarize user-provided text into key takeaways and bullet points."""
    return await _generate(
        "Summarize the following text clearly and concisely for quick reading. "
        "Include a 1-sentence *Summary* followed by 3 to 5 bullet *Key Points*.\n\n"
        f"{text}",
        temperature=0.3,
    )


async def explain_concept(concept: str) -> str:
    """Explain a Python concept with a beginner-friendly example."""
    return await _generate(
        "Explain this Python concept to a beginner. Include a short definition, "
        "a small example, one common mistake, and a tiny practice exercise.\n\n"
        f"Concept: {concept}"
    )


async def generate_code(task: str) -> str:
    """Generate beginner-friendly Python code for a task."""
    return await _generate(
        "Write clean, beginner-friendly Python 3 code for this task. "
        "Include a brief explanation, the complete code, and an example run.\n\n"
        f"Task: {task}",
        temperature=0.3,
    )


async def generate_topics() -> str:
    """Return a concise list of Python learning topics."""
    return await _generate(
        "List 10 beginner-friendly Python learning topics in a sensible learning "
        "order. For each topic, add one short sentence about what it covers. "
        "Use a numbered list and keep the whole answer concise.",
        temperature=0.5,
    )


async def generate_quiz(topic: str) -> dict[str, Any]:
    """Generate one multiple-choice quiz question and validate its shape."""
    raw_response = await _generate(
        "Create one beginner-friendly multiple-choice Python quiz question about "
        f"the topic '{topic}'.\n"
        "Return JSON with exactly these fields: question, options, correct_index, "
        "explanation. Provide exactly four distinct options. correct_index must be "
        "the zero-based index of the correct option. The explanation should say why "
        "the answer is correct. Keep the question under 200 characters, each option "
        "under 40 characters, and the explanation under 300 characters.",
        temperature=0.7,
        response_mime_type="application/json",
        response_schema=QUIZ_SCHEMA,
    )
    return parse_quiz(raw_response)


def parse_quiz(raw_response: str) -> dict[str, Any]:
    """Parse and validate the quiz JSON returned by Gemini."""
    text = raw_response.strip()

    if text.startswith("```"):
        text = text.split("\n", 1)[-1]
        if text.endswith("```"):
            text = text[:-3].strip()

    first_brace = text.find("{")
    last_brace = text.rfind("}")
    if first_brace != -1 and last_brace > first_brace:
        text = text[first_brace : last_brace + 1]

    try:
        quiz = json.loads(text)
    except json.JSONDecodeError as error:
        raise GeminiError(
            "The quiz response was not valid. Please try again."
        ) from error

    if not isinstance(quiz, dict):
        raise GeminiError("The quiz response was not valid. Please try again.")

    question = quiz.get("question")
    options = quiz.get("options")
    correct_index = quiz.get("correct_index")
    explanation = quiz.get("explanation", "")

    options_are_valid = (
        isinstance(options, list)
        and len(options) == 4
        and all(isinstance(option, str) and option.strip() for option in options)
    )
    index_is_valid = (
        isinstance(correct_index, int)
        and not isinstance(correct_index, bool)
        and 0 <= correct_index < 4
    )

    if not isinstance(question, str) or not question.strip():
        raise GeminiError("The quiz response was not valid. Please try again.")
    if not options_are_valid or not index_is_valid:
        raise GeminiError("The quiz response was not valid. Please try again.")

    return {
        "question": question.strip(),
        "options": [option.strip() for option in options],
        "correct_index": correct_index,
        "explanation": explanation.strip() if isinstance(explanation, str) else "",
    }


async def fetch_model(model_name: str) -> types.Model:
    """Fetch details for a specific model from Gemini."""
    try:
        return await _client.aio.models.get(model=model_name)
    except Exception as error:
        logger.error("Gemini model lookup failed: %s", type(error).__name__)
        raise GeminiError("That model could not be loaded from Gemini.") from error


async def fetch_configured_model() -> types.Model:
    """Fetch model details from Gemini using the configured model name."""
    return await fetch_model(get_model_name())


async def fetch_available_models(limit: int = 20) -> list[str]:
    """List model names returned by Gemini that support generateContent."""
    try:
        pager = await _client.aio.models.list(config={"page_size": 50})
        names: list[str] = []

        async for model in pager:
            actions = model.supported_actions or []
            if "generateContent" in actions and model.name:
                names.append(model.name)
            if len(names) >= limit:
                break

        return names
    except Exception as error:
        logger.error("Gemini model list failed: %s", type(error).__name__)
        raise GeminiError("The available model list could not be loaded.") from error


async def close_client() -> None:
    """Release the Gemini HTTP client on shutdown."""
    try:
        await _client.aio.aclose()
    except Exception as error:  # noqa: BLE001 - shutdown must not crash the bot
        logger.error("Gemini client shutdown failed: %s", type(error).__name__)
