"""Runtime Gemini model selection persisted in the local .env file."""

import os
import re

from dotenv import set_key

from config import BASE_DIR, GEMINI_MODEL

ENV_PATH = BASE_DIR / ".env"
MODEL_NAME_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._/-]{0,99}$")

_current_model = GEMINI_MODEL


class ModelNameError(ValueError):
    """Raised when a requested Gemini model name is not valid."""


def get_model_name() -> str:
    """Return the model currently used for AI requests."""
    return _current_model


def normalize_model_name(raw_name: str) -> str:
    """Validate and trim a model name before saving it."""
    name = raw_name.strip()
    if not MODEL_NAME_PATTERN.fullmatch(name):
        raise ModelNameError(
            "Use a model name such as gemini-3.5-flash-lite, without spaces."
        )
    return name


def set_model_name(raw_name: str) -> str:
    """Persist a new model name to .env and apply it immediately."""
    global _current_model

    name = normalize_model_name(raw_name)
    set_key(str(ENV_PATH), "GEMINI_MODEL", name, quote_mode="never")
    _current_model = name
    os.environ["GEMINI_MODEL"] = name
    return name
