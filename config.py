"""Application configuration loaded from the .env file."""

import os
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")


def _required_env(name: str) -> str:
    """Return a required environment variable or fail with a clear message."""
    value = os.getenv(name, "").strip()
    if not value:
        raise RuntimeError(f"Missing required environment variable: {name}")
    return value


def _required_int(name: str) -> int:
    value = _required_env(name)
    try:
        return int(value)
    except ValueError as error:
        raise RuntimeError(f"{name} must be a numeric Telegram user ID") from error


TELEGRAM_BOT_TOKEN = _required_env("TELEGRAM_BOT_TOKEN")
GEMINI_API_KEY = _required_env("GEMINI_API_KEY")
GEMINI_MODEL = _required_env("GEMINI_MODEL")
BOT_NAME = _required_env("BOT_NAME")

_database_path = Path(_required_env("DATABASE_PATH")).expanduser()
DATABASE_PATH = (
    _database_path if _database_path.is_absolute() else BASE_DIR / _database_path
)
ADMIN_ID = _required_int("ADMIN_ID")


def is_admin(user_id: int | None) -> bool:
    """Return whether a Telegram user can change bot settings."""
    return user_id == ADMIN_ID
