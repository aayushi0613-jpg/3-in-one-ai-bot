"""Safe local utility helpers for calculations and reminder parsing."""

import ast
import math
import operator
import re
from datetime import timedelta

_BINARY_OPERATORS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}

_UNARY_OPERATORS = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}

_SAFE_CONSTANTS = {
    "pi": math.pi,
    "e": math.e,
    "tau": math.tau,
}

_SAFE_FUNCTIONS = {
    "abs": abs,
    "round": round,
    "min": min,
    "max": max,
    "pow": pow,
    "sqrt": math.sqrt,
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "log": math.log,
    "log10": math.log10,
    "exp": math.exp,
    "floor": math.floor,
    "ceil": math.ceil,
}

_DURATION_PATTERN = re.compile(r"(?:\d+[smhd])+", re.IGNORECASE)
_DURATION_TOKEN_PATTERN = re.compile(r"(\d+)([smhd])", re.IGNORECASE)
_UNIT_SECONDS = {"s": 1, "m": 60, "h": 3600, "d": 86400}
_MAX_REMINDER_SECONDS = 30 * 86400
_MAX_EXPRESSION_LENGTH = 200


class AssistantInputError(ValueError):
    """Raised when a user provides invalid calculator or reminder input."""


def _eval_ast(node: ast.AST) -> float | int:
    if isinstance(node, ast.Expression):
        return _eval_ast(node.body)

    if isinstance(node, ast.Constant) and isinstance(node.value, int | float):
        if isinstance(node.value, bool):
            raise AssistantInputError("Boolean values are not supported.")
        return node.value

    if isinstance(node, ast.Name):
        if node.id in _SAFE_CONSTANTS:
            return _SAFE_CONSTANTS[node.id]
        raise AssistantInputError(f"Unknown name: {node.id}")

    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPERATORS:
        return _UNARY_OPERATORS[type(node.op)](_eval_ast(node.operand))

    if isinstance(node, ast.BinOp) and type(node.op) in _BINARY_OPERATORS:
        left = _eval_ast(node.left)
        right = _eval_ast(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > 1000:
            raise AssistantInputError("Exponent is too large.")
        return _BINARY_OPERATORS[type(node.op)](left, right)

    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
        func = _SAFE_FUNCTIONS.get(node.func.id)
        if func is None or node.keywords:
            raise AssistantInputError(f"Unsupported function: {node.func.id}")
        args = [_eval_ast(arg) for arg in node.args]
        return func(*args)

    raise AssistantInputError("Unsupported expression.")


def evaluate_expression(expression: str) -> str:
    """Safely evaluate a math expression and return a formatted string."""
    cleaned = expression.strip().replace("^", "**")
    if not cleaned:
        raise AssistantInputError("Please provide a math expression.")
    if len(cleaned) > _MAX_EXPRESSION_LENGTH:
        raise AssistantInputError("Expression is too long.")

    try:
        tree = ast.parse(cleaned, mode="eval")
    except SyntaxError as error:
        raise AssistantInputError("Invalid math syntax.") from error

    try:
        result = _eval_ast(tree)
    except ZeroDivisionError as error:
        raise AssistantInputError("Cannot divide by zero.") from error
    except (ValueError, OverflowError, TypeError) as error:
        raise AssistantInputError("Could not evaluate that expression.") from error

    if isinstance(result, float):
        if math.isnan(result) or math.isinf(result):
            raise AssistantInputError("Result is outside supported numeric bounds.")
        if result.is_integer():
            return str(int(result))
        return f"{result:.10g}"
    return str(result)


def format_duration(total_seconds: int) -> str:
    """Format seconds into a readable duration like '1h 30m'."""
    parts: list[str] = []
    remaining = total_seconds
    for unit, unit_seconds in (("d", 86400), ("h", 3600), ("m", 60), ("s", 1)):
        count, remaining = divmod(remaining, unit_seconds)
        if count:
            parts.append(f"{count}{unit}")
    return " ".join(parts) or "0s"


def parse_reminder_input(raw_text: str) -> tuple[timedelta, str, str]:
    """Parse '<duration> <message>' such as '15m Drink water' or '1h30m Call Alex'."""
    cleaned = raw_text.strip()
    parts = cleaned.split(maxsplit=1)
    if len(parts) < 2:
        raise AssistantInputError(
            "Use format `<time> <message>`, e.g. `10m Stretch` or `1h30m Submit report`."
        )

    duration_raw, message = parts[0], parts[1].strip()
    if not _DURATION_PATTERN.fullmatch(duration_raw):
        raise AssistantInputError(
            "Invalid duration. Use `s`, `m`, `h`, or `d` (for example: `45s`, `15m`, `1h30m`, `2d`)."
        )

    total_seconds = 0
    for amount_str, unit in _DURATION_TOKEN_PATTERN.findall(duration_raw):
        total_seconds += int(amount_str) * _UNIT_SECONDS[unit.lower()]

    if total_seconds <= 0:
        raise AssistantInputError("Reminder time must be greater than zero.")
    if total_seconds > _MAX_REMINDER_SECONDS:
        raise AssistantInputError("Reminder time cannot exceed 30 days.")
    if not message:
        raise AssistantInputError("Please include a reminder message.")

    return timedelta(seconds=total_seconds), format_duration(total_seconds), message
