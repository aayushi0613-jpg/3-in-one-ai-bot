"""Convert Markdown responses into clean, styled Telegram HTML."""

import html
import re

_FENCE_RE = re.compile(r"```([a-zA-Z0-9_+-]*)[ \t]*\n(.*?)```", re.DOTALL)
_INLINE_CODE_RE = re.compile(r"`([^`\n]+)`")
_LINK_RE = re.compile(r"\[([^\]\n]+)\]\((https?://[^\s)]+)\)")
_HEADING_RE = re.compile(r"^\s{0,3}(#{1,6})\s+(.+?)\s*#*\s*$")
_HR_RE = re.compile(r"^\s*([-*_])\1{2,}\s*$")
_BULLET_RE = re.compile(r"^([ \t]*)[-*+]\s+(.*)$")
_ORDERED_RE = re.compile(r"^([ \t]*)(\d+)\.\s+(.*)$")
_QUOTE_RE = re.compile(r"^\s*>\s?(.*)$")

_STRIKE_RE = re.compile(r"~~(.+?)~~")
_DOUBLE_BOLD_RE = re.compile(r"\*\*(.+?)\*\*|__(.+?)__")
_SINGLE_BOLD_RE = re.compile(r"(?<!\w)\*([^\s*][^*]*?[^\s*]|[^\s*])\*(?!\w)")
_ITALIC_RE = re.compile(r"(?<!\w)_([^\s_][^_]*?[^\s_]|[^\s_])_(?!\w)")

_DIVIDER = "───────────────"


def _apply_inline_formatting(line: str) -> str:
    escaped = html.escape(line, quote=False)
    escaped = _STRIKE_RE.sub(r"<s>\1</s>", escaped)
    escaped = _DOUBLE_BOLD_RE.sub(
        lambda m: f"<b>{m.group(1) if m.group(1) is not None else m.group(2)}</b>",
        escaped,
    )
    escaped = _SINGLE_BOLD_RE.sub(r"<b>\1</b>", escaped)
    escaped = _ITALIC_RE.sub(r"<i>\1</i>", escaped)
    return escaped


def markdown_to_telegram_html(text: str) -> str:
    """Convert standard or Telegram-style Markdown into valid Telegram HTML."""
    if not text:
        return ""

    placeholders: dict[str, str] = {}
    counter = 0

    def _stash(rendered_html: str) -> str:
        nonlocal counter
        token = f"\x01PH{counter}\x01"
        counter += 1
        placeholders[token] = rendered_html
        return token

    def _replace_fence(match: re.Match[str]) -> str:
        lang = re.sub(r"[^a-zA-Z0-9_+-]", "", match.group(1) or "")
        code = html.escape(match.group(2).rstrip("\n"), quote=False)
        if lang:
            return _stash(f'<pre><code class="language-{lang}">{code}</code></pre>')
        return _stash(f"<pre><code>{code}</code></pre>")

    working = _FENCE_RE.sub(_replace_fence, text)
    working = _INLINE_CODE_RE.sub(
        lambda m: _stash(f"<code>{html.escape(m.group(1), quote=False)}</code>"),
        working,
    )
    working = _LINK_RE.sub(
        lambda m: _stash(
            f'<a href="{html.escape(m.group(2), quote=True)}">'
            f"{html.escape(m.group(1), quote=False)}</a>"
        ),
        working,
    )

    out_lines: list[str] = []
    quote_buffer: list[str] = []

    def _flush_quotes() -> None:
        if quote_buffer:
            joined = "\n".join(quote_buffer)
            out_lines.append(f"<blockquote>{joined}</blockquote>")
            quote_buffer.clear()

    for line in working.splitlines():
        quote_match = _QUOTE_RE.match(line)
        if quote_match:
            quote_buffer.append(_apply_inline_formatting(quote_match.group(1)))
            continue
        _flush_quotes()

        if _HR_RE.match(line):
            out_lines.append(_DIVIDER)
            continue

        heading_match = _HEADING_RE.match(line)
        if heading_match:
            level = len(heading_match.group(1))
            title = _apply_inline_formatting(heading_match.group(2))
            if level <= 2:
                out_lines.append(f"<b><u>{title}</u></b>")
            else:
                out_lines.append(f"<b>{title}</b>")
            continue

        bullet_match = _BULLET_RE.match(line)
        if bullet_match:
            indent = "  " if len(bullet_match.group(1).expandtabs(2)) >= 2 else ""
            item = _apply_inline_formatting(bullet_match.group(2))
            out_lines.append(f"{indent}• {item}")
            continue

        ordered_match = _ORDERED_RE.match(line)
        if ordered_match:
            indent = "  " if len(ordered_match.group(1).expandtabs(2)) >= 2 else ""
            num = ordered_match.group(2)
            item = _apply_inline_formatting(ordered_match.group(3))
            out_lines.append(f"{indent}<b>{num}.</b> {item}")
            continue

        out_lines.append(_apply_inline_formatting(line))

    _flush_quotes()

    result = "\n".join(out_lines)
    for token, value in placeholders.items():
        result = result.replace(token, value)

    return re.sub(r"\n{3,}", "\n\n", result).strip()


def split_markdown_safely(text: str, limit: int = 3200) -> list[str]:
    """Split Markdown text into chunks without leaving code fences unclosed."""
    text = text.strip()
    if not text:
        return []

    chunks: list[str] = []
    open_fence_lang: str | None = None

    while len(text) > limit:
        split_at = text.rfind("\n\n", 0, limit)
        if split_at == -1:
            split_at = text.rfind("\n", 0, limit)
        if split_at == -1:
            split_at = text.rfind(" ", 0, limit)
        if split_at <= 0:
            split_at = limit

        chunk = text[:split_at].strip()
        rest = text[split_at:].strip()

        if open_fence_lang is not None:
            chunk = f"```{open_fence_lang}\n{chunk}"

        # Track fence state from the start of this chunk (including any prepended fence).
        fence_state: str | None = None
        for raw_line in chunk.splitlines():
            stripped = raw_line.strip()
            if stripped.startswith("```"):
                if fence_state is None:
                    fence_state = stripped[3:].strip()
                else:
                    fence_state = None

        if fence_state is not None:
            chunk = f"{chunk}\n```"
            open_fence_lang = fence_state
        else:
            open_fence_lang = None

        if chunk:
            chunks.append(chunk)
        text = rest

    if text:
        if open_fence_lang is not None:
            text = f"```{open_fence_lang}\n{text}"
            if not text.rstrip().endswith("```"):
                text = f"{text}\n```"
        chunks.append(text)

    return chunks
