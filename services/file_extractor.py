"""Extract readable text and structure from office, archive, notebook, and text files."""

import io
import json
import mimetypes
import re
import sqlite3
import tempfile
import xml.etree.ElementTree as ET
import zipfile
from html.parser import HTMLParser
from pathlib import Path

MAX_EXTRACTED_CHARS = 24_000
MAX_ZIP_UNCOMPRESSED_BYTES = 15 * 1024 * 1024
MAX_ZIP_ENTRIES = 25

TEXT_EXTENSIONS = {
    ".bash",
    ".bat",
    ".c",
    ".cfg",
    ".conf",
    ".cpp",
    ".cs",
    ".css",
    ".csv",
    ".eml",
    ".env",
    ".go",
    ".h",
    ".hpp",
    ".htm",
    ".html",
    ".ini",
    ".java",
    ".js",
    ".json",
    ".jsonl",
    ".jsx",
    ".kt",
    ".log",
    ".md",
    ".php",
    ".ps1",
    ".py",
    ".r",
    ".rb",
    ".rs",
    ".sh",
    ".sql",
    ".svg",
    ".tex",
    ".toml",
    ".ts",
    ".tsv",
    ".tsx",
    ".txt",
    ".xml",
    ".yaml",
    ".yml",
}

TEXT_MIME_TYPES = {
    "application/javascript",
    "application/json",
    "application/ld+json",
    "application/sql",
    "application/x-httpd-php",
    "application/x-python-code",
    "application/x-sh",
    "application/xml",
}

GEMINI_BINARY_MIMES = {
    "application/pdf",
    "image/gif",
    "image/jpeg",
    "image/png",
    "image/webp",
    "audio/aac",
    "audio/flac",
    "audio/mp3",
    "audio/mp4",
    "audio/mpeg",
    "audio/ogg",
    "audio/wav",
    "audio/x-m4a",
    "video/mp4",
    "video/quicktime",
    "video/webm",
}


class _HTMLTextExtractor(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self._skip = False
        self._parts: list[str] = []

    def handle_starttag(self, tag: str, attrs) -> None:
        if tag in ("script", "style"):
            self._skip = True
        elif tag in ("p", "br", "div", "li", "h1", "h2", "h3", "h4", "tr"):
            self._parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        if tag in ("script", "style"):
            self._skip = False

    def handle_data(self, data: str) -> None:
        if not self._skip and data.strip():
            self._parts.append(data.strip() + " ")

    def get_text(self) -> str:
        raw = "".join(self._parts)
        return re.sub(r"\n{3,}", "\n\n", raw).strip()


def infer_mime_type(filename: str, mime_type: str | None) -> str:
    """Normalize or guess MIME type from filename when generic."""
    if mime_type and mime_type != "application/octet-stream":
        return mime_type.lower()
    guessed, _ = mimetypes.guess_type(filename)
    return (guessed or mime_type or "application/octet-stream").lower()


def _local_tag(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def _extract_docx(data: bytes) -> str:
    sections: list[str] = []
    with zipfile.ZipFile(io.BytesIO(data)) as zf:
        xml_names = [
            name
            for name in zf.namelist()
            if name == "word/document.xml"
            or re.fullmatch(r"word/(header|footer)\d+\.xml", name)
        ]
        # Put main document first, then headers/footers.
        xml_names.sort(key=lambda n: (0 if n == "word/document.xml" else 1, n))

        for name in xml_names:
            info = zf.getinfo(name)
            if info.file_size > MAX_ZIP_UNCOMPRESSED_BYTES:
                continue
            root = ET.fromstring(zf.read(name))
            paragraphs: list[str] = []
            for elem in root.iter():
                if _local_tag(elem.tag) == "p":
                    texts = [
                        node.text
                        for node in elem.iter()
                        if _local_tag(node.tag) in ("t", "delText") and node.text
                    ]
                    line = "".join(texts).strip()
                    if line:
                        paragraphs.append(line)
            if paragraphs:
                sections.append("\n".join(paragraphs))

    return "\n\n".join(sections).strip()


def _extract_xlsx(data: bytes) -> str:
    sections: list[str] = []
    with zipfile.ZipFile(io.BytesIO(data)) as zf:
        shared_strings: list[str] = []
        if "xl/sharedStrings.xml" in zf.namelist():
            ss_info = zf.getinfo("xl/sharedStrings.xml")
            if ss_info.file_size <= MAX_ZIP_UNCOMPRESSED_BYTES:
                ss_root = ET.fromstring(zf.read("xl/sharedStrings.xml"))
                for si in ss_root:
                    if _local_tag(si.tag) == "si":
                        chunks = [
                            node.text
                            for node in si.iter()
                            if _local_tag(node.tag) == "t" and node.text
                        ]
                        shared_strings.append("".join(chunks))

        sheet_names = sorted(
            name
            for name in zf.namelist()
            if re.fullmatch(r"xl/worksheets/sheet\d+\.xml", name)
        )
        for idx, sheet_path in enumerate(sheet_names, start=1):
            info = zf.getinfo(sheet_path)
            if info.file_size > MAX_ZIP_UNCOMPRESSED_BYTES:
                continue
            root = ET.fromstring(zf.read(sheet_path))
            rows_out: list[str] = []
            for row_elem in root.iter():
                if _local_tag(row_elem.tag) != "row":
                    continue
                row_cells: list[str] = []
                for cell in row_elem:
                    if _local_tag(cell.tag) != "c":
                        continue
                    cell_type = cell.attrib.get("t", "")
                    val_text = ""
                    for child in cell:
                        tag = _local_tag(child.tag)
                        if tag == "v" and child.text is not None:
                            if cell_type == "s" and child.text.isdigit():
                                s_idx = int(child.text)
                                val_text = (
                                    shared_strings[s_idx]
                                    if 0 <= s_idx < len(shared_strings)
                                    else child.text
                                )
                            else:
                                val_text = child.text
                        elif tag == "is":
                            val_text = "".join(
                                n.text
                                for n in child.iter()
                                if _local_tag(n.tag) == "t" and n.text
                            )
                    row_cells.append(val_text.strip())
                if any(row_cells):
                    rows_out.append("\t".join(row_cells))
            if rows_out:
                sections.append(f"--- Sheet {idx} ---\n" + "\n".join(rows_out))

    return "\n\n".join(sections).strip()


def _extract_pptx(data: bytes) -> str:
    slides_out: list[str] = []
    with zipfile.ZipFile(io.BytesIO(data)) as zf:
        slide_files = sorted(
            (
                name
                for name in zf.namelist()
                if re.fullmatch(r"ppt/slides/slide\d+\.xml", name)
            ),
            key=lambda n: int(re.search(r"(\d+)\.xml$", n).group(1)),
        )
        for idx, slide_path in enumerate(slide_files, start=1):
            info = zf.getinfo(slide_path)
            if info.file_size > MAX_ZIP_UNCOMPRESSED_BYTES:
                continue
            root = ET.fromstring(zf.read(slide_path))
            lines: list[str] = []
            for elem in root.iter():
                if _local_tag(elem.tag) == "p":
                    texts = [
                        node.text
                        for node in elem.iter()
                        if _local_tag(node.tag) == "t" and node.text
                    ]
                    line = "".join(texts).strip()
                    if line:
                        lines.append(line)
            if lines:
                slides_out.append(f"--- Slide {idx} ---\n" + "\n".join(lines))

    return "\n\n".join(slides_out).strip()


def _extract_opendocument(data: bytes) -> str:
    with zipfile.ZipFile(io.BytesIO(data)) as zf:
        if "content.xml" not in zf.namelist():
            return ""
        info = zf.getinfo("content.xml")
        if info.file_size > MAX_ZIP_UNCOMPRESSED_BYTES:
            return ""
        root = ET.fromstring(zf.read("content.xml"))
        lines: list[str] = []
        for elem in root.iter():
            if _local_tag(elem.tag) in ("p", "h"):
                text = "".join(elem.itertext()).strip()
                if text:
                    lines.append(text)
        return "\n".join(lines).strip()


def _extract_epub(data: bytes) -> str:
    chapters: list[str] = []
    with zipfile.ZipFile(io.BytesIO(data)) as zf:
        html_files = sorted(
            name
            for name in zf.namelist()
            if Path(name).suffix.lower() in (".xhtml", ".html", ".htm")
        )
        for name in html_files[:30]:
            info = zf.getinfo(name)
            if info.file_size > MAX_ZIP_UNCOMPRESSED_BYTES:
                continue
            parser = _HTMLTextExtractor()
            parser.feed(zf.read(name).decode("utf-8", errors="replace"))
            text = parser.get_text()
            if text:
                chapters.append(text)
    return "\n\n".join(chapters).strip()


def _extract_rtf(data: bytes) -> str:
    raw = data.decode("latin-1", errors="replace")
    # Remove RTF metadata/destination groups without merging adjacent control words and text.
    cleaned = re.sub(
        r"\{\\(?:fonttbl|colortbl|stylesheet|info|\*)[^{}]*\}",
        " ",
        raw,
    )
    cleaned = re.sub(r"\\par[d]?\b", "\n", cleaned)
    cleaned = re.sub(r"\\tab\b", "\t", cleaned)
    cleaned = re.sub(r"\\'[0-9a-fA-F]{2}", "", cleaned)
    cleaned = re.sub(r"\\[a-zA-Z]+-?\d* ?", "", cleaned)
    cleaned = cleaned.replace("{", "").replace("}", "")
    cleaned = re.sub(r"[ \t]+\n", "\n", cleaned)
    return re.sub(r"\n{3,}", "\n\n", cleaned).strip()


def _extract_ipynb(data: bytes) -> str:
    notebook = json.loads(data.decode("utf-8-sig"))
    cells = notebook.get("cells", [])
    parts: list[str] = []
    for idx, cell in enumerate(cells, start=1):
        cell_type = cell.get("cell_type", "unknown")
        source = cell.get("source", "")
        if isinstance(source, list):
            source = "".join(source)
        source = str(source).strip()
        if not source:
            continue
        if cell_type == "code":
            parts.append(f"### Cell {idx} (code)\n```python\n{source}\n```")
        else:
            parts.append(f"### Cell {idx} ({cell_type})\n{source}")
    return "\n\n".join(parts).strip()


def _extract_sqlite(data: bytes) -> str:
    with tempfile.NamedTemporaryFile(suffix=".db") as tmp:
        tmp.write(data)
        tmp.flush()
        conn = sqlite3.connect(f"file:{tmp.name}?mode=ro", uri=True)
        try:
            tables = [
                row[0]
                for row in conn.execute(
                    "SELECT name FROM sqlite_master WHERE type='table' ORDER BY name"
                ).fetchall()
            ]
            sections: list[str] = [f"SQLite Tables ({len(tables)}): {', '.join(tables)}"]
            for table in tables[:10]:
                safe_table = table.replace('"', '""')
                cols = [
                    r[1]
                    for r in conn.execute(f'PRAGMA table_info("{safe_table}")').fetchall()
                ]
                count = conn.execute(f'SELECT COUNT(*) FROM "{safe_table}"').fetchone()[0]
                rows = conn.execute(f'SELECT * FROM "{safe_table}" LIMIT 5').fetchall()
                sections.append(
                    f"\nTable `{table}` ({count} rows) | Columns: {', '.join(cols)}"
                )
                for r in rows:
                    sections.append("  " + str(r))
            return "\n".join(sections).strip()
        finally:
            conn.close()


def _extract_zip_summary(data: bytes) -> str:
    lines: list[str] = []
    total_uncompressed = 0
    with zipfile.ZipFile(io.BytesIO(data)) as zf:
        infos = zf.infolist()
        lines.append(f"ZIP archive containing {len(infos)} entry/entries:")
        for info in infos[:MAX_ZIP_ENTRIES]:
            if info.is_dir():
                continue
            lines.append(f"- {info.filename} ({info.file_size} bytes)")

        extracted_snippets: list[str] = []
        for info in infos[:15]:
            if info.is_dir() or info.file_size == 0 or info.file_size > 512_000:
                continue
            total_uncompressed += info.file_size
            if total_uncompressed > MAX_ZIP_UNCOMPRESSED_BYTES:
                break
            entry_bytes = zf.read(info.filename)
            entry_text = extract_document_text(
                info.filename,
                None,
                entry_bytes,
                allow_archives=False,
            )
            if entry_text:
                extracted_snippets.append(
                    f"--- {info.filename} ---\n{entry_text[:4000]}"
                )

        if extracted_snippets:
            lines.append("\nExtracted file contents:\n" + "\n\n".join(extracted_snippets))
    return "\n".join(lines).strip()


def _extract_legacy_doc(data: bytes) -> str:
    """Best-effort readable text extraction from legacy binary .doc files."""
    utf16_runs = re.findall(rb"(?:[\x20-\x7e]\x00){6,}", data)
    decoded_utf16 = [run.decode("utf-16-le", errors="ignore").strip() for run in utf16_runs]
    ascii_runs = re.findall(rb"[\x20-\x7e]{8,}", data)
    decoded_ascii = [run.decode("ascii", errors="ignore").strip() for run in ascii_runs]

    seen: set[str] = set()
    lines: list[str] = []
    for line in decoded_utf16 + decoded_ascii:
        if line and line not in seen and not line.startswith(("Microsoft ", "Root Entry")):
            seen.add(line)
            lines.append(line)
    return "\n".join(lines).strip()


def decode_text_file(filename: str, mime_type: str | None, data: bytes) -> str | None:
    """Decode uploaded bytes as text if the file is a text, code, or config file."""
    if b"\x00" in data:
        if data.startswith((b"\xff\xfe", b"\xfe\xff")):
            try:
                return data.decode("utf-16")
            except UnicodeDecodeError:
                return None
        return None

    ext = Path(filename).suffix.lower()
    normalized_mime = infer_mime_type(filename, mime_type)
    explicit_text = (
        ext in TEXT_EXTENSIONS
        or normalized_mime.startswith("text/")
        or normalized_mime in TEXT_MIME_TYPES
    )
    if not explicit_text and normalized_mime != "application/octet-stream":
        return None

    encodings = ("utf-8-sig", "utf-8", "latin-1") if explicit_text else ("utf-8-sig", "utf-8")
    for encoding in encodings:
        try:
            text = data.decode(encoding)
        except UnicodeDecodeError:
            continue
        if not explicit_text and text:
            printable = sum(1 for ch in text[:1000] if ch.isprintable() or ch in "\n\r\t")
            if printable / min(len(text), 1000) < 0.85:
                return None
        return text
    return None


def extract_document_text(
    filename: str,
    mime_type: str | None,
    data: bytes,
    allow_archives: bool = True,
) -> str | None:
    """Extract readable text from Office documents, archives, notebooks, DBs, or text files."""
    ext = Path(filename).suffix.lower()
    normalized_mime = infer_mime_type(filename, mime_type)

    try:
        if ext == ".docx" or normalized_mime == (
            "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
        ):
            return _extract_docx(data)

        if ext == ".doc" or normalized_mime == "application/msword":
            return _extract_legacy_doc(data)

        if ext in (".xlsx", ".xlsm") or normalized_mime == (
            "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
        ):
            return _extract_xlsx(data)

        if ext == ".pptx" or normalized_mime == (
            "application/vnd.openxmlformats-officedocument.presentationml.presentation"
        ):
            return _extract_pptx(data)

        if ext in (".odt", ".ods", ".odp") or normalized_mime.startswith(
            "application/vnd.oasis.opendocument."
        ):
            return _extract_opendocument(data)

        if ext == ".epub" or normalized_mime == "application/epub+zip":
            return _extract_epub(data)

        if ext == ".rtf" or normalized_mime in ("application/rtf", "text/rtf"):
            return _extract_rtf(data)

        if ext == ".ipynb":
            return _extract_ipynb(data)

        if ext in (".db", ".sqlite", ".sqlite3") or normalized_mime in (
            "application/x-sqlite3",
            "application/vnd.sqlite3",
        ):
            return _extract_sqlite(data)

        if allow_archives and (
            ext == ".zip"
            or normalized_mime in ("application/zip", "application/x-zip-compressed")
        ):
            return _extract_zip_summary(data)
    except (zipfile.BadZipFile, ET.ParseError, json.JSONDecodeError, sqlite3.Error, KeyError, ValueError):
        return None

    return decode_text_file(filename, mime_type, data)
