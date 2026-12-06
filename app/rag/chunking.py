"""Split Markdown policy documents into section-sized chunks."""

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path


@dataclass
class Chunk:
    chunk_id: str
    title: str      # document title (the "# " heading)
    section: str    # section heading (the "## " heading), or "Overview"
    file: str
    text: str

    def as_context(self) -> str:
        return f"{self.title} - {self.section}\n{self.text}"


def chunk_markdown(text: str, file_name: str, max_chars: int = 1200) -> list[Chunk]:
    """One chunk per '## ' section; long sections are split on paragraph boundaries."""
    title_match = re.search(r"^# (.+)$", text, flags=re.MULTILINE)
    title = title_match.group(1).strip() if title_match else Path(file_name).stem

    sections: list[tuple[str, str]] = []
    current_heading, current_lines = "Overview", []
    for line in text.splitlines():
        if line.startswith("# "):
            continue
        if line.startswith("## "):
            sections.append((current_heading, "\n".join(current_lines)))
            current_heading, current_lines = line[3:].strip(), []
        else:
            current_lines.append(line)
    sections.append((current_heading, "\n".join(current_lines)))

    chunks: list[Chunk] = []
    for heading, body in sections:
        body = body.strip()
        if not body:
            continue
        for part in _split_long(body, max_chars):
            digest = hashlib.sha1(f"{file_name}|{heading}|{part}".encode()).hexdigest()[:12]
            chunks.append(Chunk(chunk_id=digest, title=title, section=heading, file=file_name, text=part))
    return chunks


def _split_long(body: str, max_chars: int) -> list[str]:
    if len(body) <= max_chars:
        return [body]
    parts, current = [], ""
    for para in body.split("\n\n"):
        if current and len(current) + len(para) + 2 > max_chars:
            parts.append(current.strip())
            current = ""
        current += para + "\n\n"
    if current.strip():
        parts.append(current.strip())
    return parts


def load_directory(directory: Path) -> list[Chunk]:
    chunks: list[Chunk] = []
    for path in sorted(directory.glob("*.md")) + sorted(directory.glob("*.txt")):
        chunks.extend(chunk_markdown(path.read_text(encoding="utf-8"), path.name))
    return chunks
