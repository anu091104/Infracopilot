"""Load raw files (Markdown, HTML, PDF, text) into one common Document shape.

Concept: every source format is messy in its own way. A loader's job is to
turn it into clean text plus metadata, so the rest of the pipeline never
cares where the text came from.
"""
from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator

from bs4 import BeautifulSoup
from pypdf import PdfReader

SUPPORTED_EXTENSIONS = {".md", ".markdown", ".html", ".htm", ".pdf", ".txt"}

FRONT_MATTER_RE = re.compile(r"\A---\s*\n(.*?)\n---\s*\n", re.DOTALL)
TITLE_RE = re.compile(r"^title:\s*[\"']?(.+?)[\"']?\s*$", re.MULTILINE)
HUGO_SHORTCODE_RE = re.compile(r"\{\{[<%].*?[%>]\}\}", re.DOTALL)
HTML_COMMENT_RE = re.compile(r"<!--.*?-->", re.DOTALL)
FIRST_H1_RE = re.compile(r"^#\s+(.+)$", re.MULTILINE)
EXTRA_BLANK_LINES_RE = re.compile(r"\n{3,}")


@dataclass
class Document:
    source_path: str
    title: str
    doc_type: str
    text: str
    metadata: dict = field(default_factory=dict)

    @property
    def content_hash(self) -> str:
        return hashlib.sha256(self.text.encode("utf-8")).hexdigest()


def _clean(text: str) -> str:
    text = text.replace("\r\n", "\n")
    text = EXTRA_BLANK_LINES_RE.sub("\n\n", text)
    return text.strip()


def load_markdown(path: Path) -> tuple[str, str]:
    raw = path.read_text(encoding="utf-8", errors="ignore")
    title = ""

    front_matter = FRONT_MATTER_RE.match(raw)
    if front_matter:
        title_match = TITLE_RE.search(front_matter.group(1))
        if title_match:
            title = title_match.group(1)
        raw = raw[front_matter.end():]

    # Kubernetes/Docker docs are built with Hugo, so they contain template
    # shortcodes like {{< note >}}. They mean nothing to an LLM: strip them.
    raw = HUGO_SHORTCODE_RE.sub("", raw)
    raw = HTML_COMMENT_RE.sub("", raw)

    if not title:
        h1 = FIRST_H1_RE.search(raw)
        title = h1.group(1).strip() if h1 else path.stem
    return title, _clean(raw)


def load_html(path: Path) -> tuple[str, str]:
    soup = BeautifulSoup(path.read_text(encoding="utf-8", errors="ignore"), "html.parser")
    for tag in soup(["script", "style", "nav", "footer", "header", "aside"]):
        tag.decompose()

    # Turn HTML headings into Markdown headings so the markdown-aware
    # chunker can use the document structure.
    for level in range(1, 7):
        for heading in soup.find_all(f"h{level}"):
            heading.replace_with(f"\n\n{'#' * level} {heading.get_text(' ', strip=True)}\n\n")

    title = soup.title.get_text(strip=True) if soup.title else path.stem
    return title, _clean(soup.get_text("\n"))


def load_pdf(path: Path) -> tuple[str, str]:
    reader = PdfReader(str(path))
    pages = [page.extract_text() or "" for page in reader.pages]
    title = ""
    if reader.metadata and reader.metadata.title:
        title = str(reader.metadata.title)
    return title or path.stem, _clean("\n\n".join(pages))


def load_text(path: Path) -> tuple[str, str]:
    return path.stem, _clean(path.read_text(encoding="utf-8", errors="ignore"))


LOADERS = {
    ".md": ("markdown", load_markdown),
    ".markdown": ("markdown", load_markdown),
    ".html": ("html", load_html),
    ".htm": ("html", load_html),
    ".pdf": ("pdf", load_pdf),
    ".txt": ("text", load_text),
}


def load_file(path: Path, root: Path) -> Document | None:
    doc_type, loader = LOADERS[path.suffix.lower()]
    try:
        title, text = loader(path)
    except Exception as exc:  # one broken file should not stop the whole run
        print(f"  ! skipped {path.name}: {exc}")
        return None
    if not text:
        return None
    return Document(
        source_path=path.relative_to(root).as_posix(),
        title=title,
        doc_type=doc_type,
        text=text,
    )


def load_directory(root: str | Path) -> Iterator[Document]:
    root = Path(root)
    for path in sorted(root.rglob("*")):
        if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS:
            doc = load_file(path, root)
            if doc is not None:
                yield doc
