"""Document loaders: one per file type, registered by suffix.

The registry is the pluggable seam — a crawler or any new source registers a
loader function and the rest of the pipeline is unchanged. Loaders normalize
to plain text but preserve structure cues: HTML headings become markdown-style
``#`` prefixes so the structure-aware chunker works across formats.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

from bs4 import BeautifulSoup
from pypdf import PdfReader

from rag_crucible.types import DocMeta, Document, StrictModel, doc_id_for


class LoaderError(Exception):
    """A file matched a registered suffix but could not be loaded."""


LoaderFn = Callable[[Path, str], Document]
# A lab target's own loader (target.load): a file's text, or None to skip it.
ExtraLoader = Callable[[Path], str | None]


class SkippedFile(StrictModel):
    source: str
    suffix: str
    reason: str
    detail: str | None = None


_LOADERS: dict[str, LoaderFn] = {}


def register_loader(suffix: str, fn: LoaderFn) -> None:
    _LOADERS[suffix.lower()] = fn


def supported_suffixes() -> tuple[str, ...]:
    return tuple(sorted(_LOADERS))


def corpus_files(root: Path) -> list[Path]:
    """Every file ``load_corpus`` reads or skips under ``root``, sorted: a
    link to a file is read where it sits, under its own name; a directory
    reached only through a link is not walked."""
    return sorted(p for p in root.rglob("*") if p.is_file())


def load_corpus(
    root: Path, extra_loader: ExtraLoader | None = None
) -> tuple[list[Document], list[SkippedFile]]:
    """Load every supported file under ``root`` (sorted for determinism).

    Unsupported and malformed files are returned as auditable skip records.
    ``extra_loader`` (a lab target's ``target.load``) is called for each file
    whose suffix no loader reads: its text is loaded as a plain document, and
    None skips the file, recorded as "target.load returned None". Without it,
    nothing changes: such a file is skipped as an unsupported suffix.
    """
    if not root.is_dir():
        raise LoaderError(f"corpus directory not found: {root}")
    documents: list[Document] = []
    skipped: list[SkippedFile] = []
    for path in corpus_files(root):
        source = path.relative_to(root).as_posix()
        loader = _LOADERS.get(path.suffix.lower())
        if loader is None and extra_loader is not None:
            loaded = _load_extra(extra_loader, path, source)
            if isinstance(loaded, Document):
                documents.append(loaded)
            else:
                skipped.append(loaded)
            continue
        if loader is None:
            skipped.append(
                SkippedFile(
                    source=source,
                    suffix=path.suffix.lower() or "<none>",
                    reason="unsupported_suffix",
                )
            )
            continue
        try:
            documents.append(loader(path, source))
        except Exception as exc:
            skipped.append(
                SkippedFile(
                    source=source,
                    suffix=path.suffix.lower(),
                    reason="loader_error",
                    detail=f"{type(exc).__name__}: {exc}",
                )
            )
    return documents, skipped


def _load_extra(extra_loader: ExtraLoader, path: Path, source: str) -> Document | SkippedFile:
    suffix = path.suffix.lower() or "<none>"
    try:
        text = extra_loader(path)
    except Exception as exc:
        return SkippedFile(
            source=source,
            suffix=suffix,
            reason="loader_error",
            detail=f"target.load raised {type(exc).__name__}: {exc}",
        )
    if text is None:
        return SkippedFile(source=source, suffix=suffix, reason="target.load returned None")
    if not isinstance(text, str):
        return SkippedFile(
            source=source,
            suffix=suffix,
            reason="loader_error",
            detail=f"target.load returned {type(text).__name__}, not str or None",
        )
    return _make_document(source, text, suffix.lstrip("."), title=path.stem)


def _make_document(source: str, text: str, filetype: str, title: str | None) -> Document:
    return Document(
        doc_id=doc_id_for(source, text),
        source=source,
        text=text,
        meta=DocMeta(title=title, filetype=filetype),
    )


def _load_text(path: Path, source: str) -> Document:
    text = path.read_text(encoding="utf-8", errors="replace")
    return _make_document(source, text, path.suffix.lstrip(".").lower(), title=path.stem)


def _load_markdown(path: Path, source: str) -> Document:
    text = path.read_text(encoding="utf-8", errors="replace")
    title = next(
        (line[2:].strip() for line in text.splitlines() if line.startswith("# ")),
        path.stem,
    )
    return _make_document(source, text, "md", title=title)


_HTML_BLOCK_TAGS = ("h1", "h2", "h3", "h4", "h5", "h6", "p", "li", "pre", "blockquote")


def _load_html(path: Path, source: str) -> Document:
    soup = BeautifulSoup(path.read_text(encoding="utf-8", errors="replace"), "html.parser")
    for tag in soup(["script", "style"]):
        tag.decompose()
    lines: list[str] = []
    for el in soup.find_all(_HTML_BLOCK_TAGS):
        content = el.get_text(" ", strip=True)
        if not content:
            continue
        if el.name and el.name.startswith("h") and el.name[1:].isdigit():
            lines.append(f"{'#' * int(el.name[1:])} {content}")
        else:
            lines.append(content)
    title_tag = soup.find("title")
    title = title_tag.get_text(strip=True) if title_tag else path.stem
    return _make_document(source, "\n\n".join(lines), "html", title=title)


def _load_pdf(path: Path, source: str) -> Document:
    reader = PdfReader(path)
    pages = [page.extract_text() or "" for page in reader.pages]
    return _make_document(source, "\n\n".join(pages).strip(), "pdf", title=path.stem)


register_loader(".txt", _load_text)
register_loader(".md", _load_markdown)
register_loader(".html", _load_html)
register_loader(".htm", _load_html)
register_loader(".pdf", _load_pdf)
